"""UI-agnostic conversation engine.

``ConversationEngine.run_turn`` is the single entry point for the TUI,
plain REPL, one-shot CLI, and API. It emits typed events and persists the
turn through the native store.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncGenerator
from dataclasses import dataclass, replace
from time import monotonic

from loguru import logger

from aria.config.models import Chat as ChatConfig
from aria.core.events import (
    AnswerDelta,
    ArtifactCreated,
    Steered,
    ThinkingDelta,
    ThreadRenamed,
    ToolCallFinished,
    ToolCallStarted,
    TurnEvent,
    TurnFailed,
    TurnFinished,
    TurnRequest,
    TurnStarted,
)
from aria.core.mcp import (
    McpRegistry,
    McpStatus,
    load_servers,
    reset_current_registry,
    set_current_registry,
)
from aria.core.memory import (
    _reset_memory_for_edit,
    create_memory,
    drain_memory,
    restore_chat_history,
)
from aria.core.prompt import handle_request
from aria.core.render import (
    create_artifacts,
    extract_renderable_items,
    sources_footer,
    strip_model_sources,
)
from aria.core.state import AppStateNotInitializedError, _state
from aria.core.steering import (
    SteeringInbox,
    active_inbox,
    register_active_inbox,
    reset_current_inbox,
    set_current_inbox,
    steer_turn,
    unregister_active_inbox,
)
from aria.core.store.store import ConversationStore
from aria.core.streaming import (
    StreamAccumulator,
    ToolBudgetError,
    stream_agent_response,
)
from aria.core.title import maybe_title_thread
from aria.core.tracing import trace_session
from aria.llm.health import (
    EndpointStatus,
    check_endpoint,
    clear_endpoint_cache,
    display_url,
    is_transport_failure,
)
from aria.llm.memory import BackgroundFlushMemory
from aria.llm.utility import utility_completion
from aria.tools.identity import reset_current_user, set_current_user

# Threads with a turn running in this process. The engine instance is per
# frontend (the API constructs one per request), so the guard must be
# process-wide, like the steering inbox registry.
_active_turns: set[str] = set()


class TurnInProgressError(RuntimeError):
    """Raised when a turn is requested for a thread that is already running."""

    def __init__(self, thread_id: str) -> None:
        self.thread_id = thread_id
        super().__init__(
            f"A turn is already running for thread {thread_id}; "
            "wait for it to finish or steer it with a message."
        )


def is_turn_active(thread_id: str) -> bool:
    """Return True while a turn is running for *thread_id* in this process."""
    return thread_id in _active_turns


def _log_memory_task(task: asyncio.Task[int]) -> None:
    """Surface auto-memory failures without failing the finished turn."""
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        logger.warning(f"Auto-memory extraction failed: {exc}")


@dataclass
class _PendingTool:
    name: str
    label: str
    arguments: dict[str, object]


@dataclass(frozen=True)
class _ToolNote:
    """One tool result recorded for the closing answer after a failed loop."""

    name: str
    is_error: bool
    preview: str


def _tool_note_text(output: str | dict[str, object]) -> str:
    """Short one-line preview of a tool output for the closing answer."""
    text = output if isinstance(output, str) else json.dumps(output, default=str)
    text = " ".join(text.split())
    return text[:300] + ("…" if len(text) > 300 else "")


class ConversationEngine:
    """Run conversation turns against the initialized runtime."""

    def __init__(self, store: ConversationStore | None = None) -> None:
        self._store = store
        self._memories: dict[str, BackgroundFlushMemory] = {}
        self._mcp_registry: McpRegistry | None = None
        self._mcp_checked = False
        self._mcp_config_error = False
        self._mcp_lock = asyncio.Lock()
        # Only the newest turn's auto-memory extraction runs; a still-running
        # older extraction is cancelled so it cannot queue behind the next
        # user turn on a single-stream local model.
        self._memory_task: asyncio.Task[int] | None = None

    def steer(self, thread_id: str, text: str) -> bool:
        """Queue a mid-turn user message for the running turn on *thread_id*.

        Returns ``True`` when a turn is active and the message was queued,
        ``False`` when no turn is running for that thread.
        """
        return steer_turn(thread_id, text)

    async def _mcp(self) -> McpRegistry | None:
        """Return the shared MCP registry, connecting servers once per engine."""
        async with self._mcp_lock:
            if not self._mcp_checked:
                try:
                    servers = await asyncio.to_thread(load_servers, strict=True)
                except (OSError, ValueError):
                    logger.warning(
                        "Could not read MCP configuration; integrations skipped"
                    )
                    self._mcp_config_error = True
                    self._mcp_checked = True
                    return None
                if not servers:
                    self._mcp_checked = True
                    return None
                registry = McpRegistry(servers)
                self._mcp_registry = registry
                try:
                    await registry.connect_all()
                    self._mcp_checked = True
                finally:
                    if not self._mcp_checked:
                        self._mcp_registry = None
                        await registry.close()
            return self._mcp_registry

    async def _endpoint_gate(self) -> EndpointStatus:
        """Probe the chat endpoint, reusing a recent healthy verdict.

        Healthy and inconclusive verdicts are cached briefly in
        :mod:`aria.llm.health`, so consecutive turns — including API requests
        served by separate engine instances — do not each pay a fresh
        TCP/TLS round trip. Definitive failures are never cached.
        """
        return await check_endpoint(cache=True)

    async def mcp_status(self) -> dict[str, McpStatus] | None:
        """Read known server states without connecting; None means invalid config."""
        servers = []
        if not self._mcp_checked and self._mcp_registry is None:
            try:
                servers = await asyncio.to_thread(load_servers, strict=True)
            except (OSError, ValueError):
                return None
        if self._mcp_config_error:
            return None
        if (registry := self._mcp_registry) is not None:
            connected = set(registry.connected_names())
            pending = McpStatus.UNAVAILABLE if self._mcp_checked else McpStatus.CHECKING
            return {
                name: McpStatus.CONNECTED if name in connected else pending
                for name in registry.configured_names()
            }
        if self._mcp_checked:
            return {}
        return {server.name: McpStatus.NOT_CHECKED for server in servers}

    @property
    def store(self) -> ConversationStore:
        if self._store is not None:
            return self._store
        if _state.store is None:
            raise AppStateNotInitializedError("Conversation store is not initialized")
        return _state.store

    async def run_turn(self, request: TurnRequest) -> AsyncGenerator[TurnEvent, None]:
        """Execute one turn, yielding events and persisting the result.

        The requesting user is entered for the whole turn so user-scoped
        tools (memory) isolate their state per account. A steering inbox is
        installed for the turn so frontends can queue mid-turn messages.
        Only one turn runs per thread at a time; a concurrent call raises
        :class:`TurnInProgressError`.
        """
        if request.thread_id in _active_turns:
            raise TurnInProgressError(request.thread_id)
        _active_turns.add(request.thread_id)
        try:
            user_token = set_current_user(request.user_id)
            inbox = SteeringInbox()
            register_active_inbox(request.thread_id, inbox)
            inbox_token = set_current_inbox(inbox)
            try:
                async for event in self._run_turn(request):
                    yield event
            finally:
                reset_current_inbox(inbox_token)
                unregister_active_inbox(request.thread_id, inbox)
                reset_current_user(user_token)
        finally:
            _active_turns.discard(request.thread_id)

    async def _run_turn(self, request: TurnRequest) -> AsyncGenerator[TurnEvent, None]:
        # A new turn preempts any still-running extraction from the previous
        # turn so it cannot compete with this turn's first token.
        previous = self._memory_task
        if previous is not None and not previous.done():
            previous.cancel()
        workflow = _state.agents_workflow
        if workflow is None:
            raise AppStateNotInitializedError("Agent workflow is not initialized")
        if not request.thread_id:
            raise ValueError("TurnRequest.thread_id must be non-empty")

        store = self.store
        conversation = await asyncio.to_thread(
            store.get_conversation, request.thread_id
        )
        if conversation is None:
            user = await asyncio.to_thread(store.get_or_create_user, request.user_id)
            conversation = await asyncio.to_thread(
                store.create_conversation,
                user.id,
                conversation_id=request.thread_id,
            )

        if request.is_edit and request.edit_message_id:
            await asyncio.to_thread(
                store.delete_messages_after,
                request.thread_id,
                request.edit_message_id,
            )
            old_memory = self._memories.pop(request.thread_id, None)
            await drain_memory(old_memory)

        existing_messages = await asyncio.to_thread(
            store.get_messages, request.thread_id
        )
        if not request.is_first_message and not existing_messages:
            request = replace(request, is_first_message=True)

        user_message = await asyncio.to_thread(
            store.append_message,
            request.thread_id,
            "user",
            request.text,
        )
        assistant_message = await asyncio.to_thread(
            store.append_message,
            request.thread_id,
            "assistant",
            "",
        )

        yield TurnStarted(
            thread_id=request.thread_id,
            user_message_id=user_message.id,
            assistant_message_id=assistant_message.id,
        )

        # Fail fast only when the probe proved the endpoint unusable: a
        # refused connection or rejected credentials. Inconclusive probes
        # (timeout, malformed URL) must not block a turn that might succeed.
        # The probe runs concurrently with prompt construction so a cold
        # start never serializes the TCP/TLS round trip in front of it.
        mcp_token = set_current_registry(await self._mcp())
        endpoint_task = asyncio.create_task(self._endpoint_gate())
        try:
            prompt, prompt_meta = await handle_request(request)
        except Exception as exc:
            endpoint_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await endpoint_task
            logger.bind(thread_id=request.thread_id).exception(
                "Prompt construction failed"
            )
            await self._fail(assistant_message.id, "", str(exc))
            yield TurnFailed(
                thread_id=request.thread_id,
                user_message=request.text,
                error=str(exc),
            )
            return
        except BaseException:
            # Cancellation while building the prompt: do not leave the probe
            # task running unsupervised.
            endpoint_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await endpoint_task
            raise
        finally:
            reset_current_registry(mcp_token)

        endpoint = await endpoint_task
        error = ""
        if endpoint.reachable is False:
            error = (
                f"Model endpoint not reachable: "
                f"{display_url(endpoint.url)} ({endpoint.detail})"
            )
        elif not endpoint.authorized:
            error = (
                f"Model endpoint rejected the API key: "
                f"{display_url(endpoint.url)} ({endpoint.detail})"
            )
        if error:
            logger.bind(thread_id=request.thread_id).warning(error)
            await self._fail(assistant_message.id, "", error)
            yield TurnFailed(
                thread_id=request.thread_id,
                user_message=request.text,
                error=error,
            )
            return

        try:
            if request.is_edit and request.edit_message_id:
                memory = await _reset_memory_for_edit(request.thread_id, store)
            else:
                memory = self._memories.get(request.thread_id)
                if memory is None:
                    messages = await asyncio.to_thread(
                        store.get_messages, request.thread_id
                    )
                    memory = (
                        await restore_chat_history(request.thread_id, messages)
                        if messages
                        else create_memory(request.thread_id)
                    )
            self._memories[request.thread_id] = memory
        except Exception as exc:
            logger.bind(thread_id=request.thread_id).exception(
                "Memory preparation failed"
            )
            await self._fail(assistant_message.id, "", str(exc))
            yield TurnFailed(
                thread_id=request.thread_id,
                user_message=request.text,
                error=str(exc),
            )
            return

        accumulator = StreamAccumulator()
        pending: dict[str, _PendingTool] = {}
        # Recent tool results, used to write an honest closing answer when
        # the failure budget stops a turn.
        tool_notes: list[_ToolNote] = []
        mcp_token = set_current_registry(await self._mcp())
        generation_started = monotonic()
        generation_finished: float | None = None
        handler = None
        inbox = active_inbox(request.thread_id)
        steered_emitted = 0

        def _close_inbox() -> None:
            if inbox is not None:
                inbox.close()

        async def _flush_steered() -> list[Steered]:
            """Persist steered user messages drained by the workflow so far."""
            nonlocal steered_emitted
            if inbox is None or len(inbox.drained) <= steered_emitted:
                return []
            events: list[Steered] = []
            for text in inbox.drained[steered_emitted:]:
                record = await asyncio.to_thread(
                    store.append_message,
                    request.thread_id,
                    "user",
                    text,
                    metadata={"steered": True},
                )
                events.append(
                    Steered(
                        thread_id=request.thread_id, text=text, message_id=record.id
                    )
                )
            steered_emitted = len(inbox.drained)
            return events

        try:
            with trace_session(request.thread_id, request.user_id):
                handler = workflow.run(
                    user_msg=prompt,
                    memory=memory,
                    max_iterations=ChatConfig.max_iteration,
                )
                # One wall-clock budget for the whole agent stream; without
                # it a hung model connection stalls the turn forever.
                async with asyncio.timeout(ChatConfig.turn_timeout):
                    async for event in stream_agent_response(handler, accumulator):
                        if isinstance(event, (ThinkingDelta, AnswerDelta)):
                            generation_finished = monotonic()
                        elif isinstance(event, ToolCallStarted):
                            pending[event.tool_id] = _PendingTool(
                                name=event.name,
                                label=event.label,
                                arguments=event.arguments,
                            )
                        elif isinstance(event, ToolCallFinished):
                            started = pending.pop(event.tool_id, None)
                            tool_notes.append(
                                _ToolNote(
                                    name=started.name if started else "tool",
                                    is_error=event.is_error,
                                    preview=_tool_note_text(event.output),
                                )
                            )
                            await asyncio.to_thread(
                                store.add_tool_run,
                                assistant_message.id,
                                tool_id=event.tool_id or None,
                                name=started.name if started else "tool",
                                label=started.label if started else "",
                                arguments=started.arguments if started else {},
                                output=event.output,
                                is_error=event.is_error,
                            )
                            # The next model call starts after this tool result;
                            # measure the final answer call, not tool latency.
                            generation_started = monotonic()
                            generation_finished = None
                        yield event
                        for steered_event in await _flush_steered():
                            yield steered_event
            # The workflow run has ended: stop accepting steering before
            # any further awaiting so no message is queued into a finished turn.
            _close_inbox()
        except GeneratorExit:
            # The consumer abandoned the stream (aclose): persist the partial
            # answer best-effort. Never yield here; GeneratorExit propagates.
            _close_inbox()
            with contextlib.suppress(Exception):
                await asyncio.shield(_flush_steered())
            with contextlib.suppress(Exception):
                await asyncio.shield(
                    self._fail(
                        assistant_message.id,
                        accumulator.answer_text,
                        "abandoned",
                    )
                )
            raise
        except asyncio.CancelledError:
            _close_inbox()
            logger.bind(thread_id=request.thread_id).info("Turn cancelled")
            # The shield keeps the partial-answer persist running even under a
            # repeated cancellation; suppress absorbs that extra cancel so the
            # failure event is still emitted before the original re-raise.
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.shield(
                    self._fail(
                        assistant_message.id,
                        accumulator.answer_text,
                        "cancelled",
                        cancelled=True,
                    )
                )
            for steered_event in await _flush_steered():
                yield steered_event
            if steered_emitted:
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(
                        store.move_message_to_end, assistant_message.id
                    )
            yield TurnFailed(
                thread_id=request.thread_id,
                user_message=request.text,
                error="cancelled",
                cancelled=True,
            )
            raise
        except TimeoutError:
            _close_inbox()
            logger.bind(thread_id=request.thread_id).warning(
                f"Turn timed out after {ChatConfig.turn_timeout}s"
            )
            if handler is not None:
                with contextlib.suppress(Exception):
                    await handler.cancel_run(timeout=1.0)
            for steered_event in await _flush_steered():
                yield steered_event
            await self._fail(assistant_message.id, accumulator.answer_text, "timeout")
            if steered_emitted:
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(
                        store.move_message_to_end, assistant_message.id
                    )
            yield TurnFailed(
                thread_id=request.thread_id,
                user_message=request.text,
                error="timeout",
            )
            return
        except Exception as exc:
            _close_inbox()
            error = str(exc)
            # The workflow task outlives the abandoned event stream; cancel
            # it so it cannot keep running tools after the turn ended.
            if handler is not None:
                with contextlib.suppress(Exception):
                    await handler.cancel_run(timeout=1.0)
            if isinstance(exc, ToolBudgetError):
                logger.bind(thread_id=request.thread_id).warning(
                    f"Turn stopped: {error}"
                )
                for steered_event in await _flush_steered():
                    yield steered_event
                answer = await self._closing_answer(
                    request.thread_id, request.text, tool_notes, error
                )
                if answer is not None:
                    metadata = {
                        "tools_called": accumulator.tools_called,
                        "has_thinking": accumulator.has_thinking,
                        "stopped": "tool_failure_budget",
                        **prompt_meta,
                    }
                    await asyncio.to_thread(
                        store.update_message,
                        assistant_message.id,
                        content=answer,
                        metadata=metadata,
                    )
                    if steered_emitted:
                        with contextlib.suppress(Exception):
                            await asyncio.to_thread(
                                store.move_message_to_end, assistant_message.id
                            )
                    yield TurnFinished(
                        thread_id=request.thread_id,
                        assistant_message_id=assistant_message.id,
                        answer_text=answer,
                        tools_called=tuple(accumulator.tools_called),
                        has_thinking=accumulator.has_thinking,
                        metadata=metadata,
                    )
                    return
                error = (
                    "Tool calls kept failing, and the closing answer could "
                    f"not be generated either: {error}"
                )
            elif "Max iterations of" in error:
                logger.bind(thread_id=request.thread_id).warning(
                    f"Turn reached the tool-call limit: {error}"
                )
                error = (
                    "Aria stopped after reaching the tool-call limit because "
                    "the same steps kept failing. Try a simpler request or "
                    "rephrase what you need."
                )
            else:
                logger.bind(thread_id=request.thread_id).exception("Turn failed")
            if is_transport_failure(exc):
                # The cached "healthy" verdict is no longer trustworthy.
                clear_endpoint_cache()
                error = (
                    f"Model endpoint not reachable: "
                    f"{display_url(ChatConfig.api_url)} ({error})"
                )
            for steered_event in await _flush_steered():
                yield steered_event
            await self._fail(assistant_message.id, accumulator.answer_text, error)
            if steered_emitted:
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(
                        store.move_message_to_end, assistant_message.id
                    )
            yield TurnFailed(
                thread_id=request.thread_id,
                user_message=request.text,
                error=error,
            )
            return
        finally:
            reset_current_registry(mcp_token)

        # Flush any steering drained right at the end of the workflow before
        # persisting the final answer so no message is lost.
        leftover_steered = await _flush_steered()

        clean_text = strip_model_sources(accumulator.answer_text)
        paths, refs = extract_renderable_items(clean_text)
        try:
            artifacts, citation_names = await create_artifacts(paths, refs)
        except Exception:
            logger.bind(thread_id=request.thread_id).warning(
                "Artifact/citation processing failed"
            )
            artifacts, citation_names = [], []
        final_text = clean_text + sources_footer(citation_names)

        for artifact in artifacts:
            try:
                await asyncio.to_thread(
                    store.add_artifact,
                    assistant_message.id,
                    kind=artifact.kind,
                    name=artifact.name,
                    path=artifact.path,
                    url=artifact.url,
                    mime=artifact.mime,
                    size=artifact.size,
                )
            except Exception:
                logger.bind(
                    thread_id=request.thread_id, artifact=artifact.name
                ).warning("Failed to persist artifact", exc_info=True)

        metadata = {
            "tools_called": accumulator.tools_called,
            "has_thinking": accumulator.has_thinking,
            **prompt_meta,
        }
        # Usage is reported by the model server; persisting it lets a
        # resumed thread show how full the context was without a new call.
        if accumulator.prompt_tokens is not None:
            metadata["prompt_tokens"] = accumulator.prompt_tokens
        if accumulator.completion_tokens is not None:
            metadata["completion_tokens"] = accumulator.completion_tokens
        if generation_finished is not None and generation_finished > generation_started:
            metadata["generation_seconds"] = round(
                generation_finished - generation_started, 3
            )
        await asyncio.to_thread(
            store.update_message,
            assistant_message.id,
            content=final_text,
            metadata=metadata,
        )
        if inbox is not None and inbox.drained:
            # The steered user rows were appended after the assistant
            # placeholder was created; bump the assistant row to the end so
            # transcript order stays user → steered user → assistant.
            await asyncio.to_thread(store.move_message_to_end, assistant_message.id)

        for steered_event in leftover_steered:
            yield steered_event

        for artifact in artifacts:
            yield ArtifactCreated(artifact)

        try:
            # Lazy: keeps the memory/config imports out of the engine's
            # module-load path and avoids a config <-> tools cycle.
            from aria.config.api import Memory as MemoryConfig

            if MemoryConfig.auto_extract and final_text.strip():
                from aria.tools.identity import effective_agent_id
                from aria.tools.memory.extraction import remember_turn

                self._memory_task = asyncio.create_task(
                    remember_turn(effective_agent_id("aria"), request.text, final_text)
                )
                self._memory_task.add_done_callback(_log_memory_task)
        except Exception:
            logger.debug("Auto-memory scheduling skipped", exc_info=True)

        yield TurnFinished(
            thread_id=request.thread_id,
            assistant_message_id=assistant_message.id,
            answer_text=final_text,
            tools_called=tuple(accumulator.tools_called),
            has_thinking=accumulator.has_thinking,
            metadata=metadata,
        )

        if conversation.title == "Untitled":
            title = await maybe_title_thread(
                request.thread_id,
                request.text,
                store,
            )
            if title:
                yield ThreadRenamed(thread_id=request.thread_id, title=title)

    async def _closing_answer(
        self,
        thread_id: str,
        user_text: str,
        tool_notes: list[_ToolNote],
        error: str,
    ) -> str | None:
        """Ask the model for a short honest answer after a failed tool loop.

        The loop stopped because tools kept failing; one completion with
        thinking disabled (no tools) summarises what was found and what
        failed using only the recorded tool results. Returns ``None`` when
        that completion call fails or returns nothing, so the caller takes
        the normal failure path instead of inventing an answer.
        """
        lines = [
            f"- {note.name} ({'failed' if note.is_error else 'succeeded'}): "
            f"{note.preview}"
            for note in tool_notes[-8:]
        ]
        evidence = "\n".join(lines) or "(no tool results)"
        messages = [
            {
                "role": "system",
                "content": (
                    "You are Aria, a helpful local assistant. A tool loop was "
                    "stopped because tools kept failing. Write a short, honest "
                    "final answer for the user using ONLY the tool results "
                    "below: say what you found and what failed, and do not "
                    "claim to have done what failed. If nothing useful was "
                    "found, say so and suggest what the user could try."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"User request: {user_text}\n\n"
                    f"Tool results (most recent last):\n{evidence}\n\n"
                    f"Stop reason: {error}"
                ),
            },
        ]
        try:
            text = await utility_completion(messages, max_tokens=1024)
        except Exception:
            logger.bind(thread_id=thread_id).opt(exception=True).warning(
                "Closing answer completion failed"
            )
            return None
        text = text.strip()
        return text or None

    async def _fail(
        self,
        assistant_message_id: str,
        partial: str,
        error: str,
        *,
        cancelled: bool = False,
    ) -> None:
        metadata = {"error": error, "cancelled": cancelled}
        try:
            await asyncio.to_thread(
                self.store.update_message,
                assistant_message_id,
                content=partial,
                metadata=metadata,
            )
        except Exception:
            logger.warning("Failed to persist failed turn", exc_info=True)

    async def delete(self, thread_id: str) -> None:
        """Delete a thread, its persisted data, and its memory state."""
        memory = self._memories.pop(thread_id, None)
        await drain_memory(memory)
        if _state.vector_db is not None:
            try:
                await asyncio.to_thread(_state.vector_db.delete_collection, thread_id)
            except Exception:
                # Best-effort cleanup: any failure (not just a missing
                # collection) must not block the store delete below.
                logger.bind(thread_id=thread_id).debug(
                    "Vector collection cleanup failed", exc_info=True
                )
        await asyncio.to_thread(self.store.delete_conversation, thread_id)

    async def close(self) -> None:
        """Drain memory flushes and close MCP sessions.

        The store is never disposed here: every caller passes the shared
        process-wide store (or relies on the runtime state fallback), and a
        borrowed store must outlive the engine that used it.
        """
        memory_task = self._memory_task
        self._memory_task = None
        if memory_task is not None and not memory_task.done():
            memory_task.cancel()
            await asyncio.wait([memory_task])
        for memory in list(self._memories.values()):
            await drain_memory(memory)
        self._memories.clear()
        if self._mcp_registry is not None:
            await self._mcp_registry.close()
            self._mcp_registry = None

"""Workflow state types, reducers, and the StatefulAgentWorkflow class.

This module owns the shared-state machinery threaded through the agent
workflow: the :class:`WorkflowState` TypedDict, the :func:`state_reducer`
pure function, and :class:`StatefulAgentWorkflow` which wires them into
the LlamaIndex :class:`AgentWorkflow` run-loop.
"""

import asyncio
import json
import os
from typing import Any, cast

from llama_index.core.agent.workflow import (
    AgentOutput,
    AgentSetup,
    AgentWorkflow,
    ToolCall,
    ToolCallResult,
)
from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.core.tools.types import ToolOutput
from loguru import logger
from typing_extensions import TypedDict

from aria.core.steering import current_inbox
from aria.llm._guards import (
    MAX_IDENTICAL_TOOL_CALLS,
    call_signature,
    compact_argument_error,
    error_is_recoverable,
    output_is_error,
    shrink_tool_output,
)


def _env_float(key: str, default: float) -> float:
    try:
        return float(os.environ.get(key, ""))
    except (TypeError, ValueError):
        return default


# Per-turn scratchpad pressure threshold (fraction of context_size).
# When exceeded, the agent is told to consolidate and produce a final answer.
SCRATCHPAD_PRESSURE_THRESHOLD = _env_float("ARIA_SCRATCHPAD_PRESSURE_THRESHOLD", 0.40)


class WorkflowState(TypedDict):
    """Shared state threaded through the agent workflow.

    Lazily seeded into ``ctx.store`` by
    :meth:`StatefulAgentWorkflow.reduce_state` on the first event
    (``AgentWorkflow`` is built with ``initial_state=None``). Live updates
    are performed by :class:`StatefulAgentWorkflow`, which applies
    :func:`state_reducer` after every workflow event.

    Attributes:
        last_error: Most recent tool error message, or ``None`` if the last
            tool call succeeded.
        tool_calls: Number of tool results seen this run.
        tool_failures: Number of failed tool results seen this run.
    """

    last_error: str | None
    tool_calls: int
    tool_failures: int


def initial_workflow_state() -> WorkflowState:
    """Return a fresh :class:`WorkflowState` for a new workflow run.

    Returns:
        A :class:`WorkflowState` with no recorded error or tool activity.
    """
    return WorkflowState(last_error=None, tool_calls=0, tool_failures=0)


def state_reducer(state: WorkflowState, ev: Any) -> WorkflowState:
    """Update *state* in response to a workflow event.

    Only :class:`ToolCallResult` is handled: it sets ``last_error`` to the
    tool's error message (or ``None`` on success) and counts the call and
    its outcome. All other events are ignored and the state is returned
    unchanged.

    Args:
        state: The current workflow state dict (mutated in-place and returned).
        ev: Any event object emitted by the workflow.

    Returns:
        The updated :class:`WorkflowState`.
    """
    if isinstance(ev, ToolCallResult):
        output = ev.tool_output
        content = str(getattr(output, "content", output))
        is_error: bool = bool(getattr(output, "is_error", False)) or output_is_error(
            content
        )
        state["last_error"] = content if is_error else None
        state["tool_calls"] = state.get("tool_calls", 0) + 1
        if is_error:
            state["tool_failures"] = state.get("tool_failures", 0) + 1
    return state


class StatefulAgentWorkflow(AgentWorkflow):
    """``AgentWorkflow`` variant with state sync, tool guards, and steering.

    LlamaIndex's built-in ``AgentWorkflow`` seeds ``ctx.store['state']`` from
    ``initial_state`` and exposes that state to the LLM via ``state_prompt``,
    but it does not provide a reducer hook for streamed workflow events. This
    subclass applies :func:`state_reducer` to the live context state and adds:

    - tool-call guardrails as model-visible feedback: repeats of an identical
      call or of a non-recoverable failure return a structured error result
      instead of running the tool again;
    - mid-turn steering: queued user messages from the turn's
      :class:`aria.core.steering.SteeringInbox` are appended to the agent's
      scratchpad before the next LLM step (and trigger another step when they
      arrive during a final answer);
    - tool-result normalization: oversized outputs are persisted with a
      preview, envelope errors set ``is_error``, and raw binding errors are
      rewritten into short actionable messages;
    - a compact ``[State]`` progress line after tool activity.
    """

    async def reduce_state(self, ctx: Any, ev: Any) -> "WorkflowState":
        """Apply :func:`state_reducer` to the stored state.

        Args:
            ctx: Workflow context exposing ``ctx.store``.
            ev: Streamed workflow event to reduce into the state.

        Returns:
            The updated workflow state persisted back into ``ctx.store``.
        """
        state = await ctx.store.get("state", default=None)
        if not state:
            state = dict(initial_workflow_state())

        reduced_state = state_reducer(cast(WorkflowState, state), ev)
        await ctx.store.set("state", reduced_state)
        return reduced_state

    async def _take_steering(self) -> list[ChatMessage]:
        """Drain the steering inbox into user messages (non-blocking)."""
        inbox = current_inbox()
        if inbox is None:
            return []
        queued = inbox.drain()
        if not queued:
            return []
        logger.info(f"Steering: injecting {len(queued)} mid-turn user message(s)")
        return [ChatMessage(role=MessageRole.USER, content=text) for text in queued]

    async def _drain_steering_into_scratchpad(self, ctx: Any, ev: AgentSetup) -> None:
        """Append steered user messages after the current scratchpad.

        LlamaIndex sends ``[*step_input, *scratchpad]`` to the model; the
        scratchpad holds the assistant tool calls and their results for
        this turn. Appending steering there keeps natural order
        (tool result → user message) and persists it with the scratchpad
        at finalize, unlike ``ev.input`` which is rebuilt from memory.
        """
        steered = await self._take_steering()
        if steered:
            await self._append_to_scratchpad(ctx, ev, steered)

    async def _append_to_scratchpad(
        self, ctx: Any, ev: AgentSetup, messages: list[ChatMessage]
    ) -> None:
        """Append *messages* to the current agent's scratchpad."""
        agent = self._agent(ev.current_agent_name)
        scratchpad_key = getattr(agent, "scratchpad_key", "scratchpad")
        scratchpad = list(await ctx.store.get(scratchpad_key, default=[]))
        await ctx.store.set(scratchpad_key, [*scratchpad, *messages])

    async def _state_block(self, ctx: Any) -> ChatMessage | None:
        """Return a one-line progress/plan state message after tool activity.

        The model sees what it has already done (counts) and the latest
        failure in a compact system message, so it can keep its own plan
        straight without a long prompt or a full replay of outputs.

        The caller appends the message to the *scratchpad* (after the tool
        results), never to the step input: the step input is followed by the
        scratchpad in the model prompt, so a changing block placed there
        would invalidate the prefix cache for every tool result on each step.
        """
        state = await ctx.store.get("state", default=None)
        if not state or not state.get("tool_calls"):
            return None
        calls = int(state.get("tool_calls", 0))
        failures = int(state.get("tool_failures", 0))
        last_error = state.get("last_error")
        line = f"[State] {calls} tool call(s) so far, {failures} failed."
        if last_error:
            short = str(last_error).strip().replace("\n", " ")
            if len(short) > 200:
                short = short[:200] + "…"
            line += f" Last error: {short}"
        return ChatMessage(role=MessageRole.SYSTEM, content=line)

    @staticmethod
    def _approx_tokens(messages: list[ChatMessage]) -> int:
        """Estimate token count from a chat-message list.

        Counts characters across each message's ``blocks`` (the typed field)
        rather than the ``content`` property, which only joins ``TextBlock``
        text and ignores images, tool-call blocks, etc. Falls back to
        ``str()`` only for non-text block shapes.
        """

        def block_chars(block: Any) -> int:
            if block is None:
                return 0
            text = getattr(block, "text", None)
            if isinstance(text, str):
                return len(text)
            return len(str(block))

        total = 0
        for m in messages:
            total += sum(block_chars(b) for b in m.blocks)
        return total // 4

    def _scratchpad_key(self, agent_name: str) -> str:
        """Return the scratchpad store key for *agent_name*."""
        agents = getattr(self, "agents", None) or {}
        agent = agents.get(agent_name)
        return getattr(agent, "scratchpad_key", "scratchpad")

    async def _pressure_warning(
        self, ctx: Any, ev: AgentSetup, scratchpad: list[ChatMessage]
    ) -> ChatMessage | None:
        """Return a context-pressure warning when scratchpad usage is high.

        When the cumulative tool output within a single turn approaches the
        context limit, the agent is told to consolidate and finish.  This
        prevents ``context_length_exceeded`` errors on long-running turns.
        The warning is only added after at least one tool result in this
        turn: before the first step the agent has nothing to consolidate.

        The model's actual input is ``ev.input`` **plus** the turn's
        scratchpad (tool calls and their results), so both are counted;
        measuring only the history missed the output that grows during a
        turn and would never warn a small local model before overflow.

        Like the state block, the caller appends it to the end of the
        scratchpad so the prompt prefix stays stable for prefix-cache reuse.
        """
        if not await ctx.store.get("has_tool_result", default=False):
            return None
        try:
            # Lazy: importing aria.core.state here would complete an
            # aria.llm ↔ aria.core import cycle.
            from aria.core.state import get_state

            context_size = get_state().served_context_window()
        except Exception:
            logger.opt(exception=True).warning(
                "Could not resolve the served context window; "
                "skipping the scratchpad pressure warning"
            )
            return None

        approx_tokens = self._approx_tokens(ev.input) + self._approx_tokens(scratchpad)
        usage_ratio = approx_tokens / context_size if context_size else 0

        if usage_ratio >= SCRATCHPAD_PRESSURE_THRESHOLD:
            warning = (
                f"\u26a0 Context is {usage_ratio:.0%} full "
                f"({approx_tokens:,}/{context_size:,} tokens). "
                f"Consolidate findings and produce a final answer now."
            )
            logger.warning(f"Scratchpad pressure {usage_ratio:.0%} — injecting warning")
            return ChatMessage(role=MessageRole.SYSTEM, content=warning)
        return None

    @staticmethod
    def _is_empty_output(output: AgentOutput) -> bool:
        return not output.tool_calls and not (output.response.content or "").strip()

    @staticmethod
    def _synthesize_error_response(last_err: str) -> str:
        return (
            "The tool call encountered an error:\n\n"
            f"```\n{last_err}\n```\n\n"
            "I'll try a different approach if you'd like"
            " \u2014 just let me know how to proceed."
        )

    async def _retry_step(self, ctx: Any, ev: AgentSetup) -> AgentOutput | None:
        try:
            output = await super().run_agent_step(ctx, ev)
        except Exception:
            logger.opt(exception=True).warning("Agent step failed during retry")
            return None
        await self.reduce_state(ctx, output)
        return output

    async def _run_with_empty_response_fallback(
        self, ctx: Any, ev: AgentSetup, output: AgentOutput
    ) -> AgentOutput:
        """Retry once when the model produced an empty final response.

        Local thinking models occasionally end their reasoning without an
        answer after using tools (empty content, no tool calls). A single
        retry with a short system nudge recovers most of those turns; if
        the turn also recorded a tool error and the retry is still empty,
        the error text becomes the fallback answer.
        """
        if not self._is_empty_output(output):
            return output
        state = await ctx.store.get("state", default=None)
        last_err = (state or {}).get("last_error")
        await self._append_to_scratchpad(
            ctx,
            ev,
            [
                ChatMessage(
                    role=MessageRole.SYSTEM,
                    content=(
                        "Your previous response was empty. Use the tool results "
                        "above to answer the user's request now, or ask the user "
                        "a specific question if something is missing."
                    ),
                )
            ],
        )
        retried = await self._retry_step(ctx, ev)
        if retried is None:
            return output
        if self._is_empty_output(retried) and last_err:
            retried.response.content = self._synthesize_error_response(last_err)
        return retried

    async def run_agent_step(self, ctx: Any, ev: AgentSetup) -> AgentOutput:
        """Run the parent agent step and synchronize custom state.

        See class docstring for behavior.
        """
        await self._drain_steering_into_scratchpad(ctx, ev)
        # Progress and pressure hints go after the scratchpad's tool results
        # (not into ev.input, which precedes the scratchpad in the prompt):
        # a changing block before the scratchpad would invalidate the prefix
        # cache for every tool result on each step.
        scratchpad = list(
            await ctx.store.get(self._scratchpad_key(ev.current_agent_name), default=[])
        )
        hints: list[ChatMessage] = []
        state_msg = await self._state_block(ctx)
        if state_msg is not None:
            hints.append(state_msg)
        pressure_msg = await self._pressure_warning(ctx, ev, scratchpad)
        if pressure_msg is not None:
            hints.append(pressure_msg)
        if hints:
            await ctx.store.set(
                self._scratchpad_key(ev.current_agent_name), [*scratchpad, *hints]
            )

        msg_count = len(ev.input)
        approx_tokens = self._approx_tokens(ev.input)
        logger.info(
            f"run_agent_step: {msg_count} messages, "
            f"~{approx_tokens} tokens "
            f"(roles: {[m.role.value for m in ev.input[:5]]}...)"
        )

        output = await super().run_agent_step(ctx, ev)
        output = await self._steer_final_answer(ctx, ev, output)
        await self.reduce_state(ctx, output)
        output = await self._run_with_empty_response_fallback(ctx, ev, output)
        # The empty-response fallback may itself have run another step.
        output = await self._steer_final_answer(ctx, ev, output)
        if not output.tool_calls:
            # No further step will run: reject later steering so a frontend
            # cannot accept a message that would never be seen.
            self._close_steering()
        return output

    async def _steer_final_answer(
        self, ctx: Any, ev: AgentSetup, output: AgentOutput
    ) -> AgentOutput:
        """Give the model another step when steering arrived during a final answer.

        A steer sent while the model was writing its final answer has not
        been seen yet (no tool iteration follows). The message goes after
        the interim answer in the scratchpad so it is not silently dropped.
        """
        while not output.tool_calls and self._has_pending_steering():
            steered = await self._take_steering()
            if not steered:
                break
            await self._append_to_scratchpad(ctx, ev, steered)
            output = await super().run_agent_step(ctx, ev)
        return output

    @staticmethod
    def _close_steering() -> None:
        inbox = current_inbox()
        if inbox is not None:
            inbox.close()

    def _agent(self, name: str) -> Any:
        return self.agents[name]

    @staticmethod
    def _has_pending_steering() -> bool:
        inbox = current_inbox()
        return inbox is not None and inbox.pending > 0

    @staticmethod
    def _guard_tool_call(
        counts: dict[str, int],
        blocked: set[str],
        ev: ToolCall,
    ) -> ToolCallResult | None:
        """Return a synthetic error result when a call must not run.

        The model gets the guardrail as tool feedback and can change
        course within the same turn instead of the whole turn dying.
        """
        signature = call_signature(ev.tool_name, ev.tool_kwargs)
        if signature in blocked:
            return _synthetic_error(
                ev,
                code="non_recoverable_repeat",
                message=(
                    "This exact tool call already failed with a "
                    "non-recoverable error. Retrying it cannot succeed; "
                    "try a different approach or ask the user."
                ),
            )
        count = counts.get(signature, 0) + 1
        counts[signature] = count
        if count > MAX_IDENTICAL_TOOL_CALLS:
            return _synthetic_error(
                ev,
                code="repeated_tool_call",
                message=(
                    f"This exact tool call was already made {count - 1} times "
                    "with the same result. Retrying it cannot help; try a "
                    "different approach or ask the user."
                ),
            )
        return None

    async def call_tool(self, ctx: Any, ev: ToolCall) -> ToolCallResult:
        """Run the parent tool call step and synchronize custom state.

        Identical-call and non-recoverable-repeat guardrails are enforced
        here as tool feedback so the model can adapt, oversized outputs are
        persisted before the model sees them, and unexpected exceptions are
        wrapped in an error result so the workflow survives.
        """
        counts: dict[str, int] = await ctx.store.get("tool_call_counts", default={})
        blocked: set[str] = await ctx.store.get("blocked_tool_calls", default=set())

        blocked_result = self._guard_tool_call(counts, blocked, ev)
        await ctx.store.set("tool_call_counts", counts)
        if blocked_result is not None:
            ctx.write_event_to_stream(ev)
            ctx.write_event_to_stream(blocked_result)
            await self.reduce_state(ctx, blocked_result)
            return blocked_result

        try:
            result = await super().call_tool(ctx, ev)
        except Exception as exc:
            # Build an error result so the workflow survives.
            result = ToolCallResult(
                tool_name=ev.tool_name,
                tool_kwargs=ev.tool_kwargs,
                tool_id=ev.tool_id,
                tool_output=ToolOutput(
                    content=f"Tool execution failed: {exc}",
                    tool_name=ev.tool_name,
                    raw_input=ev.tool_kwargs,
                    raw_output=str(exc),
                    is_error=True,
                    exception=exc,
                ),
                return_direct=False,
            )

        result = await self._normalize_tool_result(ev, result)
        original = str(
            result.tool_output.raw_output or result.tool_output.content or ""
        )
        if output_is_error(original) and not error_is_recoverable(original):
            blocked.add(call_signature(ev.tool_name, ev.tool_kwargs))
            await ctx.store.set("blocked_tool_calls", blocked)
        await ctx.store.set("has_tool_result", True)

        await self.reduce_state(ctx, result)
        return result

    @staticmethod
    async def _normalize_tool_result(
        ev: ToolCall, result: ToolCallResult
    ) -> ToolCallResult:
        """Keep tool results small and flag envelope errors consistently.

        Oversized outputs are persisted to a file, so the write runs in a
        worker thread and never blocks the event loop.
        """
        content = str(result.tool_output.content or "")
        original_content = content
        if bool(result.tool_output.is_error) and not output_is_error(content):
            content = compact_argument_error(content)
        inline, persisted_path = await asyncio.to_thread(
            shrink_tool_output, content, ev.tool_name
        )
        is_envelope_error = output_is_error(content)
        if inline != original_content or is_envelope_error:
            result.tool_output = ToolOutput(
                content=inline,
                tool_name=result.tool_output.tool_name,
                raw_input=result.tool_output.raw_input,
                raw_output=result.tool_output.raw_output,
                is_error=bool(result.tool_output.is_error) or is_envelope_error,
                exception=result.tool_output.exception,
            )
        if persisted_path is not None:
            logger.bind(tool=ev.tool_name, path=persisted_path).debug(
                "Persisted oversized tool output"
            )
        return result


def _synthetic_error(ev: ToolCall, *, code: str, message: str) -> ToolCallResult:
    """Build a structured error envelope for a guardrail-blocked call."""
    envelope = json.dumps(
        {
            "status": "error",
            "tool": ev.tool_name,
            "data": {
                "error": {
                    "code": code,
                    "message": message,
                    "recoverable": False,
                }
            },
        }
    )
    return ToolCallResult(
        tool_name=ev.tool_name,
        tool_kwargs=ev.tool_kwargs,
        tool_id=ev.tool_id,
        tool_output=ToolOutput(
            content=envelope,
            tool_name=ev.tool_name,
            raw_input=ev.tool_kwargs,
            raw_output=envelope,
            is_error=True,
        ),
        return_direct=False,
    )


# Reuse base step metadata so overridden methods stay discoverable.
setattr(
    StatefulAgentWorkflow.run_agent_step,
    "_step_config",
    getattr(AgentWorkflow.run_agent_step, "_step_config"),
)
setattr(
    StatefulAgentWorkflow.call_tool,
    "_step_config",
    getattr(AgentWorkflow.call_tool, "_step_config"),
)

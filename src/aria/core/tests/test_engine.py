"""Tests for the UI-agnostic conversation engine."""

from __future__ import annotations

import asyncio
import json
from contextlib import nullcontext
from typing import Any

import pytest
from llama_index.core.agent.workflow import (
    AgentOutput,
    AgentStream,
    ToolCall,
    ToolCallResult,
)
from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.core.tools.types import ToolOutput
from llama_index.core.workflow import WorkflowRuntimeError
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from aria.core.engine import ConversationEngine
from aria.core.events import (
    AnswerDelta,
    ThreadRenamed,
    ToolCallFinished,
    ToolCallStarted,
    TurnFailed,
    TurnFinished,
    TurnRequest,
    TurnStarted,
)
from aria.core.mcp import McpRegistry, McpServerConfig, McpStatus
from aria.core.state import _state
from aria.core.store.store import ConversationStore
from aria.llm.health import EndpointStatus


async def _endpoint_ok(*_args: Any, **_kwargs: Any) -> EndpointStatus:
    return EndpointStatus(url="http://test/v1", reachable=True, detail="HTTP 200")


class FakeMemory:
    async def drain(self) -> None:
        return None


class FakeHandler:
    def __init__(self, events: list[Any], final: AgentOutput) -> None:
        self._events = events
        self._final = final

    async def stream_events(self):
        for event in self._events:
            yield event

    def __await__(self):
        async def _result() -> AgentOutput:
            return self._final

        return _result().__await__()


class ExplodingHandler:
    """A handler whose stream raises mid-turn after yielding one delta."""

    def __init__(self) -> None:
        self.raised = False

    async def stream_events(self):
        yield AgentStream(
            delta="partial", response="partial", current_agent_name="Aria"
        )
        self.raised = True
        raise RuntimeError("model connection exploded")


class CancellingHandler:
    """A handler whose stream is cancelled mid-turn after yielding one delta."""

    def __init__(self) -> None:
        self.cancelled = False

    async def stream_events(self):
        yield AgentStream(
            delta="partial", response="partial", current_agent_name="Aria"
        )
        self.cancelled = True
        raise asyncio.CancelledError()


class FakeWorkflow:
    def __init__(self, handler: Any) -> None:
        self.handler = handler
        self.calls: list[dict[str, Any]] = []

    def run(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.handler


def _make_store() -> tuple[ConversationStore, str, str]:
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    store = ConversationStore(engine=engine)
    store.initialize()
    user = store.create_user("local")
    conversation = store.create_conversation(user.id, title="Test thread")
    return store, user.id, conversation.id


async def test_mcp_status_does_not_connect_and_reports_known_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    servers = [McpServerConfig("docs", "stdio"), McpServerConfig("calendar", "stdio")]
    checking = asyncio.Event()
    finish = asyncio.Event()

    async def fake_connect(_registry: McpRegistry) -> None:
        checking.set()
        await finish.wait()

    monkeypatch.setattr("aria.core.engine.load_servers", lambda **_: servers)
    monkeypatch.setattr(McpRegistry, "connect_all", fake_connect)
    monkeypatch.setattr(
        McpRegistry,
        "connected_names",
        lambda _registry: ["docs"] if finish.is_set() else [],
    )
    engine = ConversationEngine()

    assert await asyncio.wait_for(engine.mcp_status(), timeout=3) == {
        "docs": McpStatus.NOT_CHECKED,
        "calendar": McpStatus.NOT_CHECKED,
    }
    assert not checking.is_set()

    async with asyncio.TaskGroup() as group:
        group.create_task(engine._mcp())
        await asyncio.wait_for(checking.wait(), timeout=3)
        assert await asyncio.wait_for(engine.mcp_status(), timeout=3) == {
            "docs": McpStatus.CHECKING,
            "calendar": McpStatus.CHECKING,
        }
        finish.set()

    servers.clear()  # The snapshot now reflects the registry, not a changed config file.
    assert await engine.mcp_status() == {
        "docs": McpStatus.CONNECTED,
        "calendar": McpStatus.UNAVAILABLE,
    }
    await engine.close()


async def test_cancelled_mcp_startup_releases_registry_and_can_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered = asyncio.Event()
    closed = asyncio.Event()

    async def fake_first_connect(_registry: McpRegistry) -> None:
        entered.set()
        await asyncio.Event().wait()

    async def fake_close(_registry: McpRegistry) -> None:
        closed.set()

    monkeypatch.setattr(
        "aria.core.engine.load_servers", lambda **_: [McpServerConfig("docs", "stdio")]
    )
    monkeypatch.setattr(McpRegistry, "connect_all", fake_first_connect)
    monkeypatch.setattr(McpRegistry, "close", fake_close)
    engine = ConversationEngine()
    task = asyncio.create_task(engine._mcp())
    await asyncio.wait_for(entered.wait(), timeout=3)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert closed.is_set()
    assert await engine.mcp_status() == {"docs": McpStatus.NOT_CHECKED}

    async def fake_retry(_registry: McpRegistry) -> None:
        return None

    monkeypatch.setattr(McpRegistry, "connect_all", fake_retry)
    assert await engine._mcp() is not None
    assert await engine.mcp_status() == {"docs": McpStatus.UNAVAILABLE}
    await engine.close()


@pytest.mark.asyncio
async def test_run_turn_streams_and_persists(monkeypatch: pytest.MonkeyPatch) -> None:
    store, user_id, thread_id = _make_store()
    tool_call = ToolCall(
        tool_name="web_search",
        tool_kwargs={"reason": "search the web", "query": "aria"},
        tool_id="t1",
    )
    tool_result = ToolCallResult(
        tool_name="web_search",
        tool_kwargs={"reason": "search the web", "query": "aria"},
        tool_id="t1",
        tool_output=ToolOutput(
            content='{"ok": true}',
            tool_name="web_search",
            raw_input={},
            raw_output='{"ok": true}',
        ),
        return_direct=False,
    )
    final = AgentOutput(
        response=ChatMessage(role=MessageRole.ASSISTANT, content="Hello"),
        current_agent_name="Aria",
    )
    handler = FakeHandler(
        [
            tool_call,
            tool_result,
            AgentStream(
                delta="Hello",
                response="Hello",
                current_agent_name="Aria",
            ),
            final,
        ],
        final,
    )
    workflow = FakeWorkflow(handler)

    monkeypatch.setattr(_state, "agents_workflow", workflow)
    monkeypatch.setattr("aria.core.engine.check_endpoint", _endpoint_ok)
    monkeypatch.setattr(
        "aria.core.engine.create_memory", lambda _thread_id: FakeMemory()
    )

    async def _restore(_thread_id: str, _messages: Any) -> FakeMemory:
        return FakeMemory()

    monkeypatch.setattr("aria.core.engine.restore_chat_history", _restore)
    monkeypatch.setattr(
        "aria.core.engine.trace_session", lambda *_args, **_kwargs: nullcontext()
    )

    engine = ConversationEngine(store)
    events = [
        event
        async for event in engine.run_turn(
            TurnRequest(thread_id=thread_id, user_id=user_id, text="hello")
        )
    ]

    assert isinstance(events[0], TurnStarted)
    assert any(isinstance(event, ToolCallStarted) for event in events)
    assert any(isinstance(event, ToolCallFinished) for event in events)
    assert any(
        isinstance(event, AnswerDelta) and event.text == "Hello" for event in events
    )
    finished = next(event for event in events if isinstance(event, TurnFinished))
    assert finished.answer_text == "Hello"
    assert finished.tools_called == ("web_search",)

    messages = store.get_messages(thread_id)
    assert [message.role for message in messages] == ["user", "assistant"]
    assert messages[1].content == "Hello"
    runs = store.get_tool_runs(messages[1].id)
    assert len(runs) == 1
    assert runs[0].name == "web_search"
    assert runs[0].output == '{"ok": true}'

    assert workflow.calls[0]["user_msg"] == "hello"
    await engine.close()


def _patch_turn_common(monkeypatch: pytest.MonkeyPatch, workflow: FakeWorkflow) -> None:
    """Apply the standard fake-memory/tracing patches for a turn test."""
    monkeypatch.setattr(_state, "agents_workflow", workflow)
    monkeypatch.setattr("aria.core.engine.check_endpoint", _endpoint_ok)
    monkeypatch.setattr(
        "aria.core.engine.create_memory", lambda _thread_id: FakeMemory()
    )

    async def _restore(_thread_id: str, _messages: Any) -> FakeMemory:
        return FakeMemory()

    monkeypatch.setattr("aria.core.engine.restore_chat_history", _restore)
    monkeypatch.setattr(
        "aria.core.engine.trace_session", lambda *_args, **_kwargs: nullcontext()
    )
    monkeypatch.setattr(
        "aria.core.engine.maybe_title_thread",
        lambda *_args, **_kwargs: _notitle(),
    )


async def _notitle() -> str | None:
    return None


@pytest.mark.asyncio
async def test_turn_records_generation_duration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, user_id, thread_id = _make_store()
    final = AgentOutput(
        response=ChatMessage(role=MessageRole.ASSISTANT, content="Hello"),
        current_agent_name="Aria",
    )
    handler = FakeHandler(
        [
            AgentStream(
                delta="Hello",
                response="Hello",
                current_agent_name="Aria",
                raw={"usage": {"prompt_tokens": 10, "completion_tokens": 5}},
            ),
            final,
        ],
        final,
    )
    workflow = FakeWorkflow(handler)
    _patch_turn_common(monkeypatch, workflow)

    clock = iter([10.0, 11.0])
    monkeypatch.setattr("aria.core.engine.monotonic", lambda: next(clock))

    engine = ConversationEngine(store)
    events = [
        event
        async for event in engine.run_turn(
            TurnRequest(thread_id=thread_id, user_id=user_id, text="hello")
        )
    ]

    finished = next(event for event in events if isinstance(event, TurnFinished))
    assert finished.metadata["completion_tokens"] == 5
    assert finished.metadata["generation_seconds"] == 1.0
    await engine.close()


async def test_workflow_exception_yields_turn_failed_and_persists_partial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A mid-stream engine failure emits TurnFailed and keeps the partial."""
    store, user_id, thread_id = _make_store()
    handler = ExplodingHandler()
    _patch_turn_common(monkeypatch, FakeWorkflow(handler))

    engine = ConversationEngine(store)
    events = [
        event
        async for event in engine.run_turn(
            TurnRequest(thread_id=thread_id, user_id=user_id, text="hello")
        )
    ]

    assert handler.raised
    failed = next(event for event in events if isinstance(event, TurnFailed))
    assert "model connection exploded" in failed.error
    assert failed.cancelled is False

    messages = store.get_messages(thread_id)
    assert messages[1].content == "partial"
    assert messages[1].metadata["error"] == "model connection exploded"
    await engine.close()


@pytest.mark.asyncio
async def test_max_iterations_error_is_humanized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The raw llama-index limit message is replaced with actionable text."""

    class IterationHandler:
        async def stream_events(self):
            for _ in ():
                yield
            raise WorkflowRuntimeError(
                "Max iterations of 50 reached! Either something went wrong, "
                "or you can increase the max iterations with "
                "`.run(.., max_iterations=...)`."
            )

    store, user_id, thread_id = _make_store()
    _patch_turn_common(monkeypatch, FakeWorkflow(IterationHandler()))

    engine = ConversationEngine(store)
    events = [
        event
        async for event in engine.run_turn(
            TurnRequest(thread_id=thread_id, user_id=user_id, text="hello")
        )
    ]

    failed = next(event for event in events if isinstance(event, TurnFailed))
    assert "tool-call limit" in failed.error
    assert "increase the max iterations" not in failed.error
    await engine.close()


@pytest.mark.asyncio
async def test_run_turn_fails_fast_when_endpoint_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unavailable endpoint fails the turn before the workflow runs."""
    store, user_id, thread_id = _make_store()
    workflow = FakeWorkflow(ExplodingHandler())
    _patch_turn_common(monkeypatch, workflow)

    async def _endpoint_down(*_args: Any, **_kwargs: Any) -> EndpointStatus:
        return EndpointStatus(
            url="http://user:secret@test/v1",
            reachable=False,
            detail="connection refused",
        )

    monkeypatch.setattr("aria.core.engine.check_endpoint", _endpoint_down)

    engine = ConversationEngine(store)
    events = [
        event
        async for event in engine.run_turn(
            TurnRequest(thread_id=thread_id, user_id=user_id, text="hello")
        )
    ]

    failed = next(event for event in events if isinstance(event, TurnFailed))
    assert "Model endpoint not reachable" in failed.error
    assert "connection refused" in failed.error
    assert "secret" not in failed.error
    assert "http://test/v1" in failed.error
    assert workflow.calls == []
    await engine.close()


@pytest.mark.asyncio
async def test_run_turn_fails_fast_when_credentials_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reachable endpoint that rejects the key fails before the workflow."""
    store, user_id, thread_id = _make_store()
    workflow = FakeWorkflow(ExplodingHandler())
    _patch_turn_common(monkeypatch, workflow)

    async def _unauthorized(*_args: Any, **_kwargs: Any) -> EndpointStatus:
        return EndpointStatus(
            url="http://test/v1",
            reachable=True,
            detail="HTTP 401 (unauthorized)",
            authorized=False,
        )

    monkeypatch.setattr("aria.core.engine.check_endpoint", _unauthorized)

    engine = ConversationEngine(store)
    events = [
        event
        async for event in engine.run_turn(
            TurnRequest(thread_id=thread_id, user_id=user_id, text="hello")
        )
    ]

    failed = next(event for event in events if isinstance(event, TurnFailed))
    assert "rejected the API key" in failed.error
    assert "HTTP 401" in failed.error
    assert workflow.calls == []
    await engine.close()


@pytest.mark.asyncio
async def test_run_turn_proceeds_when_probe_is_inconclusive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A slow or malformed probe must not block a turn that may succeed."""
    store, user_id, thread_id = _make_store()
    final = AgentOutput(
        response=ChatMessage(role=MessageRole.ASSISTANT, content="ok"),
        current_agent_name="Aria",
    )
    workflow = FakeWorkflow(FakeHandler([], final))
    _patch_turn_common(monkeypatch, workflow)

    async def _endpoint_unknown(*_args: Any, **_kwargs: Any) -> EndpointStatus:
        return EndpointStatus(url="http://test/v1", reachable=None, detail="timed out")

    monkeypatch.setattr("aria.core.engine.check_endpoint", _endpoint_unknown)

    engine = ConversationEngine(store)
    events = [
        event
        async for event in engine.run_turn(
            TurnRequest(thread_id=thread_id, user_id=user_id, text="hello")
        )
    ]

    finished = next(event for event in events if isinstance(event, TurnFinished))
    assert finished.answer_text == "ok"
    assert workflow.calls
    await engine.close()


@pytest.mark.asyncio
async def test_transport_error_reports_endpoint_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A mid-turn connection failure is reported as endpoint unreachability."""

    class RaisingHandler:
        async def stream_events(self):
            yield AgentStream(delta="par", response="par", current_agent_name="Aria")
            raise ConnectionError("connection reset by peer")

    store, user_id, thread_id = _make_store()
    _patch_turn_common(monkeypatch, FakeWorkflow(RaisingHandler()))

    engine = ConversationEngine(store)
    events = [
        event
        async for event in engine.run_turn(
            TurnRequest(thread_id=thread_id, user_id=user_id, text="hello")
        )
    ]

    failed = next(event for event in events if isinstance(event, TurnFailed))
    assert "Model endpoint not reachable" in failed.error
    assert "connection reset by peer" in failed.error
    await engine.close()


@pytest.mark.asyncio
async def test_cancelled_turn_yields_cancelled_failure_and_persists_partial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation mid-stream emits TurnFailed(cancelled) and keeps the partial."""
    store, user_id, thread_id = _make_store()
    handler = CancellingHandler()
    _patch_turn_common(monkeypatch, FakeWorkflow(handler))

    engine = ConversationEngine(store)
    events = []
    with pytest.raises(asyncio.CancelledError):
        async for event in engine.run_turn(
            TurnRequest(thread_id=thread_id, user_id=user_id, text="hello")
        ):
            events.append(event)

    assert handler.cancelled
    failed = next(event for event in events if isinstance(event, TurnFailed))
    assert failed.cancelled is True
    assert failed.error == "cancelled"

    messages = store.get_messages(thread_id)
    assert messages[1].content == "partial"
    assert messages[1].metadata["cancelled"] is True
    await engine.close()


@pytest.mark.asyncio
async def test_tool_error_recorded_with_is_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failing tool call is persisted with ``is_error`` and surfaced as an event."""
    store, user_id, thread_id = _make_store()
    final = AgentOutput(
        response=ChatMessage(role=MessageRole.ASSISTANT, content="Done"),
        current_agent_name="Aria",
    )
    handler = FakeHandler(
        [
            ToolCall(
                tool_name="web_search",
                tool_kwargs={"reason": "search", "query": "aria"},
                tool_id="t1",
            ),
            ToolCallResult(
                tool_name="web_search",
                tool_kwargs={"reason": "search", "query": "aria"},
                tool_id="t1",
                tool_output=ToolOutput(
                    content="boom",
                    tool_name="web_search",
                    raw_input={},
                    raw_output="boom",
                    is_error=True,
                ),
                return_direct=False,
            ),
            final,
        ],
        final,
    )
    _patch_turn_common(monkeypatch, FakeWorkflow(handler))

    engine = ConversationEngine(store)
    events = [
        event
        async for event in engine.run_turn(
            TurnRequest(thread_id=thread_id, user_id=user_id, text="hello")
        )
    ]

    finished_event = next(e for e in events if isinstance(e, ToolCallFinished))
    assert finished_event.is_error is True
    messages = store.get_messages(thread_id)
    runs = store.get_tool_runs(messages[1].id)
    assert runs[0].is_error is True
    assert any(isinstance(e, TurnFinished) for e in events)
    await engine.close()


@pytest.mark.asyncio
async def test_turn_timeout_yields_turn_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stream that exceeds the turn budget is failed with ``timeout``."""

    class HangingHandler:
        async def stream_events(self):
            yield AgentStream(delta="par", response="par", current_agent_name="Aria")
            await asyncio.Event().wait()  # hang forever

    store, user_id, thread_id = _make_store()
    _patch_turn_common(monkeypatch, FakeWorkflow(HangingHandler()))
    monkeypatch.setattr(
        "aria.core.engine.ChatConfig",
        type("C", (), {"turn_timeout": 0.1, "max_iteration": 5}),
    )

    engine = ConversationEngine(store)
    events = [
        event
        async for event in engine.run_turn(
            TurnRequest(thread_id=thread_id, user_id=user_id, text="hello")
        )
    ]

    failed = next(event for event in events if isinstance(event, TurnFailed))
    assert failed.error == "timeout"
    messages = store.get_messages(thread_id)
    assert messages[1].metadata["error"] == "timeout"
    await engine.close()


@pytest.mark.asyncio
async def test_steer_during_turn_emits_event_and_persists_user_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aria.core.events import Steered
    from aria.core.steering import active_inbox

    store, user_id, thread_id = _make_store()

    class SteeringHandler:
        async def stream_events(self):
            yield AgentStream(delta="par", response="par", current_agent_name="Aria")
            inbox = active_inbox(thread_id)
            assert inbox is not None
            inbox.push("actually check the docs")
            inbox.drain()  # what the workflow does before the next LLM step
            yield AgentStream(
                delta="tial", response="partial", current_agent_name="Aria"
            )

        def __await__(self):
            async def done() -> AgentOutput:
                return AgentOutput(
                    response=ChatMessage(role=MessageRole.ASSISTANT, content="partial"),
                    current_agent_name="Aria",
                )

            return done().__await__()

    _patch_turn_common(monkeypatch, FakeWorkflow(SteeringHandler()))
    engine = ConversationEngine(store)
    events = [
        event
        async for event in engine.run_turn(
            TurnRequest(thread_id=thread_id, user_id=user_id, text="hello")
        )
    ]

    steered = [event for event in events if isinstance(event, Steered)]
    assert [event.text for event in steered] == ["actually check the docs"]
    messages = store.get_messages(thread_id)
    roles = [m.role for m in messages]
    assert roles == ["user", "user", "assistant"]
    assert messages[1].metadata.get("steered") is True
    assert messages[1].content == "actually check the docs"
    await engine.close()


@pytest.mark.asyncio
async def test_steer_during_final_answer_is_persisted_not_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A message accepted after the last LLM step is persisted, not lost."""
    from aria.core.events import Steered
    from aria.core.steering import active_inbox

    store, user_id, thread_id = _make_store()

    class FinalAnswerHandler:
        async def stream_events(self):
            # Steer after the final LLM step: no later drain can pick it up.
            inbox = active_inbox(thread_id)
            assert inbox is not None
            inbox.push("one more thing")
            yield AgentStream(delta="done", response="done", current_agent_name="Aria")

        def __await__(self):
            async def done() -> AgentOutput:
                return AgentOutput(
                    response=ChatMessage(role=MessageRole.ASSISTANT, content="done"),
                    current_agent_name="Aria",
                )

            return done().__await__()

    _patch_turn_common(monkeypatch, FakeWorkflow(FinalAnswerHandler()))
    engine = ConversationEngine(store)
    events = [
        event
        async for event in engine.run_turn(
            TurnRequest(thread_id=thread_id, user_id=user_id, text="hello")
        )
    ]

    steered = [event for event in events if isinstance(event, Steered)]
    assert [event.text for event in steered] == ["one more thing"]
    messages = store.get_messages(thread_id)
    assert [m.role for m in messages] == ["user", "user", "assistant"]
    assert messages[1].metadata.get("steered") is True
    assert messages[1].content == "one more thing"
    # The finished assistant row was bumped after the steered user row.
    assert messages[-1].content == "done"
    await engine.close()


@pytest.mark.asyncio
async def test_first_turn_titles_thread_before_turn_finished(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The rename event is emitted before TurnFinished; nothing slow is awaited after it."""
    store, user_id, thread_id = _make_store()
    store.rename_conversation(thread_id, "Untitled")
    final = AgentOutput(
        response=ChatMessage(role=MessageRole.ASSISTANT, content="ok"),
        current_agent_name="Aria",
    )
    _patch_turn_common(monkeypatch, FakeWorkflow(FakeHandler([], final)))

    async def _title(*_args: Any, **_kwargs: Any) -> str:
        return "Fresh Title"

    monkeypatch.setattr("aria.core.engine.maybe_title_thread", _title)

    engine = ConversationEngine(store)
    events = [
        event
        async for event in engine.run_turn(
            TurnRequest(thread_id=thread_id, user_id=user_id, text="hello")
        )
    ]

    names = [type(event).__name__ for event in events]
    assert "ThreadRenamed" in names
    assert names.index("ThreadRenamed") < names.index("TurnFinished")
    renamed = next(event for event in events if isinstance(event, ThreadRenamed))
    assert renamed.title == "Fresh Title"
    await engine.close()


@pytest.mark.asyncio
async def test_cancellation_before_workflow_marks_turn_cancelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation while building the prompt persists a cancelled turn."""
    store, user_id, thread_id = _make_store()
    workflow = FakeWorkflow(ExplodingHandler())  # must never run
    _patch_turn_common(monkeypatch, workflow)

    async def _cancelled_prompt(_request: Any) -> tuple[str, dict[str, Any]]:
        raise asyncio.CancelledError()

    monkeypatch.setattr("aria.core.engine.handle_request", _cancelled_prompt)

    engine = ConversationEngine(store)
    events = []
    with pytest.raises(asyncio.CancelledError):
        async for event in engine.run_turn(
            TurnRequest(thread_id=thread_id, user_id=user_id, text="hello")
        ):
            events.append(event)

    assert workflow.calls == []
    failed = next(event for event in events if isinstance(event, TurnFailed))
    assert failed.cancelled is True
    assert failed.error == "cancelled"
    messages = store.get_messages(thread_id)
    assert messages[1].metadata["cancelled"] is True
    assert messages[1].metadata["error"] == "cancelled"
    await engine.close()


@pytest.mark.asyncio
async def test_abandoned_stream_persists_partial_and_releases_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """aclose() finishes the inner cleanup before the active-turn guard is released."""

    class HangingAfterDeltaHandler:
        async def stream_events(self):
            yield AgentStream(
                delta="partial", response="partial", current_agent_name="Aria"
            )
            await asyncio.Event().wait()  # hang like a slow model call

        def __await__(self):
            async def done() -> AgentOutput:
                return AgentOutput(
                    response=ChatMessage(role=MessageRole.ASSISTANT, content="partial"),
                    current_agent_name="Aria",
                )

            return done().__await__()

    store, user_id, thread_id = _make_store()
    _patch_turn_common(monkeypatch, FakeWorkflow(HangingAfterDeltaHandler()))
    from aria.core.engine import is_turn_active

    engine = ConversationEngine(store)
    stream = engine.run_turn(
        TurnRequest(thread_id=thread_id, user_id=user_id, text="hello")
    )
    seen = []
    async for event in stream:
        seen.append(event)
        if isinstance(event, AnswerDelta):
            break
    assert is_turn_active(thread_id)
    await stream.aclose()

    assert not is_turn_active(thread_id)
    messages = store.get_messages(thread_id)
    assert messages[1].content == "partial"
    assert messages[1].metadata["error"] == "abandoned"
    await engine.close()


async def test_concurrent_turn_on_same_thread_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aria.core.engine import TurnInProgressError, is_turn_active

    store, user_id, thread_id = _make_store()
    started = asyncio.Event()
    release = asyncio.Event()

    class BlockingHandler:
        async def stream_events(self):
            started.set()
            await release.wait()
            yield AgentStream(delta="ok", response="ok", current_agent_name="Aria")

        def __await__(self):
            async def done() -> AgentOutput:
                return AgentOutput(
                    response=ChatMessage(role=MessageRole.ASSISTANT, content="ok"),
                    current_agent_name="Aria",
                )

            return done().__await__()

    _patch_turn_common(monkeypatch, FakeWorkflow(BlockingHandler()))
    engine = ConversationEngine(store)
    first_events: list[Any] = []

    async def consume_first() -> None:
        async for event in engine.run_turn(
            TurnRequest(thread_id=thread_id, user_id=user_id, text="first")
        ):
            first_events.append(event)

    first_task = asyncio.create_task(consume_first())
    await asyncio.wait_for(started.wait(), timeout=2)
    assert is_turn_active(thread_id)

    with pytest.raises(TurnInProgressError):
        async for _ in engine.run_turn(
            TurnRequest(thread_id=thread_id, user_id=user_id, text="second")
        ):
            pass

    release.set()
    await asyncio.wait_for(first_task, timeout=2)
    assert not is_turn_active(thread_id)
    assert any(isinstance(event, TurnFinished) for event in first_events)
    await engine.close()


def _failed_ax_result(index: int) -> ToolCallResult:
    payload = json.dumps(
        {
            "status": "error",
            "tool": "ax",
            "data": {"error": {"code": "url_download_failed", "recoverable": True}},
        }
    )
    return ToolCallResult(
        tool_name="ax",
        tool_kwargs={"i": index},
        tool_id=f"t{index}",
        tool_output=ToolOutput(
            content=payload,
            tool_name="ax",
            raw_input={"i": index},
            raw_output=payload,
            is_error=True,
        ),
        return_direct=False,
    )


class _BudgetHandler:
    """Yields five consecutive failing tool results, tripping the budget."""

    async def stream_events(self):
        for index in range(5):
            yield ToolCall(
                tool_name="ax", tool_kwargs={"i": index}, tool_id=f"t{index}"
            )
            yield _failed_ax_result(index)

    def __await__(self):
        async def done() -> AgentOutput:
            return AgentOutput(
                response=ChatMessage(role=MessageRole.ASSISTANT, content=""),
                current_agent_name="Aria",
            )

        return done().__await__()


async def test_tool_failure_budget_ends_with_a_closing_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Five consecutive tool failures stop the loop but still answer."""
    store, user_id, thread_id = _make_store()

    async def fake_completion(messages, **kwargs):
        prompt = messages[-1]["content"]
        assert "find ai news" in prompt
        assert "Stop reason:" in prompt
        return "I couldn't fetch those pages; no results were available."

    monkeypatch.setattr("aria.core.engine.utility_completion", fake_completion)
    _patch_turn_common(monkeypatch, FakeWorkflow(_BudgetHandler()))
    engine = ConversationEngine(store)
    events = [
        event
        async for event in engine.run_turn(
            TurnRequest(thread_id=thread_id, user_id=user_id, text="find ai news")
        )
    ]

    finished = [event for event in events if isinstance(event, TurnFinished)]
    assert len(finished) == 1
    assert "couldn't fetch" in finished[0].answer_text
    assert finished[0].metadata["stopped"] == "tool_failure_budget"
    assert not any(isinstance(event, TurnFailed) for event in events)
    messages = store.get_messages(thread_id)
    assert messages[-1].content == finished[0].answer_text
    await engine.close()


async def test_tool_failure_budget_fails_honestly_when_closing_answer_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the closing completion fails, the turn fails; nothing is invented."""
    store, user_id, thread_id = _make_store()

    async def failing_completion(messages, **kwargs):
        raise RuntimeError("endpoint down")

    monkeypatch.setattr("aria.core.engine.utility_completion", failing_completion)
    _patch_turn_common(monkeypatch, FakeWorkflow(_BudgetHandler()))
    engine = ConversationEngine(store)
    events = [
        event
        async for event in engine.run_turn(
            TurnRequest(thread_id=thread_id, user_id=user_id, text="find ai news")
        )
    ]

    assert any(isinstance(event, TurnFailed) for event in events)
    assert not any(isinstance(event, TurnFinished) for event in events)
    await engine.close()

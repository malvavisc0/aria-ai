"""Tests for workflow-level tool guards and mid-turn steering."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, cast

import pytest
from llama_index.core.agent.workflow import (
    AgentOutput,
    AgentSetup,
    AgentWorkflow,
    ToolCall,
)
from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.core.tools.types import ToolOutput

from aria.core.steering import (
    SteeringInbox,
    reset_current_inbox,
    set_current_inbox,
)
from aria.llm import StatefulAgentWorkflow
from aria.llm._guards import (
    MAX_IDENTICAL_TOOL_CALLS,
    error_is_recoverable,
    output_is_error,
)


class _FakeStore:
    def __init__(self, initial: dict[str, object] | None = None) -> None:
        self._data = dict(initial or {})

    async def get(self, key: str, default: object = None) -> object:
        return self._data.get(key, default)

    async def set(self, key: str, value: object) -> None:
        self._data[key] = value


class _FakeCtx:
    def __init__(self, store: _FakeStore) -> None:
        self.store = store
        self.events: list[object] = []

    def write_event_to_stream(self, event: object) -> None:
        self.events.append(event)


def _make_workflow() -> StatefulAgentWorkflow:
    workflow = StatefulAgentWorkflow.__new__(StatefulAgentWorkflow)
    workflow.root_agent = "Aria"
    return workflow


def _ok_result_content() -> str:
    return json.dumps({"status": "success", "tool": "shell", "data": {"stdout": "hi"}})


def _error_content(*, recoverable: bool = True) -> str:
    return json.dumps(
        {
            "status": "error",
            "tool": "ax",
            "data": {
                "error": {
                    "code": "boom",
                    "message": "failed",
                    "recoverable": recoverable,
                }
            },
        }
    )


def _tool_call(
    name: str = "shell", kwargs: dict | None = None, tool_id: str = "t1"
) -> ToolCall:
    return ToolCall(
        tool_name=name,
        tool_kwargs=kwargs or {"reason": "test", "commands": "echo hi"},
        tool_id=tool_id,
    )


class TestEnvelopeClassification:
    def test_success_envelope_is_not_error(self) -> None:
        assert output_is_error(_ok_result_content()) is False

    def test_data_error_envelope_is_error(self) -> None:
        assert output_is_error(_error_content()) is True

    def test_top_level_error_envelope_is_error(self) -> None:
        assert output_is_error(json.dumps({"error": {"code": "x"}})) is True

    def test_non_recoverable_flag(self) -> None:
        assert error_is_recoverable(_error_content(recoverable=False)) is False
        assert error_is_recoverable(_error_content(recoverable=True)) is True


class TestGuardToolCall:
    def test_identical_call_is_allowed_up_to_the_cap(self) -> None:
        workflow = _make_workflow()
        counts: dict[str, int] = {}
        blocked: set[str] = set()
        ev = _tool_call()
        for _ in range(MAX_IDENTICAL_TOOL_CALLS):
            assert workflow._guard_tool_call(counts, blocked, ev) is None
        guard = workflow._guard_tool_call(counts, blocked, ev)
        assert guard is not None
        assert guard.tool_output.is_error is True
        assert json.loads(str(guard.tool_output.content))["data"]["error"]["code"] == (
            "repeated_tool_call"
        )

    def test_reason_rephrasing_does_not_reset_the_count(self) -> None:
        workflow = _make_workflow()
        counts: dict[str, int] = {}
        blocked: set[str] = set()
        first = _tool_call(kwargs={"reason": "one", "commands": "echo hi"})
        for _ in range(MAX_IDENTICAL_TOOL_CALLS):
            assert workflow._guard_tool_call(counts, blocked, first) is None
        second = _tool_call(kwargs={"reason": "two", "commands": "echo hi"})
        assert workflow._guard_tool_call(counts, blocked, second) is not None

    def test_blocked_non_recoverable_call_is_refused(self) -> None:
        workflow = _make_workflow()
        counts: dict[str, int] = {}
        ev = _tool_call()
        from aria.llm._guards import call_signature

        blocked = {call_signature(ev.tool_name, ev.tool_kwargs)}
        guard = workflow._guard_tool_call(counts, blocked, ev)
        assert guard is not None
        assert json.loads(str(guard.tool_output.content))["data"]["error"]["code"] == (
            "non_recoverable_repeat"
        )


class TestNormalizeToolResult:
    def test_oversized_output_is_persisted_and_previewed(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from aria.tools import _output

        monkeypatch.setattr(
            _output, "write_tool_output", lambda *_a, **_k: str(tmp_path / "out.txt")
        )
        workflow = _make_workflow()
        ev = _tool_call()
        result = _result_for(ev, "x" * 50_000)
        normalized = workflow._normalize_tool_result(ev, result)
        content = str(normalized.tool_output.content)
        assert "Tool output truncated" in content
        assert len(content) < 5_000

    def test_envelope_error_sets_is_error_flag(self) -> None:
        workflow = _make_workflow()
        ev = _tool_call()
        result = _result_for(ev, _error_content())
        normalized = workflow._normalize_tool_result(ev, result)
        assert normalized.tool_output.is_error is True


def _result_for(ev: ToolCall, content: str):
    from llama_index.core.agent.workflow import ToolCallResult

    return ToolCallResult(
        tool_name=ev.tool_name,
        tool_kwargs=ev.tool_kwargs,
        tool_id=ev.tool_id,
        tool_output=ToolOutput(
            content=content,
            tool_name=ev.tool_name,
            raw_input=ev.tool_kwargs,
            raw_output=content,
        ),
        return_direct=False,
    )


class TestSteering:
    def _make_workflow_with_agent(self) -> StatefulAgentWorkflow:
        workflow = _make_workflow()
        workflow.agents = cast(
            dict[str, Any], {"Aria": SimpleNamespace(scratchpad_key="scratchpad")}
        )
        return workflow

    @pytest.mark.asyncio
    async def test_steering_lands_in_scratchpad_after_tool_results(self) -> None:
        workflow = self._make_workflow_with_agent()
        inbox = SteeringInbox()
        inbox.push("change course")
        ctx = _FakeCtx(
            _FakeStore(
                {
                    "scratchpad": [
                        ChatMessage(role=MessageRole.TOOL, content="tool result")
                    ]
                }
            )
        )
        ev = AgentSetup(
            input=[ChatMessage(role=MessageRole.USER, content="start")],
            current_agent_name="Aria",
        )
        token = set_current_inbox(inbox)
        try:
            await workflow._drain_steering_into_scratchpad(ctx, ev)
        finally:
            reset_current_inbox(token)
        scratchpad = cast(list[ChatMessage], await ctx.store.get("scratchpad"))
        assert [m.content for m in scratchpad] == ["tool result", "change course"]
        assert scratchpad[-1].role == MessageRole.USER
        assert inbox.drained == ["change course"]

    @pytest.mark.asyncio
    async def test_running_agent_step_drains_steering_before_the_llm_call(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        workflow = self._make_workflow_with_agent()
        seen_scratchpad: list[list[ChatMessage]] = []

        async def fake_step(self, ctx, ev):
            scratchpad = cast(list[ChatMessage], await ctx.store.get("scratchpad", []))
            seen_scratchpad.append(list(scratchpad))
            return AgentOutput(
                response=ChatMessage(role=MessageRole.ASSISTANT, content="done"),
                current_agent_name="Aria",
            )

        monkeypatch.setattr(AgentWorkflow, "run_agent_step", fake_step)
        inbox = SteeringInbox()
        inbox.push("stop and explain")
        ctx = _FakeCtx(_FakeStore())
        ev = AgentSetup(
            input=[ChatMessage(role=MessageRole.USER, content="go")],
            current_agent_name="Aria",
        )
        token = set_current_inbox(inbox)
        try:
            await workflow.run_agent_step(ctx, ev)
        finally:
            reset_current_inbox(token)

        assert [m.content for m in seen_scratchpad[0]] == ["stop and explain"]

    @pytest.mark.asyncio
    async def test_steer_after_final_answer_triggers_another_step(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        workflow = self._make_workflow_with_agent()
        inbox = SteeringInbox()
        calls = 0
        seen_scratchpads: list[list[ChatMessage]] = []

        async def fake_step(self, ctx, ev):
            nonlocal calls
            calls += 1
            scratchpad = cast(
                list[ChatMessage], await ctx.store.get("scratchpad", default=[])
            )
            seen_scratchpads.append(list(scratchpad))
            if calls == 1:
                # Simulate steering arriving during the final answer call.
                inbox.push("change the answer")
            return AgentOutput(
                response=ChatMessage(role=MessageRole.ASSISTANT, content=f"a{calls}"),
                current_agent_name="Aria",
            )

        monkeypatch.setattr(AgentWorkflow, "run_agent_step", fake_step)
        ctx = _FakeCtx(_FakeStore())
        ev = AgentSetup(
            input=[ChatMessage(role=MessageRole.USER, content="go")],
            current_agent_name="Aria",
        )
        token = set_current_inbox(inbox)
        try:
            output = await workflow.run_agent_step(ctx, ev)
        finally:
            reset_current_inbox(token)

        assert calls == 2
        assert str(output.response.content) == "a2"
        assert [m.content for m in seen_scratchpads[1]] == ["change the answer"]
        assert inbox.closed is True

    @pytest.mark.asyncio
    async def test_final_answer_closes_steering_inbox(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        workflow = self._make_workflow_with_agent()
        inbox = SteeringInbox()

        async def fake_step(self, ctx, ev):
            return AgentOutput(
                response=ChatMessage(role=MessageRole.ASSISTANT, content="done"),
                current_agent_name="Aria",
            )

        monkeypatch.setattr(AgentWorkflow, "run_agent_step", fake_step)
        ctx = _FakeCtx(_FakeStore())
        ev = AgentSetup(
            input=[ChatMessage(role=MessageRole.USER, content="go")],
            current_agent_name="Aria",
        )
        token = set_current_inbox(inbox)
        try:
            await workflow.run_agent_step(ctx, ev)
        finally:
            reset_current_inbox(token)

        assert inbox.closed is True

    def test_steer_turn_rejects_closed_inbox(self) -> None:
        from aria.core.steering import (
            register_active_inbox,
            steer_turn,
            unregister_active_inbox,
        )

        inbox = SteeringInbox()
        register_active_inbox("t-closed", inbox)
        try:
            assert steer_turn("t-closed", "hi") is True
            inbox.close()
            assert steer_turn("t-closed", "again") is False
            assert inbox.drain() == ["hi"]
        finally:
            unregister_active_inbox("t-closed", inbox)


class TestCallToolGuards:
    @pytest.mark.asyncio
    async def test_repeated_call_returns_feedback_without_running_the_tool(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        workflow = _make_workflow()
        runs = 0

        async def fake_call_tool(self, ctx, ev):
            nonlocal runs
            runs += 1
            return _result_for(ev, _ok_result_content())

        monkeypatch.setattr(AgentWorkflow, "call_tool", fake_call_tool)
        store = _FakeStore({"tool_call_counts": {}})
        ctx = _FakeCtx(store)
        ev = _tool_call()
        for _ in range(MAX_IDENTICAL_TOOL_CALLS + 1):
            await workflow.call_tool(ctx, ev)

        assert runs == MAX_IDENTICAL_TOOL_CALLS
        assert ctx.events  # blocked attempt is streamed to the frontend

    @pytest.mark.asyncio
    async def test_non_recoverable_error_blocks_the_identical_retry(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        workflow = _make_workflow()

        async def fake_call_tool(self, ctx, ev):
            return _result_for(ev, _error_content(recoverable=False))

        monkeypatch.setattr(AgentWorkflow, "call_tool", fake_call_tool)
        ctx = _FakeCtx(_FakeStore({"tool_call_counts": {}}))
        ev = _tool_call()
        await workflow.call_tool(ctx, ev)
        blocked = await workflow.call_tool(ctx, ev)
        assert blocked.tool_output.is_error is True
        assert json.loads(blocked.tool_output.content)["data"]["error"]["code"] == (
            "non_recoverable_repeat"
        )

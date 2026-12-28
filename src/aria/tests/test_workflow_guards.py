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
    ToolCallResult,
)
from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.core.tools.types import ToolOutput

from aria.core.steering import (
    SteeringInbox,
    register_active_inbox,
    reset_current_inbox,
    set_current_inbox,
    steer_turn,
    unregister_active_inbox,
)
from aria.llm import StatefulAgentWorkflow
from aria.llm._guards import (
    MAX_IDENTICAL_TOOL_CALLS,
    call_signature,
    error_is_recoverable,
    output_is_error,
)
from aria.tools import _output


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
        blocked = {call_signature(ev.tool_name, ev.tool_kwargs)}
        guard = workflow._guard_tool_call(counts, blocked, ev)
        assert guard is not None
        assert json.loads(str(guard.tool_output.content))["data"]["error"]["code"] == (
            "non_recoverable_repeat"
        )


class TestNormalizeToolResult:
    async def test_oversized_output_is_persisted_and_previewed(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            _output, "write_tool_output", lambda *_a, **_k: str(tmp_path / "out.txt")
        )
        workflow = _make_workflow()
        ev = _tool_call()
        result = _result_for(ev, "x" * 50_000)
        normalized = await workflow._normalize_tool_result(ev, result)
        content = str(normalized.tool_output.content)
        assert "Tool output truncated" in content
        assert len(content) < 5_000

    async def test_self_budgeted_read_tool_output_is_not_shrunk(self) -> None:
        """read_file chunks are sized for the model; shrinking hides the page."""
        workflow = _make_workflow()
        ev = _tool_call(name="read_file")
        body = "x" * 60_000
        normalized = await workflow._normalize_tool_result(ev, _result_for(ev, body))
        assert str(normalized.tool_output.content) == body

    async def test_envelope_error_sets_is_error_flag(self) -> None:
        workflow = _make_workflow()
        ev = _tool_call()
        result = _result_for(ev, _error_content())
        normalized = await workflow._normalize_tool_result(ev, result)
        assert normalized.tool_output.is_error is True


def _result_for(ev: ToolCall, content: str) -> ToolCallResult:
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
        inbox = SteeringInbox()
        register_active_inbox("t-closed", inbox)
        try:
            assert steer_turn("t-closed", "hi") is True
            inbox.close()
            assert steer_turn("t-closed", "again") is False
            # close() drained the accepted "hi" into .drained (the engine
            # persists from there); the queue itself is empty and "again"
            # was rejected outright.
            assert inbox.drained == ["hi"]
            assert inbox.drain() == []
        finally:
            unregister_active_inbox("t-closed", inbox)


class TestCallToolGuards:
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


class TestScratchpadCompaction:
    def test_compacts_oldest_tool_results_with_preview(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from aria.llm._state import compact_scratchpad

        monkeypatch.setattr(
            "aria.llm._state._persist_compacted_output",
            lambda _text: "/tmp/compacted.txt",
        )
        messages = [
            ChatMessage(
                role=MessageRole.TOOL,
                content="a" * 8000,
                additional_kwargs={"tool_call_id": "c1"},
            ),
            ChatMessage(
                role=MessageRole.TOOL,
                content="b" * 8000,
                additional_kwargs={"tool_call_id": "c2"},
            ),
        ]
        # 8000 chars per tool msg = 2000 tokens; threshold at 60% of 1500
        # tokens = 900 tokens => both results must be compacted.
        out = compact_scratchpad(messages, context_size=1500)

        assert out is not messages
        assert str(out[0].content).startswith("[Tool output compacted")
        assert "/tmp/compacted.txt" in str(out[0].content)
        assert out[0].additional_kwargs["tool_call_id"] == "c1"
        assert len(str(out[0].content)) < 1000
        assert str(out[1].content).startswith("[Tool output compacted")

    def test_leaves_small_scratchpad_untouched(self) -> None:
        from aria.llm._state import compact_scratchpad

        messages = [ChatMessage(role=MessageRole.TOOL, content="small")]
        assert compact_scratchpad(messages, context_size=131072) is messages

    def test_preview_only_when_persist_fails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from aria.llm._state import compact_scratchpad

        monkeypatch.setattr(
            "aria.llm._state._persist_compacted_output", lambda _text: None
        )
        messages = [ChatMessage(role=MessageRole.TOOL, content="a" * 8000)]

        out = compact_scratchpad(messages, context_size=1500)

        assert str(out[0].content).startswith("[Tool output compacted")
        assert "preview only" in str(out[0].content)


class TestReadDedupe:
    async def test_duplicate_read_file_returns_short_notice(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        workflow = _make_workflow()
        runs = 0

        async def fake_call_tool(self, ctx, ev):
            nonlocal runs
            runs += 1
            return _result_for(ev, '{"status":"success","data":{"lines":["x"]}}')

        monkeypatch.setattr(AgentWorkflow, "call_tool", fake_call_tool)
        ctx = _FakeCtx(_FakeStore({"tool_call_counts": {}}))
        ev = _tool_call(
            name="read_file",
            kwargs={"reason": "read", "file_name": "/tmp/a.py", "offset": 0},
        )

        first = await workflow.call_tool(ctx, ev)
        second = await workflow.call_tool(ctx, ev)

        assert runs == 2
        assert "Duplicate read_file call" in str(second.tool_output.content)
        assert "Duplicate" not in str(first.tool_output.content)

        # A different tool invalidates the per-turn read cache.
        await workflow.call_tool(
            ctx, _tool_call(name="shell", kwargs={"reason": "ls", "commands": "ls"})
        )
        third = await workflow.call_tool(ctx, ev)
        assert "Duplicate" not in str(third.tool_output.content)


class TestPressureWarning:
    async def test_pressure_warning_counts_tool_scratchpad_tokens(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Large tool outputs in the scratchpad must trigger the warning."""
        workflow = _make_workflow()
        ctx = _FakeCtx(
            _FakeStore(
                {
                    "has_tool_result": True,
                    # ~30k tokens of tool output (120k chars / 4).
                    "scratchpad": [
                        ChatMessage(role=MessageRole.TOOL, content="x" * 120_000)
                    ],
                }
            )
        )

        class _State:
            def served_context_window(self) -> int:
                return 32_000

        monkeypatch.setattr("aria.core.state.get_state", lambda: _State())
        ev = AgentSetup(
            input=[ChatMessage(role=MessageRole.USER, content="hi")],
            current_agent_name="Aria",
        )
        scratchpad = cast(list[ChatMessage], await ctx.store.get("scratchpad"))
        warning = await workflow._pressure_warning(ctx, ev, scratchpad)

        assert warning is not None
        assert "Context is" in (warning.content or "")
        assert "full" in (warning.content or "")

    async def test_no_pressure_warning_when_scratchpad_is_small(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        workflow = _make_workflow()
        ctx = _FakeCtx(
            _FakeStore(
                {
                    "has_tool_result": True,
                    "scratchpad": [ChatMessage(role=MessageRole.TOOL, content="ok")],
                }
            )
        )

        class _State:
            def served_context_window(self) -> int:
                return 32_000

        monkeypatch.setattr("aria.core.state.get_state", lambda: _State())
        ev = AgentSetup(
            input=[ChatMessage(role=MessageRole.USER, content="hi")],
            current_agent_name="Aria",
        )
        scratchpad = cast(list[ChatMessage], await ctx.store.get("scratchpad"))
        warning = await workflow._pressure_warning(ctx, ev, scratchpad)

        assert warning is None


class TestEmptyResponseFallback:
    def _make_workflow_with_agent(self) -> StatefulAgentWorkflow:
        workflow = _make_workflow()
        workflow.agents = cast(
            dict[str, Any], {"Aria": SimpleNamespace(scratchpad_key="scratchpad")}
        )
        return workflow

    @staticmethod
    def _setup() -> AgentSetup:
        return AgentSetup(
            input=[ChatMessage(role=MessageRole.USER, content="question")],
            current_agent_name="Aria",
        )

    async def test_empty_response_is_retried_once_with_a_nudge(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An empty completion after tool use is retried once and recovers."""
        workflow = self._make_workflow_with_agent()
        calls = 0

        async def fake_step(self, ctx, ev):
            nonlocal calls
            calls += 1
            content = "done" if calls == 2 else ""
            return AgentOutput(
                response=ChatMessage(role=MessageRole.ASSISTANT, content=content),
                current_agent_name="Aria",
            )

        monkeypatch.setattr(AgentWorkflow, "run_agent_step", fake_step)
        ctx = _FakeCtx(_FakeStore({"state": {"last_error": None, "tool_calls": 3}}))
        output = await workflow.run_agent_step(ctx, self._setup())

        assert calls == 2
        assert output.response.content == "done"
        scratchpad = cast(list[ChatMessage], await ctx.store.get("scratchpad"))
        assert any(
            m.role == MessageRole.SYSTEM and "response was empty" in (m.content or "")
            for m in scratchpad
        )

    async def test_empty_response_after_tool_error_synthesizes_error_answer(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """If the retry is empty too, the tool error becomes the answer."""
        workflow = self._make_workflow_with_agent()
        calls = 0

        async def fake_step(self, ctx, ev):
            nonlocal calls
            calls += 1
            return AgentOutput(
                response=ChatMessage(role=MessageRole.ASSISTANT, content=""),
                current_agent_name="Aria",
            )

        monkeypatch.setattr(AgentWorkflow, "run_agent_step", fake_step)
        ctx = _FakeCtx(_FakeStore({"state": {"last_error": "boom", "tool_calls": 1}}))
        output = await workflow.run_agent_step(ctx, self._setup())

        assert calls == 2
        assert "The tool call encountered an error" in (output.response.content or "")
        assert "boom" in (output.response.content or "")

    async def test_empty_response_without_error_stays_empty_after_one_retry(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No tool error: after one retry the stream's own fallback is used."""
        workflow = self._make_workflow_with_agent()
        calls = 0

        async def fake_step(self, ctx, ev):
            nonlocal calls
            calls += 1
            return AgentOutput(
                response=ChatMessage(role=MessageRole.ASSISTANT, content=""),
                current_agent_name="Aria",
            )

        monkeypatch.setattr(AgentWorkflow, "run_agent_step", fake_step)
        ctx = _FakeCtx(_FakeStore({"state": {"last_error": None, "tool_calls": 2}}))
        output = await workflow.run_agent_step(ctx, self._setup())

        assert calls == 2
        assert not (output.response.content or "").strip()

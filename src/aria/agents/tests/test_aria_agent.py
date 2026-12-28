"""Tests for the unified Aria agent's memory finalization."""

from __future__ import annotations

from typing import Any, cast

from llama_index.core.agent.workflow import AgentOutput
from llama_index.core.base.llms.types import ChatMessage, MessageRole

from aria.agents.aria import ChatterAgent


class _Store:
    def __init__(self, data: dict[str, Any]) -> None:
        self.data = data

    async def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    async def set(self, key: str, value: Any) -> None:
        self.data[key] = value


class _Memory:
    def __init__(self) -> None:
        self.messages: list[ChatMessage] = []

    async def aput_messages(self, messages: list[ChatMessage]) -> None:
        self.messages.extend(messages)

    async def aput(self, message: ChatMessage) -> None:
        self.messages.append(message)


async def test_finalize_saves_only_steered_users_and_final_answer() -> None:
    """Tool calls/results must not leak into the next turn's short-term memory."""
    scratchpad = [
        ChatMessage(role=MessageRole.USER, content="steer mid-turn"),
        ChatMessage(
            role=MessageRole.ASSISTANT, content="", additional_kwargs={"tool_calls": []}
        ),
        ChatMessage(
            role=MessageRole.TOOL,
            content='{"status":"success","data":{"huge":"x"}}',
            additional_kwargs={"tool_call_id": "call_1"},
        ),
        ChatMessage(role=MessageRole.SYSTEM, content="[State] progress"),
    ]
    store = _Store({"scratchpad": scratchpad})
    ctx = type("Ctx", (), {"store": store})()
    memory = _Memory()
    output = AgentOutput(
        response=ChatMessage(role=MessageRole.ASSISTANT, content="final answer"),
        current_agent_name="Aria",
    )
    agent = type("Agent", (), {"scratchpad_key": "scratchpad"})()

    result = await ChatterAgent.finalize(
        cast(Any, agent), cast(Any, ctx), output, cast(Any, memory)
    )

    assert result is output
    assert [m.role for m in memory.messages] == [
        MessageRole.USER,
        MessageRole.ASSISTANT,
    ]
    assert memory.messages[0].content == "steer mid-turn"
    assert memory.messages[1].content == "final answer"
    assert store.data["scratchpad"] == []

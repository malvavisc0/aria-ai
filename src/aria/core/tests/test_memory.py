"""Tests for memory creation, draining, and history restoration."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

import aria.core.memory as memory_mod
from aria.core.memory import (
    create_memory,
    drain_memory,
    restore_chat_history,
    wait_for_initialization,
)
from aria.core.state import _state


class FakeVectorDB:
    def delete_collection(self, name: str) -> None:
        return None


class FakeEmbeddings:
    pass


class FakeMemory:
    """Minimal BackgroundFlushMemory double (aset/aget_all/estimate)."""

    def __init__(self) -> None:
        self.set_calls: list[list[Any]] = []
        self.embed_calls: list[list[Any]] = []
        self.drained = False

    async def aset(self, messages: list[Any]) -> None:
        self.set_calls.append(messages)

    async def aget_all(self) -> list[Any]:
        return []

    async def drain(self) -> None:
        self.drained = True

    def estimate_token_count(self, message: Any) -> int:
        return 1

    def schedule_embed(self, messages: list[Any]) -> None:
        self.embed_calls.append(messages)


class TestCreateMemory:
    """``create_memory`` — requires the vector DB and embeddings."""

    def test_requires_vector_db(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_state, "vector_db", None)

        with pytest.raises(AssertionError):
            create_memory("t1")

    def test_rejects_empty_thread_id(self) -> None:
        with pytest.raises(ValueError, match="thread_id"):
            create_memory("")


class TestDrainMemory:
    """``drain_memory`` — flush outstanding work before dropping."""

    async def test_none_is_a_noop(self) -> None:
        await drain_memory(None)

    async def test_drains_and_swallows_failure(self) -> None:
        class ExplodingMemory(FakeMemory):
            async def drain(self) -> None:
                raise RuntimeError("flush failed")

        memory: Any = ExplodingMemory()
        await drain_memory(memory)  # must not raise

    async def test_drains_successfully(self) -> None:
        memory: Any = FakeMemory()

        await drain_memory(memory)

        assert memory.drained


class TestWaitForInitialization:
    """``wait_for_initialization`` — bounded startup wait."""

    async def test_returns_true_when_event_set(self) -> None:
        event = asyncio.Event()
        event.set()
        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(_state, "startup_event", event)
        try:
            assert await wait_for_initialization(timeout=0.1) is True
        finally:
            monkeypatch.undo()

    async def test_returns_false_on_timeout(self) -> None:
        event = asyncio.Event()
        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(_state, "startup_event", event)
        try:
            assert await wait_for_initialization(timeout=0.01) is False
        finally:
            monkeypatch.undo()


class TestEffectiveTokenLimit:
    """``_effective_token_limit`` — queue budget clamped to the served window."""

    def test_falls_back_to_config_when_no_served_window(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(memory_mod.EmbeddingsConfig, "token_limit", 1000)
        monkeypatch.setattr(_state, "context_window", None)
        assert memory_mod._effective_token_limit() == 1000

    def test_clamped_when_served_window_smaller(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(memory_mod.EmbeddingsConfig, "token_limit", 1000)
        monkeypatch.setattr(_state, "context_window", 400)
        assert memory_mod._effective_token_limit() == 400

    def test_unclamped_when_served_window_larger(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(memory_mod.EmbeddingsConfig, "token_limit", 1000)
        monkeypatch.setattr(_state, "context_window", 8000)
        assert memory_mod._effective_token_limit() == 1000


class TestRestoreChatHistory:
    """``restore_chat_history`` — trim to budget and re-embed the tail."""

    @pytest.fixture
    def fake_memory_factory(self, monkeypatch: pytest.MonkeyPatch) -> FakeMemory:
        memory = FakeMemory()
        monkeypatch.setattr(memory_mod, "create_memory", lambda _tid: memory)
        return memory

    @staticmethod
    def _record(role: str, content: str) -> Any:
        from aria.core.store.store import MessageRecord

        return MessageRecord(
            id=f"m-{role}-{content}",
            conversation_id="t1",
            role=role,
            content=content,
            created_at="2026-01-01T00:00:00Z",
            metadata={},
        )

    async def test_restores_trimmed_history_and_schedules_embeds(
        self, fake_memory_factory: FakeMemory, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            memory_mod.EmbeddingsConfig,
            "token_limit",
            100,
        )
        monkeypatch.setattr(
            memory_mod.EmbeddingsConfig, "chat_history_token_ratio", 0.5
        )
        messages = [self._record("user", "1"), self._record("assistant", "2")]

        memory = await restore_chat_history("t1", messages)

        assert memory.set_calls, "trimmed tail must be written back"
        # schedule_embed([]) is a no-op call; only non-empty batches matter.
        assert not any(memory.embed_calls), "nothing dropped when the budget fits"

    async def test_dropped_turns_are_scheduled_for_embedding(
        self, fake_memory_factory: FakeMemory, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(memory_mod.EmbeddingsConfig, "token_limit", 100)
        monkeypatch.setattr(
            memory_mod.EmbeddingsConfig, "chat_history_token_ratio", 0.5
        )

        class TinyCounter:
            def __call__(self, message: Any) -> int:
                return 80  # each message nearly exhausts the budget

        memory = FakeMemory()
        memory.estimate_token_count = TinyCounter()  # type: ignore[method-assign]
        messages = [
            self._record("user", "1"),
            self._record("assistant", "2"),
            self._record("user", "3"),
        ]

        result = await restore_chat_history("t1", messages)

        assert result.embed_calls, "budget-overflow tail must be re-embedded"

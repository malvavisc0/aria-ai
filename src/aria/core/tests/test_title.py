"""Tests for thread title generation and persistence."""

from __future__ import annotations

import pytest

from aria.core.store.store import ConversationStore
from aria.core.title import generate_thread_title, maybe_title_thread


def _store_with_thread() -> tuple[ConversationStore, str]:
    from sqlalchemy import create_engine
    from sqlalchemy.pool import StaticPool

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    store = ConversationStore(engine=engine)
    store.initialize()
    user = store.create_user("local")
    conversation = store.create_conversation(user.id)
    return store, conversation.id


async def test_maybe_title_thread_persists_generated_title(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, thread_id = _store_with_thread()

    async def fake_generate(_user: str, _reply: str) -> str:
        return "Solid-state batteries"

    monkeypatch.setattr("aria.core.title.generate_thread_title", fake_generate)

    title = await maybe_title_thread(thread_id, "research it", "summary", store)

    assert title == "Solid-state batteries"
    renamed = store.get_conversation(thread_id)
    assert renamed is not None
    assert renamed.title == "Solid-state batteries"


async def test_maybe_title_thread_returns_none_without_title(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, thread_id = _store_with_thread()

    async def fake_generate(_user: str, _reply: str) -> str | None:
        return None

    monkeypatch.setattr("aria.core.title.generate_thread_title", fake_generate)

    title = await maybe_title_thread(thread_id, "research it", "summary", store)

    assert title is None
    untouched = store.get_conversation(thread_id)
    assert untouched is not None
    assert untouched.title == "Untitled"


async def test_maybe_title_thread_failure_is_contained(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model failure must not raise or rename the thread."""
    store, thread_id = _store_with_thread()

    async def exploding_generate(_user: str, _reply: str) -> str:
        raise RuntimeError("model down")

    monkeypatch.setattr("aria.core.title.generate_thread_title", exploding_generate)

    title = await maybe_title_thread(thread_id, "research it", "summary", store)

    assert title is None
    untouched = store.get_conversation(thread_id)
    assert untouched is not None
    assert untouched.title == "Untitled"


def test_generate_thread_title_signature_stable() -> None:
    """The utility call contract: messages, max_tokens, and a timeout."""
    import inspect

    sig = inspect.signature(generate_thread_title)
    assert list(sig.parameters) == ["user_message", "assistant_reply"]
    assert (
        sig.return_annotation
        in (
            "str | None",
            str,
        )
        or sig.return_annotation == str | None
    )

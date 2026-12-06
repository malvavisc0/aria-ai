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


async def test_generate_thread_title_strips_markdown_and_punctuation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_completion(**_: object) -> str:
        return "  **Micron DDR4** DIMMs.  "

    monkeypatch.setattr("aria.core.title.utility_completion", fake_completion)

    title = await generate_thread_title("Which DIMMs?", "Answer")

    assert title == "Micron DDR4 DIMMs"


async def test_generate_thread_title_allows_aria_topic_titles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_completion(**_: object) -> str:
        return "Aria Capabilities"

    monkeypatch.setattr("aria.core.title.utility_completion", fake_completion)

    assert (
        await generate_thread_title("what can you do", "Answer") == "Aria Capabilities"
    )


async def test_generate_thread_title_keeps_meaningful_symbols(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_completion(**_: object) -> str:
        return "C++ compiler flags"

    monkeypatch.setattr("aria.core.title.utility_completion", fake_completion)

    title = await generate_thread_title("C++ flags", "Answer")

    assert title == "C++ compiler flags"


async def test_generate_thread_title_rejects_assistant_greeting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_completion(**_: object) -> str:
        return (
            "I'm **Aria**, your local research assistant.\n\nI help you find sources."
        )

    monkeypatch.setattr("aria.core.title.utility_completion", fake_completion)

    title = await generate_thread_title("who are you", "I'm Aria...")

    assert title == "Who are you"


async def test_generate_thread_title_does_not_send_assistant_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, object] = {}

    async def fake_completion(**kwargs: object) -> str:
        seen.update(kwargs)
        return "About Aria"

    monkeypatch.setattr("aria.core.title.utility_completion", fake_completion)

    await generate_thread_title("who are you", "I'm **Aria**, your assistant.")

    messages = seen["messages"]
    assert isinstance(messages, list)
    assert "I'm **Aria**" not in str(messages)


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

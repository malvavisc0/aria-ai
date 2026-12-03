"""Tests for the new assistant CLI commands."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool
from typer.testing import CliRunner

import aria.cli.threads as threads_cli
from aria.cli.chat import _Renderer
from aria.cli.main import app
from aria.core.store.store import ConversationStore

runner = CliRunner()


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> ConversationStore:
    """An in-memory store; tests never touch the developer's real DB."""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    store = ConversationStore(engine=engine)
    store.initialize()
    monkeypatch.setattr(threads_cli, "_store", lambda: store)
    return store


def test_help_lists_assistant_commands() -> None:
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0, result.output
    assert "ask" in result.output
    assert "chat" in result.output
    assert "threads" in result.output


def test_threads_list_without_user(store: ConversationStore) -> None:
    result = runner.invoke(app, ["threads", "list"])

    assert result.exit_code == 0, result.output
    assert "No user 'local'" in result.output


def test_threads_list_shows_conversation(store: ConversationStore) -> None:
    user = store.create_user("local")
    store.create_conversation(user.id, title="My thread")

    result = runner.invoke(app, ["threads", "list"])

    assert result.exit_code == 0, result.output
    assert "My thread" in result.output


def test_threads_show_renders_messages_and_tools(
    store: ConversationStore, capsys: pytest.CaptureFixture
) -> None:
    user = store.create_user("local")
    conversation = store.create_conversation(user.id, title="Shown thread")
    store.append_message(conversation.id, "user", "hi")
    assistant = store.append_message(conversation.id, "assistant", "hello")
    store.add_tool_run(
        assistant.id, tool_id="t1", name="web_search", label="search", output="{}"
    )

    result = runner.invoke(app, ["threads", "show", conversation.id])

    assert result.exit_code == 0, result.output
    assert "hello" in result.output
    assert "search" in result.output


def test_threads_show_missing_thread_exits_1(store: ConversationStore) -> None:
    result = runner.invoke(app, ["threads", "show", "no-such-id"])

    assert result.exit_code == 1


def test_renderer_sources_line_uses_the_trailing_footer(
    capsys: pytest.CaptureFixture,
) -> None:
    """A model-generated "**Sources:**" mid-answer must not swallow the text.

    The engine appends the canonical footer last, so the renderer takes
    what follows the *last* occurrence.
    """
    from aria.core.events import TurnFinished
    from aria.core.render import sources_footer

    renderer = _Renderer()
    answer = (
        "Compare A and B.\n\n**Sources:** see the appendix table\n\nB wins on cost."
    )
    renderer.handle(
        TurnFinished("t", "m", answer + sources_footer(["Cost table", "B spec"]))
    )

    err = capsys.readouterr().err
    assert "Sources: Cost table · B spec" in err
    assert "appendix" not in err


def test_threads_export_writes_markdown(
    store: ConversationStore, tmp_path: Path
) -> None:
    user = store.create_user("local")
    conversation = store.create_conversation(user.id, title="Export thread")
    store.append_message(conversation.id, "user", "question")
    store.append_message(conversation.id, "assistant", "answer")

    out = tmp_path / "thread.md"
    result = runner.invoke(
        app, ["threads", "export", conversation.id, "--output", str(out)]
    )

    assert result.exit_code == 0, result.output
    text = out.read_text(encoding="utf-8")
    assert "# Export thread" in text
    assert "answer" in text


def test_threads_delete_removes_conversation(store: ConversationStore) -> None:
    user = store.create_user("local")
    conversation = store.create_conversation(user.id, title="Doomed")

    result = runner.invoke(app, ["threads", "delete", conversation.id, "--yes"])

    assert result.exit_code == 0, result.output
    assert store.get_conversation(conversation.id) is None

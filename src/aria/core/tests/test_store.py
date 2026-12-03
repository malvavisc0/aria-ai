"""Tests for the native conversation store."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from aria.core.store.store import ConversationStore, LegacyDatabaseError


def _store() -> ConversationStore:
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    store = ConversationStore(engine=engine)
    store.initialize()
    return store


def test_user_conversation_and_messages_round_trip() -> None:
    store = _store()
    user = store.create_user("local", display_name="Local")
    conversation = store.create_conversation(user.id, title="Test thread")

    user_message = store.append_message(conversation.id, "user", "hello")
    assistant_message = store.append_message(conversation.id, "assistant", "hi")

    messages = store.get_messages(conversation.id)
    assert [m.id for m in messages] == [user_message.id, assistant_message.id]
    assert [m.role for m in messages] == ["user", "assistant"]
    loaded = store.get_conversation(conversation.id)
    assert loaded is not None
    assert loaded.title == "Test thread"


def test_tool_runs_and_artifacts_attach_to_message() -> None:
    store = _store()
    user = store.create_user("local")
    conversation = store.create_conversation(user.id)
    message = store.append_message(conversation.id, "assistant", "done")

    store.add_tool_run(
        message.id,
        tool_id="t1",
        name="web_search",
        label="search the web",
        arguments={"query": "aria"},
        output={"ok": True},
    )
    store.add_artifact(
        message.id,
        kind="text",
        name="report.md",
        path="/tmp/report.md",
        mime="text/markdown",
        size=10,
    )

    runs = store.get_tool_runs(message.id)
    artifacts = store.get_artifacts(message.id)
    assert len(runs) == 1
    assert runs[0].name == "web_search"
    assert runs[0].arguments == {"query": "aria"}
    assert len(artifacts) == 1
    assert artifacts[0].name == "report.md"


def test_delete_conversation_cascades() -> None:
    store = _store()
    user = store.create_user("local")
    conversation = store.create_conversation(user.id)
    message = store.append_message(conversation.id, "user", "hello")
    store.add_tool_run(message.id, tool_id="t1", name="tool")
    store.add_artifact(message.id, kind="file", name="notes.txt")

    assert store.delete_conversation(conversation.id) is True
    assert store.get_conversation(conversation.id) is None
    assert store.get_messages(conversation.id) == []
    assert store.get_tool_runs(message.id) == []
    assert store.get_artifacts(message.id) == []


def test_delete_messages_after_edit_point() -> None:
    store = _store()
    user = store.create_user("local")
    conversation = store.create_conversation(user.id)
    first = store.append_message(conversation.id, "user", "first")
    second = store.append_message(conversation.id, "assistant", "second")
    third = store.append_message(conversation.id, "user", "third")

    deleted = store.delete_messages_after(conversation.id, second.id)

    assert deleted == 2
    assert [m.id for m in store.get_messages(conversation.id)] == [first.id]
    assert third.id


def test_legacy_database_is_rejected(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE steps (id TEXT PRIMARY KEY)")
        conn.execute("CREATE TABLE elements (id TEXT PRIMARY KEY)")
        conn.execute("CREATE TABLE feedbacks (id TEXT PRIMARY KEY)")
        conn.commit()

    store = ConversationStore(db_path=db_path)

    with pytest.raises(LegacyDatabaseError, match="Chainlit-based version"):
        store.initialize()


def test_corrupt_database_is_not_treated_as_fresh(tmp_path: Path) -> None:
    db_path = tmp_path / "corrupt.db"
    db_path.write_bytes(b"this is not a sqlite database")

    store = ConversationStore(db_path=db_path)

    with pytest.raises(sqlite3.DatabaseError):
        store.initialize()


def test_records_with_dict_fields_are_hashable() -> None:
    store = _store()
    user = store.create_user("local", metadata={"role": "admin"})
    conversation = store.create_conversation(user.id, metadata={"topic": "x"})
    message = store.append_message(conversation.id, "user", "hi", metadata={"n": 1})
    run = store.add_tool_run(
        message.id, tool_id="t", name="tool", arguments={"q": "aria"}
    )
    artifact = store.add_artifact(message.id, kind="file", name="report.txt")

    assert len({user, conversation, message, run, artifact}) == 5
    assert store.get_user("local") == user


def test_fresh_database_creates_native_tables(tmp_path: Path) -> None:
    db_path = tmp_path / "native.db"
    store = ConversationStore(db_path=db_path)
    store.initialize()

    with sqlite3.connect(db_path) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }

    assert {"users", "conversations", "messages", "tool_runs", "artifacts"} <= tables
    assert "steps" not in tables

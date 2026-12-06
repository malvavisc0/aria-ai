"""Native SQLite conversation store.

All methods are synchronous; callers on the event loop should run them with
``asyncio.to_thread``. The store owns a single SQLAlchemy engine and never
imports a UI framework.

There is no migration from the Chainlit schema. ``initialize()`` refuses to
create tables when the legacy ``steps``/``elements``/``feedbacks`` tables are
present so an old database cannot be silently misinterpreted.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from loguru import logger
from sqlalchemy import Engine, and_, create_engine, event, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from aria.config.database import SQLite
from aria.core.store.models import (
    Artifact,
    Base,
    Conversation,
    Message,
    ToolRun,
    User,
)


class LegacyDatabaseError(RuntimeError):
    """Raised when an old Chainlit database is detected."""


@dataclass(frozen=True)
class UserRecord:
    """Immutable snapshot of a ``users`` row."""

    id: str
    identifier: str
    display_name: str
    password: str | None
    created_at: str
    metadata: dict[str, Any] = field(hash=False)


@dataclass(frozen=True)
class ConversationRecord:
    """Immutable snapshot of a ``conversations`` row."""

    id: str
    user_id: str | None
    title: str
    created_at: str
    updated_at: str
    metadata: dict[str, Any] = field(hash=False)


@dataclass(frozen=True)
class MessageRecord:
    """Immutable snapshot of a ``messages`` row."""

    id: str
    conversation_id: str
    role: str
    content: str
    created_at: str
    metadata: dict[str, Any] = field(hash=False)


@dataclass(frozen=True)
class ToolRunRecord:
    """Immutable snapshot of a ``tool_runs`` row."""

    id: str
    message_id: str
    tool_id: str | None
    name: str
    label: str
    arguments: dict[str, Any] = field(hash=False)
    output: str
    is_error: bool
    created_at: str


@dataclass(frozen=True)
class ArtifactRecord:
    """Immutable snapshot of an ``artifacts`` row; all fields are scalar."""

    id: str
    message_id: str
    kind: str
    name: str
    path: str | None
    url: str | None
    mime: str | None
    size: int | None
    created_at: str


_LEGACY_TABLES = {"steps", "elements", "feedbacks"}


def _utcnow() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def _new_id() -> str:
    return str(uuid.uuid4())


def _dump(value: Any) -> str:
    return json.dumps(value if value is not None else {}, ensure_ascii=False)


def _load(value: str | None) -> dict[str, Any]:
    if not value:
        return {}
    try:
        parsed = json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _text_output(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(value)


def _user_record(user: User) -> UserRecord:
    return UserRecord(
        id=user.id,
        identifier=user.identifier,
        display_name=user.display_name,
        password=user.password,
        created_at=user.created_at,
        metadata=_load(user.metadata_),
    )


def _conversation_record(conv: Conversation) -> ConversationRecord:
    return ConversationRecord(
        id=conv.id,
        user_id=conv.user_id,
        title=conv.title,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
        metadata=_load(conv.metadata_),
    )


def _message_record(msg: Message) -> MessageRecord:
    return MessageRecord(
        id=msg.id,
        conversation_id=msg.conversation_id,
        role=msg.role,
        content=msg.content,
        created_at=msg.created_at,
        metadata=_load(msg.metadata_),
    )


def _tool_run_record(run: ToolRun) -> ToolRunRecord:
    return ToolRunRecord(
        id=run.id,
        message_id=run.message_id,
        tool_id=run.tool_id,
        name=run.name,
        label=run.label,
        arguments=_load(run.arguments),
        output=run.output or "",
        is_error=run.is_error,
        created_at=run.created_at,
    )


def _enable_sqlite_foreign_keys(engine: Engine) -> None:
    """Turn on SQLite foreign keys so ON DELETE CASCADE is enforced."""

    @event.listens_for(engine, "connect")
    def _fk_on(dbapi_connection: Any, _connection_record: Any) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


def _artifact_record(artifact: Artifact) -> ArtifactRecord:
    return ArtifactRecord(
        id=artifact.id,
        message_id=artifact.message_id,
        kind=artifact.kind,
        name=artifact.name,
        path=artifact.path,
        url=artifact.url,
        mime=artifact.mime,
        size=artifact.size,
        created_at=artifact.created_at,
    )


class ConversationStore:
    """SQLite-backed conversation store with a fresh Aria schema."""

    def __init__(
        self,
        db_path: Path | None = None,
        *,
        engine: Engine | None = None,
    ) -> None:
        """Bind the store to a database file or a pre-built engine.

        Args:
            db_path: SQLite file to use; defaults to the configured Aria
                database path.
            engine: Existing engine to reuse (tests pass an in-memory one);
                SQLite foreign keys are enabled on it.
        """
        self.db_path = db_path or SQLite.file_path
        self._engine = engine
        if engine is not None:
            _enable_sqlite_foreign_keys(engine)

    @property
    def engine(self) -> Engine:
        """Create the SQLAlchemy engine lazily on first use and cache it."""
        if self._engine is None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._engine = create_engine(f"sqlite:///{self.db_path}")
            _enable_sqlite_foreign_keys(self._engine)
        return self._engine

    def initialize(self) -> None:
        """Validate the database and create the native tables."""
        legacy = self._legacy_tables()
        if legacy:
            names = ", ".join(sorted(legacy))
            raise LegacyDatabaseError(
                "This database was created by the Chainlit-based version "
                f"(found legacy tables: {names}). Aria no longer migrates it. "
                f"Back up and delete '{self.db_path}' (and the ChromaDB "
                "directory next to it), then rerun `aria init`."
            )
        Base.metadata.create_all(self.engine)

    def _legacy_tables(self) -> set[str]:
        """Return the Chainlit-era tables present in the database.

        Raises:
            sqlite3.DatabaseError: If the file exists but cannot be read
                (corrupt or locked). A broken database must not be mistaken
                for a fresh one.
        """
        if self._engine is not None:
            from sqlalchemy import inspect

            return set(inspect(self._engine).get_table_names()) & _LEGACY_TABLES
        if not self.db_path.exists():
            return set()
        try:
            with sqlite3.connect(self.db_path) as conn:
                rows = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
                return {row[0] for row in rows} & _LEGACY_TABLES
        except sqlite3.DatabaseError as exc:
            logger.warning(f"Cannot inspect '{self.db_path}' for legacy tables: {exc}")
            raise

    # ------------------------------------------------------------------
    # Users
    # ------------------------------------------------------------------

    def create_user(
        self,
        identifier: str,
        *,
        display_name: str | None = None,
        password: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> UserRecord:
        """Create a user row and return its record.

        Args:
            identifier: Unique account identifier (e.g. email, ``local``).
            display_name: Display name; defaults to ``identifier``.
            password: Already-hashed password from
                :func:`aria.core.store.auth.hash_password`; plaintext is
                never stored.
            metadata: JSON-serializable metadata; ``None`` stores ``{}``.

        Returns:
            The stored user as a :class:`UserRecord`.
        """
        with Session(self.engine) as session:
            user = User(
                id=_new_id(),
                identifier=identifier,
                display_name=display_name or identifier,
                password=password,
                created_at=_utcnow(),
                metadata_=_dump(metadata),
            )
            session.add(user)
            session.commit()
            return _user_record(user)

    def get_user(self, identifier: str) -> UserRecord | None:
        """Return the user with *identifier*, or ``None`` if absent."""
        with Session(self.engine) as session:
            user = session.scalar(select(User).where(User.identifier == identifier))
            return _user_record(user) if user else None

    def get_or_create_user(
        self,
        identifier: str = "local",
        *,
        display_name: str | None = None,
    ) -> UserRecord:
        """Return the user with *identifier*, creating it when absent.

        Two concurrent first requests for a new user can both pass the
        existence check and race the INSERT; the loser's IntegrityError
        means the winner already created the row, so re-read instead of
        failing the request.

        Args:
            identifier: Account identifier; defaults to the CLI's ``local``.
            display_name: Used only when creating; ignored otherwise.

        Returns:
            The existing or newly created :class:`UserRecord`.
        """
        existing = self.get_user(identifier)
        if existing is not None:
            return existing
        try:
            return self.create_user(identifier, display_name=display_name)
        except IntegrityError:
            return self.get_user(identifier)  # type: ignore[return-value]

    def list_users(self) -> list[UserRecord]:
        """Return all users ordered by creation time, oldest first."""
        with Session(self.engine) as session:
            users = session.scalars(select(User).order_by(User.created_at)).all()
            return [_user_record(u) for u in users]

    def set_user_password(self, identifier: str, password_hash: str) -> bool:
        """Store a new password hash for a user.

        Args:
            identifier: Account identifier.
            password_hash: Pre-hashed value from
                :func:`aria.core.store.auth.hash_password`. Plaintext is
                never accepted or stored.

        Returns:
            True if the user exists and the hash was stored, else False.
        """
        with Session(self.engine) as session:
            user = session.scalar(select(User).where(User.identifier == identifier))
            if user is None:
                return False
            user.password = password_hash
            session.commit()
            return True

    def update_user_metadata(self, identifier: str, metadata: dict[str, Any]) -> bool:
        """Replace (not merge) a user's metadata with *metadata*.

        Returns:
            True if the user exists and the metadata was replaced, else
            False.
        """
        with Session(self.engine) as session:
            user = session.scalar(select(User).where(User.identifier == identifier))
            if user is None:
                return False
            user.metadata_ = _dump(metadata)
            session.commit()
            return True

    def delete_user(self, identifier: str) -> bool:
        """Delete a user; owned conversations cascade with it.

        Returns:
            True if the user existed and was deleted, else False.
        """
        with Session(self.engine) as session:
            user = session.scalar(select(User).where(User.identifier == identifier))
            if user is None:
                return False
            session.delete(user)
            session.commit()
            return True

    # ------------------------------------------------------------------
    # Conversations
    # ------------------------------------------------------------------

    def create_conversation(
        self,
        user_id: str | None,
        *,
        title: str = "Untitled",
        metadata: dict[str, Any] | None = None,
        conversation_id: str | None = None,
    ) -> ConversationRecord:
        """Create a conversation row and return its record.

        Args:
            user_id: Owning user id, or ``None`` for an unowned thread.
            title: Thread title; defaults to ``"Untitled"``.
            metadata: JSON-serializable metadata; ``None`` stores ``{}``.
            conversation_id: Explicit row id; a fresh UUID when omitted.

        Returns:
            The created conversation as a :class:`ConversationRecord`.
        """
        now = _utcnow()
        with Session(self.engine) as session:
            conv = Conversation(
                id=conversation_id or _new_id(),
                user_id=user_id,
                title=title,
                created_at=now,
                updated_at=now,
                metadata_=_dump(metadata),
            )
            session.add(conv)
            session.commit()
            return _conversation_record(conv)

    def get_conversation(self, conversation_id: str) -> ConversationRecord | None:
        """Return the conversation with *conversation_id*, or ``None``."""
        with Session(self.engine) as session:
            conv = session.get(Conversation, conversation_id)
            return _conversation_record(conv) if conv else None

    def list_conversations(
        self, user_id: str | None = None, *, limit: int | None = None
    ) -> list[ConversationRecord]:
        """Return conversations, most recently updated first.

        Args:
            user_id: Restrict to one user's threads when not ``None``.
            limit: Maximum number of rows when not ``None``.
        """
        stmt = select(Conversation).order_by(Conversation.updated_at.desc())
        if user_id is not None:
            stmt = stmt.where(Conversation.user_id == user_id)
        if limit is not None:
            stmt = stmt.limit(limit)
        with Session(self.engine) as session:
            return [_conversation_record(c) for c in session.scalars(stmt).all()]

    def rename_conversation(self, conversation_id: str, title: str) -> bool:
        """Set a conversation's title and bump its ``updated_at``.

        Returns:
            True if the conversation existed, else False.
        """
        with Session(self.engine) as session:
            conv = session.get(Conversation, conversation_id)
            if conv is None:
                return False
            conv.title = title
            conv.updated_at = _utcnow()
            session.commit()
            return True

    def touch_conversation(self, conversation_id: str) -> None:
        """Bump a conversation's ``updated_at`` to now; no-op when absent."""
        with Session(self.engine) as session:
            conv = session.get(Conversation, conversation_id)
            if conv is not None:
                conv.updated_at = _utcnow()
                session.commit()

    def delete_conversation(self, conversation_id: str) -> bool:
        """Delete a conversation; its messages cascade with it.

        Returns:
            True if the conversation existed and was deleted, else False.
        """
        with Session(self.engine) as session:
            conv = session.get(Conversation, conversation_id)
            if conv is None:
                return False
            session.delete(conv)
            session.commit()
            return True

    # ------------------------------------------------------------------
    # Messages
    # ------------------------------------------------------------------

    def append_message(
        self,
        conversation_id: str,
        role: str,
        content: str = "",
        *,
        metadata: dict[str, Any] | None = None,
    ) -> MessageRecord:
        """Append a message to a conversation and return its record.

        Also bumps the parent conversation's ``updated_at`` to now.

        Args:
            conversation_id: Parent conversation id.
            role: Message role, e.g. ``"user"`` or ``"assistant"``.
            content: Message body; defaults to empty.
            metadata: JSON-serializable metadata; ``None`` stores ``{}``.

        Returns:
            The stored message as a :class:`MessageRecord`.

        Raises:
            KeyError: If no conversation row exists for *conversation_id*.
        """
        now = _utcnow()
        with Session(self.engine) as session:
            conv = session.get(Conversation, conversation_id)
            if conv is None:
                raise KeyError(f"Conversation {conversation_id} not found")
            msg = Message(
                id=_new_id(),
                conversation_id=conversation_id,
                role=role,
                content=content,
                created_at=now,
                metadata_=_dump(metadata),
            )
            conv.updated_at = now
            session.add(msg)
            session.commit()
            return _message_record(msg)

    def update_message(
        self,
        message_id: str,
        *,
        content: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        """Partially update a message; ``None`` arguments are unchanged.

        Args:
            message_id: Message row id.
            content: New body when not ``None``.
            metadata: Full replacement metadata when not ``None``.

        Returns:
            True if the message existed, else False.
        """
        with Session(self.engine) as session:
            msg = session.get(Message, message_id)
            if msg is None:
                return False
            if content is not None:
                msg.content = content
            if metadata is not None:
                msg.metadata_ = _dump(metadata)
            session.commit()
            return True

    def get_message(self, message_id: str) -> MessageRecord | None:
        """Return the message with *message_id*, or ``None``."""
        with Session(self.engine) as session:
            msg = session.get(Message, message_id)
            return _message_record(msg) if msg else None

    def get_messages(self, conversation_id: str) -> list[MessageRecord]:
        """Return a conversation's messages, oldest first."""
        with Session(self.engine) as session:
            stmt = (
                select(Message)
                .where(Message.conversation_id == conversation_id)
                .order_by(Message.created_at, Message.id)
            )
            return [_message_record(m) for m in session.scalars(stmt).all()]

    def delete_messages_after(self, conversation_id: str, message_id: str) -> int:
        """Delete *message_id* and every later message in the conversation.

        Used by edit-and-rerun. Returns the number of deleted messages.
        Matching uses the same ``(created_at, id)`` ordering the reads
        use, so equal timestamps (or a clock step between appends) delete
        exactly the suffix the user sees — and the conversation is marked
        updated so the thread re-sorts in listings.
        """
        with Session(self.engine) as session:
            target = session.get(Message, message_id)
            if target is None or target.conversation_id != conversation_id:
                return 0
            stmt = (
                select(Message)
                .where(Message.conversation_id == conversation_id)
                .where(
                    or_(
                        Message.created_at > target.created_at,
                        and_(
                            Message.created_at == target.created_at,
                            Message.id >= target.id,
                        ),
                    )
                )
            )
            messages = session.scalars(stmt).all()
            for msg in messages:
                session.delete(msg)
            if messages:
                conversation = session.get(Conversation, conversation_id)
                if conversation is not None:
                    conversation.updated_at = _utcnow()
            session.commit()
            return len(messages)

    # ------------------------------------------------------------------
    # Tool runs and artifacts
    # ------------------------------------------------------------------

    def add_tool_run(
        self,
        message_id: str,
        *,
        tool_id: str | None,
        name: str,
        label: str = "",
        arguments: dict[str, Any] | None = None,
        output: Any = "",
        is_error: bool = False,
    ) -> ToolRunRecord:
        """Record one tool call attached to a message.

        Args:
            message_id: Parent message row id.
            tool_id: Correlation id, or ``None`` when untracked.
            name: Tool name.
            label: Human-readable label; defaults to empty.
            arguments: JSON-serializable call arguments; ``None`` stores
                ``{}``.
            output: Tool output; non-string values are JSON-encoded.
            is_error: Whether the run failed.

        Returns:
            The stored run as a :class:`ToolRunRecord`.
        """
        with Session(self.engine) as session:
            run = ToolRun(
                id=_new_id(),
                message_id=message_id,
                tool_id=tool_id,
                name=name,
                label=label,
                arguments=_dump(arguments),
                output=_text_output(output),
                is_error=is_error,
                created_at=_utcnow(),
            )
            session.add(run)
            session.commit()
            return _tool_run_record(run)

    def get_tool_runs(self, message_id: str) -> list[ToolRunRecord]:
        """Return a message's tool runs, oldest first."""
        with Session(self.engine) as session:
            stmt = (
                select(ToolRun)
                .where(ToolRun.message_id == message_id)
                .order_by(ToolRun.created_at, ToolRun.id)
            )
            return [_tool_run_record(r) for r in session.scalars(stmt).all()]

    def add_artifact(
        self,
        message_id: str,
        *,
        kind: str,
        name: str,
        path: str | None = None,
        url: str | None = None,
        mime: str | None = None,
        size: int | None = None,
    ) -> ArtifactRecord:
        """Attach an artifact reference to a message.

        Only the artifact's metadata is stored; the file itself is neither
        written nor fetched.

        Args:
            message_id: Parent message row id.
            kind: Artifact kind, e.g. ``"file"`` or ``"citation"``.
            name: Display name.
            path: Local filesystem path, when the artifact is a file.
            url: Remote URL, when the artifact is linked rather than stored.
            mime: MIME type.
            size: Size in bytes when known.

        Returns:
            The stored artifact as an :class:`ArtifactRecord`.
        """
        with Session(self.engine) as session:
            artifact = Artifact(
                id=_new_id(),
                message_id=message_id,
                kind=kind,
                name=name,
                path=path,
                url=url,
                mime=mime,
                size=size,
                created_at=_utcnow(),
            )
            session.add(artifact)
            session.commit()
            return _artifact_record(artifact)

    def get_artifacts(self, message_id: str) -> list[ArtifactRecord]:
        """Return a message's artifacts, oldest first."""
        with Session(self.engine) as session:
            stmt = (
                select(Artifact)
                .where(Artifact.message_id == message_id)
                .order_by(Artifact.created_at, Artifact.id)
            )
            return [_artifact_record(a) for a in session.scalars(stmt).all()]

    def list_artifact_paths(self) -> set[str]:
        """Return every non-null artifact path currently referenced."""
        with Session(self.engine) as session:
            paths = session.scalars(
                select(Artifact.path).where(Artifact.path.is_not(None))
            ).all()
            return {path for path in paths if path}

    # ------------------------------------------------------------------
    # Maintenance
    # ------------------------------------------------------------------

    def delete_conversation_data(self, conversation_id: str) -> None:
        """Delete a conversation and its messages/tool runs/artifacts."""
        with Session(self.engine) as session:
            conv = session.get(Conversation, conversation_id)
            if conv is not None:
                session.delete(conv)
                session.commit()

    def dispose(self) -> None:
        """Dispose the SQLAlchemy engine and release its connections.

        The next store access creates a fresh engine against the same
        database path.
        """
        if self._engine is not None:
            self._engine.dispose()
            self._engine = None

"""Typed event stream emitted by :class:`aria.core.engine.ConversationEngine`.

Frontends (Textual TUI, plain REPL, API) consume these events and never
receive UI framework objects. Dict-bearing event fields are excluded from
hashing with ``field(hash=False)`` so the events remain hashable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ImageInput:
    """An image attached to a turn, already encoded for the vision API."""

    mime_type: str
    base64: str
    name: str


@dataclass(frozen=True)
class Artifact:
    """A file, citation, or audio artifact produced by a turn."""

    kind: str
    name: str
    path: str | None = None
    url: str | None = None
    mime: str | None = None
    size: int | None = None


@dataclass(frozen=True)
class TurnRequest:
    """Input to one conversation turn."""

    thread_id: str
    user_id: str
    text: str
    command: str | None = None
    attachment_paths: tuple[str, ...] = ()
    image_data: tuple[ImageInput, ...] = ()
    is_edit: bool = False
    edit_message_id: str | None = None
    is_first_message: bool = False


@dataclass(frozen=True)
class TurnStarted:
    thread_id: str
    user_message_id: str
    assistant_message_id: str


@dataclass(frozen=True)
class ThinkingDelta:
    text: str


@dataclass(frozen=True)
class AnswerDelta:
    text: str


@dataclass(frozen=True)
class ToolCallStarted:
    tool_id: str
    name: str
    label: str
    arguments: dict[str, Any] = field(hash=False)


@dataclass(frozen=True)
class ToolCallFinished:
    tool_id: str
    output: str | dict[str, Any] = field(hash=False)
    is_error: bool = False


@dataclass(frozen=True)
class ArtifactCreated:
    artifact: Artifact


@dataclass(frozen=True)
class Steered:
    """A user message was accepted into a running turn."""

    thread_id: str
    text: str
    message_id: str = ""


@dataclass(frozen=True)
class ThreadRenamed:
    thread_id: str
    title: str


@dataclass(frozen=True)
class TurnFinished:
    thread_id: str
    assistant_message_id: str
    answer_text: str
    tools_called: tuple[str, ...] = ()
    has_thinking: bool = False
    metadata: dict[str, Any] = field(default_factory=dict, hash=False)


@dataclass(frozen=True)
class TurnFailed:
    thread_id: str
    user_message: str
    error: str
    cancelled: bool = False


TurnEvent = (
    TurnStarted
    | ThinkingDelta
    | AnswerDelta
    | ToolCallStarted
    | ToolCallFinished
    | Steered
    | ArtifactCreated
    | ThreadRenamed
    | TurnFinished
    | TurnFailed
)

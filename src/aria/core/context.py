"""Per-turn context shared with core helpers and tool calls."""

from __future__ import annotations

from contextvars import ContextVar

#: The conversation/thread id for the turn currently being executed.
#: Read by the agent workflow to inject ``thread_id`` into worker spawns.
current_thread_id: ContextVar[str | None] = ContextVar(
    "aria_current_thread_id", default=None
)

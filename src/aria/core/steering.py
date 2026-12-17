"""Mid-turn steering inbox for a running agent turn.

A frontend can hand the user a way to send another message while the agent
is working (between tool calls). The message is queued in a
:class:`SteeringInbox` that the engine enters for the duration of the turn.
``StatefulAgentWorkflow.run_agent_step`` drains the inbox before each LLM
step and appends the new user message, so the model sees it and can change
course without cancelling the turn.

The inbox is entered through a :mod:`contextvars` variable (like the MCP
registry and turn user identity), because the workflow object is shared
across turns while the inbox belongs to exactly one turn. A module-level
registry keyed by thread id lets separate frontend/API engine instances
find the running turn's inbox with :func:`steer_turn`.
"""

from __future__ import annotations

import asyncio
from contextvars import ContextVar, Token

_current: ContextVar[SteeringInbox | None] = ContextVar(
    "aria_steering_inbox", default=None
)

# Active turn inboxes keyed by thread id. Separate API requests and
# frontends construct their own engine instances, so steering lookup must
# not live on one engine object; the thread id is the shared key.
_active: dict[str, SteeringInbox] = {}


class SteeringInbox:
    """One turn's queue of user messages sent while the turn is running."""

    def __init__(self) -> None:
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        # Every message drained into the agent, in order, so the engine can
        # mark the turn as steered and the frontend can show them.
        self.drained: list[str] = []
        # Set when the workflow has produced its final answer: further
        # messages can no longer be processed, so steer_turn must reject
        # them instead of silently queueing into a finished turn.
        self.closed: bool = False

    def push(self, text: str) -> None:
        """Queue a user message for the next agent step."""
        message = text.strip()
        if message and not self.closed:
            self._queue.put_nowait(message)

    def close(self) -> None:
        """Stop accepting messages and drain anything still queued.

        A message accepted during the final answer stream is never handed
        to the workflow, but the frontend was told it was queued — so it is
        drained here for the engine to persist as a steered user row
        instead of being silently dropped.
        """
        self.closed = True
        self.drain()

    def drain(self) -> list[str]:
        """Return and clear every queued message (non-blocking)."""
        drained: list[str] = []
        while True:
            try:
                drained.append(self._queue.get_nowait())
            except asyncio.QueueEmpty:
                break
        if drained:
            self.drained.extend(drained)
        return drained

    @property
    def pending(self) -> int:
        """Number of messages waiting to be drained."""
        return self._queue.qsize()


def current_inbox() -> SteeringInbox | None:
    """Return the inbox entered for the current turn, if any."""
    return _current.get()


def set_current_inbox(inbox: SteeringInbox | None) -> Token[SteeringInbox | None]:
    """Enter *inbox* for the current context; return the reset token."""
    return _current.set(inbox)


def reset_current_inbox(token: Token[SteeringInbox | None]) -> None:
    """Restore the inbox that was active before :func:`set_current_inbox`."""
    _current.reset(token)


def register_active_inbox(thread_id: str, inbox: SteeringInbox) -> None:
    """Make *inbox* the live steering target for *thread_id*."""
    _active[thread_id] = inbox


def unregister_active_inbox(thread_id: str, inbox: SteeringInbox) -> None:
    """Remove *inbox* if it is still the live target for *thread_id*."""
    if _active.get(thread_id) is inbox:
        del _active[thread_id]


def active_inbox(thread_id: str) -> SteeringInbox | None:
    """Return the running turn's inbox for *thread_id*, if any."""
    return _active.get(thread_id)


def steer_turn(thread_id: str, text: str) -> bool:
    """Queue *text* for the running turn on *thread_id*.

    Returns ``True`` when a turn is active and accepts the message, ``False``
    when no turn is running or it has already produced its final answer.
    """
    inbox = _active.get(thread_id)
    if inbox is None or inbox.closed or not text.strip():
        return False
    inbox.push(text)
    return True

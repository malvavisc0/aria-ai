"""Per-turn execution identity for user-scoped tool state.

Tools that persist per-agent state (memory, reasoning sessions) read the
identity of the user running the current turn from this module instead of
sharing one global agent namespace across all API users. The engine enters
the user around each turn via :func:`set_current_user`.
"""

from __future__ import annotations

from contextvars import ContextVar, Token

_current_user: ContextVar[str | None] = ContextVar("aria_current_user", default=None)

_SINGLE_USER_IDS = frozenset({"local"})
"""Frontend defaults that mean a single human on the machine.

Tool state stored under these ids keeps the unscoped namespace so a
single-user CLI/TUI session keeps seeing everything stored before
per-user scoping existed.
"""


def set_current_user(user_id: str | None) -> Token[str | None]:
    """Enter *user_id* for the current turn; return the reset token."""
    return _current_user.set(user_id)


def reset_current_user(token: Token[str | None]) -> None:
    """Restore the user that was active before :func:`set_current_user`."""
    _current_user.reset(token)


def get_current_user() -> str | None:
    """Return the user executing the current turn, or ``None`` outside one."""
    return _current_user.get()


def effective_agent_id(default: str = "aria") -> str:
    """Return *default* scoped to the current user when isolation matters.

    Outside a turn (CLI management commands) and for the single-user
    frontend defaults the unscoped id is kept; every other user gets a
    dedicated ``"{default}::{user}"`` namespace so multi-user deployments
    never share memory or reasoning sessions.
    """
    user = _current_user.get()
    if user is None or user in _SINGLE_USER_IDS:
        return default
    return f"{default}::{user}"

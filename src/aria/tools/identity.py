"""Per-turn execution identity for user-scoped tool state.

Tools that persist per-agent state (memory, reasoning sessions) read the
identity of the user running the current turn from this module instead of
sharing one global agent namespace across all API users. The engine enters
the user around each turn via :func:`set_current_user`.
"""

from __future__ import annotations

import hashlib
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


def agent_id_for(user_id: str | None, default: str = "aria") -> str:
    """Return the storage namespace for *user_id*.

    Outside a turn (``None``) and for single-user frontend defaults the
    unscoped id is kept; every other user gets ``"{default}::{user}"``.
    """
    if user_id is None or user_id in _SINGLE_USER_IDS:
        return default
    return f"{default}::{user_id}"


def effective_agent_id(default: str = "aria") -> str:
    """Return *default* scoped to the current user when isolation matters."""
    return agent_id_for(_current_user.get(), default)


def storage_key(identity: str | None) -> str:
    """Stable, non-identifying directory key for per-user artifacts."""
    return hashlib.sha256((identity or "local").encode("utf-8")).hexdigest()[:16]

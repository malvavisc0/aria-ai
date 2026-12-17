"""Process-wide browser manager registry."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from aria.tools.browser.manager import BrowserManager

_manager: Optional["BrowserManager"] = None


def get_browser_manager() -> Optional["BrowserManager"]:
    """Get the global BrowserManager instance.

    Returns None if the browser is not installed or not started.
    """
    return _manager


def set_browser_manager(manager: Optional["BrowserManager"]) -> None:
    """Set the global BrowserManager instance.

    Called from on_app_startup() and on_app_shutdown().
    """
    global _manager
    _manager = manager

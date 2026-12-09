"""Process-wide browser manager registry."""

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from aria.tools.browser.manager import BrowserManager


class _BrowserManagerHolder:
    manager: Optional["BrowserManager"] = None


_holder = _BrowserManagerHolder()


def get_browser_manager() -> Optional["BrowserManager"]:
    """Get the global BrowserManager instance.

    Returns None if Obscura is not installed or not started.
    """
    return _holder.manager


def set_browser_manager(manager: Optional["BrowserManager"]) -> None:
    """Set the global BrowserManager instance.

    Called from on_app_startup() and on_app_shutdown().
    """
    _holder.manager = manager

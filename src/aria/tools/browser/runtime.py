"""Process-wide Lightpanda manager registry."""

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from aria.tools.browser.manager import LightpandaManager


class _BrowserManagerHolder:
    manager: Optional["LightpandaManager"] = None


_holder = _BrowserManagerHolder()


def get_browser_manager() -> Optional["LightpandaManager"]:
    """Get the global LightpandaManager instance.

    Returns None if Lightpanda is not installed or not started.
    """
    return _holder.manager


def set_browser_manager(manager: Optional["LightpandaManager"]) -> None:
    """Set the global LightpandaManager instance.

    Called from on_app_startup() and on_app_shutdown().
    """
    _holder.manager = manager

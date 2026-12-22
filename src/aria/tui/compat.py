"""Compatibility shims for upstream Textual defects."""

from __future__ import annotations

from loguru import logger
from textual.geometry import Offset
from textual.screen import Screen
from textual.widget import Widget

_installed = False


def install_detached_hit_guard() -> None:
    """Ignore compositor hits on widgets detached from the DOM.

    Textualize/textual#6643: the compositor can keep returning a just-pruned
    widget for a frame. Starting a text selection on one dereferences its
    ``None`` parent and crashes ``Screen._forward_event``. Returning no hit
    lets Textual take its existing "nothing selectable here" path instead.

    Degrades to a no-op when Textual's hit-test API is missing so an
    upstream rename can never block TUI startup.
    """
    global _installed
    if _installed:
        return
    original = getattr(Screen, "get_widget_and_offset_at", None)
    if original is None:
        logger.warning(
            "Screen.get_widget_and_offset_at is missing (Textual API moved?); "
            "detached-widget hit guard not installed"
        )
        return
    _installed = True

    def get_widget_and_offset_at(
        self: Screen, x: int, y: int
    ) -> tuple[Widget | None, Offset | None]:
        widget, offset = original(self, x, y)
        if widget is not None and not widget.is_attached:
            return None, None
        return widget, offset

    Screen.get_widget_and_offset_at = get_widget_and_offset_at

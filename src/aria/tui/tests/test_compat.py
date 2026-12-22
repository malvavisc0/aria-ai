"""Regression tests for Textual compatibility shims."""

from __future__ import annotations

import pytest
from textual import events
from textual.app import App, ComposeResult
from textual.screen import Screen
from textual.widgets import Label

from aria.tui.compat import install_detached_hit_guard

install_detached_hit_guard()


class _ProbeApp(App[None]):
    def compose(self) -> ComposeResult:
        yield Label("probe", id="probe")


async def test_mouse_down_on_detached_widget_does_not_crash() -> None:
    app = _ProbeApp()
    async with app.run_test(size=(40, 10)) as pilot:
        await pilot.pause()
        label = app.query_one("#probe", Label)
        x, y = label.region.x, label.region.y
        await label.remove()

        assert label.parent is None
        stale_widget, _ = app.screen._compositor.get_widget_and_offset_at(x, y)
        assert stale_widget is label
        assert app.screen.get_widget_and_offset_at(x, y) == (None, None)

        app.screen._forward_event(
            events.MouseDown(None, x, y, 0, 0, 1, False, False, False)
        )
        await pilot.pause()
        assert app.is_running


def test_install_noop_when_textual_api_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    from aria.tui import compat

    monkeypatch.setattr(compat, "_installed", False)
    monkeypatch.delattr(Screen, "get_widget_and_offset_at")
    compat.install_detached_hit_guard()

"""Keyboard reference and live theme picker overlays."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.content import Content
from textual.screen import ModalScreen
from textual.widgets import Label, OptionList, Static
from textual.widgets.option_list import Option

from aria.tui.theme import DEFAULT_THEME, THEME_CHOICES, THEMES, resolve_theme


class ThemePicker(ModalScreen[str | None]):
    """Preview themes live; Escape restores the theme that was active."""

    BINDINGS = [Binding("escape", "cancel", "Cancel", priority=True)]

    def __init__(self, current: str) -> None:
        super().__init__()
        self._current = current
        self._restore = current

    def compose(self) -> ComposeResult:
        options = [
            Option(f"{label:<18} {description}", id=name)
            for name, label, description in THEME_CHOICES
        ]
        with Vertical(id="theme-dialog"):
            yield Label("◆  Theme", id="theme-title")
            yield Label(
                "Live preview. Enter applies. Escape cancels.",
                classes="dialog-caption",
            )
            yield OptionList(*options, id="theme-options", compact=True, markup=False)
            yield Label(
                "↑↓ Preview   Enter Apply   Esc Cancel",
                classes="dialog-keys",
            )

    def on_mount(self) -> None:
        options = self.query_one(OptionList)
        name = self._current if self._current in THEMES else DEFAULT_THEME
        options.highlighted = options.get_option_index(name)
        options.focus()

    def on_option_list_option_highlighted(
        self, event: OptionList.OptionHighlighted
    ) -> None:
        if event.option_id is not None:
            self.app.theme = resolve_theme(event.option_id)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        self.dismiss(event.option_id)

    def action_cancel(self) -> None:
        self.app.theme = self._restore
        self.dismiss(None)


class HelpScreen(ModalScreen[None]):
    """The keys that are not discoverable from the prompt alone."""

    BINDINGS = [Binding("escape", "close", "Back", priority=True)]

    SECTIONS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
        (
            "GLOBAL",
            (
                ("^K", "Command palette"),
                ("^B", "Open or close threads"),
                ("^T", "Choose a theme"),
                ("^N", "Start a new thread"),
                ("^C", "Cancel the current turn"),
                ("^Q", "Quit Aria"),
                ("? / F1", "This keyboard reference"),
            ),
        ),
        (
            "SESSION",
            (
                ("^J", "Inspect evidence"),
                ("^O", "Expand tool steps"),
                ("^W", "Show background jobs"),
                ("F2", "Open capabilities"),
                ("F3", "Manage knowledge documents"),
                ("Del Del", "Delete selected thread"),
            ),
        ),
        (
            "COMPOSER",
            (
                ("Enter", "Send"),
                ("@path", "Attach a file"),
                ("/", "Run a command"),
            ),
        ),
        (
            "READING",
            (
                ("PgUp / PgDn", "Scroll transcript"),
                ("Esc", "Close a panel"),
            ),
        ),
    )

    def compose(self) -> ComposeResult:
        with Vertical(id="help-dialog"):
            yield Label("◆  Keys", id="help-title")
            yield Label(
                "Keyboard first. Every action has a key.",
                classes="dialog-caption",
            )
            with VerticalScroll(id="help-scroll"):
                for section, rows in self.SECTIONS:
                    yield Label(section, classes="help-section")
                    for key, description in rows:
                        with Horizontal(classes="help-row"):
                            yield Label(key, classes="help-key")
                            yield Static(
                                Content(description),
                                classes="help-desc",
                                markup=False,
                            )
            yield Label("Esc  Back", classes="dialog-keys")

    def on_mount(self) -> None:
        self.query_one(VerticalScroll).focus()

    def action_close(self) -> None:
        self.dismiss()

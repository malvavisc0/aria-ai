"""The notebook's read-only Capabilities inspector."""

from __future__ import annotations

from typing import TYPE_CHECKING

from textual import events, on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.content import Content
from textual.screen import ModalScreen
from textual.widgets import Button, Label, Static

from aria.core.capabilities import snapshot_capabilities

if TYPE_CHECKING:
    from aria.core.engine import ConversationEngine


class CapabilitiesScreen(ModalScreen[None]):
    """Show the runtime inventory without invoking tools or services."""

    BINDINGS = [Binding("escape", "close", "Back", priority=True)]

    def __init__(self, engine: ConversationEngine) -> None:
        super().__init__()
        self._engine = engine

    def compose(self) -> ComposeResult:
        with Vertical(id="capabilities-dialog"):
            with Horizontal(id="capabilities-heading"):
                yield Label("◆  Capabilities", id="capabilities-title")
                yield Button(
                    "Esc  Back", id="close-capabilities", classes="quiet-button"
                )
            yield Label("Session snapshot  ·  ↑↓ Scroll", id="capabilities-caption")
            yield VerticalScroll(
                Label("Reading session state...", classes="capability-detail"),
                id="capabilities-list",
            )

    def on_mount(self) -> None:
        self.query_one(VerticalScroll).focus()
        self.run_worker(self._load())

    def on_resize(self, event: events.Resize) -> None:
        self.set_class(event.size.width < 74, "-narrow")

    async def _load(self) -> None:
        groups = await snapshot_capabilities(self._engine)
        rows = []
        for group, items in groups.items():
            rows.append(Label(group.upper(), classes="capability-section"))
            for item in items:
                heading = Horizontal(
                    Label(
                        item.name, classes="capability-name", markup=False
                    ).with_tooltip(Content(item.name)),
                    Label(
                        item.status,
                        classes=f"capability-state -{item.status.name.lower()}",
                    ),
                    classes="capability-heading",
                )
                rows.append(
                    Horizontal(
                        heading,
                        Static(item.detail, markup=False, classes="capability-detail"),
                        classes="capability-row",
                    )
                )
        listing = self.query_one(VerticalScroll)
        await listing.remove_children()
        await listing.mount(*rows)

    @on(Button.Pressed, "#close-capabilities")
    def action_close(self) -> None:
        self.dismiss()

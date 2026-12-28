"""The notebook's read-only Capabilities inspector."""

from __future__ import annotations

from typing import TYPE_CHECKING

from loguru import logger
from textual import events, on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.content import Content
from textual.screen import ModalScreen
from textual.widgets import Button, Label, Static

from aria import __version__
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
            yield Label(
                f"Aria v{__version__}  ·  ↑↓ Scroll",
                id="capabilities-caption",
                markup=False,
            )
            yield VerticalScroll(
                Label("Reading session state...", classes="capability-detail"),
                id="capabilities-list",
            )

    def on_mount(self) -> None:
        self.set_class(self.size.width < 74, "-narrow")
        self.query_one(VerticalScroll).focus()
        self.run_worker(self._load(), group="capabilities", exclusive=True)

    def on_resize(self, event: events.Resize) -> None:
        self.set_class(event.size.width < 74, "-narrow")

    async def _load(self) -> None:
        listing = self.query_one(VerticalScroll)
        try:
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
                            Static(
                                item.detail,
                                markup=False,
                                classes="capability-detail",
                            ),
                            classes="capability-row",
                        )
                    )
            item_count = sum(len(items) for items in groups.values())
            per_item = 2 if self.size.width < 74 else 1
            desired = 6 + len(groups) + item_count * per_item
            max_height = max(8, int(self.app.size.height * 0.90))
            self.query_one("#capabilities-dialog").styles.height = min(
                desired, max_height
            )
            await listing.remove_children()
            await listing.mount(*rows)
        except Exception:
            logger.opt(exception=True).warning("capabilities load failed")
            try:
                await listing.remove_children()
                await listing.mount(
                    Label(
                        "Could not read capabilities. Close this panel and try again.",
                        classes="capability-detail",
                    )
                )
            except Exception:
                logger.opt(exception=True).warning("capabilities error render failed")

    @on(Button.Pressed, "#close-capabilities")
    def action_close(self) -> None:
        self.dismiss()

"""Memory browser overlay for the TUI.

Reuses the knowledge modal's CSS ids (only one modal is mounted at a
time) so the two management screens stay visually consistent.
"""

from __future__ import annotations

import asyncio
from typing import Any

from loguru import logger
from textual import events
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.content import Content
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, OptionList
from textual.widgets.option_list import Option

from aria.tools.identity import agent_id_for
from aria.tools.memory.database import get_database


class MemoryScreen(ModalScreen[None]):
    """List, search, and delete the facts Aria remembers about a user."""

    BINDINGS = [
        Binding("escape", "close", "Back", priority=True),
        Binding("slash", "focus_search", "Search", priority=True),
    ]

    def __init__(self, user_id: str) -> None:
        super().__init__()
        self._user_id = user_id
        self._entries: list[dict[str, Any]] = []
        self._pending_delete: str | None = None
        self._query = ""
        self._busy = False

    def on_resize(self, event: events.Resize) -> None:
        self.set_class(event.size.width < 68, "-compact")

    def compose(self) -> ComposeResult:
        with Vertical(id="knowledge-dialog"):
            yield Label(
                Content.assemble(("◆  ", "$primary"), ("Memory", "$foreground")),
                id="knowledge-title",
                markup=False,
            )
            with VerticalScroll(id="knowledge-scroll"):
                yield Label("", id="knowledge-summary", markup=False)
                yield Label("", id="knowledge-summary-context", markup=False)
                yield Label("", id="knowledge-status", markup=False)
                yield OptionList(id="knowledge-list", markup=False)
                with Vertical(id="knowledge-empty"):
                    yield Label(
                        "No memories yet", id="knowledge-empty-title", markup=False
                    )
                    yield Label(
                        "Durable preferences and project facts appear here.",
                        id="knowledge-empty-hint",
                        markup=False,
                    )
            with Horizontal(id="knowledge-path-row"):
                yield Label("›", id="knowledge-prompt")
                yield Input(placeholder=" Search memory…", id="knowledge-path")
            with Horizontal(id="knowledge-actions"):
                yield Button("Delete", id="knowledge-remove")
                yield Button("Refresh", id="knowledge-reindex")
            yield Label(
                "Enter  Search     /  Find     Tab  Buttons     Esc  Back",
                id="knowledge-keys",
                markup=False,
            )

    def on_mount(self) -> None:
        self.query_one("#knowledge-path", Input).value = ""
        self.run_worker(self._load(""), group="memory", exclusive=True)

    def _set_status(self, text: str, *, error: bool = False) -> None:
        status = self.query_one("#knowledge-status", Label)
        status.display = True
        status.update(text)
        status.set_class(error, "-error")

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        for button in self.query(Button):
            button.disabled = busy
        self.query_one("#knowledge-path", Input).disabled = busy

    async def _load(self, query: str) -> None:
        self._query = query
        agent_id = agent_id_for(self._user_id)

        def _read() -> list[dict[str, Any]]:
            db = get_database()
            if query.strip():
                return db.search(agent_id, query.strip(), 100)
            return db.list_entries(agent_id, max_results=100)

        try:
            entries = await asyncio.to_thread(_read)
        except Exception as exc:
            logger.opt(exception=True).warning("memory list failed")
            if self.is_attached:
                self._set_status(f"Could not read memory: {exc}", error=True)
            return
        if not self.is_attached:
            return
        self._entries = entries
        auto = sum("auto" in entry.get("tags", []) for entry in entries)
        label = "entries" if len(entries) != 1 else "entry"
        self.query_one("#knowledge-summary", Label).update(
            f"{len(entries)} {label}  ·  {auto} auto  ·  {len(entries) - auto} manual"
        )
        scope = "single-user" if agent_id == "aria" else agent_id
        self.query_one("#knowledge-summary-context", Label).update(
            f"Scope {scope}  ·  stored in tools.db"
        )
        options = [
            Option(
                f"{entry['key']}  —  {entry['value'][:90]}"
                + (f"  [{', '.join(entry['tags'])}]" if entry.get("tags") else ""),
                id=f"memory-{index}",
            )
            for index, entry in enumerate(entries)
        ]
        option_list = self.query_one("#knowledge-list", OptionList)
        option_list.clear_options()
        option_list.add_options(options)
        empty = self.query_one("#knowledge-empty", Vertical)
        option_list.display = bool(options)
        empty.display = not options
        if options:
            option_list.highlighted = 0
            option_list.focus()
        else:
            self.query_one("#knowledge-path", Input).focus()
        self._pending_delete = None
        # Only a fruitless search is an error state; a successful search
        # (or any listing) is a normal, non-error status.
        no_match = bool(query) and not entries
        self._set_status("No entries match." if no_match else "", error=no_match)

    def _selected(self) -> dict[str, Any] | None:
        option_list = self.query_one("#knowledge-list", OptionList)
        index = option_list.highlighted
        if index is None or not (0 <= index < len(self._entries)):
            return None
        return self._entries[index]

    def _delete_current(self) -> None:
        entry = self._selected()
        if entry is None:
            self._set_status("Select an entry to delete.", error=True)
            return
        entry_id = entry["id"]
        if self._pending_delete != entry_id:
            self._pending_delete = entry_id
            self._set_status(f"Press Delete again to remove {entry['key']}", error=True)
            return
        self._pending_delete = None
        self.run_worker(self._delete(entry_id), group="memory-action", exclusive=True)

    async def _delete(self, entry_id: str) -> None:
        if self._busy:
            return
        self._set_busy(True)
        self._set_status("Deleting…")
        try:
            agent_id = agent_id_for(self._user_id)
            ok = await asyncio.to_thread(get_database().delete, entry_id, agent_id)
            await self._load(self._query)
            if not ok:
                self._set_status("Entry not found.", error=True)
            else:
                self._set_status("Deleted.")
        except Exception as exc:
            logger.opt(exception=True).warning("memory delete failed")
            self._set_status(f"Delete failed: {exc}", error=True)
        finally:
            if self.is_attached:
                self._set_busy(False)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "knowledge-path":
            if self._busy:
                return
            self._set_busy(True)
            self.run_worker(self._search(event.value), group="memory", exclusive=True)

    async def _search(self, query: str) -> None:
        try:
            await self._load(query)
        finally:
            if self.is_attached:
                self._set_busy(False)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "knowledge-remove":
            self._delete_current()
        elif event.button.id == "knowledge-reindex":
            if self._busy:
                return
            self._set_busy(True)
            self.run_worker(self._search(self._query), group="memory", exclusive=True)

    def action_focus_search(self) -> None:
        self.query_one("#knowledge-path", Input).focus()

    def action_close(self) -> None:
        if self._busy:
            self._set_status("A memory operation is still running.")
            return
        self.dismiss()

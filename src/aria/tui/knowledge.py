"""Knowledge hub management overlay for the TUI."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path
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

from aria.config.api import KnowledgeHub
from aria.scripts.docling import is_installed
from aria.server.knowledge_hub import (
    add_document,
    list_documents,
    reindex_knowledge,
    remove_document,
)

_MARKS = {"indexed": "*", "skipped": "!", "pending": "·"}


class KnowledgeScreen(ModalScreen[None]):
    """List, add, remove, and reindex knowledge-hub documents."""

    BINDINGS = [Binding("escape", "close", "Back", priority=True)]

    def __init__(self) -> None:
        super().__init__()
        self._paths: list[str] = []
        self._pending_remove: str | None = None
        self._busy = False

    def on_resize(self, event: events.Resize) -> None:
        self.set_class(event.size.width < 68, "-compact")

    def compose(self) -> ComposeResult:
        with Vertical(id="knowledge-dialog"):
            yield Label(
                Content.assemble(("◆  ", "$primary"), ("Knowledge", "$foreground")),
                id="knowledge-title",
            )
            with VerticalScroll(id="knowledge-scroll"):
                yield Label("", id="knowledge-summary")
                yield Label("", id="knowledge-summary-context")
                yield Label(
                    "Select a file or add one below.",
                    id="knowledge-status",
                )
                yield OptionList(id="knowledge-list", markup=False)
                with Vertical(id="knowledge-empty"):
                    yield Label("No documents indexed", id="knowledge-empty-title")
                    yield Label(
                        "Add a PDF, text, or Office file.",
                        id="knowledge-empty-hint",
                    )
            with Horizontal(id="knowledge-path-row"):
                yield Label("›", id="knowledge-prompt")
                yield Input(
                    placeholder=" Add a file path…",
                    id="knowledge-path",
                )
            with Horizontal(id="knowledge-actions"):
                yield Button("Add", id="knowledge-add")
                yield Button("Remove", id="knowledge-remove")
                yield Button("Reindex", id="knowledge-reindex")
                yield Button(
                    "Rebuild", id="knowledge-force", tooltip="Re-embed every file"
                )
            yield Label(
                "Enter  Add     Tab  Buttons     Esc  Back",
                id="knowledge-keys",
            )

    def on_mount(self) -> None:
        self.run_worker(self._refresh(), group="knowledge", exclusive=True)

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

    async def _refresh(self) -> None:
        try:
            docs = await list_documents()
        except Exception as exc:
            logger.opt(exception=True).warning("knowledge list failed")
            if self.is_attached:
                self._set_status(f"Could not read knowledge: {exc}", error=True)
            return
        if not self.is_attached:
            return
        self._paths = [str(doc["path"]) for doc in docs]
        indexed = sum(doc["state"] == "indexed" for doc in docs)
        skipped = sum(doc["state"] == "skipped" for doc in docs)
        count = len(docs)
        noun = "doc" if count == 1 else "docs"
        self.query_one("#knowledge-summary", Label).update(
            f"{count} {noun}  ·  {indexed} indexed  ·  {skipped} skipped"
        )
        enabled = "enabled" if KnowledgeHub.enabled else "disabled"
        # is_installed() stats the filesystem (package glob + paths): keep
        # the sync probe off the event loop (§6).
        docling_ready = await asyncio.to_thread(is_installed)
        self.query_one("#knowledge-summary-context", Label).update(
            f"Docling {'ready' if docling_ready else 'missing'}  ·  "
            f"{enabled}  ·  {KnowledgeHub.dir}"
        )

        options = [
            Option(
                f"{_MARKS.get(str(doc['state']), '·')} "
                f"{doc['path']}  ({doc['state']}"
                + (f": {doc['reason']}" if doc.get("reason") else "")
                + ")",
                id=f"doc-{index}",
            )
            for index, doc in enumerate(docs)
        ]
        option_list = self.query_one("#knowledge-list", OptionList)
        option_list.clear_options()
        option_list.add_options(options)
        empty = self.query_one("#knowledge-empty", Vertical)
        option_list.display = bool(options)
        empty.display = not options
        if not self._busy:
            self.query_one("#knowledge-status", Label).display = bool(options)
        self.query_one("#knowledge-scroll", VerticalScroll).set_class(
            not options, "-empty"
        )
        if options:
            option_list.highlighted = 0
            option_list.focus()
        else:
            self.query_one("#knowledge-path", Input).focus()

    def _start(
        self, action: Callable[[], Awaitable[dict[str, Any]]], message: str
    ) -> None:
        """Run *action* in a worker; ignored while another action is running.

        Takes a factory rather than a ready coroutine: a refused action must
        not create (and then drop un-awaited) a coroutine object.
        """
        if self._busy:
            return
        self._set_busy(True)
        self._set_status(message)
        self.run_worker(
            self._run(action),
            group="knowledge-action",
            exclusive=True,
        )

    async def _run(self, action: Callable[[], Awaitable[dict[str, Any]]]) -> None:
        try:
            result = await action()
            error = result.get("error")
            if not error and isinstance(result.get("reindex"), dict):
                # add/remove wrap the indexer's result: the nested payload
                # carries the real failure ("infra not ready", 0 chunks) and
                # must be treated like any other error, not as clean success.
                error = result["reindex"].get("error")
            if error:
                self._set_status(str(error), error=True)
            else:
                reindex = result.get("reindex")
                payload = reindex if isinstance(reindex, dict) else result
                chunks = payload.get("indexed")
                if result.get("removed"):
                    self._set_status(f"Removed {result['removed']}")
                elif isinstance(chunks, int):
                    self._set_status(f"Done · {chunks} chunks indexed")
                else:
                    self._set_status("Done")
            if not error and self.is_attached:
                self.query_one("#knowledge-path", Input).value = ""
                await self._refresh()
        except Exception as exc:
            logger.opt(exception=True).warning("knowledge operation failed")
            self._set_status(f"Knowledge operation failed: {exc}", error=True)
        finally:
            if self.is_attached:
                self._set_busy(False)

    def _selected(self) -> str | None:
        option_list = self.query_one("#knowledge-list", OptionList)
        index = option_list.highlighted
        if index is None or not (0 <= index < len(self._paths)):
            return None
        return self._paths[index]

    def _add_current(self) -> None:
        value = self.query_one("#knowledge-path", Input).value.strip()
        if not value:
            self._set_status("Enter a file path first.", error=True)
            self.query_one("#knowledge-path", Input).focus()
            return
        self._pending_remove = None
        self._start(lambda: add_document(value), f"Adding {Path(value).name}…")

    def _remove_current(self) -> None:
        path = self._selected()
        if path is None:
            self._set_status("Select a file to remove.", error=True)
            return
        if self._pending_remove != path:
            self._pending_remove = path
            self._set_status(f"Press Remove again to delete {path}", error=True)
            return
        self._pending_remove = None
        self._start(lambda: remove_document(path), f"Removing {path}…")

    def _reindex(self, force: bool) -> None:
        self._pending_remove = None
        label = "Force reindexing…" if force else "Indexing changed files…"
        self._start(lambda: reindex_knowledge(force=force), label)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "knowledge-path":
            self._add_current()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "knowledge-add":
            self._add_current()
        elif event.button.id == "knowledge-remove":
            self._remove_current()
        elif event.button.id == "knowledge-reindex":
            self._reindex(False)
        elif event.button.id == "knowledge-force":
            self._reindex(True)

    def action_close(self) -> None:
        if self._busy:
            self._set_status("Indexing is still running; wait for it to finish.")
            return
        self.dismiss()

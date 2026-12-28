"""Assistant turns, numbered citations, and the evidence inspector."""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import sys
from pathlib import Path
from time import monotonic
from urllib.parse import urlsplit

from loguru import logger
from markdown_it import MarkdownIt
from markdown_it.rules_core import StateCore
from markdown_it.token import Token
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.content import Content
from textual.screen import ModalScreen
from textual.timer import Timer
from textual.widget import Widget
from textual.widgets import Button, Collapsible, Label, Markdown, OptionList, Static

# Private API: textual 8.x exports no MarkdownTable/MarkdownTableContent
# publicly; the >=8.2.8,<9 pin makes upgrades deliberate.
from textual.widgets._markdown import MarkdownTable, MarkdownTableContent
from textual.widgets.markdown import MarkdownBlock
from textual.widgets.option_list import Option

from aria.core.events import Artifact
from aria.core.render import sources_footer
from aria.core.store.store import ArtifactRecord

type Evidence = Artifact | ArtifactRecord

# Keep a value and its unit on the same line; keep numeric table columns aligned.
_UNITS = re.compile(
    r"(\d[\d.,–—-]*)\s+"
    r"(Wh/kg|kWh|MWh|GWh|Wh|kg|kW|MW|GW|mm|cm|km|GB|TB|MB|ms|min|°C|°F|%)"
    r"(?![A-Za-z])"
)
_NUMERIC = re.compile(r"^\s*(?:[A-Z]{3}\s*)?[<>≈~±+\-–—$€£]?\s*\d")
_TABLE_SEPARATOR = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$")


def _numeric_columns(rows: list[list[Content]]) -> list[bool]:
    """Right-align columns whose every non-empty data cell starts with a number."""
    width = max((len(row) for row in rows), default=0)
    aligned: list[bool] = []
    for index in range(width):
        values = [
            row[index].plain.strip()
            for row in rows
            if index < len(row) and row[index].plain.strip()
        ]
        aligned.append(bool(values) and all(_NUMERIC.match(value) for value in values))
    return aligned


class _MarkdownStream:
    """Line filter that holds an open table until the whole block arrives.

    A Textual ``MarkdownTable`` re-sizes and re-aligns every cell on each
    append, so streaming one row per token freezes the UI for hundreds of
    milliseconds per row. This filter passes prose through immediately while
    buffering a table, then releases it in one append when the block ends.
    Fenced code blocks are passed through untouched.
    """

    def __init__(self) -> None:
        self._line = ""
        self._held = ""
        self._table: list[str] = []
        self._fence: str | None = None

    @property
    def in_table(self) -> bool:
        return bool(self._table)

    def feed(self, text: str) -> str:
        """Consume *text* and return markdown safe to render now."""
        data = self._line + text
        lines = data.splitlines(keepends=True)
        out: list[str] = []
        tail: str | None = None
        if lines and not lines[-1].endswith(("\n", "\r")):
            tail = lines.pop()
        self._line = ""
        for line in lines:
            out.extend(self._consume(line))
        if tail is not None:
            # Decide after the complete lines are consumed: the last of them
            # may have opened a hold (a pipe header, table, or fence) that the
            # partial tail must not overtake. A tail that is (the start of) a
            # fence token must be held too: emitting it without consuming it
            # would render an opener the filter never records, so the closer
            # would look like an opener and hold everything after it.
            stripped_tail = tail.lstrip()
            could_be_fence = (
                stripped_tail.startswith(("```", "~~~"))
                or bool(stripped_tail)
                and set(stripped_tail) <= {"`", "~"}
            )
            if (
                self._held
                or self._table
                or self._fence is not None
                or "|" in tail
                or could_be_fence
            ):
                self._line = tail
            else:
                # Ordinary prose should appear immediately, not wait for a
                # line break from a slow model.
                out.append(tail)
        return "".join(out)

    def flush(self) -> str:
        """Release held lines and any still-open table at end of turn."""
        out: list[str] = []
        if self._held:
            out.append(self._held)
            self._held = ""
        if self._line:
            if self._table:
                self._table.append(self._line)
            else:
                out.append(self._line)
            self._line = ""
        if self._table:
            out.append("".join(self._table))
            self._table.clear()
        # An unterminated fence at end of turn must not leak into the next
        # feed: every following line would be swallowed as code.
        self._fence = None
        return "".join(out)

    def _consume(self, line: str) -> list[str]:
        stripped = line.lstrip()
        if self._fence is not None:
            if stripped.startswith(self._fence):
                self._fence = None
            return [line]
        if stripped.startswith(("```", "~~~")):
            self._fence = stripped[:3]
            if self._held:
                held, self._held = self._held, ""
                return [held, line]
            return [line]
        if self._table:
            if stripped and "|" in line:
                self._table.append(line)
                return []
            table = "".join(self._table)
            self._table.clear()
            return [table, *self._consume(line)]
        if self._held:
            if _TABLE_SEPARATOR.match(line):
                self._table = [self._held, line]
                self._held = ""
                return []
            held, self._held = self._held, ""
            return [held, *self._consume(line)]
        if "|" in line:
            # Might be a table header; wait one line for the separator.
            self._held = line
            return []
        return [line]


_PREVIEW_SUFFIXES = {
    ".csv",
    ".gif",
    ".jpeg",
    ".jpg",
    ".json",
    ".md",
    ".mp3",
    ".mp4",
    ".pdf",
    ".png",
    ".txt",
    ".wav",
    ".webp",
}


class NotebookTableContent(MarkdownTableContent):
    """Table content that right-aligns numeric columns.

    Composition and row updates stay in Textual's implementation; alignment is
    applied as a post-pass so upgrades to the private table code keep working.
    """

    def __init__(
        self,
        headers: list[Content],
        rows: list[list[Content]],
        alignments: list[bool],
    ) -> None:
        super().__init__(headers, rows)
        self.alignments = alignments

    def _align(self, cell: Widget, index: int) -> None:
        right = index < len(self.alignments) and self.alignments[index]
        cell.styles.text_align = "right" if right else "left"

    def _apply_alignments(self) -> None:
        self.alignments = _numeric_columns(self.rows)
        for index, header in enumerate(self.query(".header")):
            self._align(header, index)
        for row_index in range(1, self.last_row + 1):
            for index, cell in enumerate(self.query(f".cell.row{row_index}")):
                self._align(cell, index)

    def on_mount(self) -> None:
        super().on_mount()
        self._apply_alignments()

    def _update_content(
        self, headers: list[Content], rows: list[list[Content]]
    ) -> None:
        super()._update_content(headers, rows)
        self.rows = rows.copy()
        self._apply_alignments()

    async def _update_rows(self, updated_rows: list[list[Content]]) -> None:
        if not updated_rows:
            return
        previous_last = self.last_row
        await super()._update_rows(updated_rows)
        self.rows = self.rows[: max(0, previous_last - 1)] + updated_rows
        self._apply_alignments()


class NotebookTable(MarkdownTable):
    """Keep short cells intact and give prose columns room to wrap."""

    BINDINGS = [
        Binding("left", "scroll_left", show=False),
        Binding("right", "scroll_right", show=False),
    ]

    def allow_focus(self) -> bool:
        return self.max_scroll_x > 0

    def compose(self) -> ComposeResult:
        self._headers, self._rows = self._get_headers_and_rows()
        grid = NotebookTableContent(
            self._headers, self._rows, _numeric_columns(self._rows)
        )
        self._size_columns(grid)
        yield grid

    def _size_columns(self, grid: MarkdownTableContent) -> None:
        widths = [header.cell_length for header in self._headers]
        for row in self._rows:
            for index, cell in enumerate(row[: len(widths)]):
                widths[index] = max(widths[index], cell.cell_length)

        columns: list[str] = []
        min_width = len(widths) + 1  # Inner dividers and two outer keylines.
        for header, width in zip(self._headers, widths, strict=True):
            if width <= 16:
                padded = max(4, width) + 2
                columns.append(str(padded))
                min_width += padded
            else:
                columns.append("1fr")
                min_width += min(16, max(8, header.cell_length)) + 2

        grid.styles.grid_columns = " ".join(columns)
        grid.styles.min_width = min_width
        grid.styles.width = "1fr" if "1fr" in columns else min_width

    async def _update_from_block(self, block: MarkdownBlock) -> None:
        await super()._update_from_block(block)
        if isinstance(block, NotebookTable) and self.is_attached:
            self._size_columns(self.query_one(MarkdownTableContent))


class NotebookMarkdown(Markdown):
    BLOCKS = {**Markdown.BLOCKS, "table_open": NotebookTable}


class UserPrompt(Horizontal):
    """A right-aligned user turn; position and timestamp identify the speaker."""

    def __init__(self, text: str, timestamp: str) -> None:
        self._text = text
        self._timestamp = timestamp
        super().__init__(classes="user-row")

    def compose(self) -> ComposeResult:
        with Horizontal(classes="user-message"):
            yield Static("", classes="user-rail")
            with Vertical(classes="user-content"):
                yield Label(
                    self._timestamp,
                    classes="timestamp user-time",
                    markup=False,
                )
                yield Static(self._text, classes="prompt-text", markup=False)


class TurnAnswer(Vertical):
    """A streamed answer with its activity disclosure below it."""

    _FLUSH_INTERVAL = 0.08
    _LONG_FLUSH_INTERVAL = 0.14
    _LONG_ANSWER_CHARS = 4_000

    def __init__(self, heading: Horizontal, *, live: bool = False) -> None:
        super().__init__(classes="message answer-message")
        self._heading = heading
        self._started_at = monotonic() if live else None
        self._steps = Vertical(classes="activity-steps")
        self._pending: dict[str, tuple[Static, str]] = {}
        self._failed_steps = 0
        self._thought = False
        self.finished = False
        self.started_writing = False
        self.artifacts: list[Evidence] = []
        self.activity = Collapsible(
            self._steps,
            collapsed=not live,
            collapsed_symbol="▸",
            expanded_symbol="▾",
            classes="activity",
        )
        self.activity.display = False
        self.answer = NotebookMarkdown(parser_factory=self._parser, open_links=False)
        self._stream = _MarkdownStream()
        self._stream_pending: list[str] = []
        self._flush_timer: Timer | None = None
        self._flush_lock = asyncio.Lock()
        self._evidence = Button(classes="quiet-button evidence-button")
        self._evidence.display = False

    def compose(self) -> ComposeResult:
        yield self._heading
        yield self.answer
        yield self.activity
        yield self._evidence

    @property
    def streaming_table(self) -> bool:
        """True while an unfinished markdown table is being buffered."""
        return self._stream.in_table

    def buffer(self, text: str) -> None:
        """Queue streamed text; tables are held until their block is complete."""
        safe = self._stream.feed(text)
        if safe:
            self._stream_pending.append(safe)
        if self._flush_timer is None:
            pending_chars = len(self.answer.source) + sum(
                len(chunk) for chunk in self._stream_pending
            )
            interval = (
                self._LONG_FLUSH_INTERVAL
                if pending_chars > self._LONG_ANSWER_CHARS
                else self._FLUSH_INTERVAL
            )
            self._flush_timer = self.set_timer(interval, self._flush_on_timer)

    async def _flush_on_timer(self) -> None:
        self._flush_timer = None
        await self.flush()

    async def flush(self) -> None:
        """Append buffered markdown in one batch."""
        if self._flush_timer is not None:
            self._flush_timer.stop()
            self._flush_timer = None
        if not self._stream_pending:
            return
        text = "".join(self._stream_pending)
        self._stream_pending.clear()
        async with self._flush_lock:
            await self.answer.append(text)

    async def flush_all(self) -> None:
        """Flush pending text and release any still-open table block."""
        await self.flush()
        tail = self._stream.flush()
        if tail:
            async with self._flush_lock:
                await self.answer.append(tail)

    def on_unmount(self) -> None:
        if self._flush_timer is not None:
            self._flush_timer.stop()
            self._flush_timer = None

    async def think(self) -> bool:
        """Reveal the activity area with a reasoning marker, at most once.

        Only the first ``ThinkingDelta`` of a turn opens it; later calls are
        no-ops so streaming does not spam duplicate rows. Returns True when
        this call actually opened the thinking state.
        """
        if self._thought:
            return False
        self._thought = True
        await self._steps.mount(Static("·  Reasoning", classes="activity-step"))
        self._show_activity()
        return True

    async def start_step(self, tool_id: str, label: str) -> None:
        row = Static(f"◌  {label}", classes="activity-step -running", markup=False)
        await self._steps.mount(row)
        self._pending[tool_id] = (row, label)
        self._show_activity()

    async def finish_step(self, tool_id: str, fallback: str, *, error: bool) -> None:
        """Resolve a running step row, or append a standalone one.

        Args:
            tool_id: Key from the matching ``start_step``. Unknown ids (for
                example steps restored from history without a stored tool id)
                get a fresh row labelled ``fallback`` instead.
            fallback: Label to show when no running row matches.
            error: Mark the row failed and count it in the summary.
        """
        step = self._pending.pop(tool_id, None)
        mark = "✗" if error else "✓"
        if step is None:
            row = Static(f"{mark}  {fallback}", classes="activity-step", markup=False)
            await self._steps.mount(row)
        else:
            row, label = step
            row.update(f"{mark}  {label}")
            row.remove_class("-running")
        row.set_class(error, "-error")
        self._failed_steps += int(error)
        self._show_activity()

    def _show_activity(self) -> None:
        if not self.activity.display:
            self.activity.display = True
        if not self.finished:
            self.activity.title = self._live_title()

    def _live_title(self) -> str:
        count = len(self._steps.children) - int(self._thought)
        if count <= 0:
            return "Working"
        return f"Working · {count} {'step' if count == 1 else 'steps'}"

    def _end_activity(self, *, interrupted: bool) -> None:
        self.finished = True
        for row, label in self._pending.values():
            row.update(f"·  {label} ({'stopped' if interrupted else 'no result'})")
            row.remove_class("-running")
        self._pending.clear()
        count = len(self._steps.children) - int(self._thought)
        if count == 0:
            self.activity.display = False
            return
        parts = [f"{count} {'step' if count == 1 else 'steps'}"]
        if self._failed_steps:
            parts.append(f"{self._failed_steps} failed")
        if self._started_at is not None:
            elapsed = monotonic() - self._started_at
            parts.append(f"{elapsed:.1f}s" if elapsed < 10 else f"{elapsed:.0f}s")
        self.activity.title = " · ".join(parts)

    def toggle_activity(self) -> None:
        self.query_ancestor(VerticalScroll).release_anchor()
        self.activity.collapsed = not self.activity.collapsed
        if not self.activity.collapsed:
            self.activity.scroll_visible(top=True, animate=False)

    @property
    def sources(self) -> list[Evidence]:
        return [item for item in self.artifacts if item.kind == "citation"]

    async def finish_answer(self, text: str, *, interrupted: bool = False) -> None:
        """Render the final answer text and settle the activity area.

        Strips the numbered sources footer from ``text`` (citations surface
        as the evidence button instead), shows that button when the turn
        produced any artifacts, and retitles the activity summary while
        leaving its expanded state untouched.

        Args:
            text: Final answer, sources footer still attached.
            interrupted: Relabel still-running steps as stopped rather than
                finished, for cancelled or failed turns.
        """
        self._end_activity(interrupted=interrupted)
        await self.flush_all()
        sources = self.sources
        if sources:
            text = text.removesuffix(sources_footer([item.name for item in sources]))
        # The streamed source is already rendered; only re-parse when the
        # final text actually differs (footer stripped or citations added).
        if sources or text != self.answer.source:
            await self.answer.update(text)
        if self.artifacts:
            files = [item.name for item in self.artifacts if item.kind != "citation"]
            parts = []
            if sources:
                parts.append(
                    f"{len(sources)} {'source' if len(sources) == 1 else 'sources'}"
                )
            if files:
                parts.append(files[0] if len(files) == 1 else f"{len(files)} artifacts")
            label = " · ".join(parts)
            self._evidence.label = Content(f"◆  Evidence · {label}  ›")
            self._evidence.tooltip = "Inspect sources and artifacts · Ctrl+J"
            self._evidence.display = True

    def _parser(self) -> MarkdownIt:
        parser = MarkdownIt("gfm-like", {"html": False})

        def keep_post_emphasis_space(state: StateCore) -> None:
            after = {"strong_close", "em_close", "s_close"}
            for block in state.tokens:
                if not block.children:
                    continue
                previous = ""
                for token in block.children:
                    if token.type == "text":
                        token.content = _UNITS.sub(
                            lambda match: f"{match.group(1)}\u00a0{match.group(2)}",
                            token.content,
                        )
                        if previous in after and token.content.startswith(" "):
                            # Textual trims a leading space at a style boundary.
                            # A zero-width non-joiner makes the run start with a
                            # non-space so the gap survives Content assembly.
                            token.content = "\u200c" + token.content
                    previous = token.type

        parser.core.ruler.after(
            "text_join", "aria_emphasis_spaces", keep_post_emphasis_space
        )

        numbers = {
            parser.normalizeLink(item.url): index
            for index, item in enumerate(self.sources, 1)
            if item.url
        }
        if not numbers:
            return parser

        def number_links(state: StateCore) -> None:
            # Use parsed links so references inside code stay literal and link labels survive.
            for block in state.tokens:
                if not block.children:
                    continue
                children: list[Token] = []
                number = None
                automatic = False
                for token in block.children:
                    if token.type == "link_open":
                        href = token.attrGet("href")
                        number = numbers.get(href) if isinstance(href, str) else None
                        automatic = number is not None and token.info == "auto"
                        if number is not None:
                            token.attrSet("href", f"aria-citation:{number}")
                    elif token.type == "link_close" and number is not None:
                        children.append(
                            Token(
                                "text",
                                "",
                                0,
                                content=f"{'' if automatic else chr(0xA0)}[{number}]",
                            )
                        )
                        number = None
                        automatic = False
                    elif automatic:
                        continue
                    children.append(token)
                block.children = children

        parser.core.ruler.after("text_join", "aria_citations", number_links)
        return parser


class EvidenceScreen(ModalScreen[None]):
    """Inspect a single answer's sources and files without leaving the thread."""

    BINDINGS = [
        Binding("escape,ctrl+j", "close", "Close", priority=True),
        Binding("o", "open", "Open"),
        Binding("c", "copy", "Copy address"),
    ]

    def __init__(self, artifacts: list[Evidence], *, selected: int = 0) -> None:
        super().__init__()
        self._sources = [item for item in artifacts if item.kind == "citation"]
        self._files = [item for item in artifacts if item.kind != "citation"]
        self._items = self._sources + self._files
        self._selected_index = selected

    @staticmethod
    def _item_context(item: Evidence) -> str:
        if item.url:
            try:
                return urlsplit(item.url).hostname or item.kind
            except ValueError:
                pass
        suffix = Path(item.path).suffix.lstrip(".") if item.path else ""
        return suffix or item.kind

    def compose(self) -> ComposeResult:
        options: list[Option] = []
        for group, items, start in (
            ("Sources", self._sources, 0),
            ("Artifacts", self._files, len(self._sources)),
        ):
            if not items:
                continue
            options.append(
                Option(Content(f"{group.upper()}  {len(items)}"), disabled=True)
            )
            for index, item in enumerate(items, start):
                prefix = f"[{index + 1}]  " if group == "Sources" else " ◆   "
                prompt = Content.assemble(
                    prefix, item.name, "  ", (self._item_context(item), "$text-muted")
                )
                options.append(Option(prompt, id=str(index)))
        with Vertical(id="evidence-dialog"):
            yield Label("◆  Evidence", id="evidence-title")
            yield OptionList(*options, id="evidence-list", compact=True, markup=False)
            yield Static("", id="evidence-address", markup=False)
            yield Label("Enter / O  Open     C  Copy     Esc  Back", id="evidence-keys")

    def on_mount(self) -> None:
        options = self.query_one(OptionList)
        options.highlighted = options.get_option_index(str(self._selected_index))
        options.focus()

    def _selected(self) -> Evidence | None:
        option = self.query_one(OptionList).highlighted_option
        return (
            self._items[int(option.id)]
            if option is not None and option.id is not None
            else None
        )

    @staticmethod
    def _address(item: Evidence) -> str:
        return (
            (item.url or item.path or "")
            if item.kind == "citation"
            else (item.path or item.url or "")
        )

    def on_option_list_option_highlighted(
        self, event: OptionList.OptionHighlighted
    ) -> None:
        if event.option_id is not None:
            self._show_address(self._address(self._items[int(event.option_id)]))

    def _show_address(self, text: str) -> None:
        self.query_one("#evidence-address", Static).update(text)

    def action_close(self) -> None:
        self.dismiss()

    def action_copy(self) -> None:
        if (item := self._selected()) is not None and (address := self._address(item)):
            self.app.copy_to_clipboard(address)
            self._show_address(f"Copied · {address}")

    async def on_option_list_option_selected(self) -> None:
        await self.action_open()

    async def action_open(self) -> None:
        """Open the highlighted evidence item with the platform handler.

        Files are resolved and restricted to previewable types (scripts and
        executables are refused); web citations go to the browser.
        """
        item = self._selected()
        if item is None:
            return
        address = self._address(item)
        if address and address == item.path:
            try:
                path = await asyncio.to_thread(
                    Path(address).expanduser().resolve, strict=True
                )
                if not await asyncio.to_thread(path.is_file):
                    raise FileNotFoundError(address)
            except (OSError, RuntimeError):
                self._show_address("This file is no longer available on disk.")
                return
            # Do not dispatch scripts or executables to the platform file opener.
            if path.suffix.lower() not in _PREVIEW_SUFFIXES:
                self._show_address(
                    "This file type has no preview. Press C to copy its path."
                )
                return
            try:
                if sys.platform == "win32":
                    await asyncio.to_thread(os.startfile, str(path))
                else:
                    opener = "open" if sys.platform == "darwin" else "xdg-open"
                    process = await asyncio.create_subprocess_exec(
                        opener,
                        str(path),
                        stdout=asyncio.subprocess.DEVNULL,
                        stderr=asyncio.subprocess.DEVNULL,
                    )
                    try:
                        async with asyncio.timeout(2):
                            if await process.wait() != 0:
                                self._show_address(
                                    "No desktop opener. Press C to copy the file path."
                                )
                    except TimeoutError:
                        # Some desktop openers wait for the launched application
                        # to exit, so a timeout here still means the file opened.
                        # The process must still be detached: leaving the
                        # transport to GC risks an unreaped child and resource
                        # warnings at shutdown.
                        logger.debug("opener outlived the wait; treating as opened")
                        process.kill()
                        with contextlib.suppress(ProcessLookupError):
                            await process.wait()
            except OSError:
                self._show_address("No desktop opener. Press C to copy the file path.")
        elif address.startswith(("https://", "http://")):
            await asyncio.to_thread(self.app.open_url, address)

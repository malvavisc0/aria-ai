"""Clean, answer-first Textual TUI for the Aria assistant."""

from __future__ import annotations

import asyncio
import io
import re
import shlex
import sys
from collections.abc import Iterable
from contextlib import aclosing
from dataclasses import replace
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import cast

from loguru import logger
from textual import events, on
from textual.app import App, ComposeResult, SystemCommand
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.content import Content
from textual.css.query import NoMatches
from textual.message import Message
from textual.screen import Screen
from textual.timer import Timer
from textual.widget import Widget
from textual.widgets import (
    Button,
    Input,
    Label,
    ListItem,
    ListView,
    Markdown,
    Static,
    TextArea,
)

from aria import __version__
from aria.config.api import KnowledgeHub
from aria.core.attachments import process_attachments
from aria.core.capabilities import Capability, snapshot_capabilities
from aria.core.engine import ConversationEngine
from aria.core.events import (
    AnswerDelta,
    ArtifactCreated,
    Steered,
    ThinkingDelta,
    ThreadRenamed,
    ToolCallFinished,
    ToolCallStarted,
    TurnEvent,
    TurnFailed,
    TurnFinished,
    TurnRequest,
)
from aria.core.jobs import Job, list_jobs
from aria.core.prompt import enhance_prompt
from aria.core.state import get_state
from aria.core.store.store import (
    ArtifactRecord,
    ConversationRecord,
    ConversationStore,
    MessageRecord,
    ToolRunRecord,
    UserRecord,
)
from aria.llm.health import (
    EndpointStatus,
    check_endpoint,
    clear_endpoint_cache,
    display_url,
)
from aria.tui.capabilities import CapabilitiesScreen
from aria.tui.compat import install_detached_hit_guard
from aria.tui.knowledge import KnowledgeScreen
from aria.tui.memory import MemoryScreen
from aria.tui.overlays import HelpScreen, RenameThreadScreen, ThemePicker
from aria.tui.session import (
    SessionPanel,
    attention_count,
    context_meter,
    job_rows,
    tool_rows,
)
from aria.tui.theme import DEFAULT_THEME, NOTEBOOK_CSS, THEMES
from aria.tui.transcript import EvidenceScreen, TurnAnswer, UserPrompt

_STARTERS = (
    ("Research", "Write a cited brief", "Research this and cite the key claims: "),
    ("Report", "Draft a document", "Draft a report with an executive summary on: "),
    ("Review", "Prioritize findings", "Review this and prioritize the findings: "),
    ("Experiment", "Test a hypothesis", "Design an experiment to test: "),
)
_COMPACT_WIDTH = 110
_NARROW_WIDTH = 72
# Render a bounded history page: every message is a full Markdown widget, so
# loading a long thread eagerly blocks the first paint for seconds.
_HISTORY_PAGE = 8
_IDLE_PLACEHOLDER = "Ask anything…   @path attaches a file"
_NARROW_PLACEHOLDER = "Ask anything…"

install_detached_hit_guard()


class PromptArea(TextArea):
    """Multiline prompt editor: Enter sends, Shift+Enter or Alt+Enter adds a line."""

    class Submitted(Message):
        """Posted when the user submits the prompt."""

        def __init__(self, text: str) -> None:
            self.text = text
            super().__init__()

    def action_submit(self) -> None:
        """Submit the current prompt text."""
        if self.text.strip():
            self.post_message(self.Submitted(self.text))

    @property
    def value(self) -> str:
        """Input-compatible alias for the prompt text."""
        return self.text

    @value.setter
    def value(self, value: str) -> None:
        self.load_text(value)

    def load_text(self, text: str) -> None:
        """Load text and keep the block cursor off an empty placeholder."""
        super().load_text(text)
        self._sync_empty()

    def on_mount(self) -> None:
        """Keep the block cursor off the empty placeholder."""
        self._sync_empty()

    def on_text_area_changed(self) -> None:
        """Hide the cursor while the placeholder is the only visible text."""
        self._sync_empty()

    def _sync_empty(self) -> None:
        # Textual's ``show_cursor`` only applies to read-only areas, so an
        # empty editable prompt would paint a block over the placeholder.
        self.set_class(not self.text, "-empty")

    @property
    def _draw_cursor(self) -> bool:
        # Skip the cursor entirely while the placeholder is the only text;
        # otherwise it replaces the first placeholder character.
        return bool(self.text) and super()._draw_cursor

    @property
    def cursor_position(self) -> int:
        """Input-compatible linear cursor offset."""
        row, column = self.selection[1]
        lines = self.text.split("\n")
        return sum(len(line) + 1 for line in lines[:row]) + column

    @cursor_position.setter
    def cursor_position(self, value: int) -> None:
        lines = self.text.split("\n")
        remaining = max(value, 0)
        for row, line in enumerate(lines):
            if remaining <= len(line):
                self.move_cursor((row, remaining))
                return
            remaining -= len(line) + 1
        self.move_cursor((len(lines) - 1, len(lines[-1])))

    async def _on_key(self, event: events.Key) -> None:
        # TextArea consumes printable keys before app bindings see them, so
        # route ``?`` through the smart Help/type action here.
        if event.character == "?":
            event.stop()
            event.prevent_default()
            cast(AriaTUI, self.app).action_help_key()
            return
        if event.key == "enter":
            event.stop()
            event.prevent_default()
            self.action_submit()
            return
        if event.key in ("shift+enter", "alt+enter"):
            event.stop()
            event.prevent_default()
            self.insert("\n")
            return
        await super()._on_key(event)


class RetryButton(Button):
    """Re-runs the exact prompt of the turn it hangs under.

    The payload rides on the button so an older failure still retries its
    own prompt even after a later turn failed with different text.
    """

    def __init__(self, text: str, command: str | None) -> None:
        super().__init__(
            "↻ Retry",
            classes="quiet-button retry-button",
            tooltip="Re-run this prompt · R",
        )
        self.retry_text = text
        self.retry_command = command


class ActivityPulse(Static):
    """Animate a single cell without relaying out the status row."""

    _frames = "◓◑◒◐"
    _frame = 0

    def set_running(self, running: bool) -> None:
        """Start or stop the spinner without moving the status row.

        Args:
            running: Whether a turn is live and the spinner should animate.
        """
        if running == bool(self.content):
            return
        if running:
            if self.app.console_options.ascii_only:
                self._frames = "|/-\\"
            self._frame = 0
            self.update(self._frames[0], layout=False)
            if self.app.animation_level != "none":
                self.auto_refresh = 0.16
        else:
            self.auto_refresh = None
            self.update("", layout=False)

    def automatic_refresh(self) -> None:
        """Advance the spinner by one cell on the automatic refresh timer."""
        if self.auto_refresh is not None and self.is_on_screen:
            self._frame = (self._frame + 1) % len(self._frames)
            self.update(self._frames[self._frame], layout=False)


def _attachments_from_text(text: str) -> list[str]:
    """Return existing files referenced as ``@path`` mentions in *text*.

    Handles shell-quoted paths (``@"my file.pdf"`` / ``"@my file.pdf"``)
    and bare unquoted paths containing spaces (matched as the longest
    existing file path that starts at an ``@``).
    """
    found: list[str] = []
    seen: set[str] = set()

    def _add(candidate: Path) -> None:
        path = str(candidate)
        if path not in seen:
            seen.add(path)
            found.append(path)

    try:
        tokens = shlex.split(text)
    except ValueError:
        tokens = text.split()
    for token in tokens:
        if token.startswith("@") and len(token) > 1:
            candidate = Path(token[1:]).expanduser()
            if candidate.is_file():
                _add(candidate)

    # Bare mentions with spaces: at each @ take every space boundary and
    # keep the longest span that names an existing file.
    for match in re.finditer(r"(?<!\w)@", text):
        rest = text[match.end() :]
        if not rest:
            continue
        best: Path | None = None
        cursor = 0
        while True:
            space = rest.find(" ", cursor)
            raw = rest if space == -1 else rest[:space]
            for cleaned in (raw, raw.rstrip("\"'.,;:!?")):
                if cleaned:
                    candidate = Path(cleaned).expanduser()
                    if candidate.is_file():
                        best = candidate
            if space == -1:
                break
            cursor = space + 1
        if best is not None:
            _add(best)
    return found


class AriaTUI(App[None]):
    """An answer-first notebook for the terminal."""

    TITLE = "Aria"
    CSS = NOTEBOOK_CSS

    BINDINGS = [
        Binding(
            "ctrl+k", "command_palette", "Commands", key_display="^K", priority=True
        ),
        Binding("ctrl+b", "toggle_sidebar", "Threads", key_display="^B"),
        Binding("ctrl+j", "inspect_evidence", "Evidence", key_display="^J"),
        Binding("ctrl+o", "toggle_activity", "Activity", key_display="^O"),
        Binding("ctrl+n", "new_thread", "New", key_display="^N"),
        Binding("ctrl+t", "choose_theme", "Theme", key_display="^T"),
        Binding("ctrl+r", "rename_thread", "Rename thread", show=False),
        Binding("r", "retry_turn", "Retry", show=False),
        Binding("f1", "help", "Help", key_display="?"),
        Binding("question_mark", "help_key", show=False, priority=True),
        Binding("f2", "capabilities", "Capabilities", show=False),
        Binding("f3", "knowledge", "Knowledge", key_display="F3"),
        Binding("f4", "memory", "Memory", key_display="F4"),
        Binding("ctrl+q", "quit", "Quit", show=False),
        Binding("ctrl+d", "quit", "Quit", show=False, priority=True),
        Binding("ctrl+w", "show_jobs", "Jobs", show=False),
        Binding("ctrl+c", "cancel_turn", "Cancel", key_display="^C", priority=True),
        Binding("delete", "delete_thread", "Delete thread", show=False),
        Binding("escape", "close_threads", show=False),
        Binding("pageup", "scroll_chat(-1)", show=False),
        Binding("pagedown", "scroll_chat(1)", show=False),
        Binding("ctrl+e", "enhance_prompt", "Enhance", show=False, priority=True),
        Binding("ctrl+p", "command_palette", show=False),
    ]
    _BINDING_INDEX = {
        binding.action: binding
        for binding in reversed(BINDINGS)
        if isinstance(binding, Binding) and binding.show
    }

    def __init__(
        self,
        engine: ConversationEngine,
        store: ConversationStore,
        user: UserRecord,
        conversation: ConversationRecord,
        *,
        model: str | None = None,
        locale_hint: bool = False,
    ) -> None:
        super().__init__()
        for theme in THEMES.values():
            self.register_theme(theme)
        self.theme = DEFAULT_THEME
        self.engine = engine
        self.store = store
        self.user = user
        self.conversation = conversation
        self._model = model
        self._locale_hint = locale_hint
        self._thread_ids: list[str] = []
        self._thread_titles: list[str] = []
        self._pending_delete: str | None = None
        self._turn_task: asyncio.Task[None] | None = None
        self._active_answer: TurnAnswer | None = None
        self._job_refresh: Timer | None = None
        self._running_jobs: set[str] = set()
        self._capabilities: dict[str, list[Capability]] = {}
        self._prompt_tokens: int | None = None
        self._speed: float | None = None
        self._speed_tokens: int | None = None
        self._speed_seconds: float | None = None
        self._ui_state = "checking"
        self._chat_view: VerticalScroll | None = None
        self._new_reply_button: Button | None = None
        self._new_reply_visible = False
        self._hint_timer: Timer | None = None
        self._knowledge_next_turn = False
        self._enhance_next_turn = False
        self._enhance_running = False
        # Last endpoint probe verdict; a completed turn outranks a stale
        # failure. The epoch discards probes that resolve after a success.
        self._endpoint_status: EndpointStatus | None = None
        self._endpoint_epoch = 0
        self._history_messages: list[MessageRecord] = []
        self._history_cursor = 0
        self._last_failed: tuple[str, str | None] | None = None
        self._table_status = False
        # Steered messages this client already echoed; the matching
        # ``Steered`` event must not render a second bubble.
        self._locally_steered: list[str] = []

    @property
    def _notebook(self) -> Screen:
        # Stream events can arrive while a modal is the active screen, and a
        # teardown cancel can land after the screen stack is gone.
        try:
            return self.screen_stack[0]
        except IndexError:
            raise NoMatches("notebook screen is gone") from None

    def compose(self) -> ComposeResult:
        with Horizontal(id="masthead"):
            lead, gear = ("o-", "*") if self.console_options.ascii_only else ("○─", "⚙︎")
            yield Label(
                Content.assemble((lead, "$text-muted"), (gear, "$primary")),
                id="brand-mark",
            )
            yield Label("ARIA", id="wordmark")
            yield Label(f"v{__version__}", id="app-version", markup=False)
            yield Label("/", id="mast-divider")
            yield Label(
                self.conversation.title, id="thread-title", markup=False
            ).with_tooltip(self.conversation.title)
            yield Button(
                self._model_label(),
                id="model",
                classes="quiet-button",
                tooltip=self._model_tooltip(),
            )
        # Nested `with` blocks are the widget tree — the sidebar is a sibling
        # of main, not a child, so these cannot be combined.
        with Horizontal(id="body"):
            with Vertical(id="main"):
                with Vertical(id="reading"):
                    yield VerticalScroll(Vertical(id="transcript"), id="chat")
                    with Vertical(id="composer"):
                        yield Button(
                            "↓  New reply below",
                            id="new-reply",
                            classes="quiet-button",
                            tooltip="Jump to the latest answer",
                        )
                        with Horizontal(id="turn-status"):
                            yield ActivityPulse(id="activity-pulse", markup=False)
                            yield Static("", id="status", markup=False)
                        with Horizontal(id="mode-chips"):
                            yield Button(
                                "◆ Knowledge",
                                id="chip-knowledge",
                                classes="quiet-button mode-chip",
                                tooltip="Grounded in indexed documents for the next turn · click to turn off",
                            )
                            yield Button(
                                "✦ Enhance",
                                id="chip-enhance",
                                classes="quiet-button mode-chip",
                                tooltip="Rewrite the next prompt · click to turn off",
                            )
                        with Horizontal(id="prompt-frame"):
                            yield Label("›", id="prompt-mark")
                            yield PromptArea(
                                placeholder=_IDLE_PLACEHOLDER,
                                id="prompt",
                                compact=True,
                            )
                            yield Button(
                                "Enhance",
                                id="enhance",
                                classes="quiet-button",
                                tooltip="Rewrite the draft before sending (Ctrl+E)",
                            )
                            yield Button("↵ Send", id="send", classes="quiet-button")
                        yield Static("", id="hints", markup=False)
            with Vertical(id="sidebar"):
                yield SessionPanel(id="session")
                with Horizontal(id="sidebar-heading"):
                    yield Label("THREADS", classes="section")
                    yield Button("Esc", id="close-threads", classes="quiet-button")
                yield ListView(id="threads", initial_index=None)
                yield Label("", id="thread-note", markup=False)

    async def on_mount(self) -> None:
        self._apply_layout(self.size.width)
        self._chat_view = self._notebook.query_one("#chat", VerticalScroll)
        self._new_reply_button = self._notebook.query_one("#new-reply", Button)
        self._set_state(self._model_state())
        self._notebook.query_one("#prompt", PromptArea).focus()
        self._job_refresh = self.set_interval(3, self._refresh_jobs, pause=True)
        await self._refresh_threads()
        await self._load_transcript()
        await self._refresh_jobs()
        self._update_send_button()
        self._update_enhance_button()
        self._update_mode_chips()
        self._update_hints()
        self.call_after_refresh(self._update_hints)
        self.run_worker(self._refresh_capabilities(), exclusive=True, group="session")
        self.run_worker(self._probe_endpoint(), exclusive=True, group="endpoint")
        if self._locale_hint:
            logger.warning(
                "terminal locale is not UTF-8; rendering forced to UTF-8 — "
                "set LANG=C.UTF-8 to avoid missing symbols"
            )
            self.notify(
                "Terminal locale is not UTF-8 — symbols and emoji may be "
                "missing. Set LANG=C.UTF-8 to fix.",
                title="Locale",
                severity="warning",
            )

    def on_resize(self, event: events.Resize) -> None:
        compact = event.size.width < _COMPACT_WIDTH
        self._apply_layout(event.size.width)
        sidebar = self._notebook.query_one("#sidebar", Vertical)
        if not compact:
            # A stale drawer class from a compact session would pop the
            # drawer open on the next resize.
            sidebar.remove_class("-open")
        elif self.focused and self.focused.id in {"threads", "close-threads"}:
            sidebar.add_class("-open")
        self._set_state(self._model_state())
        if self._hint_timer is not None:
            self._hint_timer.stop()
        self._hint_timer = self.set_timer(0.05, self._finish_hint_refresh)

    def _finish_hint_refresh(self) -> None:
        self._hint_timer = None
        self._update_hints()
        # A timer can fire before the resized layout has settled under load.
        # Re-run once after the next paint so the hint bar sees its final width.
        self.call_after_refresh(self._update_hints)

    def _apply_layout(self, width: int) -> None:
        compact = width < _COMPACT_WIDTH
        narrow = width < _NARROW_WIDTH
        self._notebook.set_class(compact, "-compact")
        self._notebook.set_class(narrow, "-narrow")
        try:
            prompt = self._notebook.query_one("#prompt", PromptArea)
        except NoMatches:
            return
        prompt.placeholder = _NARROW_PLACEHOLDER if narrow else _IDLE_PLACEHOLDER

    def _handle_exception(self, error: Exception) -> None:
        """Record unhandled Textual/UI exceptions before the app exits."""
        logger.opt(exception=error).error("unhandled TUI exception")
        super()._handle_exception(error)

    def get_system_commands(self, screen: Screen) -> Iterable[SystemCommand]:
        """Extend the command palette, but only on the base notebook screen.

        Textual's own "Keys" and "Theme" palette entries are hidden on
        every screen (Aria provides both itself); Aria's extra commands
        are added only on the notebook so palette entries cannot reach
        behind a modal dialog.
        """
        for command in super().get_system_commands(screen):
            # Aria provides its own Keyboard shortcuts and Theme commands.
            if command.title not in {"Keys", "Theme"}:
                yield command
        if screen is not self._notebook:
            return
        yield SystemCommand(
            "Capabilities",
            "See this session's model, features, and integrations",
            self.action_capabilities,
        )
        yield SystemCommand(
            "New thread", "Start a clean notebook page", self.action_new_thread
        )
        yield SystemCommand(
            "Threads", "Browse and resume a recent thread", self._focus_threads
        )
        has_evidence, has_activity = self._thread_signals()
        if has_evidence:
            yield SystemCommand(
                "Evidence",
                "Inspect sources and artifacts",
                self.action_inspect_evidence,
            )
        if has_activity:
            yield SystemCommand(
                "Activity", "Expand or fold tool steps", self.action_toggle_activity
            )
        yield SystemCommand(
            "Theme", "Preview and choose a color theme", self.action_choose_theme
        )
        if KnowledgeHub.enabled:
            yield SystemCommand(
                "Knowledge",
                "Manage indexed documents and reindex",
                self.action_knowledge,
            )
            yield SystemCommand(
                "Knowledge for next turn",
                "Ground the next reply in indexed documents",
                self.action_toggle_knowledge,
            )
        try:
            prompt = self._notebook.query_one("#prompt", PromptArea)
        except NoMatches:
            prompt = None
        if prompt is not None and prompt.text.strip():
            yield SystemCommand(
                "Enhance prompt",
                "Rewrite the current draft with the prompt enhancer",
                self.action_enhance_prompt,
            )
        yield SystemCommand(
            "Memory",
            "Browse and delete what Aria remembers",
            self.action_memory,
        )
        yield SystemCommand(
            "Rename thread",
            "Give the current thread a manual name",
            self.action_rename_thread,
        )
        yield SystemCommand(
            "Keyboard shortcuts",
            "Show Aria's keyboard reference",
            self.action_help,
        )
        yield SystemCommand(
            "Background jobs",
            "See what Aria left running",
            self.action_show_jobs,
        )
        for name, description, prompt in _STARTERS:
            yield SystemCommand(name, description, partial(self._seed_prompt, prompt))

    def _seed_prompt(self, text: str) -> None:
        prompt = self._notebook.query_one("#prompt", PromptArea)
        prompt.value = text
        prompt.focus()
        prompt.cursor_position = len(text)

    def _hydrate_history(
        self, messages: list[MessageRecord]
    ) -> list[tuple[MessageRecord, list[ToolRunRecord], list[ArtifactRecord]]]:
        """Fetch tool runs and artifacts for a bounded slice of messages."""
        return [
            (
                message,
                self.store.get_tool_runs(message.id)
                if message.role == "assistant"
                else [],
                self.store.get_artifacts(message.id)
                if message.role == "assistant"
                else [],
            )
            for message in messages
        ]

    def _apply_latest_metadata(self, messages: list[MessageRecord]) -> None:
        """Use the newest assistant data for the context and speed rows.

        A newer message without tokens or speed metadata must not hide the
        values recorded by an earlier turn, so keep scanning until both rows
        have found their newest valid value.
        """
        tokens_found = False
        speed_found = False
        for message in reversed(messages):
            if message.role != "assistant":
                continue
            if not tokens_found:
                tokens = message.metadata.get("prompt_tokens")
                if isinstance(tokens, int):
                    self._prompt_tokens = tokens
                    tokens_found = True
            if not speed_found:
                speed_found = self._record_speed(message.metadata)
            if tokens_found and speed_found:
                break

    async def _render_history(
        self,
        records: list[tuple[MessageRecord, list[ToolRunRecord], list[ArtifactRecord]]],
        *,
        before: Widget | None = None,
    ) -> MessageRecord | None:
        """Mount a history slice; return the last message that rendered."""
        transcript = self._notebook.query_one("#transcript", Vertical)
        follows_prompt = False
        last: MessageRecord | None = None
        with self.batch_update():
            for message, steps, artifacts in records:
                error = message.metadata.get("error")
                if not (message.content or error or steps or artifacts):
                    continue
                if message.role == "user":
                    prompt = UserPrompt(
                        message.content, self._clock(message.created_at)
                    )
                    await transcript.mount(prompt, before=before)
                    follows_prompt = True
                    last = message
                    continue
                answer = TurnAnswer(
                    self._turn_heading(
                        message.created_at, show_timestamp=not follows_prompt
                    )
                )
                answer.set_class(not follows_prompt, "-standalone")
                follows_prompt = False
                await transcript.mount(answer, before=before)
                last = message
                if steps and message.metadata.get("has_thinking"):
                    await answer.think()
                for step in steps:
                    await answer.finish_step(
                        step.tool_id or "", step.label or step.name, error=step.is_error
                    )
                answer.artifacts.extend(artifacts)
                if error:
                    await self._show_turn_error(
                        answer,
                        str(error),
                        cancelled=bool(message.metadata.get("cancelled")),
                        partial=message.content,
                    )
                else:
                    await answer.finish_answer(message.content)
        return last

    async def _sync_history_controls(self) -> None:
        """Keep the load-earlier button in step with the history cursor."""
        transcript = self._notebook.query_one("#transcript", Vertical)
        try:
            button = transcript.query_one("#load-earlier", Button)
        except NoMatches:
            button = None
        if self._history_cursor <= 0:
            if button is not None:
                await button.remove()
            return
        remaining = self._history_cursor
        noun = "message" if remaining == 1 else "messages"
        label = f"↑  Load {remaining} earlier {noun}"
        if button is None:
            first = transcript.children[0] if transcript.children else None
            await transcript.mount(
                Button(label, id="load-earlier", classes="quiet-button load-earlier"),
                before=first,
            )
        else:
            button.label = label

    async def _add_history(self) -> bool:
        transcript = self._notebook.query_one("#transcript", Vertical)
        messages = await asyncio.to_thread(
            self.store.get_messages, self.conversation.id
        )
        self._history_messages = messages
        self._history_cursor = max(0, len(messages) - _HISTORY_PAGE)
        self._apply_latest_metadata(messages)
        if messages:
            records = await asyncio.to_thread(
                self._hydrate_history, messages[self._history_cursor :]
            )
            await self._render_history(records)
            await self._sync_history_controls()
        return bool(transcript.children)

    @on(Button.Pressed, "#load-earlier")
    async def _load_earlier(self) -> None:
        if self._history_cursor <= 0:
            return
        start = max(0, self._history_cursor - _HISTORY_PAGE)
        try:
            records = await asyncio.to_thread(
                self._hydrate_history,
                self._history_messages[start : self._history_cursor],
            )
        except Exception:
            # A transient store failure must degrade to a status message,
            # not exit the app through _handle_exception.
            logger.opt(exception=True).warning("history page load failed")
            self._set_status("Could not load earlier messages", error=True)
            return
        transcript = self._notebook.query_one("#transcript", Vertical)
        before = next(
            (child for child in transcript.children if child.id != "load-earlier"),
            None,
        )
        rendered = await self._render_history(records, before=before)
        if (
            isinstance(before, TurnAnswer)
            and rendered is not None
            and rendered.role == "user"
        ):
            before.remove_class("-standalone")
        self._history_cursor = start
        await self._sync_history_controls()
        self._notebook.query_one("#chat", VerticalScroll).scroll_home(animate=False)

    async def _load_transcript(self) -> None:
        try:
            chat = self._notebook.query_one("#chat", VerticalScroll)
            chat.anchor(False)
            if await self._add_history():
                chat.anchor()
            else:
                chat.scroll_home(animate=False)
                await self._add_welcome()
            self._show_context()
        except Exception:
            logger.opt(exception=True).warning("transcript load failed")
            self._set_status("Could not load this thread", error=True)

    async def _add_welcome(self) -> None:
        starters = [
            Button(
                Content.assemble(
                    (f"{name:<10} ", "bold"),
                    description,
                ),
                id=f"starter-{index}",
                classes="quiet-button starter",
            )
            for index, (name, description, _) in enumerate(_STARTERS)
        ]
        welcome = Vertical(
            Label("What are we working on?", id="welcome-title"),
            Label(
                "Ask a question, or pick a template to get started.",
                id="welcome-description",
            ),
            Horizontal(*starters[:2], classes="starter-group"),
            Horizontal(*starters[2:], classes="starter-group -second"),
            id="welcome",
        )
        await self._notebook.query_one("#transcript", Vertical).mount(welcome)

    @staticmethod
    def _clock(created_at: str | None = None) -> str:
        """Time for today's messages, date for older ones."""
        timestamp = datetime.fromisoformat(created_at) if created_at else datetime.now()
        local = timestamp.astimezone()
        if local.date() == datetime.now().astimezone().date():
            return local.strftime("%H:%M")
        return local.strftime("%b %d")

    @staticmethod
    def _turn_heading(
        created_at: str | None = None, *, show_timestamp: bool = True
    ) -> Horizontal:
        """Aria's heading row; shown only for answers without a prompt above."""
        labels = [Label("◆  Aria", classes="role")]
        if show_timestamp:
            labels.append(Label(AriaTUI._clock(created_at), classes="timestamp"))
        return Horizontal(*labels, classes="turn-heading")

    async def _add_prompt(self, text: str, created_at: str | None = None) -> None:
        await self._notebook.query_one("#transcript", Vertical).mount(
            UserPrompt(text, self._clock(created_at))
        )

    async def _add_steer_prompt(self, text: str) -> None:
        """Mount a steered prompt before the in-progress answer widget."""
        widget = UserPrompt(text, self._clock(None))
        transcript = self._notebook.query_one("#transcript", Vertical)
        answer = self._active_answer
        if isinstance(answer, Widget) and answer.parent is not None:
            await transcript.mount(widget, before=answer)
        else:
            await transcript.mount(widget)

    async def _show_turn_error(
        self,
        answer: TurnAnswer,
        error: str,
        *,
        cancelled: bool = False,
        partial: str | None = None,
        retryable: bool = False,
    ) -> None:
        """Best-effort error rendering; an unmounted turn must not crash the app."""
        try:
            await answer.flush_all()
        except Exception:
            logger.opt(exception=True).warning("could not flush partial answer")
        try:
            source = answer.answer.source
        except Exception:
            logger.opt(exception=True).warning("could not read partial answer")
            source = ""
        # Judge "partial" by the text that is actually rendered: history
        # passes the stored content via `partial`, and a freshly mounted
        # (empty) source would otherwise hide the suffix.
        rendered = partial if partial is not None else source
        try:
            await answer.finish_answer(rendered, interrupted=True)
        except Exception:
            logger.opt(exception=True).warning("could not finish errored answer")
        text = "Turn cancelled" if cancelled else f"Turn failed · {error}"
        if rendered:
            text += " · Partial answer kept"
        try:
            children: list[Widget] = [
                Static(f"✗  {text}", classes="event error", markup=False)
            ]
            if retryable and not cancelled and self._last_failed is not None:
                children.append(RetryButton(*self._last_failed))
            await answer.mount(Horizontal(*children, classes="turn-error-row"))
        except Exception:
            logger.opt(exception=True).warning("could not mount turn error")

    def _set_status(self, text: str = "", *, error: bool = False) -> None:
        try:
            status = self._notebook.query_one("#status", Static)
            pulse = self._notebook.query_one(ActivityPulse)
        except NoMatches:
            return
        if status.content != text:
            status.update(text, layout=False)
        status.set_class(error, "-error")
        busy = self._can_cancel() and not error
        pulse.set_running(busy)
        self._set_state(self._model_state())

    def _model_state(self) -> str:
        """The model dot reflects the session's real health, not just the turn.

        Precedence: failed turn -> busy turn -> endpoint outage/auth ->
        tool attention -> endpoint unknown/checking -> healthy idle.
        """
        try:
            status = self._notebook.query_one("#status", Static)
        except NoMatches:
            return "idle"
        if status.has_class("-error"):
            return "error"
        if self._can_cancel():
            return "busy"
        endpoint = self._endpoint_status
        if endpoint is not None:
            if endpoint.reachable is False:
                return "error"
            if not endpoint.authorized:
                return "warning"
        if attention_count(self._capabilities):
            return "warning"
        if endpoint is None or endpoint.reachable is None:
            return "checking"
        return "idle"

    def _update_send_button(self) -> None:
        """Keep the primary action honest: send when idle, stop while running."""
        try:
            button = self._notebook.query_one("#send", Button)
            prompt = self._notebook.query_one("#prompt", PromptArea)
        except NoMatches:
            return
        active = self._can_cancel()
        has_text = bool(prompt.text.strip())
        button.label = "■  Stop" if active else "↵ Send"
        button.disabled = not active and not has_text
        if active:
            button.tooltip = "Stop the current turn · Ctrl+C"
        elif has_text:
            button.tooltip = "Send · Enter"
        else:
            button.tooltip = "Type a prompt to send"

    def _update_enhance_button(self, *, disabled: bool | None = None) -> None:
        """Disable the enhancer until there is a draft to rewrite."""
        try:
            button = self._notebook.query_one("#enhance", Button)
            prompt = self._notebook.query_one("#prompt", PromptArea)
        except NoMatches:
            return
        if disabled is not None:
            button.disabled = disabled
        else:
            button.disabled = self._enhance_running or not prompt.text.strip()

    def _update_mode_chips(self) -> None:
        """Keep armed knowledge/enhance modes visible until the next turn."""
        try:
            row = self._notebook.query_one("#mode-chips", Horizontal)
            knowledge = self._notebook.query_one("#chip-knowledge", Button)
            enhance = self._notebook.query_one("#chip-enhance", Button)
        except NoMatches:
            return
        knowledge.display = self._knowledge_next_turn
        enhance.display = self._enhance_next_turn
        row.display = self._knowledge_next_turn or self._enhance_next_turn

    def _model_tooltip(self, state: str = "idle") -> str:
        """Name the active model and its state, even in narrow layouts."""
        state_label = {
            "busy": "responding",
            "error": "needs attention",
            "warning": "check session",
            "checking": "checking endpoint",
        }.get(state, "ready")
        return f"{self._model or 'no model'} · {state_label} — capabilities"

    @on(TextArea.Changed, "#prompt")
    def _prompt_changed(self) -> None:
        self._update_send_button()
        self._update_enhance_button()

    def _thread_signals(self) -> tuple[bool, bool]:
        answers = list(self._notebook.query(TurnAnswer))
        return (
            any(answer.finished and answer.artifacts for answer in answers),
            any(answer.activity.display for answer in answers),
        )

    def _hint_parts(self, action: str) -> tuple[str, str] | None:
        """Key display and label from the live binding table."""
        binding = self._BINDING_INDEX.get(action)
        if binding is None:
            return None
        return (
            binding.key_display or binding.key,
            binding.description or action,
        )

    def _hints_content(self) -> Content:
        """Fit hints by priority, then show them in reading order.

        The footer is allowed to grow and shrink with the terminal; no hint is
        ever clipped mid-word. Evidence and activity only appear when the
        current thread can act on them.
        """
        try:
            hints = self._notebook.query_one("#hints", Static)
        except NoMatches:
            return Content("")
        available = hints.size.width - 4
        if available <= 0:
            available = self.size.width - 4

        has_evidence, has_activity = self._thread_signals()
        candidates: list[tuple[int, str, int]] = []
        if self._can_cancel():
            candidates.append((0, "cancel_turn", 0))
        candidates.extend(
            (
                (1, "command_palette", 0),
                (2, "toggle_sidebar", 0),
                (3, "help", 0),
            )
        )
        if has_evidence:
            candidates.append((4, "inspect_evidence", 0))
        if has_activity:
            candidates.append((5, "toggle_activity", 0))
        candidates.extend(
            (
                (6, "new_thread", 64),
                (7, "choose_theme", 72),
                (9, "memory", 72),
            )
        )
        if KnowledgeHub.enabled:
            candidates.append((8, "knowledge", 72))

        selected: set[str] = set()
        used = 0
        for _, action, minimum in sorted(candidates):
            parts = self._hint_parts(action)
            if parts is None:
                continue
            key, label = parts
            cost = len(key) + 1 + len(label) + (3 if selected else 0)
            if available >= minimum and used + cost <= available:
                selected.add(action)
                used += cost

        display_order = (
            "cancel_turn",
            "command_palette",
            "toggle_sidebar",
            "inspect_evidence",
            "toggle_activity",
            "new_thread",
            "choose_theme",
            "knowledge",
            "memory",
            "help",
        )
        content: list[tuple[str, str] | str] = []
        for action in display_order:
            if action not in selected:
                continue
            parts = self._hint_parts(action)
            if parts is None:
                continue
            if content:
                content.append("   ")
            key, label = parts
            content.extend(
                (
                    (f"{key} ", "$primary"),
                    (label, "$text-muted"),
                )
            )
        return Content.assemble(*content) if content else Content("")

    def _update_hints(self) -> None:
        if not self.screen_stack:
            return
        try:
            hints = self._notebook.query_one("#hints", Static)
        except NoMatches:
            return
        hints.update(self._hints_content())

    def _confirm_delete(self, thread_id: str | None = None) -> None:
        self._pending_delete = thread_id
        note = self._notebook.query_one("#thread-note", Label)
        note.update("Press delete again to confirm")
        note.display = thread_id is not None

    @property
    def _turn_active(self) -> bool:
        return self._turn_task is not None and not self._turn_task.done()

    def _can_cancel(self) -> bool:
        """Both halves of cancellation must agree the turn is still live."""
        task = self._turn_task
        return self._active_answer is not None and task is not None and not task.done()

    def _update_title(self, title: str) -> None:
        label = self._notebook.query_one("#thread-title", Label)
        label.update(title)
        label.tooltip = title

    async def _refresh_threads(self) -> None:
        try:
            await self._reload_threads()
        except Exception:
            logger.opt(exception=True).warning("thread list refresh failed")

    async def _reload_threads(self) -> None:
        list_view = self._notebook.query_one("#threads", ListView)
        conversations = await asyncio.to_thread(
            self.store.list_conversations, self.user.id, limit=30
        )
        self._thread_ids = [conversation.id for conversation in conversations]
        self._thread_titles = [conversation.title for conversation in conversations]
        await list_view.clear()
        await list_view.extend(
            ListItem(
                Horizontal(
                    Label(
                        "▎" if record.id == self.conversation.id else "",
                        classes="thread-marker",
                    ),
                    Label(record.title, classes="thread-name", markup=False),
                    classes="turn-heading",
                ).with_tooltip(record.title),
                classes="-current" if record.id == self.conversation.id else None,
            )
            for record in conversations
        )
        if self.conversation.id in self._thread_ids:
            list_view.index = self._thread_ids.index(self.conversation.id)

    async def action_delete_thread(self) -> None:
        """Delete the sidebar-highlighted thread (DEL twice to confirm)."""
        if self._turn_active:
            self._set_status("Cancel the current turn before deleting a thread.")
            return
        list_view = self._notebook.query_one("#threads", ListView)
        index = list_view.index
        if index is None or not (0 <= index < len(self._thread_ids)):
            self._set_status("no thread selected in the sidebar")
            return
        thread_id = self._thread_ids[index]
        title = (
            self._thread_titles[index]
            if index < len(self._thread_titles)
            else thread_id[:8]
        )
        if self._pending_delete != thread_id:
            self._confirm_delete(thread_id)
            return
        self._confirm_delete()
        try:
            await self.engine.delete(thread_id)
            if thread_id == self.conversation.id:
                conversation = await asyncio.to_thread(
                    self.store.create_conversation, self.user.id
                )
                await self._show_thread(conversation)
            else:
                await self._refresh_threads()
        except Exception:
            # Deleting/creating must not exit the app on a store error;
            # the status line keeps the user informed.
            logger.bind(thread_id=thread_id).opt(exception=True).error(
                "thread delete failed"
            )
            self._set_status("Could not delete this thread", error=True)
            return
        self._set_status(f"deleted '{title}'")

    def _set_new_reply_visible(self, visible: bool) -> None:
        if self._new_reply_button is None or visible == self._new_reply_visible:
            return
        self._new_reply_visible = visible
        self._new_reply_button.display = visible

    def _show_new_reply_cue(self) -> None:
        chat = self._chat_view
        if chat is None:
            return
        # Scrolling up during a turn releases the anchor without clearing it.
        released = getattr(chat, "_anchor_released", False)
        away = bool(released) and not chat.is_vertical_scroll_end
        self._set_new_reply_visible(away)

    @on(Button.Pressed, "#new-reply")
    def action_jump_to_latest(self) -> None:
        chat = self._chat_view
        if chat is not None:
            chat.anchor()
            chat.scroll_end(animate=False)
        self._set_new_reply_visible(False)
        self._notebook.query_one("#prompt", PromptArea).focus()

    def _session(self) -> SessionPanel:
        return self._notebook.query_one("#session", SessionPanel)

    def _model_label(self, state: str = "idle") -> Content:
        """``● model  ▾`` — one health dot, the model name, and dropdown cue."""
        dot = {
            "busy": ("◌ ", "$warning"),
            "error": ("● ", "$error"),
            "warning": ("● ", "$warning"),
            "checking": ("○ ", "$text-muted"),
        }.get(state, ("● ", "$success"))
        return Content.assemble(
            dot,
            self._model or "no model",
            ("  ▾", "$text-muted"),
        )

    def _set_state(self, state: str) -> None:
        try:
            button = self._notebook.query_one("#model", Button)
        except NoMatches:
            return
        label = self._model_label(state)
        self._ui_state = state
        button.label = label
        button.tooltip = self._model_tooltip(state)
        # width:auto measures once; keep the box in step with the label.
        button.styles.width = label.cell_length

    def _record_speed(self, metadata: dict[str, object]) -> bool:
        """Record decode speed from turn metadata; True when it was present."""
        tokens = metadata.get("completion_tokens")
        seconds = metadata.get("generation_seconds")
        if (
            isinstance(tokens, int)
            and tokens > 0
            and isinstance(seconds, (int, float))
            and seconds > 0
        ):
            self._speed = tokens / seconds
            self._speed_tokens = tokens
            self._speed_seconds = float(seconds)
            return True
        return False

    async def _refresh_capabilities(self) -> None:
        try:
            self._capabilities = await snapshot_capabilities(self.engine)
            # The snapshot can land after the app started closing.
            panels = self._notebook.query(SessionPanel)
            if not panels:
                return
            await panels.first().show_tools(tool_rows(self._capabilities))
            self._set_state(self._model_state())
        except Exception:
            logger.opt(exception=True).warning("capability refresh failed")

    async def _probe_endpoint(self) -> None:
        """Refresh the session endpoint row with one reachability probe."""
        epoch = self._endpoint_epoch
        try:
            status = await check_endpoint()
            if epoch != self._endpoint_epoch:
                return
            self._endpoint_status = status
            self._set_state(self._model_state())
            panels = self._notebook.query(SessionPanel)
            if not panels:
                return
            panels.first().show_endpoint(
                status.reachable,
                status.url,
                status.detail,
                status.authorized,
            )
            # A probe must never stomp the live turn status; the caller
            # already has a specific failure message in that case.
            if self._can_cancel():
                return
            if status.reachable is False:
                clear_endpoint_cache()
                self._set_status(
                    f"Model endpoint not reachable: {display_url(status.url)}",
                    error=True,
                )
            elif not status.authorized:
                clear_endpoint_cache()
                self._set_status(
                    f"Model endpoint rejected the API key: {display_url(status.url)}",
                    error=True,
                )
        except Exception:
            logger.opt(exception=True).warning("endpoint probe failed")

    def _mark_endpoint_usable(self) -> None:
        """A completed turn proves the endpoint works; drop a stale failure.

        The epoch bumps unconditionally: an in-flight probe started
        before this turn must not overwrite the just-proven status when
        it lands, even when no status row exists yet to rewrite.
        """
        self._endpoint_epoch += 1
        status = self._endpoint_status
        if status is None or status.usable or not status.url:
            # Nothing to rewrite on the panel, but probes older than
            # this turn are still obsolete.
            return
        self._endpoint_status = EndpointStatus(
            url=status.url,
            reachable=True,
            detail="last turn completed",
        )
        self._set_state(self._model_state())
        try:
            session = self._session()
        except NoMatches:
            return
        session.show_endpoint(True, status.url, "last turn completed")

    def _show_context(self) -> None:
        window = get_state().served_context_window() if self._model else None
        session = self._session()
        session.show_context(context_meter(self._prompt_tokens, window))
        session.show_speed(self._speed, self._speed_tokens, self._speed_seconds)

    async def _refresh_jobs(self) -> list[Job]:
        try:
            return await self._refresh_jobs_from_disk()
        except Exception:
            logger.opt(exception=True).warning("background job refresh failed")
            return []

    async def _refresh_jobs_from_disk(self) -> list[Job]:
        jobs = await asyncio.to_thread(list_jobs)
        running = {job.name for job in jobs if job.running}
        for name in sorted(self._running_jobs - running):
            self.notify(
                f"“{name}” finished. Ask Aria to read its output when you need it.",
                title="Background job done",
                timeout=8,
            )
        self._running_jobs = running
        panels = self._notebook.query(SessionPanel)
        if not panels:  # The timer can fire while the app closes.
            return jobs
        await panels.first().show_jobs(job_rows(jobs))
        if self._job_refresh is not None:
            if running:
                self._job_refresh.resume()
            else:
                self._job_refresh.pause()
        return jobs

    async def _switch_thread(self, thread_id: str) -> None:
        if thread_id == self.conversation.id:
            self.action_close_threads()
            return
        if self._turn_active:
            self._set_status("Wait for the current turn before switching threads.")
            return
        try:
            conversation = await asyncio.to_thread(
                self.store.get_conversation, thread_id
            )
        except Exception:
            logger.bind(thread_id=thread_id).opt(exception=True).warning(
                "thread switch failed"
            )
            self._set_status("Could not open this thread", error=True)
            return
        if conversation is None:
            self._set_status(f"thread not found: {thread_id}")
            return
        await self._show_thread(conversation)

    async def _show_thread(self, conversation: ConversationRecord) -> None:
        self.conversation = conversation
        self._confirm_delete()
        self._update_title(conversation.title)
        self._set_status()
        await self._notebook.query_one("#transcript", Vertical).remove_children()
        self._prompt_tokens = None
        self._speed = None
        self._speed_tokens = None
        self._speed_seconds = None
        self._history_messages = []
        self._history_cursor = 0
        self._last_failed = None
        self._table_status = False
        await self._load_transcript()
        await self._refresh_threads()
        await self._refresh_jobs()
        self.action_close_threads()
        self._update_hints()

    async def on_list_view_selected(self, event: ListView.Selected) -> None:
        index = event.index
        if 0 <= index < len(self._thread_ids):
            await self._switch_thread(self._thread_ids[index])

    def on_list_view_highlighted(self, event: ListView.Highlighted) -> None:
        index = event.list_view.index
        if self._pending_delete and (
            index is None
            or index >= len(self._thread_ids)
            or self._pending_delete != self._thread_ids[index]
        ):
            self._confirm_delete()

    async def on_prompt_area_submitted(self, event: PromptArea.Submitted) -> None:
        text = event.text.strip()
        if not text:
            return
        if self._turn_active:
            if text.startswith("/"):
                self._set_status("A turn is running. Commands are available after it.")
                return
            await self._steer(text)
            return
        self._notebook.query_one("#prompt", PromptArea).clear()
        if text.startswith("/"):
            await self._handle_command(text)
            return

        await self._start_turn(text)

    async def _steer(self, text: str) -> None:
        """Send a mid-turn message to the running agent."""
        if not self.engine.steer(self.conversation.id, text):
            self._set_status("A turn is running. Your draft is kept.")
            return
        self._notebook.query_one("#prompt", PromptArea).clear()
        self._locally_steered.append(text)
        await self._add_steer_prompt(text)
        self._set_status("Sent to Aria · steering the current turn")

    async def _start_turn(self, text: str, command: str | None = None) -> None:
        await self._notebook.query("#welcome").remove()
        self._notebook.query_one("#chat", VerticalScroll).anchor()
        await self._add_prompt(text)
        answer = TurnAnswer(self._turn_heading(show_timestamp=False), live=True)
        await self._notebook.query_one("#transcript", Vertical).mount(answer)
        self._active_answer = answer
        self._last_failed = (text, command)
        self._table_status = False
        self._turn_task = asyncio.create_task(self._run_turn(text, answer, command))
        self._set_status("Starting turn · Ctrl+C to cancel")
        self._update_send_button()
        self._update_enhance_button()
        self._update_mode_chips()
        self._update_hints()
        self.refresh_bindings()

    @on(Button.Pressed, ".retry-button")
    async def _retry_clicked(self, event: Button.Pressed) -> None:
        if isinstance(event.button, RetryButton):
            await self._retry(event.button.retry_text, event.button.retry_command)

    async def action_retry_turn(self) -> None:
        """Re-run the most recent failed prompt (bound to ``r``)."""
        if self._last_failed is not None:
            await self._retry(*self._last_failed)

    async def _retry(self, text: str, command: str | None) -> None:
        if self.screen is not self._notebook or self._turn_active:
            return
        await self._start_turn(text, command)

    @on(Button.Pressed, "#enhance")
    async def _enhance_clicked(self) -> None:
        await self.action_enhance_prompt()

    @on(Button.Pressed, "#send")
    async def _send(self) -> None:
        if self._turn_active:
            self.action_cancel_turn()
            return
        prompt = self._notebook.query_one("#prompt", PromptArea)
        prompt.focus()
        prompt.action_submit()

    @on(Button.Pressed, ".starter")
    def _pick_starter(self, event: Button.Pressed) -> None:
        assert event.button.id is not None
        index = int(event.button.id.rsplit("-", 1)[1])
        self._seed_prompt(_STARTERS[index][2])

    @on(Button.Pressed, "#model")
    def action_capabilities(self) -> None:
        if self.screen is self._notebook:
            self.push_screen(CapabilitiesScreen(self.engine))

    @on(Button.Pressed, ".evidence-button")
    def _inspect_answer(self, event: Button.Pressed) -> None:
        self.push_screen(
            EvidenceScreen(event.button.query_ancestor(TurnAnswer).artifacts)
        )

    async def on_markdown_link_clicked(self, event: Markdown.LinkClicked) -> None:
        """Dispatch an answer's links by scheme.

        ``aria-citation:`` anchors open the evidence screen focused on the
        numbered source, web links go to the platform browser, and markdown
        anchors scroll the answer in place.
        """
        answer = event.markdown.query_ancestor(TurnAnswer)
        if event.href.startswith("aria-citation:"):
            number = event.href.removeprefix("aria-citation:")
            if number.isascii() and number.isdecimal() and len(number) < 4:
                index = int(number) - 1
                if 0 <= index < len(answer.sources):
                    self.push_screen(EvidenceScreen(answer.artifacts, selected=index))
        elif event.href.startswith(("https://", "http://")):
            await asyncio.to_thread(self.open_url, event.href)
        elif event.href.startswith("#"):
            event.markdown.goto_anchor(event.href[1:])

    async def _handle_command(self, text: str) -> None:
        command, _, _ = text.partition(" ")
        command = command.lower()
        if command in {"/quit", "/exit"}:
            await self.action_quit()
            return
        if command == "/help":
            self.action_help()
            return
        if command == "/new":
            await self.action_new_thread()
            return
        if command == "/threads":
            self._focus_threads()
            return
        if command in {"/jobs", "/tasks"}:
            await self.action_show_jobs()
            return
        if command == "/theme":
            self.action_choose_theme()
            return
        if command in {"/keys", "/shortcuts"}:
            self.action_help()
            return
        if command == "/knowledge":
            if not KnowledgeHub.enabled:
                self._set_status(
                    "Knowledge hub is disabled — set ARIA_KNOWLEDGE_ENABLED=true"
                )
                return
            argument = text.partition(" ")[2].strip().lower()
            if argument in {"on", "use"}:
                self._knowledge_next_turn = True
                self._set_status("Knowledge grounding on for next turn")
                self._update_mode_chips()
            elif argument == "off":
                self._knowledge_next_turn = False
                self._set_status("Knowledge grounding off")
                self._update_mode_chips()
            else:
                self.action_knowledge()
            return
        if command == "/research":
            argument = text.partition(" ")[2].strip()
            if not argument:
                self._set_status("Usage: /research <question>")
                return
            await self._start_turn(argument, command="research")
            return
        if command == "/enhance":
            self.action_toggle_enhance()
            return
        if command == "/memory":
            self.action_memory()
            return
        self._set_status(f"unknown command: {command}")

    async def _run_turn(
        self, text: str, answer: TurnAnswer, command: str | None = None
    ) -> None:
        thread_id = self.conversation.id
        try:
            attachments = await asyncio.to_thread(_attachments_from_text, text)
            processed, images = await asyncio.to_thread(
                process_attachments, tuple(attachments), thread_id
            )
            # Compose turn modes: explicit command first, then the toggles
            # the user armed for this turn. Both toggles can apply at once.
            modes: list[str] = [part for part in (command or "").split(",") if part]
            if self._knowledge_next_turn and "knowledge" not in modes:
                modes.append("knowledge")
            if self._enhance_next_turn and "enhance" not in modes:
                modes.append("enhance")
            self._enhance_next_turn = False
            self._knowledge_next_turn = False
            self._update_mode_chips()
            # Retry must re-run the composed modes, not just the raw command.
            self._last_failed = (text, ",".join(modes) or None)
            request = TurnRequest(
                thread_id=thread_id,
                user_id=self.user.identifier,
                text=text,
                command=",".join(modes) or None,
                attachment_paths=tuple(processed),
                image_data=tuple(images),
            )
            async with aclosing(self.engine.run_turn(request)) as stream:
                async for event in stream:
                    await self._handle_event(event, answer)
        except asyncio.CancelledError:
            if not answer.finished:
                self._active_answer = None
                self._set_status("Turn cancelled")
                # A cancelled turn's error notice is not retryable, so a stale
                # prompt/command pair must not stay armed for the `r` binding.
                self._last_failed = None
                await self._show_turn_error(answer, "cancelled", cancelled=True)
            raise
        except Exception as exc:
            logger.bind(thread_id=thread_id).opt(exception=True).error("turn failed")
            self._active_answer = None
            self._set_status("Turn failed", error=True)
            await self._show_turn_error(answer, str(exc), retryable=True)
        finally:
            self._active_answer = None
            self._turn_task = None
            self._locally_steered.clear()
            if self.screen_stack:
                try:
                    if self._ui_state == "busy":
                        self._set_status()
                    self.refresh_bindings()
                    self._update_send_button()
                    self._update_hints()
                    self._set_new_reply_visible(False)
                    await self._refresh_jobs()
                    self.run_worker(
                        self._refresh_capabilities(), exclusive=True, group="session"
                    )
                except Exception:
                    logger.opt(exception=True).warning("turn cleanup failed")

    async def _handle_event(self, event: TurnEvent, answer: TurnAnswer) -> None:
        activity_was_visible = answer.activity.display
        if isinstance(event, ThinkingDelta):
            if await answer.think():
                self._set_status("Thinking · Ctrl+C to cancel")
        elif isinstance(event, AnswerDelta):
            if not answer.started_writing:
                answer.started_writing = True
                self._set_status("Writing · Ctrl+C to cancel")
            answer.buffer(event.text)
            if answer.streaming_table != self._table_status:
                self._table_status = answer.streaming_table
                self._set_status(
                    "Writing table · Ctrl+C to cancel"
                    if self._table_status
                    else "Writing · Ctrl+C to cancel"
                )
            self._show_new_reply_cue()
        elif isinstance(event, ToolCallStarted):
            await answer.flush()
            label = event.label or event.name
            self._set_status(label)
            await answer.start_step(event.tool_id, label)
        elif isinstance(event, ToolCallFinished):
            await answer.flush()
            # Fallback label is the human-facing "Tool": a raw provider
            # tool id (e.g. "call_abc123") says nothing to the user.
            await answer.finish_step(event.tool_id, "Tool", error=event.is_error)
            self._set_status("Working · Ctrl+C to cancel")
        elif isinstance(event, ArtifactCreated):
            answer.artifacts.append(event.artifact)
        elif isinstance(event, Steered):
            if event.text in self._locally_steered:
                self._locally_steered.remove(event.text)
            else:
                await self._add_steer_prompt(event.text)
            self._set_status("Steering received · Ctrl+C to cancel")
        elif isinstance(event, ThreadRenamed):
            if event.thread_id == self.conversation.id:
                self.conversation = replace(self.conversation, title=event.title)
                self._update_title(event.title)
            # No sidebar refresh here: within a turn, TurnFinished always
            # follows and refreshes once — refreshing twice rebuilds the
            # whole thread list per turn.
        elif isinstance(event, TurnFinished):
            await answer.finish_answer(event.answer_text)
            self._active_answer = None
            self._last_failed = None
            tokens = event.metadata.get("prompt_tokens")
            if isinstance(tokens, int):
                self._prompt_tokens = tokens
            self._record_speed(event.metadata)
            self._show_context()
            self._set_status()
            self._mark_endpoint_usable()
            self.refresh_bindings()
            # Buttons/status update before the (awaiting) thread refresh:
            # while it runs, _turn_active must already read as false so
            # Enter is accepted and Stop is gone.
            self._update_send_button()
            self._update_hints()
            await self._refresh_threads()
        elif isinstance(event, TurnFailed):
            self._active_answer = None
            if event.cancelled:
                # A cancelled turn's notice is not retryable; keep `r` honest.
                self._last_failed = None
            # A user-initiated cancel is not an error state: no -error
            # status class, no persistent error dot.
            self._set_status(
                "Turn cancelled" if event.cancelled else "Turn failed",
                error=not event.cancelled,
            )
            await self._show_turn_error(
                answer,
                event.error,
                cancelled=event.cancelled,
                retryable=not event.cancelled,
            )
            # A failed turn is the right moment to refresh endpoint health,
            # but a user cancel says nothing about it.
            if not event.cancelled:
                self.run_worker(
                    self._probe_endpoint(), exclusive=True, group="endpoint"
                )
        if isinstance(event, (TurnFinished, TurnFailed)):
            self._update_send_button()
            self._update_hints()
        elif not activity_was_visible and answer.activity.display:
            self._update_hints()

    def _nearby_answer(self, selector: str) -> TurnAnswer | None:
        chat = self._notebook.query_one("#chat", VerticalScroll)
        # A focused disclosure wins. Otherwise prefer the last applicable turn in view.
        widgets = [
            widget
            for widget in chat.query(selector)
            if widget.display
            and isinstance(widget.parent, Widget)
            and widget.parent.display
        ]
        focused = self.focused
        visible = [
            widget for widget in widgets if chat.content_region.overlaps(widget.region)
        ]
        if focused in widgets and isinstance(focused, Widget):
            return focused.query_ancestor(TurnAnswer)
        candidates = visible or widgets
        return candidates[-1].query_ancestor(TurnAnswer) if candidates else None

    def action_inspect_evidence(self) -> None:
        if self.screen is not self._notebook:
            return
        answer = self._nearby_answer(".evidence-button")
        if answer is not None and answer.artifacts:
            self.push_screen(EvidenceScreen(answer.artifacts))
        else:
            self._set_status("No sources or artifacts in this thread yet.")

    def action_toggle_activity(self) -> None:
        if self.screen is not self._notebook:
            return
        answer = self._nearby_answer(".activity CollapsibleTitle")
        if answer is not None:
            answer.toggle_activity()
        else:
            self._set_status("No activity in this thread yet.")

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Enable key bindings from live UI state.

        Cancel stays available so it can explain when nothing is running;
        delete needs the thread list focused, closing the sidebar needs the
        drawer open or the list focused, and retry needs a failed turn.
        """
        if action == "retry_turn":
            return (
                self.screen is self._notebook
                and self._last_failed is not None
                and not self._turn_active
            )
        if action == "delete_thread":
            return self.focused is not None and self.focused.id == "threads"
        if action == "close_threads":
            return self.screen is self._notebook and (
                self._notebook.query_one("#sidebar", Vertical).has_class("-open")
                or (self.focused is not None and self.focused.id == "threads")
            )
        return super().check_action(action, parameters)

    def action_cancel_turn(self) -> None:
        """Cancel the in-flight turn task, keeping any partial answer shown."""
        if self.screen is not self._notebook and not self._can_cancel():
            return
        task = self._turn_task
        if not self._can_cancel() or task is None:
            self._set_status("Nothing is running · Ctrl+Q quits")
            return
        if task.cancelling():
            return
        task.cancel()
        self._set_status("Cancelling…")

    async def action_new_thread(self) -> None:
        if self._turn_active:
            self._set_status("Cancel the current turn before starting a new thread.")
            return
        try:
            conversation = await asyncio.to_thread(
                self.store.create_conversation, self.user.id
            )
        except Exception:
            logger.opt(exception=True).warning("new thread creation failed")
            self._set_status("Could not start a new thread", error=True)
            return
        await self._show_thread(conversation)

    def _focus_threads(self) -> None:
        sidebar = self._notebook.query_one("#sidebar", Vertical)
        sidebar.remove_class("-hidden")
        # -open is a compact-drawer modifier: adding it on a wide layout
        # leaves a stale class that re-opens the drawer on the next
        # resize to compact.
        if self.screen.has_class("-compact"):
            sidebar.add_class("-open")
        self._notebook.query_one("#threads", ListView).focus()

    @on(Button.Pressed, "#close-threads")
    def action_close_threads(self) -> None:
        self._notebook.query_one("#sidebar", Vertical).remove_class("-open")
        if self._pending_delete is not None:
            self._confirm_delete()
        self._notebook.query_one("#prompt", PromptArea).focus()

    def action_toggle_sidebar(self) -> None:
        sidebar = self._notebook.query_one("#sidebar", Vertical)
        if self._notebook.has_class("-compact"):
            if sidebar.has_class("-open"):
                self.action_close_threads()
            else:
                self._focus_threads()
        elif sidebar.has_class("-hidden"):
            self._focus_threads()
        else:
            sidebar.add_class("-hidden")
            self.action_close_threads()

    def action_choose_theme(self) -> None:
        if self.screen is self._notebook:
            self.push_screen(ThemePicker(self.theme))

    def action_help(self) -> None:
        if self.screen is self._notebook:
            self.push_screen(HelpScreen())

    def action_help_key(self) -> None:
        """Press ?: type it into a non-empty draft, otherwise open Help."""
        try:
            prompt = self._notebook.query_one("#prompt", PromptArea)
        except NoMatches:
            prompt = None
        if prompt is not None and prompt.has_focus and prompt.text:
            prompt.insert("?")
            return
        self.action_help()

    def action_knowledge(self) -> None:
        if not KnowledgeHub.enabled:
            self._set_status(
                "Knowledge hub is disabled — set ARIA_KNOWLEDGE_ENABLED=true"
            )
            return
        if self.screen is self._notebook:
            self.push_screen(KnowledgeScreen())

    def action_memory(self) -> None:
        if self.screen is self._notebook:
            self.push_screen(MemoryScreen(self.user.identifier))

    def action_toggle_knowledge(self) -> None:
        if not KnowledgeHub.enabled:
            self._set_status(
                "Knowledge hub is disabled — set ARIA_KNOWLEDGE_ENABLED=true"
            )
            return
        self._knowledge_next_turn = not self._knowledge_next_turn
        state = "on" if self._knowledge_next_turn else "off"
        self._set_status(f"Knowledge grounding {state} for next turn")
        self._update_mode_chips()

    def action_toggle_enhance(self) -> None:
        self._enhance_next_turn = not self._enhance_next_turn
        state = "on" if self._enhance_next_turn else "off"
        self._set_status(f"Prompt enhancement {state} for next turn")
        self._update_mode_chips()

    @on(Button.Pressed, "#chip-knowledge")
    def _knowledge_chip_clicked(self) -> None:
        self.action_toggle_knowledge()

    @on(Button.Pressed, "#chip-enhance")
    def _enhance_chip_clicked(self) -> None:
        self.action_toggle_enhance()

    async def action_enhance_prompt(self) -> None:
        """Rewrite the current draft in place with the prompt enhancer.

        The enhancer call (up to 30s model round-trip) runs in a worker:
        awaiting it inline inside a priority binding would freeze the
        whole UI pump for its duration.
        """
        if self.screen is not self._notebook or self._enhance_running:
            return
        prompt = self._notebook.query_one("#prompt", PromptArea)
        text = prompt.text.strip()
        if not text:
            self._set_status("Type a prompt before enhancing.")
            return
        self._enhance_running = True
        self._update_enhance_button(disabled=True)
        self._set_status("Enhancing prompt…")
        self.run_worker(
            self._enhance(prompt, text, self.conversation.id),
            group="enhance",
            exclusive=True,
        )

    async def _enhance(self, prompt: PromptArea, text: str, thread_id: str) -> None:
        """Worker body: enhance *text* and apply it while it is still current."""
        try:
            enhanced, meta = await enhance_prompt(text, "enhance")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.opt(exception=True).warning("prompt enhancement failed")
            self._set_status(f"Enhancement failed: {exc}")
            return
        finally:
            self._enhance_running = False
            self._update_enhance_button()
        # Apply only when neither the draft nor the thread changed while
        # the enhancer ran; otherwise queued keystrokes would replay into
        # stale text.
        if self.conversation.id != thread_id or prompt.text.strip() != text:
            self._set_status("Prompt changed while enhancing; original kept.")
            return
        if meta.get("prompt_enhanced") and enhanced.strip() != text:
            prompt.load_text(enhanced)
            prompt.cursor_position = len(enhanced)
            prompt.focus()
            self._set_status("Prompt enhanced.")
        else:
            self._set_status("Prompt unchanged (enhancer unavailable).")

    def action_rename_thread(self) -> None:
        if self.screen is not self._notebook:
            return
        if self._turn_active:
            self._set_status("Wait for the current turn before renaming the thread.")
            return
        self.push_screen(
            RenameThreadScreen(self.conversation.title),
            self._rename_closed,
        )

    def _rename_closed(self, title: str | None) -> None:
        if title is None or title == self.conversation.title:
            return
        self.run_worker(self._rename_thread(title), group="thread", exclusive=True)

    async def _rename_thread(self, title: str) -> None:
        conversation_id = self.conversation.id
        try:
            renamed = await asyncio.to_thread(
                self.store.rename_conversation, conversation_id, title
            )
            if not renamed:
                self._set_status("Could not rename this thread.", error=True)
                return
            updated = await asyncio.to_thread(
                self.store.get_conversation, conversation_id
            )
            if updated is not None and self.conversation.id == conversation_id:
                # Only retarget the UI when the user has not switched to
                # another thread while the DB round-trips were in flight.
                self.conversation = updated
                self._update_title(title)
                self._set_status(f"Renamed thread to '{title}'")
            await self._refresh_threads()
        except Exception:
            logger.bind(thread_id=conversation_id).opt(exception=True).error(
                "thread rename failed"
            )
            self._set_status("Could not rename this thread.", error=True)

    async def on_key(self, event: events.Key) -> None:
        if event.character == "?" and not isinstance(self.focused, (Input, TextArea)):
            event.prevent_default()
            event.stop()
            self.action_help()

    def action_scroll_chat(self, direction: int) -> None:
        chat = self._notebook.query_one("#chat", VerticalScroll)
        if direction < 0:
            chat.scroll_page_up(animate=False)
        else:
            chat.scroll_page_down(animate=False)

    async def action_show_jobs(self) -> None:
        if await self._refresh_jobs():
            self._focus_threads()
        else:
            self._set_status("No background jobs. Aria starts them for long work.")

    async def action_quit(self) -> None:
        task = self._turn_task
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await super().action_quit()


def _ensure_utf8_rendering() -> bool:
    """Best-effort UTF-8 switch for the Textual render stream.

    Textual paints through ``sys.__stderr__``, whose encoding follows the
    process locale; under ``LC_ALL=C`` it is ASCII and every non-ASCII
    glyph is dropped on write. Switching the stream to UTF-8 keeps emoji
    and symbols renderable even when the terminal locale is misconfigured.

    Returns:
        True when the locale encoding was not UTF-8, i.e. the user should
        be told to fix their locale.
    """
    stream = sys.__stderr__
    if not isinstance(stream, io.TextIOWrapper):
        return False
    if (stream.encoding or "").lower().startswith("utf"):
        return False
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except (ValueError, OSError):
        logger.warning("could not switch the render stream to UTF-8")
    return True


async def run_tui(
    engine: ConversationEngine,
    store: ConversationStore,
    user: UserRecord,
    conversation: ConversationRecord,
) -> None:
    """Run the TUI until the user quits."""
    locale_hint = _ensure_utf8_rendering()
    state = get_state()
    app = AriaTUI(
        engine,
        store,
        user,
        conversation,
        model=state.llm.model if state.llm else None,
        locale_hint=locale_hint,
    )
    await app.run_async()

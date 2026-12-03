"""The notebook's always-visible session panel: model, tools, background jobs.

Everything here is read from state Aria already holds — the capability
snapshot, the last turn's token usage, and the ``ax processes`` registry.
Nothing starts a service, probes a server, or runs a tool.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from textual.app import ComposeResult
from textual.containers import Vertical
from textual.content import Content
from textual.widgets import Button, Label

from aria.core.capabilities import Capability, Status
from aria.core.jobs import Job, elapsed

# One row per capability, in reading order. Each label names what the user
# gets, not the component that provides it.
_ROWS: tuple[tuple[str, str], ...] = (
    ("Web search", "Web search"),
    ("Browser", "Browser"),
    ("Documents", "PDF conversion"),
    ("Image OCR", "Image OCR"),
    ("Knowledge", "Knowledge hub"),
    ("Voice", "Audio transcription"),
    ("Vision", "Vision"),
)

# Optional add-ons. When one is simply not installed its row reads "off"
# (the tooltip carries the install command) instead of raising a warning.
_OPTIONAL = {"Browser", "Image OCR", "Audio transcription"}

_OK = {Status.LOADED, Status.AVAILABLE, Status.ENABLED, Status.CONNECTED}
_OFF = {Status.DISABLED, Status.NOT_CONFIGURED}
_PENDING = {Status.NOT_CHECKED, Status.CHECKING}


@dataclass(frozen=True, slots=True)
class Row:
    """One line of the panel: glyph, name, short state, tone, and tooltip."""

    glyph: str
    name: str
    state: str
    tone: str  # ok | off | fix | wait | live
    detail: str = ""


def _not_installed(item: Capability) -> bool:
    detail = item.detail.lower()
    return any(
        phrase in detail
        for phrase in ("not installed", "isn't installed", "missing", "run aria")
    )


def _short_reason(item: Capability) -> str:
    detail = item.detail.lower()
    if "isn't running" in detail or "not running" in detail:
        return "not running"
    if _not_installed(item):
        return "not installed"
    if "wasn't found" in detail:
        return "not found"
    return "unavailable"


def _row(label: str, item: Capability) -> Row:
    if item.status in _OK:
        return Row("●", label, "", "ok", item.detail)
    if item.status in _PENDING:
        return Row("◌", label, "first turn", "wait", item.detail)
    if item.status in _OFF:
        return Row("○", label, "off", "off", item.detail)
    if item.name in _OPTIONAL and _not_installed(item):
        return Row("○", label, "not installed", "off", item.detail)
    return Row("▲", label, _short_reason(item), "fix", item.detail)


def tool_rows(groups: dict[str, list[Capability]]) -> list[Row]:
    """Turn the capability snapshot into a handful of glanceable rows."""
    by_name = {item.name: item for rows in groups.values() for item in rows}
    rows: list[Row] = []
    skip: set[str] = set()
    direct = by_name.get("Direct tools")
    if direct is not None and direct.status is Status.UNAVAILABLE:
        # Without the dispatcher every research row fails for the same reason.
        rows.append(Row("▲", "Tools", "not loaded", "fix", direct.detail))
        skip = {
            "Web search",
            "Browser",
            "PDF conversion",
            "Image OCR",
            "Audio transcription",
        }
    rows.extend(
        _row(label, by_name[name])
        for label, name in _ROWS
        if name in by_name and name not in skip
    )
    integrations = [
        item
        for item in groups.get("MCP integrations", [])
        if item.status is not Status.NOT_CONFIGURED
    ]
    rows.extend(_row(item.name, item) for item in integrations[:3])
    if len(integrations) > 3:
        rows.append(Row(" ", f"+{len(integrations) - 3} integrations", "", "off"))
    return rows


def attention_count(groups: dict[str, list[Capability]]) -> int:
    """How many rows need the user to fix something."""
    return sum(1 for row in tool_rows(groups) if row.tone == "fix")


def job_rows(jobs: Iterable[Job]) -> list[Row]:
    rows = []
    for job in list(jobs)[:4]:
        if job.running:
            rows.append(Row("◐", job.name, elapsed(job), "live", job.command))
        else:
            rows.append(Row("✓", job.name, "done", "off", job.command))
    return rows


def _k(value: int) -> str:
    """Token counts in binary thousands, as context windows are advertised."""
    if value >= 10 * 1024:
        return f"{round(value / 1024)}k"
    if value >= 1024:
        return f"{value / 1024:.1f}".rstrip("0").rstrip(".") + "k"
    return str(value)


def context_meter(prompt_tokens: int | None, window: int | None, width: int = 8) -> str:
    """``6.1k / 33k ▰▰▱▱▱▱▱▱`` — empty when either number is unknown."""
    if not prompt_tokens or not window:
        return ""
    filled = max(1, round(min(1.0, prompt_tokens / window) * width))
    bar = "▰" * filled + "▱" * (width - filled)
    return f"{_k(prompt_tokens)} / {_k(window)}  {bar}"


class SessionPanel(Vertical):
    """Model, context, tool health, and background jobs at a glance."""

    def compose(self) -> ComposeResult:
        yield Label("SESSION", classes="section")
        yield Button("", id="session-model", classes="quiet-button")
        yield Label("", id="session-context", classes="session-row -off")
        yield Vertical(id="session-tools")
        with Vertical(id="session-jobs-section"):
            yield Label("BACKGROUND", classes="section")
            yield Vertical(id="session-jobs")

    def show_model(self, model: str | None, mode: str) -> None:
        button = self.query_one("#session-model", Button)
        button.label = Content.assemble(
            ("● ", "$success") if model else ("▲ ", "$error"),
            (model or "No model loaded", "bold" if model else ""),
        )
        button.tooltip = f"{mode} model · open Capabilities for details"

    def show_context(self, meter: str) -> None:
        label = self.query_one("#session-context", Label)
        label.update(Content.assemble(("context ", "$text-muted"), meter))
        label.display = bool(meter)

    async def show_tools(self, rows: list[Row]) -> None:
        await self._fill(self.query_one("#session-tools", Vertical), rows)

    async def show_jobs(self, rows: list[Row]) -> None:
        self.query_one("#session-jobs-section").display = bool(rows)
        await self._fill(self.query_one("#session-jobs", Vertical), rows)

    @staticmethod
    async def _fill(container: Vertical, rows: list[Row]) -> None:
        widgets = [
            Label(
                Content.assemble(
                    f"{row.glyph} ",
                    row.name,
                    (f" · {row.state}" if row.state else "", "$text-muted"),
                ),
                classes=f"session-row -{row.tone}",
                markup=False,
            ).with_tooltip(row.detail or row.name)
            for row in rows
        ]
        async with container.batch():
            await container.remove_children()
            await container.mount_all(widgets)

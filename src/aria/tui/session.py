"""The notebook's always-visible session panel: context, tools, background jobs.

Everything here is read from state Aria already holds — the capability
snapshot, the last turn's token usage, and the ``ax processes`` registry.
Nothing starts a service, probes a server, or runs a tool.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from urllib.parse import urlparse

from textual.app import ComposeResult
from textual.containers import Vertical
from textual.content import Content
from textual.css.query import NoMatches
from textual.widgets import Label

from aria.core.capabilities import Capability, Status
from aria.core.jobs import Job, elapsed
from aria.llm.health import display_url

# One row per capability, in reading order. Each label names what the user
# gets, not the component that provides it.
_ROWS: tuple[tuple[str, str], ...] = (
    ("Web search", "Web search"),
    ("Browser", "Browser"),
    ("Documents", "PDF conversion"),
    ("Image OCR", "Image OCR"),
    ("Knowledge", "Knowledge hub"),
    ("Vision", "Vision"),
)

# Optional add-ons. When one is simply not installed its row reads "off"
# (the tooltip carries the install command) instead of raising a warning.
_OPTIONAL = {"Browser", "Image OCR"}

_OK = {Status.LOADED, Status.AVAILABLE, Status.ENABLED, Status.CONNECTED}
_OFF = {Status.DISABLED, Status.NOT_CONFIGURED}
_PENDING = {Status.NOT_CHECKED, Status.CHECKING}
_ATTENTION = {"fix"}


@dataclass(frozen=True, slots=True)
class Row:
    """One line of the panel: glyph, name, short state, tone, and tooltip."""

    glyph: str
    name: str
    state: str
    tone: str  # ok | off | fix | wait | live
    detail: str = ""
    extra_class: str = ""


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
        state = "checking" if item.status is Status.CHECKING else "not checked"
        return Row("◌", label, state, "wait", item.detail)
    if item.status in _OFF:
        state = "disabled" if item.status is Status.DISABLED else "not configured"
        return Row("○", label, state, "off", item.detail)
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
    # Broken integrations must be surfaced before the display cap: a fix
    # needed on the fourth integration is invisible if truncation wins.
    integrations.sort(key=lambda item: item.status is not Status.UNAVAILABLE)
    rows.extend(_row(item.name, item) for item in integrations[:3])
    if len(integrations) > 3:
        rows.append(Row(" ", f"+{len(integrations) - 3} integrations", "", "off"))
    return rows


def attention_count(groups: dict[str, list[Capability]]) -> int:
    """How many rows need the user to fix something."""
    return sum(1 for row in tool_rows(groups) if row.tone == "fix")


def job_rows(jobs: Iterable[Job]) -> list[Row]:
    """Up to four rows of running and recently finished jobs."""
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


_PARTIAL = "▏▎▍▌▋▊▉"


def context_meter(
    prompt_tokens: int | None, window: int | None, width: int = 10
) -> Content:
    """A charge-style context meter: ``◈ 18k/128k  █▋░░░░░░░░ 14%``.

    The leading glyph and fill shift from muted to warning to error as the
    window fills. Unknown counts render as a quiet placeholder.

    Args:
        prompt_tokens: Tokens used by the last turn, if known.
        window: The model's context window, if known.
        width: Number of cells in the charge bar.

    Returns:
        Styled content suitable for a one-row ``Label``.
    """
    if not prompt_tokens or not window:
        return Content.assemble(("◈ ", "$text-muted"), ("—", "$text-muted"))
    ratio = min(1.0, prompt_tokens / window)
    tone = "$error" if ratio >= 0.9 else "$warning" if ratio >= 0.7 else "$text-muted"
    units = ratio * width
    full = min(width, int(units))
    cells: list[tuple[str, str]] = [("█", tone)] * full
    if full < width and units - full > 0.05:
        partial = _PARTIAL[min(len(_PARTIAL) - 1, int((units - full) * len(_PARTIAL)))]
        cells.append((partial, tone))
    cells.extend([("░", "$border-blurred")] * (width - len(cells)))
    return Content.assemble(
        ("◈ ", tone),
        (_k(prompt_tokens), "$foreground"),
        ("/", "$text-muted"),
        (_k(window), "$text-muted"),
        "  ",
        *cells,
        (f"\u200c {round(ratio * 100)}%", tone),
    )


class SessionPanel(Vertical):
    """Context, tool health, and background jobs at a glance.

    Only tools that need attention are listed; the capabilities screen holds
    the full inventory.
    """

    _jobs_signature: tuple[tuple[str, str, str, str, str], ...] | None = None
    _tools_signature: tuple[tuple[str, str, str, str, str, str], ...] | None = None

    def compose(self) -> ComposeResult:
        yield Label("SESSION", classes="section")
        yield Label(
            Content.assemble(
                ("◌ ", "$text-muted"), ("checking endpoint…", "$text-muted")
            ),
            id="session-endpoint",
            classes="session-row -off",
        )
        yield Label(
            Content.assemble(("◷ ", "$text-muted"), ("—", "$text-muted")),
            id="session-speed",
            classes="session-row -off",
        ).with_tooltip("Decode speed appears after the first completed turn")
        yield Label(
            Content.assemble(("◈ ", "$text-muted"), ("—", "$text-muted")),
            id="session-context",
            classes="session-row -off",
        )
        yield Vertical(id="session-tools")
        with Vertical(id="session-jobs-section"):
            yield Label("BACKGROUND", classes="section")
            yield Vertical(id="session-jobs")

    def show_endpoint(
        self,
        reachable: bool | None,
        url: str,
        detail: str,
        authorized: bool = True,
    ) -> None:
        """Show chat endpoint health; hidden until probed.

        ``reachable=None`` means the probe was inconclusive (timeout or
        configuration problem) and is rendered muted rather than as an
        outage. ``authorized=False`` marks a reachable server that rejected
        the configured credentials.
        """
        try:
            label = self.query_one("#session-endpoint", Label)
        except NoMatches:
            return
        try:
            parts = urlparse(url)
            host = parts.netloc.rsplit("@", 1)[-1] or url
        except ValueError:
            # Malformed configured URLs (e.g. bad IPv6 brackets) must not
            # abort the probe rendering — show the raw value muted.
            host = url or ""
        if not url:
            content = Content.assemble(
                ("• ", "$text-muted"),
                ("no endpoint — run aria init", "$text-muted"),
            )
        elif reachable is False:
            content = Content.assemble(
                ("✗ ", "$error"),
                (f"endpoint {host}", "$error"),
            )
        elif not authorized:
            content = Content.assemble(
                ("! ", "$warning"),
                (f"endpoint {host}", "$warning"),
            )
        elif reachable is None:
            content = Content.assemble(
                ("? ", "$text-muted"),
                (f"endpoint {host}", "$text-muted"),
            )
        else:
            content = Content.assemble(
                ("✓ ", "$text-muted"),
                (f"endpoint {host}", "$foreground"),
            )
        label.update(content)
        safe_url = display_url(url)
        label.tooltip = f"{safe_url} — {detail}" if safe_url else detail
        label.display = True

    def show_context(self, meter: Content) -> None:
        """Replace the context meter; the row stays reserved when unknown."""
        try:
            label = self.query_one("#session-context", Label)
        except NoMatches:
            return
        label.update(meter)
        label.tooltip = "Context window used / available"
        label.display = True

    def show_speed(
        self,
        tokens_per_second: float | None,
        completion_tokens: int | None = None,
        seconds: float | None = None,
    ) -> None:
        """Show the last measured decode rate, hiding the row when unknown."""
        try:
            label = self.query_one("#session-speed", Label)
        except NoMatches:
            return
        if tokens_per_second is None or tokens_per_second <= 0:
            label.update(Content.assemble(("◷ ", "$text-muted"), ("—", "$text-muted")))
            label.tooltip = "Decode speed appears after the first completed turn"
            label.display = True
            return
        value = (
            f"{tokens_per_second:.0f}"
            if tokens_per_second >= 10
            else f"{tokens_per_second:.1f}"
        )
        label.update(
            Content.assemble(
                ("◷ ", "$text-muted"),
                (value, "$foreground"),
                ("\u200c tok/s", "$text-muted"),
            )
        )
        detail = "Approximate decode speed for the last turn"
        if completion_tokens is not None and seconds is not None:
            detail += f" · {completion_tokens:,} tokens over {seconds:.1f}s"
        label.tooltip = detail
        label.display = True

    async def show_tools(self, rows: list[Row]) -> None:
        """Show failures plus a folded summary of healthy tools."""
        tools = self.query_one("#session-tools", Vertical)
        alerts = [row for row in rows if row.tone in _ATTENTION]
        ready = [row for row in rows if row.tone == "ok"]
        visible_rows = list(alerts)
        if ready:
            summary = Row(
                "✓",
                f"{len(ready)} tools ready",
                "",
                "off",
                "All listed tools are ready · F2 Capabilities for the full inventory",
                extra_class="session-more",
            )
            visible_rows.append(summary)
        # _refresh_capabilities runs at the end of every turn: skip the
        # remove/remount churn when alerts and the ready count did not change.
        signature = tuple(
            (row.glyph, row.name, row.state, row.tone, row.detail, row.extra_class)
            for row in visible_rows
        )
        if signature == self._tools_signature:
            return
        self._tools_signature = signature
        async with tools.batch():
            await tools.remove_children()
            if visible_rows:
                await tools.mount_all(self._labels(visible_rows, align=True))

    async def show_jobs(self, rows: list[Row]) -> None:
        """Show only the background jobs that the registry reports."""
        signature = tuple(
            (row.glyph, row.name, row.state, row.tone, row.detail) for row in rows
        )
        section = self.query_one("#session-jobs-section")
        visible = bool(rows)
        if signature == self._jobs_signature and section.display == visible:
            return
        self._jobs_signature = signature
        section.display = visible
        await self._fill(self.query_one("#session-jobs", Vertical), rows)

    @staticmethod
    def _labels(rows: list[Row], *, align: bool) -> list[Label]:
        labels: list[Label] = []
        for row in rows:
            classes = f"session-row -{row.tone}"
            if row.extra_class:
                classes += f" {row.extra_class}"
            labels.append(
                Label(
                    SessionPanel._content(row, align=align),
                    classes=classes,
                    markup=False,
                ).with_tooltip(row.detail or row.name)
            )
        return labels

    @staticmethod
    def _content(row: Row, *, align: bool) -> Content:
        if not align:
            return Content.assemble(
                f"{row.glyph} ",
                row.name,
                (f" · {row.state}" if row.state else "", "$text-muted"),
            )
        # A fixed name column keeps state words aligned for quick scanning.
        name = f"{row.name:<14}"
        if row.state:
            return Content.assemble(
                f"{row.glyph} {name}", (f" {row.state}", "$text-muted")
            )
        return Content(f"{row.glyph} {row.name}")

    @staticmethod
    async def _fill(container: Vertical, rows: list[Row]) -> None:
        async with container.batch():
            await container.remove_children()
            await container.mount_all(SessionPanel._labels(rows, align=False))

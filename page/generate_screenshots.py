"""Regenerate the landing-page TUI screenshots in ``page/`` (dark + light).

Renders the five gallery scenes headless with canned content, exports
Textual SVG screenshots with a substituted monospace font, and converts
them to PNG with ``rsvg-convert``:

    uv run python page/generate_screenshots.py

Writes ``page/tui-*.png`` and ``page/tui-*-light.png``; intermediates land
in ``page/_shots/`` (not committed). Update the width/height attributes in
``page/index.html`` whenever the PNG dimensions change.
"""

from __future__ import annotations

import asyncio
import re
import subprocess
import sys
from pathlib import Path

from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool
from textual.widgets import Label

import aria.tui.app as app_module
from aria.config.api import Vllm
from aria.core.capabilities import Capability, Status
from aria.core.engine import ConversationEngine
from aria.core.render import sources_footer
from aria.core.store.store import (
    ConversationRecord,
    ConversationStore,
    UserRecord,
)
from aria.llm.health import EndpointStatus
from aria.tui.app import AriaTUI
from aria.tui.transcript import EvidenceScreen, TurnAnswer

PAGE = Path(__file__).resolve().parent
SHOTS = PAGE / "_shots"

# The session panel lives in the sidebar; crop its cells out of the wide
# scene at the same 2x scale as the other shots (829x878 px).
SESSION_CROP_CELLS = (116, 3, 34, 18)
SESSION_GRID = (150, 50)  # cells, matching the session scene size


def _fake_healthy_runtime() -> None:
    """Make the session panel show a healthy machine.

    The headless run has no live vLLM endpoint and no tool services, so the
    real probes would paint error chrome (red endpoint, "tools not loaded").
    Patch the two probes at their app-module names: the UI code stays real.
    """

    async def snapshot(engine: object) -> dict[str, list[Capability]]:
        return {
            "Direct tools": [
                Capability("Direct tools", Status.LOADED, "Registered in the registry.")
            ],
            "Research tools": [
                Capability("Web search", Status.AVAILABLE, "Search providers ready."),
                Capability("Browser", Status.AVAILABLE, "Obscura is installed."),
                Capability(
                    "PDF conversion", Status.AVAILABLE, "MarkItDown is installed."
                ),
                Capability("Image OCR", Status.AVAILABLE, "Granite-Docling is ready."),
                Capability("Knowledge hub", Status.AVAILABLE, "12 documents indexed."),
                Capability("Vision", Status.ENABLED, "Image input is enabled."),
            ],
            "MCP integrations": [],
        }

    async def probe(api_base: str | None = None, **_: object) -> EndpointStatus:
        return EndpointStatus(
            url="http://localhost:9090/v1",
            reachable=True,
            detail="server is up",
            authorized=True,
        )

    app_module.snapshot_capabilities = snapshot
    app_module.check_endpoint = probe


ANSWER = (
    "## Solid-state battery roadmap\n\n"
    "Solid-state cells move from lab prototypes to pilot lines between "
    "**2027 and 2030**, with automotive qualification following "
    "[Nature Energy](https://www.nature.com/articles/s41560-026-ssb-roadmap).\n\n"
    "| Phase | Window | Status |\n| --- | --- | --- |\n"
    "| Pilot lines | 2026–2027 | Active |\n"
    "| Automotive qualification | 2028–2029 | Planned |\n"
    "| Volume production | 2030+ | Contested |\n\n"
    "Sulfide electrolytes lead on conductivity; oxide routes lead on "
    "stability [BloombergNEF](https://about.bnef.com/blog/).\n\n"
    "The remaining risk is cycle life under stack pressure, not cell energy "
    "density. Ask Aria to re-run the sourcing pass before quoting the volume "
    "dates." + sources_footer(["Nature Energy", "BloombergNEF"])
)


def _build() -> tuple[
    ConversationStore, UserRecord, ConversationRecord, ConversationEngine
]:
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    store = ConversationStore(engine=engine)
    store.initialize()
    user = store.create_user("local")
    for title in (
        "Podcast notes → brief",
        "Inbox triage script",
        "CUDA graphs on hybrid GDN",
    ):
        store.create_conversation(user.id, title=title)
    conversation = store.create_conversation(
        user.id, title="Solid-state battery roadmap"
    )

    store.append_message(
        conversation.id,
        "user",
        "What does the solid-state battery commercialization roadmap look like?",
    )
    msg = store.append_message(
        conversation.id,
        "assistant",
        ANSWER,
        metadata={
            "prompt_tokens": 32768,
            "completion_tokens": 80,
            "generation_seconds": 2.0,
            "has_thinking": True,
        },
    )
    store.add_tool_run(msg.id, tool_id="t1", name="ax", label="Search the web")
    store.add_tool_run(msg.id, tool_id="t2", name="ax", label="Fetch the report")
    store.add_artifact(
        msg.id,
        kind="citation",
        name="Nature Energy",
        url="https://www.nature.com/articles/s41560-026-ssb-roadmap",
    )
    store.add_artifact(
        msg.id, kind="citation", name="BloombergNEF", url="https://about.bnef.com/blog/"
    )
    store.add_artifact(
        msg.id,
        kind="file",
        name="roadmap.md",
        path="/home/miles/.aria/workspace/roadmap.md",
        mime="text/markdown",
    )
    return store, user, conversation, ConversationEngine(store)


def _fix_fonts(svg: str) -> str:
    """Point every font declaration at a locally installed monospace font."""
    svg = re.sub(
        r'font-family:\s*[^;"}]*', 'font-family: "Noto Sans Mono", monospace', svg
    )
    return re.sub(r'font-family="[^"]*"', 'font-family="Noto Sans Mono"', svg)


def _convert(
    name: str, zoom: float, *, crop_cells: tuple[int, int, int, int] | None = None
) -> None:
    svg = SHOTS / f"{name}.svg"
    png = PAGE / f"{name}.png"
    subprocess.run(
        ["rsvg-convert", "-z", str(zoom), str(svg), "-o", str(png)], check=True
    )
    if crop_cells is not None:
        # Export metrics of the session scene: 1829x1219 SVG px for the grid.
        cell_w = 1829 / SESSION_GRID[0]
        cell_h = 1219 / SESSION_GRID[1]
        x, y, w, h = crop_cells
        image = Image.open(png)
        image.crop(
            (
                round(x * cell_w * zoom),
                round(y * cell_h * zoom),
                round((x + w) * cell_w * zoom),
                round((y + h) * cell_h * zoom),
            )
        ).save(png)
    print(f"{name}.png {Image.open(png).size}")


async def _shoot(name: str, size: tuple[int, int], theme: str, scene: str) -> None:
    store, user, conversation, engine = _build()
    Vllm.chat_context_size = 131072
    app = AriaTUI(
        engine, store, user, conversation, model="Qwen3.6-35B-A3B", remote=True
    )
    app.animation_level = "none"
    async with app.run_test(size=size) as pilot:
        for _ in range(50):
            endpoint = app.query_one("#session-endpoint", Label)
            if "endpoint localhost" in str(endpoint.content):
                break
            await pilot.pause()
        await pilot.pause()
        if scene == "evidence":
            answer = list(app.query(TurnAnswer))[-1]
            app.push_screen(EvidenceScreen(answer.artifacts))
            await pilot.pause()
        app.theme = theme
        await pilot.pause()
        svg = _fix_fonts(app.export_screenshot())
        (SHOTS / f"{name}.svg").write_text(svg, encoding="utf-8")


async def _main() -> None:
    SHOTS.mkdir(exist_ok=True)
    _fake_healthy_runtime()
    scenes: list[tuple[str, tuple[int, int], str, str]] = [
        ("tui-notebook", (128, 46), "aria-ink", "notebook"),
        ("tui-notebook", (128, 46), "aria-paper", "notebook"),
        ("tui-answer", (122, 36), "aria-ink", "answer"),
        ("tui-answer", (122, 36), "aria-paper", "answer"),
        ("tui-evidence", (112, 30), "aria-ink", "evidence"),
        ("tui-evidence", (112, 30), "aria-paper", "evidence"),
        ("tui-session", SESSION_GRID, "aria-ink", "session"),
        ("tui-session", SESSION_GRID, "aria-paper", "session"),
        ("tui-compact", (52, 20), "aria-ink", "compact"),
        ("tui-compact", (52, 20), "aria-paper", "compact"),
    ]
    for base, size, theme, scene in scenes:
        name = base if theme == "aria-ink" else f"{base}-light"
        await _shoot(name, size, theme, scene)
    for name in ("tui-notebook", "tui-answer", "tui-evidence"):
        _convert(name, 1.65)
        _convert(f"{name}-light", 1.65)
    for name in ("tui-session", "tui-session-light"):
        _convert(name, 2, crop_cells=SESSION_CROP_CELLS)
    for name in ("tui-compact", "tui-compact-light"):
        _convert(name, 2)


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(_main())

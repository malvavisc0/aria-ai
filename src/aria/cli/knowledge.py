"""Knowledge hub CLI commands.

Enable/disable the hub, inspect status, and reindex documents.
"""

from __future__ import annotations

import json
from typing import Annotated, TypedDict, cast

import typer
from loguru import logger
from rich.console import Console
from rich.table import Table

from aria.bootstrap import env_path
from aria.helpers.dotenv import parse_dotenv, write_dotenv

app = typer.Typer(help="Knowledge hub (mini-RAG) — enable, status, and reindex.")

console = Console()


class ReindexResult(TypedDict, total=False):
    """Structured result returned by the indexer."""

    indexed: int
    skipped: list[dict[str, object]]
    forced: bool
    error: str


def _extract_data(payload: str) -> dict | None:
    """Return the data dict from a success envelope, or None on any failure."""
    try:
        envelope = json.loads(payload)
    except json.JSONDecodeError:
        return None
    if envelope.get("status") != "success":
        return None
    return envelope.get("data") or {}


def _docling_value(installed: bool) -> str:
    return (
        "[green]installed[/green]"
        if installed
        else "[red]NOT installed[/red] (Run: aria documents install)"
    )


def _render_status(payload: str) -> None:
    """Pretty-print the hub status; warn loudly if docling is missing."""
    data = _extract_data(payload)
    if data is None:
        typer.echo(payload)
        return
    if not data.get("enabled"):
        typer.echo("Knowledge hub: disabled (run: aria knowledge enable)")
        return
    last = data.get("last_index_at") or "never"
    skipped = data.get("skipped") or []
    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Property", style="cyan")
    table.add_column("Value")
    table.add_row("Directory", data.get("dir", ""))
    table.add_row("Collection", data.get("collection", ""))
    table.add_row("Docling worker", _docling_value(bool(data.get("docling_installed"))))
    table.add_row("Indexed files", str(data.get("indexed_files", 0)))
    table.add_row("Last index", str(last))
    console.print(table)
    if skipped:
        console.print(f"\n[yellow]⚠ {len(skipped)} file(s) skipped:[/yellow]")
        for s in skipped:
            console.print(
                f"  • {s.get('path', '')}  [dim]({s.get('reason', '')})[/dim]"
            )


def _set_enabled(enabled: bool) -> None:
    """Persist ``ARIA_KNOWLEDGE_ENABLED`` in the active ``.env`` file."""
    env_file = env_path()
    if not env_file.exists():
        console.print("[red]✗[/red] No .env found — run: aria init")
        raise typer.Exit(1)
    values, raw_lines = parse_dotenv(env_file)
    values["ARIA_KNOWLEDGE_ENABLED"] = "true" if enabled else "false"
    try:
        write_dotenv(env_file, values, raw_lines)
    except OSError as exc:
        console.print(f"[red]✗[/red] Could not update {env_file}: {exc}")
        raise typer.Exit(1) from exc
    state = "enabled" if enabled else "disabled"
    console.print(f"[green]✓[/green] Knowledge hub {state} in {env_file}")
    console.print(
        "[dim]Restart aria chat (or aria server if you use the API) to apply. "
        "Index documents with: aria knowledge reindex[/dim]"
    )


@app.command("enable")
def enable_cmd() -> None:
    """Enable the knowledge hub in the active .env file."""
    _set_enabled(True)


@app.command("disable")
def disable_cmd() -> None:
    """Disable the knowledge hub in the active .env file."""
    _set_enabled(False)


@app.command("status")
def status_cmd() -> None:
    """Show knowledge hub index status."""
    import asyncio

    from aria.tools.knowledge.functions import knowledge_status

    payload = asyncio.run(knowledge_status(reason="CLI knowledge status"))
    _render_status(payload)


def _reindex_sync(force: bool) -> ReindexResult:
    """Initialize the CLI-side index dependencies and run a reindex."""
    import asyncio

    from aria.config.api import KnowledgeHub

    if not KnowledgeHub.enabled:
        return {"error": "Knowledge hub is disabled (ARIA_KNOWLEDGE_ENABLED != 'true')"}

    async def run() -> ReindexResult:
        # Lazy: the heavy state/vector/embedding stack stays off the CLI
        # import path until a reindex is actually requested.
        from aria.core.startup import init_vector_db, load_embeddings_sync
        from aria.core.state import get_state
        from aria.server.knowledge_hub import KnowledgeHubIndexer
        from aria.tools.database import get_tools_database

        # Both create_tables and the vector DB initializer are blocking
        # I/O: keep them off the event loop (§6). get_state() keeps the
        # documented state access contract.
        state = get_state()
        await asyncio.to_thread(lambda: get_tools_database().create_tables())
        if state.vector_db is None:
            await asyncio.to_thread(init_vector_db)
        if state.embeddings is None:
            await asyncio.to_thread(load_embeddings_sync)
        return cast(ReindexResult, await KnowledgeHubIndexer().reindex(force=force))

    try:
        return asyncio.run(run())
    except Exception as exc:
        logger.opt(exception=True).warning("CLI reindex failed")
        return {"error": str(exc)}


@app.command("reindex")
def reindex_cmd(
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            "-f",
            help="Re-embed every file even when its mtime/size is unchanged.",
        ),
    ] = False,
) -> None:
    """Index new/changed documents under ARIA_KNOWLEDGE_DIR."""
    result = _reindex_sync(force)
    error = result.get("error")
    if error:
        console.print(f"[red]✗[/red] {error}")
        raise typer.Exit(1)

    skipped = result.get("skipped") or []
    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Property", style="cyan")
    table.add_column("Value")
    table.add_row("Indexed chunks", str(result.get("indexed", 0)))
    table.add_row("Skipped files", str(len(skipped)))
    table.add_row("Forced", "yes" if result.get("forced") else "no")
    console.print(table)
    for item in skipped:
        console.print(
            f"  [yellow]skip[/yellow] {item.get('path', '')} "
            f"[dim]({item.get('reason', '')})[/dim]"
        )

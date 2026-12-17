"""Storage maintenance for Aria artifacts.

Sweeps files in the workspace ``uploads/`` and ``citations/`` directories
that are no longer referenced by an ``artifacts`` row. Tool-generated reports
and other workspace files are intentionally left alone.
"""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

from aria.config.folders import Workspace
from aria.core.store.store import ConversationStore, LegacyDatabaseError
from aria.helpers.format import format_size

app = typer.Typer(
    help="Storage — reclaim orphaned upload/citation files on disk.",
)

console = Console()
error_console = Console(stderr=True, style="bold red")

_SWEEP_DIRS = ("uploads", "citations")


def _iter_orphans() -> list[tuple[str, int]]:
    """Return ``(relative_path, size_bytes)`` for unreferenced artifacts."""
    store = ConversationStore()
    try:
        store.initialize()
        referenced = {Path(path).resolve() for path in store.list_artifact_paths()}
    except LegacyDatabaseError as exc:
        error_console.print(str(exc))
        raise typer.Exit(1) from exc
    finally:
        store.dispose()

    orphans: list[tuple[str, int]] = []
    for dirname in _SWEEP_DIRS:
        directory = Workspace.path / dirname
        if not directory.exists():
            continue
        for path in directory.rglob("*"):
            if not path.is_file():
                continue
            try:
                resolved = path.resolve()
            except OSError:
                continue
            if resolved in referenced:
                continue
            orphans.append(
                (path.relative_to(Workspace.path).as_posix(), path.stat().st_size)
            )
    return orphans


def sweep_orphans(
    orphans: list[tuple[str, int]] | None = None,
) -> tuple[int, int]:
    """Delete orphaned artifact files; return ``(deleted_count, bytes)``."""
    if orphans is None:
        orphans = _iter_orphans()
    deleted = 0
    reclaimed = 0
    for rel, size in orphans:
        full = Workspace.path / rel
        try:
            full.unlink()
            deleted += 1
            reclaimed += size
        except OSError as exc:
            # A file that vanished mid-sweep is fine; anything else (e.g.
            # permissions) must be visible in the count report.
            console.print(f"[yellow]Could not delete {rel}: {exc}[/yellow]")
    return deleted, reclaimed


@app.command("sweep")
def sweep_cmd(
    yes: bool = typer.Option(
        False, "--yes", "-y", help="Delete orphans without prompting."
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="List orphans without deleting."
    ),
) -> None:
    """Delete orphaned upload/citation files."""
    orphans = _iter_orphans()
    if not orphans:
        console.print("[green]✓[/green] No orphaned files found.")
        return

    total = sum(size for _, size in orphans)
    console.print(
        f"Found [yellow]{len(orphans)}[/yellow] orphaned file(s) "
        f"([yellow]{format_size(total)}[/yellow]):"
    )
    for rel, size in orphans:
        console.print(f"  {rel}  ({format_size(size)})")

    if dry_run:
        return
    if not yes:
        typer.confirm("Delete these files?", abort=True)

    deleted, reclaimed = sweep_orphans(orphans)
    console.print(
        f"[green]✓[/green] Deleted {deleted} of {len(orphans)} orphaned file(s) "
        f"({format_size(reclaimed)} reclaimed)."
    )

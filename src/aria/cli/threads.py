"""Thread inspection and export commands."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table

from aria.core.store.store import ConversationStore, LegacyDatabaseError

app = typer.Typer(name="threads", help="List, inspect, export, or delete threads")
console = Console()
error_console = Console(stderr=True, style="bold red")


def _store() -> ConversationStore:
    """Open the store or exit with the legacy-database guidance."""
    try:
        store = ConversationStore()
        store.initialize()
        return store
    except LegacyDatabaseError as exc:
        error_console.print(str(exc))
        raise typer.Exit(1) from exc


@app.command("list")
def list_threads(
    user: str = typer.Option("local", "--user", help="User identifier"),
) -> None:
    """List recent threads."""
    store = _store()
    user_record = store.get_user(user)
    if user_record is None:
        console.print(f"[dim]No user '{user}'.[/dim]")
        return
    conversations = store.list_conversations(user_record.id, limit=50)
    if not conversations:
        console.print("[dim]No threads yet.[/dim]")
        return
    table = Table(title="Threads", show_lines=False)
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Title")
    table.add_column("Updated", style="dim")
    for conversation in conversations:
        table.add_row(conversation.id, conversation.title, conversation.updated_at)
    console.print(table)


@app.command("show")
def show_thread(
    thread_id: str = typer.Argument(..., help="Thread id"),
) -> None:
    """Show a thread's messages, tool runs, and artifacts."""
    store = _store()
    conversation = store.get_conversation(thread_id)
    if conversation is None:
        error_console.print(f"Thread not found: {thread_id}")
        raise typer.Exit(1)

    console.print(f"[bold]{conversation.title}[/bold] [dim]{conversation.id}[/dim]")
    for message in store.get_messages(thread_id):
        console.print(f"\n[bold]{message.role}[/bold] [dim]{message.created_at}[/dim]")
        if message.content:
            console.print(Markdown(message.content))
        else:
            console.print("[dim](empty)[/dim]")
        for run in store.get_tool_runs(message.id):
            marker = "✗" if run.is_error else "✓"
            console.print(f"  [dim]{marker} {run.label or run.name}[/dim]")
        for artifact in store.get_artifacts(message.id):
            console.print(
                f"  [cyan]◆[/cyan] {artifact.name} "
                f"[dim]{artifact.path or artifact.url or ''}[/dim]"
            )


@app.command("export")
def export_thread(
    thread_id: str = typer.Argument(..., help="Thread id"),
    output: Path | None = typer.Option(
        None, "--output", "-o", help="Write markdown to this path"
    ),
) -> None:
    """Export a thread as markdown."""
    store = _store()
    conversation = store.get_conversation(thread_id)
    if conversation is None:
        error_console.print(f"Thread not found: {thread_id}")
        raise typer.Exit(1)

    lines = [f"# {conversation.title}", "", f"_Thread: {conversation.id}_", ""]
    for message in store.get_messages(thread_id):
        lines.append(f"## {message.role.title()}")
        lines.append("")
        lines.append(message.content or "_(empty)_")
        lines.append("")
        for run in store.get_tool_runs(message.id):
            marker = "x" if run.is_error else "ok"
            lines.append(f"- tool `{run.label or run.name}` ({marker})")
        for artifact in store.get_artifacts(message.id):
            target = artifact.path or artifact.url or ""
            lines.append(f"- artifact `{artifact.name}` {target}")
        lines.append("")

    text = "\n".join(lines).rstrip() + "\n"
    if output is None:
        # Machine-readable export to stdout; callers pipe it to a file.
        print(text, end="")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
        console.print(f"[green]Wrote {output}[/green]")


@app.command("delete")
def delete_thread(
    thread_id: str = typer.Argument(..., help="Thread id"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation"),
) -> None:
    """Delete a thread and its messages."""
    store = _store()
    conversation = store.get_conversation(thread_id)
    if conversation is None:
        error_console.print(f"Thread not found: {thread_id}")
        raise typer.Exit(1)
    if not yes and not typer.confirm(f"Delete '{conversation.title}'?"):
        raise typer.Abort()
    store.delete_conversation(thread_id)
    console.print(f"[green]Deleted {thread_id}[/green]")

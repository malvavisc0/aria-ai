"""User management commands backed by the native conversation store."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from aria.config.folders import Workspace
from aria.core.store.auth import hash_password
from aria.core.store.store import (
    ConversationRecord,
    ConversationStore,
    LegacyDatabaseError,
    UserRecord,
)

app = typer.Typer(
    name="users",
    help="User management commands for the Aria application.",
)

console = Console()
error_console = Console(stderr=True, style="bold red")


def _store() -> ConversationStore:
    try:
        store = ConversationStore()
        store.initialize()
        return store
    except LegacyDatabaseError as exc:
        error_console.print(str(exc))
        raise typer.Exit(1) from exc


def _require_user(store: ConversationStore, identifier: str) -> UserRecord:
    user = store.get_user(identifier)
    if user is None:
        error_console.print(f"[red]✗[/red] User '{identifier}' not found")
        raise typer.Exit(1)
    return user


def _cleanup_artifacts(
    store: ConversationStore, conversations: list[ConversationRecord]
) -> None:
    """Remove artifact files that live inside the Aria workspace."""
    workspace = Workspace.path.resolve()
    for conversation in conversations:
        for message in store.get_messages(conversation.id):
            for artifact in store.get_artifacts(message.id):
                if not artifact.path:
                    continue
                path = Path(artifact.path)
                try:
                    resolved = path.resolve()
                    if resolved.is_relative_to(workspace) and resolved.is_file():
                        resolved.unlink()
                except OSError:
                    continue


@app.command("list")
def list_users() -> None:
    """List all users in the database."""
    store = _store()
    users = store.list_users()
    if not users:
        console.print("[yellow]No users found in database.[/yellow]")
        return

    console.print(f"[bold]Users[/bold] ({len(users)} total)\n")
    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("ID", style="dim", width=36)
    table.add_column("Identifier", style="green")
    table.add_column("Name")
    table.add_column("Role", style="yellow")
    table.add_column("Created At", style="dim")

    for user in users:
        role = user.metadata.get("role", "unknown")
        table.add_row(
            user.id,
            user.identifier,
            user.display_name,
            str(role),
            user.created_at,
        )

    console.print(table)


@app.command("add")
def add_user(
    identifier: Annotated[
        str,
        typer.Option(prompt="User identifier (email)", help="User email address"),
    ],
    name: Annotated[str, typer.Option(help="User name")],
    role: Annotated[str, typer.Option(help="User role (user, admin, etc.)")] = "user",
) -> None:
    """Create a new user account."""
    store = _store()
    if store.get_user(identifier) is not None:
        error_console.print(f"[red]✗[/red] User '{identifier}' already exists")
        raise typer.Exit(1)

    password = typer.prompt(
        text="Password",
        confirmation_prompt=True,
        type=str,
        hide_input=True,
    )
    store.create_user(
        identifier,
        display_name=name,
        password=hash_password(password),
        metadata={"role": role, "created_by": "cli"},
    )
    console.print(
        f"[green]✓[/green] User '[cyan]{identifier}[/cyan]' created (role: {role})"
    )


@app.command("reset")
def reset_password(
    identifier: Annotated[
        str,
        typer.Option(prompt="User identifier (email)", help="User email address"),
    ],
) -> None:
    """Reset a user's password."""
    store = _store()
    user = _require_user(store, identifier)
    password = typer.prompt(
        text="New password",
        confirmation_prompt=True,
        hide_input=True,
    )
    store.set_user_password(identifier, hash_password(password))
    metadata = dict(user.metadata)
    metadata["password_updated_at"] = datetime.now(UTC).isoformat()
    store.update_user_metadata(identifier, metadata)
    console.print(f"[green]✓[/green] Password reset for '[cyan]{identifier}[/cyan]'")


@app.command("edit")
def update_user(
    identifier: Annotated[
        str,
        typer.Option(prompt="User identifier (email)", help="User email address"),
    ],
    role: Annotated[str | None, typer.Option(help="New role for the user")] = None,
    metadata_json: Annotated[
        str | None, typer.Option(help="JSON string of metadata to merge")
    ] = None,
) -> None:
    """Modify user metadata and role."""
    if not role and not metadata_json:
        error_console.print(
            "[red]✗[/red] Provide at least one of --role or --metadata-json"
        )
        raise typer.Exit(1)

    store = _store()
    user = _require_user(store, identifier)
    metadata = dict(user.metadata)
    if role:
        metadata["role"] = role
    if metadata_json:
        try:
            parsed = json.loads(metadata_json)
        except json.JSONDecodeError as exc:
            error_console.print(f"[red]✗[/red] Invalid JSON: {exc}")
            raise typer.Exit(1) from exc
        # Only a JSON object can merge into metadata; a bare string or
        # array would raise a raw TypeError mid-update.
        if not isinstance(parsed, dict):
            error_console.print(
                "[red]✗[/red] --metadata-json must be a JSON object "
                f'(got {type(parsed).__name__}); e.g. \'{{"key": "value"}}\''
            )
            raise typer.Exit(1)
        metadata.update(parsed)
    metadata["updated_at"] = datetime.now(UTC).isoformat()
    store.update_user_metadata(identifier, metadata)
    console.print(f"[green]✓[/green] User '[cyan]{identifier}[/cyan]' updated")


@app.command("delete")
def delete_user(
    identifier: Annotated[str, typer.Option(help="User identifier (email)")],
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation prompt"),
) -> None:
    """Delete a user and all associated conversations."""
    store = _store()
    user = _require_user(store, identifier)
    conversations = store.list_conversations(user.id)

    if not yes:
        console.print(
            f"[yellow]Warning:[/yellow] This will delete user "
            f"'[cyan]{identifier}[/cyan]' and {len(conversations)} thread(s) "
            "with all associated data."
        )
        typer.confirm("Proceed?", abort=True)

    _cleanup_artifacts(store, conversations)
    store.delete_user(identifier)
    console.print(
        f"[green]✓[/green] User '[cyan]{identifier}[/cyan]' deleted "
        f"({len(conversations)} threads removed)"
    )


@app.command("clean")
def clean_user_chats(
    identifier: Annotated[str, typer.Option(help="User identifier (email)")],
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation prompt"),
) -> None:
    """Delete all conversations for a user, keeping the account."""
    store = _store()
    user = _require_user(store, identifier)
    conversations = store.list_conversations(user.id)

    if not conversations:
        console.print(
            f"[yellow]No threads found for user '[cyan]{identifier}[/cyan]'.[/yellow]"
        )
        return

    if not yes:
        console.print(
            f"[yellow]Warning:[/yellow] This will delete {len(conversations)} "
            f"thread(s) for user '[cyan]{identifier}[/cyan]' with all associated data."
        )
        typer.confirm("Proceed?", abort=True)

    _cleanup_artifacts(store, conversations)
    for conversation in conversations:
        store.delete_conversation(conversation.id)
    console.print(
        f"[green]✓[/green] Deleted {len(conversations)} thread(s) for "
        f"user '[cyan]{identifier}[/cyan]'"
    )

"""Main CLI entry point for the Aria application.

This module defines the root CLI application and registers sub-commands
for human-facing system management of the Aria AI assistant.

Agent-facing commands (browser, doctor, knowledge, memory, processes,
python, web) are available through the ``ax`` CLI instead.

Sub-commands:
    Chat:
        ask, chat
    Setup & diagnostics:
        config, init, storage, system
    Models & services:
        browser, documents, llm, models, server
    Workspace & data:
        knowledge, mcp, threads, users

Example:
    ```bash
    # Show help
    aria --help

    # Start the web server
    aria server run

    # Manage users
    aria users list
    ```
"""

import typer
from rich.console import Console
from rich.panel import Panel

from aria.cli import (
    browser,
    config,
    configure_cli_logging,
    init,
    knowledge,
    mcp,
    models,
    server,
    storage,
    system,
    threads,
    users,
)
from aria.cli import (
    documents as documents_cli,
)
from aria.cli import (
    llm as llm_cli,
)
from aria.cli.chat import ask, chat

app = typer.Typer(
    name="aria",
    help=(
        "Aria — local AI assistant management CLI\n\n"
        "Human-facing commands for server, user, model, and system management.\n"
        "Agent-facing commands (browser, doctor, knowledge, memory, processes, "
        "python, web) are available via the ``ax`` CLI."
    ),
    rich_markup_mode="rich",
    add_completion=False,
)
app.command(name="ask", rich_help_panel="Chat")(ask)
app.command(name="chat", rich_help_panel="Chat")(chat)
app.add_typer(config.app, name="config", rich_help_panel="Setup & diagnostics")
app.add_typer(init.app, name="init", rich_help_panel="Setup & diagnostics")
app.add_typer(storage.app, name="storage", rich_help_panel="Setup & diagnostics")
app.add_typer(system.app, name="system", rich_help_panel="Setup & diagnostics")
app.add_typer(browser.app, name="browser", rich_help_panel="Models & services")
app.add_typer(documents_cli.app, name="documents", rich_help_panel="Models & services")
app.add_typer(llm_cli.app, name="llm", rich_help_panel="Models & services")
app.add_typer(models.app, name="models", rich_help_panel="Models & services")
app.add_typer(server.app, name="server", rich_help_panel="Models & services")
app.add_typer(knowledge.app, name="knowledge", rich_help_panel="Workspace & data")
app.add_typer(mcp.app, name="mcp", rich_help_panel="Workspace & data")
app.add_typer(threads.app, name="threads", rich_help_panel="Workspace & data")
app.add_typer(users.app, name="users", rich_help_panel="Workspace & data")

console = Console()


def _print_banner():
    """Print the Aria banner with version info."""
    from aria import __version__

    console.print()
    console.print(
        Panel(
            f"[bold]ARIA CLI[/bold]\n[dim]Management CLI • v{__version__}[/dim]",
            border_style="cyan",
            expand=False,
            padding=(0, 2),
        )
    )
    console.print()
    console.print("[dim]For agent commands, use: [bold]ax[/bold][/dim]")
    console.print()


@app.callback(invoke_without_command=True)
def main(ctx: typer.Context) -> None:
    """Aria - AI Assistant Management CLI.

    Display banner and help when called without a command.
    """
    configure_cli_logging()
    if ctx.invoked_subcommand is None:
        _print_banner()
        console.print(ctx.get_help())

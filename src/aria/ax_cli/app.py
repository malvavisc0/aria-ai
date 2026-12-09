"""AX CLI — Agent Experience command-line interface.

A stripped-down Typer app exposing only agent-facing commands.
Human management commands (users, server, config, system, models, llm,
documents) are only available through the full ``aria`` CLI.
"""

import typer
from rich.console import Console
from rich.panel import Panel

from aria.cli import configure_cli_logging
from aria.cli import doctor as doctor_cli
from aria.cli import knowledge as knowledge_cli
from aria.cli import memory as memory_cli
from aria.cli import processes as processes_cli
from aria.cli import python as python_cli
from aria.cli import web as web_cli
from aria.cli.browser import ops_app as browser_ops_cli

app = typer.Typer(
    name="ax",
    help=(
        "AX — Agent Experience CLI\n\n"
        "Streamlined interface for agent-facing operations: web research, "
        "browser automation, memory management, code execution, and "
        "background processes. For full system management use ``aria``."
    ),
    rich_markup_mode="rich",
    add_completion=False,
)

app.add_typer(
    doctor_cli.app,
    name="doctor",
    rich_help_panel="Diagnostics",
)
app.add_typer(
    knowledge_cli.app,
    name="knowledge",
    rich_help_panel="Data & memory",
)
app.add_typer(
    memory_cli.app,
    name="memory",
    rich_help_panel="Data & memory",
)
app.add_typer(
    browser_ops_cli,
    name="browser",
    rich_help_panel="Tools & jobs",
)
app.add_typer(
    processes_cli.app,
    name="processes",
    rich_help_panel="Tools & jobs",
)
app.add_typer(
    python_cli.app,
    name="python",
    help="Run Python code in a sandboxed subprocess.",
    rich_help_panel="Tools & jobs",
)
app.add_typer(
    web_cli.app,
    name="web",
    rich_help_panel="Tools & jobs",
)

console = Console()


def _print_banner() -> None:
    """Print the AX banner with version info."""
    from aria import __version__

    console.print()
    console.print(
        Panel(
            f"[bold]AX CLI[/bold]\n[dim]Agent Experience CLI • v{__version__}[/dim]",
            border_style="magenta",
            expand=False,
            padding=(0, 2),
        )
    )
    console.print()
    console.print("[dim]For system management, use: [bold]aria[/bold][/dim]")
    console.print()


@app.callback(invoke_without_command=True)
def main(ctx: typer.Context) -> None:
    """AX — Agent Experience CLI.

    Display banner and help when called without a command.
    """
    configure_cli_logging()
    if ctx.invoked_subcommand is None:
        _print_banner()
        console.print(ctx.get_help())

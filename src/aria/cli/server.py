"""Server CLI commands for the Aria application.

This module provides CLI commands to manage the Aria API service:
- run: Run the server in foreground (blocking)
- start: Start the server in background
- stop: Stop the server
- status: Show server status (API and chat endpoint)

Aria connects to an external OpenAI-compatible engine configured via
``CHAT_OPENAI_API``; it does not launch one itself.

Example:
    ```bash
    # Run in foreground (Ctrl+C to stop)
    aria server run

    # Start in background
    aria server start

    # Check status
    aria server status

    # Stop server
    aria server stop
    ```
"""

from __future__ import annotations

from typing import Callable

import typer
from rich.box import ROUNDED
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from aria.config.folders import Debug as DebugConfig
from aria.preflight import run_preflight_checks
from aria.server import ServerManager
from aria.server.lifecycle import (
    ensure_endpoint_reachable,
    is_endpoint_healthy,
    stop_server,
    wait_for_web_health,
)

app = typer.Typer(
    name="server",
    help="Manage the Aria API service",
)
console = Console()
error_console = Console(stderr=True, style="bold red")

# Health check settings
HEALTH_CHECK_TIMEOUT = 180  # seconds (API startup can take a while)


def _print_startup_banner(host: str, port: int, background: bool = False) -> None:
    mode = "background" if background else "foreground"
    console.print()
    console.print(
        Panel(
            f"[bold cyan]Aria API[/bold cyan]\n"
            f"[white]{host}:{port}[/white]"
            f" • [dim]{mode} mode — press Ctrl+C to stop[/dim]",
            border_style="cyan",
            expand=False,
            padding=(0, 2),
        )
    )


def _print_startup_failure(message: str) -> None:
    error_console.print()
    error_console.print(
        Panel(
            f"[bold red]Startup failed[/bold red]\n{message}\n\n"
            f"[dim]See logs:[/dim] {DebugConfig.logs_path}",
            border_style="red",
            expand=False,
            padding=(0, 2),
        )
    )


def _get_captured_startup_error() -> str | None:
    # seam for tests
    return ServerManager.get_startup_error()


def _get_startup_failure_message(exc: Exception | None = None) -> str:
    captured = _get_captured_startup_error()
    if captured:
        return captured
    if exc is not None:
        return str(exc)
    return "Aria API failed to start. Check the log files for details."


def _format_check_line(check) -> str:
    """Render one preflight check as a tagged Rich line."""
    if not check.passed:
        text = f"{check.name}  [red]{check.error}[/red]"
        if check.hint:
            text += f"  [dim]→ {check.hint}[/dim]"
        return f"  [red]✗[/red]  {text}"
    if check.warning:
        text = check.name
        if check.details:
            text += f"  [yellow]{check.details}[/yellow]"
        return f"  [yellow]⚠[/yellow]  {text}"
    if check.informational:
        text = check.name
        if check.details:
            text += f"  [cyan]{check.details}[/cyan]"
        return f"  [cyan]ℹ[/cyan]  {text}"
    text = check.name
    if check.details:
        text += f"  [dim]{check.details}[/dim]"
    return f"  [green]✓[/green]  {text}"


def _print_preflight_result(result) -> bool:
    """Print preflight results as a clean bordered panel and return True if all pass."""
    grouped = result.group_by_category()

    category_config = {
        "environment": "Environment",
        "models": "Models",
        "binaries": "Binaries",
        "storage": "Storage",
        "connectivity": "Connectivity",
        "tools": "Tools",
    }

    lines: list[str] = []

    for category in category_config:
        if category not in grouped:
            continue
        checks = grouped[category]
        passed = sum(1 for c in checks if c.passed)
        total = len(checks)
        label = category_config[category]
        all_ok = passed == total

        badge = (
            f"[green]{passed}/{total}[/green]"
            if all_ok
            else f"[red]{passed}/{total}[/red]"
        )
        lines.append(f"[bold]{label}[/bold]  {badge}")

        for check in checks:
            lines.append(_format_check_line(check))
        lines.append("")

    if result.passed:
        title = "[bold green]✓ Preflight passed[/bold green]"
        border = "green"
    else:
        title = "[bold red]✗ Preflight failed[/bold red]"
        border = "red"

    # Strip the trailing empty line so the panel doesn't have a gap at the bottom.
    if lines and lines[-1] == "":
        lines.pop()

    console.print()
    console.print(
        Panel(
            "\n".join(lines),
            title=title,
            border_style=border,
            box=ROUNDED,
            expand=False,
            padding=(0, 2),
        )
    )
    console.print()
    return result.passed


def _wait_for_health(
    host: str,
    port: int,
    timeout: float,
    *,
    process_alive: Callable[[], bool] | None = None,
) -> bool:
    """Wait for the API to become healthy (delegates to shared lifecycle)."""
    # seam for tests
    return wait_for_web_health(host, port, timeout, process_alive=process_alive)


@app.command("run")
def server_run():
    """Run the Aria API service in foreground (blocking).

    Connects to the OpenAI-compatible engine at ``CHAT_OPENAI_API``.
    Press Ctrl+C to stop.

    Preflight verifies binaries and models are present — run ``aria init``
    first to install and download them.
    """
    result = run_preflight_checks()
    if not _print_preflight_result(result):
        raise typer.Exit(1)

    manager = ServerManager()
    if manager.is_running():
        # ServerManager.run() returns immediately when already running;
        # printing "press Ctrl+C" here would imply a foreground process
        # that does not exist.
        console.print(
            f"[yellow]Aria API is already running[/yellow] (PID {manager.pid}) — "
            "use `aria server stop` to stop it."
        )
        raise typer.Exit(1)

    _ensure_endpoint_reachable()
    _print_startup_banner(manager.host, manager.port)
    console.print("[dim]Press Ctrl+C to stop[/dim]")
    try:
        manager.run()
    except KeyboardInterrupt:
        console.print("\n[yellow]Aria API stopped[/yellow]")
    except Exception as e:
        _print_startup_failure(_get_startup_failure_message(e))
        raise typer.Exit(1)

    post_run_error = _get_captured_startup_error()
    if post_run_error:
        _print_startup_failure(post_run_error)
        raise typer.Exit(1)


def _is_endpoint_healthy() -> bool:
    """Check if the chat endpoint is responding."""
    # seam for tests
    return is_endpoint_healthy()


def _ensure_endpoint_reachable() -> None:
    """Verify the OpenAI-compatible endpoint is reachable before serving."""
    result = ensure_endpoint_reachable(
        progress=lambda m: console.print(f"[dim]{m}[/dim]")
    )
    if result.ok:
        console.print("[green]✓[/green] LLM endpoint ready")
        return
    error_console.print(f"[red]✗[/red] {result.error}")
    raise typer.Exit(1)


@app.command("start")
def server_start():
    """Start the Aria API service in background.

    Connects to the OpenAI-compatible engine at ``CHAT_OPENAI_API``.

    Preflight verifies binaries and models are present — run ``aria init``
    first to install and download them.
    """
    result = run_preflight_checks()
    if not _print_preflight_result(result):
        raise typer.Exit(1)

    _ensure_endpoint_reachable()

    manager = ServerManager()
    if manager.is_running():
        console.print(
            f"[yellow]Aria API is already running[/yellow] (PID {manager.pid})"
        )
        return

    _print_startup_banner(manager.host, manager.port, background=True)

    if not manager.start():
        error_console.print("[red]Failed to start server process[/red]")
        raise typer.Exit(1)

    # Wait for health check (with early exit if process dies)
    console.print("[dim]Waiting for server to be ready...[/dim]")
    if _wait_for_health(
        manager.host,
        manager.port,
        HEALTH_CHECK_TIMEOUT,
        process_alive=manager.is_running,
    ):
        from aria.config.service import Server

        console.print(f"[green]✓[/green] Server started on {Server.get_base_url()}")
        console.print(f"[dim]PID: {manager.pid}[/dim]")
    else:
        _print_startup_failure(
            _get_captured_startup_error()
            or "Server failed to become healthy within the startup timeout."
        )
        manager.stop()
        raise typer.Exit(1)


@app.command("stop")
def server_stop(
    force_stop: bool = typer.Option(
        False,
        "--force-stop",
        help="Stop even while the knowledge hub is digesting documents.",
    ),
):
    """Stop the Aria API service.

    The external chat engine is left running.

    Refuses to stop while the knowledge hub is digesting documents,
    unless --force-stop is specified.
    """
    result = stop_server(
        progress=lambda m: console.print(f"[dim]{m}[/dim]"),
        force=force_stop,
    )

    if result.blocked_by_digest:
        console.print("[dim]Use --force-stop to stop anyway.[/dim]")
        raise typer.Exit(1)

    if result.web_stopped:
        console.print("[green]✓[/green] Aria API stopped")
    else:
        console.print("[yellow]Aria API is not running[/yellow]")
        raise typer.Exit(1)


@app.command("status")
def server_status():
    """Show the current status of the Aria API and chat endpoint."""
    from aria.config.models import Chat

    manager = ServerManager()
    status = manager.get_status()

    # API status table
    table = Table(title="Aria Webserver Status", show_header=True)
    table.add_column("Property", style="cyan", width=12)
    table.add_column("Value", style="green")

    if status.running:
        table.add_row("Status", "● Running")
    else:
        table.add_row("Status", "○ Stopped")

    table.add_row("PID", str(status.pid) if status.pid else "N/A")

    table.add_row("Host", status.host)
    table.add_row("Port", str(status.port))

    from aria.config.service import Server

    table.add_row("URL", Server.get_base_url())

    if status.started_at:
        table.add_row("Started", status.started_at.strftime("%Y-%m-%d %H:%M:%S"))
    else:
        table.add_row("Started", "N/A")

    if status.uptime_seconds is not None:
        hours, remainder = divmod(int(status.uptime_seconds), 3600)
        minutes, seconds = divmod(remainder, 60)
        uptime_str = f"{hours}h {minutes}m {seconds}s"
        table.add_row("Uptime", uptime_str)
    else:
        table.add_row("Uptime", "N/A")

    console.print(table)

    # Chat endpoint status (always show, not just when the API is running)
    console.print()
    endpoint_table = Table(title="LLM Endpoint", show_header=True)
    endpoint_table.add_column("Setting", style="cyan", width=16)
    endpoint_table.add_column("Value", style="green")
    endpoint_table.add_row("Endpoint", Chat.api_url)
    endpoint_table.add_row("Model", Chat.model)
    endpoint_table.add_row(
        "Status",
        "● Reachable" if _is_endpoint_healthy() else "○ Unreachable",
    )
    console.print(endpoint_table)

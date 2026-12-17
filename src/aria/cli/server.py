"""Server CLI commands for the Aria application.

This module provides CLI commands to manage the Aria API service:
- run: Run the server in foreground (blocking)
- start: Start the server in background
- stop: Stop the server
- status: Show server status (API and vLLM servers)

vLLM servers are managed internally by the API lifecycle.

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
    is_vllm_healthy,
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
HEALTH_CHECK_TIMEOUT = 180  # seconds (vLLM model loading can take 30s+)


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
    from aria.scripts.vllm import is_vllm_installed

    vllm_line = ""
    if is_vllm_installed():
        vllm_line = (
            f"\n[dim]vLLM log:[/dim] {DebugConfig.logs_path.parent / 'vllm.log'}"
        )

    error_console.print()
    error_console.print(
        Panel(
            f"[bold red]Startup failed[/bold red]\n{message}\n\n"
            f"[dim]See logs:[/dim] {DebugConfig.logs_path}{vllm_line}",
            border_style="red",
            expand=False,
            padding=(0, 2),
        )
    )


def _get_captured_startup_error() -> str | None:
    # seam for tests
    return ServerManager.get_startup_error()


def _print_vllm_startup_failure(exc: Exception) -> None:
    _print_startup_failure(
        _get_captured_startup_error() or f"Failed to start vLLM: {exc}"
    )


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
        "hardware": "Hardware",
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

    vLLM server processes are started automatically by the API lifecycle.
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

    vllm_started_here = _ensure_endpoint_reachable(report_started=True)
    _print_startup_banner(manager.host, manager.port)
    console.print("[dim]Press Ctrl+C to stop[/dim]")
    try:
        manager.run()
    except KeyboardInterrupt:
        console.print("\n[yellow]Aria API stopped[/yellow]")
    except Exception as e:
        _print_startup_failure(_get_startup_failure_message(e))
        raise typer.Exit(1)
    finally:
        # The API shutdown treats a pre-started vLLM as adopted and leaves it
        # running; a vLLM started for this foreground session must not leak.
        if vllm_started_here:
            from aria.server.vllm import VllmServerManager

            VllmServerManager().stop_all()

    post_run_error = _get_captured_startup_error()
    if post_run_error:
        _print_startup_failure(post_run_error)
        raise typer.Exit(1)


def _is_vllm_healthy() -> bool:
    """Check if the vLLM chat server is responding to health checks."""
    # seam for tests
    return is_vllm_healthy()


def _ensure_endpoint_reachable(*, report_started: bool = False) -> bool:
    """Verify the OpenAI-compatible endpoint is reachable before serving.

    Delegates to the shared lifecycle: remote mode validates the
    configured endpoint (fail-fast); local mode requires CUDA, starts
    vLLM if unhealthy, and waits for health.

    With ``report_started``, returns whether this call started a local
    vLLM server (True) or found one already healthy (False); exits on
    failure either way. The foreground ``run`` command uses the flag to
    stop a vLLM it started when the foreground server exits.
    """
    from aria.config.api import Vllm as VllmConfig

    was_healthy = not VllmConfig.remote and _is_vllm_healthy()
    result = ensure_endpoint_reachable(
        progress=lambda m: console.print(f"[dim]{m}[/dim]")
    )
    if result.ok:
        console.print("[green]✓[/green] OpenAI endpoint ready")
        if report_started:
            return not VllmConfig.remote and not was_healthy
        return False
    error_console.print(f"[red]✗[/red] {result.error}")
    raise typer.Exit(1)


def _ensure_vllm_running() -> None:
    """Start vLLM servers if they are not already running.

    This is a safety net for two scenarios:
    1. The API is already running but vLLM crashed or was never started.
    2. The API just started but its lifecycle hook failed to start vLLM.

    In remote mode, just verifies the remote endpoint is reachable.
    """
    from aria.config.api import Vllm as VllmConfig

    if VllmConfig.remote:
        if _is_vllm_healthy():
            console.print("[green]✓[/green] Remote vLLM endpoint reachable")
        else:
            from aria.config.models import Chat

            error_console.print(
                f"[red]✗[/red] Remote vLLM endpoint not reachable: {Chat.api_url}"
            )
            raise typer.Exit(1)
        return

    if _is_vllm_healthy():
        console.print("[green]✓[/green] vLLM servers running")
        return

    from aria.server.vllm import VllmServerManager

    console.print("[dim]vLLM not running — starting...[/dim]")
    try:
        vllm = VllmServerManager()
        vllm.start_all()
        console.print("[green]✓[/green] vLLM servers started")
    except Exception as e:
        _print_vllm_startup_failure(e)
        raise typer.Exit(1)


@app.command("start")
def server_start(
    force_restart_vllm: bool = typer.Option(
        False,
        "--force-restart-vllm",
        help="Stop any running vLLM servers before starting the API.",
    ),
):
    """Start the Aria API service in background.

    vLLM server processes are started automatically by the API lifecycle.

    Preflight verifies binaries and models are present — run ``aria init``
    first to install and download them.
    """
    result = run_preflight_checks()
    if not _print_preflight_result(result):
        raise typer.Exit(1)

    # Stop vLLM first if requested (before endpoint validation)
    if force_restart_vllm:
        from aria.server.vllm import VllmServerManager

        vllm = VllmServerManager()
        console.print("[dim]Stopping existing vLLM servers...[/dim]")
        vllm.stop_all()

    vllm_started_here = _ensure_endpoint_reachable(report_started=True)

    manager = ServerManager()
    if manager.is_running():
        console.print(
            f"[yellow]Aria API is already running[/yellow] (PID {manager.pid})"
        )
        # Still verify vLLM in case it crashed independently.
        _ensure_vllm_running()
        return

    _print_startup_banner(manager.host, manager.port, background=True)

    if not manager.start():
        # The endpoint bring-up may have started a local vLLM for this
        # attempt; leaving it running leaks the whole GPU budget.
        if vllm_started_here:
            # Lazy: remote/status CLI paths never need the local vLLM manager.
            from aria.server.vllm import VllmServerManager

            VllmServerManager().stop_all()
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
        if vllm_started_here:
            # The failed API attempt must not leave a vLLM it started for
            # itself holding the GPU.
            # Lazy: remote/status CLI paths never need the local vLLM manager.
            from aria.server.vllm import VllmServerManager

            VllmServerManager().stop_all()
        raise typer.Exit(1)

    # Verify vLLM is running after the API is up (safety net in case
    # the API lifecycle failed to start it).
    _ensure_vllm_running()


@app.command("stop")
def server_stop(
    skip_vllm: bool = typer.Option(
        False,
        "--skip-vllm",
        help="Keep vLLM servers running (only stop the API).",
    ),
    force_stop: bool = typer.Option(
        False,
        "--force-stop",
        help="Stop even while the knowledge hub is digesting documents.",
    ),
):
    """Stop the Aria API service.

    Also stops all vLLM server processes managed by the API,
    unless --skip-vllm is specified.

    Refuses to stop while the knowledge hub is digesting documents,
    unless --force-stop is specified.
    """
    if skip_vllm:
        console.print("[dim]vLLM servers will be left running[/dim]")

    result = stop_server(
        skip_vllm=skip_vllm,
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

    if not result.vllm_skipped:
        from aria.config.api import Vllm as VllmConfig

        if VllmConfig.remote:
            console.print(
                "[dim]Remote vLLM mode — local server management skipped[/dim]"
            )
        elif result.vllm_killed_any:
            console.print("[green]✓[/green] vLLM servers stopped")
        else:
            console.print("[dim]No vLLM servers were running[/dim]")

    # Work was done when the API stopped or any vLLM (including orphans
    # absent from the PID file) was killed — not merely when PID entries
    # existed.
    if not result.web_stopped and not result.vllm_killed_any:
        raise typer.Exit(1)


@app.command("status")
def server_status():
    """Show the current status of the Aria API and vLLM servers."""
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

    # vLLM servers status (always show, not just when the API is running)
    console.print()
    from aria.config.api import Vllm as VllmConfig

    if VllmConfig.remote:
        # Remote mode — show endpoint info instead of local processes
        vllm_table = Table(title="vLLM (Remote)", show_header=True)
        vllm_table.add_column("Setting", style="cyan", width=16)
        vllm_table.add_column("Value", style="green")
        vllm_table.add_row("Mode", "Remote")
        vllm_table.add_row("Endpoint", Chat.api_url)
        healthy = _is_vllm_healthy()
        vllm_table.add_row(
            "Status",
            "● Reachable" if healthy else "○ Unreachable",
        )
        console.print(vllm_table)
    else:
        vllm_table = Table(title="vLLM Servers", show_header=True)
        vllm_table.add_column("Role", style="cyan", width=12)
        vllm_table.add_column("Port", style="yellow")
        vllm_table.add_column("Status", style="green")

        port = Chat.get_port()
        vllm_table.add_row(
            "chat",
            str(port),
            "● Running" if _is_vllm_healthy() else "○ Stopped",
        )

        console.print(vllm_table)

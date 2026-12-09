"""Obscura browser binary management commands for the Aria CLI.

This module provides commands to download and manage the Obscura browser
binary from GitHub releases. Obscura is a self-contained headless browser
with a CDP server, rendering, and screenshots.

Commands:
    download: Download the Obscura binary from GitHub releases
    status: Check installed Obscura version and status

Example:
    ```bash
    # Download the pinned Obscura release
    aria obscura download

    # Check installation status
    aria obscura status
    ```
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from aria.config.api import Obscura
from aria.scripts.obscura import download_obscura

app = typer.Typer(
    name="obscura",
    help="Obscura browser binary management commands.",
)

console = Console()
error_console = Console(stderr=True, style="bold red")


@app.command("download")
def download_command(
    bin_dir: Annotated[
        Path, typer.Option(help="Directory to install the binary to")
    ] = Obscura.get_bin_path(),
    version: Annotated[
        str | None,
        typer.Option(help="Specific version tag to install (default: from config)"),
    ] = None,
):
    """Download the Obscura binary from GitHub releases.

    Downloads the appropriate Obscura release for your platform from the
    official GitHub releases. Obscura is a single binary with rendering,
    screenshots, and a CDP server.

    Args:
        bin_dir: Target directory for the binary (default from config)
        version: Specific release tag to download (default: from config)

    Example:
        ```bash
        # Download to the default location
        aria obscura download

        # Download to custom directory
        aria obscura download --bin-dir /path/to/binaries
        ```
    """
    try:
        binary_path = download_obscura(bin_dir=Path(bin_dir), version=version)
        console.print(f"[green]✓[/green] Obscura binary installed at {binary_path}")
    except Exception as e:
        error_console.print(f"[red]✗[/red] Installation failed: {e}")
        raise typer.Exit(1)


@app.command("status")
def check_status():
    """Check installed Obscura version and status.

    Displays information about the Obscura installation including:
    - Installation directory
    - Binary path and existence
    - Whether browser tools are available

    Example:
        ```bash
        aria obscura status
        ```
    """
    binary_path = Obscura.get_binary_path()
    bin_dir = Obscura.get_bin_path()

    console.print("[bold]Obscura Browser Status[/bold]\n")

    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Property", style="cyan", width=20)
    table.add_column("Value", style="green")

    table.add_row("Binary Directory", str(bin_dir))
    table.add_row("Configured Version", Obscura.version)
    table.add_row("CDP Port", str(Obscura.port))
    table.add_row("Stealth Mode", "Enabled" if Obscura.stealth else "Disabled")

    if binary_path:
        table.add_row("Binary Path", str(binary_path))
        table.add_row("Status", "[green]✓ Installed[/green]")
        table.add_row("Browser Tools", "[green]Available[/green]")
    else:
        table.add_row("Status", "[yellow]✗ Not installed[/yellow]")
        table.add_row("Browser Tools", "[yellow]Disabled[/yellow]")
        table.add_row("Install Command", "aria obscura download")

    console.print(table)

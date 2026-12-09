"""Browser commands for the Aria and AX CLIs.

Two Typer apps live here:

``app`` — ``aria browser`` binary management.
    download: Download the browser binary from GitHub releases
    status: Check installed browser version and status

``ops_app`` — ``ax browser`` page operations.
    visit: Visit a page and extract its content
    click: Click an element on the visited page
    screenshot: Capture the current page as a PNG
    close: Close the current browser page

Example:
    ```bash
    # Download the pinned browser release
    aria browser download

    # Visit a page and interact with it
    ax browser visit https://example.com
    ```
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from aria.config.api import Browser
from aria.scripts.browser import download_obscura

app = typer.Typer(
    name="browser",
    help="Headless browser binary management commands.",
)

ops_app = typer.Typer(
    help="Browse pages in the headless browser.",
)

console = Console()
error_console = Console(stderr=True, style="bold red")


@app.command("download")
def download_command(
    bin_dir: Annotated[
        Path, typer.Option(help="Directory to install the binary to")
    ] = Browser.get_bin_path(),
    version: Annotated[
        str | None,
        typer.Option(help="Specific version tag to install (default: from config)"),
    ] = None,
):
    """Download the browser binary from GitHub releases.

    Downloads the appropriate Obscura release for your platform from the
    official GitHub releases. Obscura is a single binary with rendering,
    screenshots, and a CDP server.

    Args:
        bin_dir: Target directory for the binary (default from config)
        version: Specific release tag to download (default: from config)

    Example:
        ```bash
        # Download to the default location
        aria browser download

        # Download to custom directory
        aria browser download --bin-dir /path/to/binaries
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
    """Check installed browser version and status.

    Displays information about the browser installation including:
    - Installation directory
    - Binary path and existence
    - Whether browser tools are available

    Example:
        ```bash
        aria browser status
        ```
    """
    binary_path = Browser.get_binary_path()
    bin_dir = Browser.get_bin_path()

    console.print("[bold]Browser Status[/bold]\n")

    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Property", style="cyan", width=20)
    table.add_column("Value", style="green")

    table.add_row("Binary Directory", str(bin_dir))
    table.add_row("Configured Version", Browser.version)
    table.add_row("CDP Port", str(Browser.port))
    table.add_row("Stealth Mode", "Enabled" if Browser.stealth else "Disabled")

    if binary_path:
        table.add_row("Binary Path", str(binary_path))
        table.add_row("Status", "[green]✓ Installed[/green]")
        table.add_row("Browser Tools", "[green]Available[/green]")
    else:
        table.add_row("Status", "[yellow]✗ Not installed[/yellow]")
        table.add_row("Browser Tools", "[yellow]Disabled[/yellow]")
        table.add_row("Install Command", "aria browser download")

    console.print(table)


@ops_app.command("visit")
def visit_cmd(
    url: str = typer.Argument(..., help="URL to visit in the browser"),
):
    """Visit a web page in the browser and extract its content.

    The page stays open so you can interact with it using
    ``ax browser click``. When done, close it with ``ax browser close``.
    """
    from aria.tools.browser.functions import visit_url as _visit_url

    result = asyncio.run(
        _visit_url(
            reason="CLI browser visit",
            url=url,
        )
    )
    typer.echo(result)


@ops_app.command("click")
def click_cmd(
    selector: str = typer.Argument(
        ..., help="CSS selector (e.g. 'button.accept', '#submit')"
    ),
):
    """Click an element on the currently open page.

    Use after ``ax browser visit`` has loaded a page. Returns the updated
    page content after the click.
    """
    from aria.tools.browser.functions import browser_click

    result = asyncio.run(
        browser_click(
            reason="CLI browser click",
            selector=selector,
        )
    )
    typer.echo(result)


@ops_app.command("screenshot")
def screenshot_cmd(
    full_page: bool = typer.Option(
        True,
        "--full-page/--viewport",
        help="Capture the full scrollable page or only the viewport",
    ),
):
    """Capture the current browser page as a PNG screenshot."""
    from aria.tools.browser.functions import browser_screenshot

    result = asyncio.run(
        browser_screenshot(
            reason="CLI browser screenshot",
            full_page=full_page,
        )
    )
    typer.echo(result)


@ops_app.command("close")
def close_cmd():
    """Close the current browser page.

    Navigates back to a blank page. The browser itself stays running.
    """
    from aria.tools.browser.functions import browser_close

    result = asyncio.run(browser_close(reason="CLI browser close"))
    typer.echo(result)

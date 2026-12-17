"""MCP server configuration CLI.

Servers are stored in ``$ARIA_HOME/mcp.json`` and shared by the CLI, TUI,
and API. The runtime connects configured servers at startup through the
shared MCP bridge.
"""

from __future__ import annotations

import shlex

import typer
from rich.console import Console
from rich.table import Table

from aria.core.mcp import (
    SERVER_TYPES,
    McpServerConfig,
    config_path,
    load_servers,
    save_servers,
)

app = typer.Typer(help="Manage MCP server configuration.")

console = Console()


def _parse_env(pairs: list[str]) -> dict[str, str]:
    """Parse repeated ``KEY=VALUE`` options, failing fast on bad input."""
    env: dict[str, str] = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key.strip():
            raise typer.BadParameter(f"--env expects KEY=VALUE, got {pair!r}")
        env[key.strip()] = value
    return env


def _split_command(command: str) -> list[str]:
    """Tokenize a stdio command, translating unbalanced quotes to BadParameter."""
    try:
        return shlex.split(command)
    except ValueError as exc:
        raise typer.BadParameter(f"--command is not valid shell syntax: {exc}") from exc


def _check_stdio(command: str | None) -> None:
    if not command:
        raise typer.BadParameter("--type stdio requires --command.")
    if not _split_command(command):
        raise typer.BadParameter("--command is empty.")


def _validate_name(name: str) -> str:
    """Require a non-empty, stripped server name.

    The name is both a config key and the duplicate-check identity, so
    storing ``" foo "`` would create an entry the user cannot match or
    remove.
    """
    cleaned = name.strip()
    if not cleaned:
        raise typer.BadParameter("Server name cannot be empty or whitespace.")
    return cleaned


def _check_remote(url: str | None, server_type: str, env: list[str]) -> None:
    if not url:
        raise typer.BadParameter(f"--type {server_type} requires --url.")
    if env:
        raise typer.BadParameter("--env only applies to stdio servers.")


def _resolve_add_args(
    command: str | None,
    url: str | None,
    server_type: str | None,
    env: list[str],
) -> str:
    if bool(command) == bool(url):
        raise typer.BadParameter(
            "Pass exactly one of --command (stdio) or --url (sse/streamable-http)."
        )
    resolved_type = server_type or ("stdio" if command else "streamable-http")
    if resolved_type not in SERVER_TYPES:
        raise typer.BadParameter(f"--type must be one of: {', '.join(SERVER_TYPES)}")
    if resolved_type == "stdio":
        _check_stdio(command)
    else:
        _check_remote(url, resolved_type, env)
    return resolved_type


@app.command("add")
def add_cmd(
    name: str = typer.Argument(..., help="Server name."),
    command: str | None = typer.Option(
        None, "--command", "-c", help="stdio command, e.g. 'uvx mcp-server-fs ~'"
    ),
    url: str | None = typer.Option(
        None, "--url", "-u", help="Server URL for sse / streamable-http."
    ),
    server_type: str | None = typer.Option(
        None,
        "--type",
        "-t",
        help="stdio | sse | streamable-http (inferred from --command/--url).",
    ),
    env: list[str] = typer.Option(
        [], "--env", "-e", help="stdio env var, KEY=VALUE (repeatable)."
    ),
) -> None:
    """Add an MCP server."""
    name = _validate_name(name)
    resolved_type = _resolve_add_args(command, url, server_type, env)
    servers = load_servers()
    if any(server.name.casefold() == name.casefold() for server in servers):
        console.print(f"[red]Server {name!r} already exists.[/red] Remove it first.")
        raise typer.Exit(1)

    if resolved_type == "stdio":
        assert command is not None
        parts = _split_command(command)
        server = McpServerConfig(
            name=name,
            type="stdio",
            command=parts[0],
            args=tuple(parts[1:]),
            env=_parse_env(env),
        )
    else:
        assert url is not None
        server = McpServerConfig(name=name, type=resolved_type, url=url)

    save_servers([*servers, server])
    target = command if resolved_type == "stdio" else url
    console.print(f"[green]Added[/green] {name!r} ({resolved_type}: {target})")
    console.print(f"[dim]Config: {config_path()}[/dim]")
    console.print("[dim]Start a new chat to apply.[/dim]")


@app.command("list")
def list_cmd() -> None:
    """List configured MCP servers."""
    servers = load_servers()
    if not servers:
        console.print("No MCP servers configured.")
        console.print(
            "[dim]Add one with: aria mcp add <name> --command 'uvx <package>'[/dim]"
        )
        return
    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Name", style="cyan")
    table.add_column("Type")
    table.add_column("Target")
    for server in servers:
        # stdio servers carry their arguments in `args`; showing only the
        # executable hides e.g. the actual package being served.
        if server.command:
            target = " ".join([server.command, *server.args])
        else:
            target = server.url or ""
        table.add_row(server.name, server.type, target)
    console.print(table)


@app.command("remove")
def remove_cmd(
    name: str = typer.Argument(..., help="Name of the server to remove."),
) -> None:
    """Remove an MCP server."""
    servers = load_servers()
    kept = [
        server
        for server in servers
        if server.name.casefold() != name.strip().casefold()
    ]
    if len(kept) == len(servers):
        console.print(f"[red]No server named {name!r}.[/red]")
        raise typer.Exit(1)
    save_servers(kept)
    console.print(f"[green]Removed[/green] {name!r}")
    console.print("[dim]Start a new chat to apply.[/dim]")

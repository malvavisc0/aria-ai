"""MCP server configuration and live client sessions shared by all frontends.

Configuration lives in ``$ARIA_HOME/mcp.json``. Live ``ClientSession``
connections are owned by :class:`McpRegistry`, which the conversation
engine enters for the duration of a turn via a context variable. Tool
code (``aria.tools.mcp_bridge``) reads the registry instead of any UI
framework session.
"""

from __future__ import annotations

import asyncio
import json
import shlex
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager, suppress
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from loguru import logger
from mcp import ClientSession, StdioServerParameters
from mcp.client.sse import sse_client
from mcp.client.stdio import get_default_environment, stdio_client
from mcp.types import CallToolResult, Tool

try:
    # Newer mcp exposes the CamelCase client; the fallback shim below serves
    # mcp 2.x, which only exports the snake_case name.
    from mcp.client.streamable_http import (
        streamablehttp_client,  # pyright: ignore[reportAttributeAccessIssue]  # symbol absent on mcp 2.x, handled below
    )
except ImportError:
    # mcp 2.x renamed the streamable client and takes a custom http_client;
    # these symbols only exist on that version, so they import here.
    from mcp.client.streamable_http import (
        create_mcp_http_client,  # pyright: ignore[reportPrivateImportUsage]  # mcp 2.x re-exports no public factory
        streamable_http_client,  # type: ignore[attr-defined]  # absent on newer mcp, unused there
    )

    @asynccontextmanager
    async def streamablehttp_client(
        *, url: str, headers: dict[str, str]
    ) -> AsyncIterator[tuple[Any, Any]]:
        client = create_mcp_http_client(headers=headers or None)
        async with client:
            async with streamable_http_client(url=url, http_client=client) as streams:
                yield streams


from aria.config.folders import Data

SERVER_TYPES = ("stdio", "sse", "streamable-http")


class McpStatus(Enum):
    """What the engine currently knows about a configured server."""

    NOT_CHECKED = "not_checked"
    CHECKING = "checking"
    CONNECTED = "connected"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class McpServerConfig:
    """One configured MCP server."""

    name: str
    type: str
    command: str | None = None
    args: tuple[str, ...] = ()
    # Frozen dataclasses stay hashable only when dict fields are excluded
    # from the hash (§3), like the engine event records.
    env: dict[str, str] = field(default_factory=dict, hash=False)
    url: str | None = None
    headers: dict[str, str] = field(default_factory=dict, hash=False)


def config_path() -> Path:
    """Return the MCP configuration path."""
    return Data.path / "mcp.json"


def load_servers(
    path: Path | None = None, *, strict: bool = False
) -> list[McpServerConfig]:
    """Load configured servers (empty if absent); report invalid config in strict mode."""
    config_file = path or config_path()
    try:
        payload = json.loads(config_file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (OSError, ValueError):
        if strict:
            raise
        return []

    raw_servers = payload.get("servers", []) if isinstance(payload, dict) else None
    if not isinstance(raw_servers, list):
        if strict:
            raise ValueError("MCP configuration must contain a list of servers")
        return []
    servers: list[McpServerConfig] = []
    for raw in raw_servers:
        if not isinstance(raw, dict) or not raw.get("name"):
            if strict:
                raise ValueError("Each MCP server must be an object with a name")
            continue
        env, headers = raw.get("env") or {}, raw.get("headers") or {}
        if not isinstance(env, dict) or not isinstance(headers, dict):
            if strict:
                raise ValueError("MCP server environment and headers must be objects")
            continue
        server_type = str(raw.get("type", "stdio"))
        command = raw.get("command")
        args: tuple[str, ...] = ()
        if isinstance(raw.get("args"), list):
            args = tuple(str(arg) for arg in raw["args"])
        elif isinstance(command, str):
            try:
                parts = shlex.split(command)
            except ValueError:
                if strict:
                    raise
                continue
            if parts:
                command, args = parts[0], tuple(parts[1:])
        servers.append(
            McpServerConfig(
                name=str(raw["name"]),
                type=server_type,
                command=str(command) if command else None,
                args=args,
                env={str(key): str(value) for key, value in env.items()},
                url=str(raw["url"]) if raw.get("url") else None,
                headers={str(key): str(value) for key, value in headers.items()},
            )
        )
    return servers


def save_servers(servers: Sequence[McpServerConfig], path: Path | None = None) -> None:
    """Persist *servers* as JSON, creating the data directory if needed."""
    config_file = path or config_path()
    config_file.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "servers": [
            {
                "name": server.name,
                "type": server.type,
                "command": server.command,
                "args": list(server.args),
                "env": server.env,
                "url": server.url,
                "headers": server.headers,
            }
            for server in servers
        ]
    }
    config_file.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Live client sessions
# ---------------------------------------------------------------------------

_current: ContextVar[McpRegistry | None] = ContextVar("aria_mcp_registry", default=None)


def current_registry() -> McpRegistry | None:
    """Return the registry entered for the current turn, if any."""
    return _current.get()


def set_current_registry(registry: McpRegistry | None) -> Token[McpRegistry | None]:
    """Enter *registry* for the current context; return the reset token."""
    return _current.set(registry)


def reset_current_registry(token: Token[McpRegistry | None]) -> None:
    """Restore the registry that was active before :func:`set_current_registry`."""
    _current.reset(token)


@dataclass
class _Connection:
    """One server connection held open by a background task."""

    config: McpServerConfig
    started: asyncio.Event
    stop: asyncio.Event
    task: asyncio.Task[None] | None = None
    session: ClientSession | None = None
    error: str | None = None


class McpRegistry:
    """Live MCP ``ClientSession``s for one engine/session scope.

    The conversation engine creates one registry per engine instance and
    sets it as the current registry around each turn, so tool calls can
    resolve sessions without any UI framework state. Background processes
    never inherit a registry.
    """

    def __init__(self, servers: Sequence[McpServerConfig] | None = None) -> None:
        self._configs: dict[str, McpServerConfig] = {
            server.name: server
            for server in (servers if servers is not None else load_servers())
        }
        self._connections: dict[str, _Connection] = {}

    # -- connection lifecycle -------------------------------------------

    def _transport(self, config: McpServerConfig) -> Any:
        """Return the transport context manager for *config*."""
        if config.type == "stdio":
            if not config.command:
                raise ValueError(f"stdio server '{config.name}' has no command")
            params = StdioServerParameters(
                command=config.command,
                args=list(config.args),
                env={**get_default_environment(), **config.env},
            )
            return stdio_client(params)
        if not config.url:
            raise ValueError(f"server '{config.name}' has no url")
        headers = dict(config.headers)
        if config.type == "sse":
            return sse_client(url=config.url, headers=headers)
        return streamablehttp_client(url=config.url, headers=headers)

    async def _run(self, connection: _Connection) -> None:
        """Open the transport, initialize a session, and hold it open."""
        name = connection.config.name
        try:
            async with self._transport(connection.config) as streams:
                read, write = streams[0], streams[1]
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    connection.session = session
                    connection.started.set()
                    try:
                        await connection.stop.wait()
                    finally:
                        connection.session = None
        except asyncio.CancelledError:
            connection.started.set()
            raise
        except Exception as exc:
            connection.error = str(exc)
            connection.started.set()
            logger.warning(f"MCP server '{name}' failed: {exc}")

    async def _reap(self, connection: _Connection) -> None:
        """Cancel and await a failed connection's background task."""
        task = connection.task
        if task is not None and not task.done():
            task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await task

    async def connect(self, name: str, *, timeout: float = 15.0) -> bool:
        """Connect one configured server; return True when it is live.

        A concurrent or cancelled start never orphans a transport task:
        later callers join the in-flight attempt, and cancellation leaves
        the still-starting connection registered for ``close()`` to reap.
        """
        config = self._configs.get(name)
        if config is None:
            raise KeyError(f"Unknown MCP server: {name}")
        existing = self._connections.get(name)
        if existing is not None:
            if existing.session is not None:
                return True
            # Join the in-flight start instead of racing a second transport
            # and orphaning the first task.
            try:
                await asyncio.wait_for(existing.started.wait(), timeout=timeout)
            except asyncio.TimeoutError:
                existing.error = f"connection timed out after {timeout}s"
            if existing.session is not None:
                return True
            await self._reap(existing)
            self._connections.pop(name, None)
            return False
        connection = _Connection(
            config=config,
            started=asyncio.Event(),
            stop=asyncio.Event(),
        )
        connection.task = asyncio.create_task(self._run(connection))
        self._connections[name] = connection
        try:
            await asyncio.wait_for(connection.started.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            connection.error = f"connection timed out after {timeout}s"
        # A cancellation while starting leaves the task tracked in
        # _connections: a later connect joins it and close() reaps it.
        if connection.session is None:
            await self._reap(connection)
            self._connections.pop(name, None)
            return False
        return True

    async def connect_all(self, *, timeout: float = 15.0) -> None:
        """Connect every configured server; failures are logged and skipped."""
        for name in list(self._configs):
            await self.connect(name, timeout=timeout)

    async def disconnect(self, name: str) -> None:
        """Stop and drop one connection."""
        connection = self._connections.pop(name, None)
        if connection is None:
            return
        connection.stop.set()
        if connection.task is not None:
            connection.task.cancel()
            with suppress(asyncio.CancelledError):
                await connection.task

    async def close(self) -> None:
        """Stop every connection."""
        for name in list(self._connections):
            await self.disconnect(name)

    # -- accessors -------------------------------------------------------

    # Every network RPC gets a bound (§6); list_tools is cheap discovery,
    # while a tool call may legitimately run heavy server-side work.
    _LIST_TOOLS_TIMEOUT = 30.0
    _CALL_TOOL_TIMEOUT = 120.0

    def configured_names(self) -> list[str]:
        """Return the names this registry was initialized with."""
        return list(self._configs)

    def connected_names(self) -> list[str]:
        """Return the names of servers with a live session."""
        return [
            name
            for name, connection in self._connections.items()
            if connection.session is not None
        ]

    def session(self, name: str) -> ClientSession | None:
        """Return the live session for *name* (case-insensitive), or None."""
        connection = self._connections.get(name)
        if connection and connection.session is not None:
            return connection.session
        lowered = name.lower()
        for key, candidate in self._connections.items():
            if key.lower() == lowered:
                return candidate.session
        return None

    def errors(self) -> dict[str, str]:
        """Return per-server connection errors (for ``ax mcp list``)."""
        return {
            name: connection.error
            for name, connection in self._connections.items()
            if connection.error
        }

    async def list_tools(self, name: str) -> list[Tool]:
        """List tools advertised by *name*."""
        session = self.session(name)
        if session is None:
            raise RuntimeError(f"MCP server '{name}' is not connected")
        result = await asyncio.wait_for(
            session.list_tools(), timeout=self._LIST_TOOLS_TIMEOUT
        )
        return list(result.tools)

    async def call_tool(
        self, name: str, tool: str, args: dict[str, Any]
    ) -> CallToolResult:
        """Call *tool* on *name* with *args*."""
        session = self.session(name)
        if session is None:
            raise RuntimeError(f"MCP server '{name}' is not connected")
        return await asyncio.wait_for(
            session.call_tool(tool, args), timeout=self._CALL_TOOL_TIMEOUT
        )

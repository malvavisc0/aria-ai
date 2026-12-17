"""Bridge between configured MCP servers and the ``ax mcp`` family.

Routed via ax: the bridge does NOT add FunctionTools to the agent. It
enumerates a server's tools (for ``ax mcp list``) and forwards a raw-dict
``call_tool`` invocation, persisting large results per AGENTS.md.

Live client sessions are owned by :class:`aria.core.mcp.McpRegistry`;
the conversation engine enters a registry around each turn and this
bridge reads it instead of importing any UI framework.
"""

from __future__ import annotations

import asyncio
from typing import Any

from mcp import ClientSession
from mcp.types import CallToolResult, TextContent

from aria.core.budget import scaled_chars
from aria.core.mcp import current_registry, load_servers
from aria.tools._output import write_tool_output
from aria.tools.utils import tool_response

_PERSIST_THRESHOLD = 2000  # chars (upper bound; context-scaled)

# A hung MCP server must not pin an ``ax mcp`` call forever; the engine's
# per-turn budget is the backstop, but the bridge returns a structured
# error well before that.
_MCP_CALL_TIMEOUT = 60.0


def resolve_session(server: str) -> ClientSession | None:
    """Return the connected ClientSession for *server*, or None.

    Looks up the current-turn registry entered by the engine. Configured
    but unconnected servers are reported by :func:`list_servers` with
    ``connected: false``.
    """
    sessions = _connected_sessions()
    if not sessions:
        return None
    if server in sessions:
        return sessions[server]
    lowered = server.lower()
    for name, entry in sessions.items():
        if name.lower() == lowered:
            return entry
    return None


def _is_error(result: CallToolResult) -> bool:
    """Read the error flag across mcp 1.x (isError) and 2.x (is_error)."""
    return bool(getattr(result, "is_error", getattr(result, "isError", False)))


def _content_to_text(result: CallToolResult) -> str:
    parts: list[str] = []
    for block in result.content:
        if isinstance(block, TextContent):
            parts.append(block.text)
        else:
            parts.append(repr(block))
    if _is_error(result):
        parts.insert(0, "[MCP tool returned isError=True]")
    return "\n".join(parts) or "[empty result]"


def _connected_sessions() -> dict[str, Any] | None:
    """Return the live session map from the current-turn registry, if any."""
    registry = current_registry()
    if registry is None:
        return None
    return {
        name: session
        for name in registry.connected_names()
        if (session := registry.session(name)) is not None
    }


def connected_server_names() -> list[str]:
    """Return the names of connected MCP servers in this session (sync, cheap).

    Reads only the session-store keys — no async ``list_tools`` round-trip.
    Used for the per-turn prompt nudge so the agent knows which servers exist
    without calling ``ax mcp list`` first.
    """
    sessions = _connected_sessions()
    if not sessions:
        return []
    return list(sessions.keys())


async def list_servers(reason: str = "mcp list") -> str:
    """Return the server index for ``ax mcp list`` (no server arg).

    One row per configured or connected server with connection state (and
    tool count when connected) so a small model sees the whole picture in
    one call. Connection errors are surfaced per row.

    Args:
        reason: The agent's stated reason for the call.

    Returns:
        JSON with ``servers`` rows (``server``, ``connected``, optional
        ``tools`` count and per-row ``error``).
    """
    sessions = _connected_sessions() or {}
    registry = current_registry()
    errors = registry.errors() if registry is not None else {}
    names = set(sessions)
    if registry is not None:
        names.update(registry.connected_names())
    for server in load_servers():
        names.add(server.name)
    rows = []
    for name in sorted(names):
        row: dict[str, Any] = {
            "server": name,
            "connected": name in sessions,
        }
        if name in errors:
            row["error"] = errors[name]
        if name in sessions:
            try:
                tools = await asyncio.wait_for(
                    sessions[name].list_tools(), timeout=_MCP_CALL_TIMEOUT
                )
                row["tools"] = len(tools.tools)
            except TimeoutError:
                row["error"] = (
                    f"server did not answer list_tools within {_MCP_CALL_TIMEOUT}s"
                )
            except Exception as exc:
                row["error"] = str(exc)
        rows.append(row)
    return tool_response(tool="ax", reason=reason, data={"servers": rows})


async def list_tools(
    server: str, client: ClientSession, reason: str = "mcp list"
) -> str:
    """Enumerate tools on *server* for ``ax mcp list args={'server': ...}``."""
    try:
        result = await asyncio.wait_for(client.list_tools(), timeout=_MCP_CALL_TIMEOUT)
    except TimeoutError:
        return tool_response(
            tool="ax",
            reason=reason,
            data={
                "error": {
                    "code": "mcp_call_timeout",
                    "message": f"Server '{server}' did not answer list_tools "
                    f"within {_MCP_CALL_TIMEOUT}s.",
                    "how_to_fix": "The server is hung or overloaded: stop it, "
                    "then retry.",
                }
            },
        )
    except Exception as exc:
        return tool_response(
            tool="ax",
            reason=reason,
            data={
                "error": {
                    "code": "mcp_call_failed",
                    "message": f"Server '{server}' error: {exc}",
                    "how_to_fix": "Check the server status with 'mcp list', then retry.",
                }
            },
        )
    tools = [
        {
            "server": server,
            "name": t.name,
            "description": (t.description or "")[:200],
            "inputSchema": getattr(t, "input_schema", getattr(t, "inputSchema", {})),
        }
        for t in result.tools
    ]
    body = tool_response(
        tool="ax", reason=reason, data={"server": server, "tools": tools}
    )
    # Full schemas can be large (a 30-tool server is several KB) -- persist.
    if len(body) > scaled_chars(_PERSIST_THRESHOLD):
        path = write_tool_output(tool="mcp", suffix=f"list_{server}", content=body)
        return tool_response(
            tool="ax",
            reason=reason,
            data={"server": server, "count": len(tools), "path": path},
        )
    return body


async def call_tool(
    server: str,
    client: ClientSession,
    name: str,
    arguments: dict[str, Any],
    reason: str = "",
) -> str:
    """Forward a raw-dict call, persisting large results to a file.

    Args:
        server: MCP server name.
        client: Connected session for the server.
        name: Remote tool name to invoke.
        arguments: Arguments for the remote tool.
        reason: The agent's stated reason for the call.

    Returns:
        JSON with ``server``, ``name``, and either ``content`` or a
        persisted ``path``, plus the remote ``isError`` flag. Errors use
        the ``mcp_call_failed`` code.
    """
    try:
        result = await asyncio.wait_for(
            client.call_tool(name, arguments), timeout=_MCP_CALL_TIMEOUT
        )
    except TimeoutError:
        return tool_response(
            tool="ax",
            reason=reason or f"mcp call {server}.{name}",
            data={
                "error": {
                    "code": "mcp_call_timeout",
                    "message": f"Server '{server}' did not answer "
                    f"'{name}' within {_MCP_CALL_TIMEOUT}s.",
                    "how_to_fix": "The server is hung or overloaded: stop it, "
                    "then retry.",
                }
            },
        )
    except Exception as exc:
        return tool_response(
            tool="ax",
            reason=reason or f"mcp call {server}.{name}",
            data={
                "error": {
                    "code": "mcp_call_failed",
                    "message": f"Server '{server}' error: {exc}",
                    "how_to_fix": "Check the server status with 'mcp list', then retry.",
                }
            },
        )
    text = _content_to_text(result)
    if len(text) > scaled_chars(_PERSIST_THRESHOLD):
        path = write_tool_output(tool=f"mcp_{server}", suffix=name, content=text)
        return tool_response(
            tool="ax",
            reason=reason or f"mcp call {server}.{name}",
            data={
                "server": server,
                "name": name,
                "path": path,
                "isError": _is_error(result),
            },
        )
    return tool_response(
        tool="ax",
        reason=reason or f"mcp call {server}.{name}",
        data={
            "server": server,
            "name": name,
            "content": text,
            "isError": _is_error(result),
        },
    )

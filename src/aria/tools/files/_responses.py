"""Response builders for file operations.

This module provides standardized response helpers for file tool operations,
ensuring consistent output format using the Standard Envelope pattern.
"""

from __future__ import annotations

from typing import Any

from aria.tools import err, get_function_name, tool_response


def file_success_response(reason: str, data: dict[str, Any], tool: str = "") -> str:
    """Build standardized success response for file operations.

    Args:
        reason: The agent's stated reason for calling this tool.
        data: The response data payload.
        tool: Tool name (if empty, uses get_function_name).

    Returns:
        JSON string with standardized success format.
    """
    if not tool:
        tool = get_function_name(depth=2)
    return tool_response(
        tool=tool,
        reason=reason,
        data=data,
    )


def _ok(tool: str, reason: str, result: dict[str, Any], **metadata) -> str:
    """Build a standard success response."""
    return tool_response(tool=tool, reason=reason, data=result, **metadata)


def _err(
    tool: str,
    reason: str,
    message: str,
    code: str = "INVALID_ARGS",
    how_to_fix: str = "Correct the arguments and retry.",
    **metadata,
) -> str:
    """Build a standard error response for invalid tool arguments."""
    return err(
        tool=tool,
        reason=reason,
        code=code,
        message=message,
        how_to_fix=how_to_fix,
        **metadata,
    )

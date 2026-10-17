"""Response builders for file operations.

This module provides standardized response helpers for file tool operations,
ensuring consistent output format using the Standard Envelope pattern.
"""

from typing import Any

from aria.tools import get_function_name, tool_error_response, tool_response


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


def file_error_response(reason: str, exc: Exception) -> str:
    """Build standardized error response for file operations.

    Args:
        reason: The agent's stated reason for calling this tool.
        exc: The exception that occurred.

    Returns:
        JSON string with standardized error format.
    """
    return tool_error_response(
        tool=get_function_name(),
        reason=reason,
        exc=exc,
    )


def _ok(tool: str, reason: str, result: dict[str, Any], **metadata) -> str:
    """Build a standard success response."""
    return tool_response(tool=tool, reason=reason, data=result, **metadata)


def _err(tool: str, reason: str, message: str, **metadata) -> str:
    """Build a standard error response from a message string."""
    return tool_error_response(
        tool=tool,
        reason=reason,
        exc=RuntimeError(message),
        **metadata,
    )

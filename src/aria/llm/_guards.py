"""Tool-call guard helpers shared by the workflow and the event stream.

Both :class:`aria.llm._state.StatefulAgentWorkflow` (which sees every tool
call before it runs) and :mod:`aria.core.streaming` (which sees every
streamed tool event) need to fingerprint calls, recognise structured error
envelopes, and shrink oversized outputs. Keeping these helpers in one leaf
module avoids an ``aria.core`` <-> ``aria.llm`` import cycle.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from loguru import logger

from aria.core.budget import scaled_chars

# The model can get stuck retrying failing tools (for example fetching URLs
# that do not resolve). These caps are enforced in code, so termination does
# not depend on the model following its instructions.
MAX_IDENTICAL_TOOL_CALLS = 3
MAX_CONSECUTIVE_TOOL_FAILURES = 5

# Backstop for output from tools that do not bound their own response
# (e.g. a multi-command shell batch). Every tool's own inline budget is a
# few thousand chars (persist_items persists above 4k, read_file chunks at
# 8k, process logs return 2x2k tails); anything above this is persisted to a
# file and replaced by a short preview.
MAX_INLINE_TOOL_OUTPUT = 8_000
PREVIEW_CHARS = 600

# Tools that already return deliberately chunked, budgeted content (read_file
# caps a chunk at 8k chars and tells the model how to page; search_files
# persists oversized previews itself). Shrinking their output would replace
# the requested chunk with a tiny preview and make the agent reread the same
# lines forever.
SELF_BUDGETED_TOOLS = frozenset({"read_file", "search_files"})


def call_signature(tool_name: str | None, tool_kwargs: Mapping[str, Any] | None) -> str:
    """Stable fingerprint of a tool call's name and arguments.

    ``reason`` is free-form narration the model may rephrase between
    retries; it is not part of the call's behavior, so it is excluded or
    the same failing call would look different every time.
    """
    kwargs = dict(tool_kwargs or {})
    kwargs.pop("reason", None)
    payload = json.dumps(
        {"name": tool_name or "", "kwargs": kwargs},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def parse_envelope(output: str | Mapping[str, Any]) -> dict[str, Any] | None:
    """Best-effort JSON decoding of a tool output into its envelope dict."""
    if isinstance(output, Mapping):
        return dict(output)
    if not isinstance(output, str):
        return None
    try:
        parsed = json.loads(output)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def output_is_error(output: str | Mapping[str, Any]) -> bool:
    """Detect a structured error envelope returned as a normal tool result.

    Most Aria tools signal expected failures by returning
    ``{"status": "error", ...}`` instead of raising, so
    ``ToolOutput.is_error`` stays False even though the call failed. Older
    envelopes may put the error at the top level instead of under
    ``data.error``; both shapes count.
    """
    envelope = parse_envelope(output)
    if envelope is None:
        return False
    if envelope.get("status") == "error":
        return True
    return isinstance(envelope.get("error"), dict)


def error_is_recoverable(output: str | Mapping[str, Any]) -> bool:
    """Whether a tool-error envelope tells the caller retrying can help.

    Unknown shapes default to recoverable so a formatting change can never
    poison a call that might still succeed.
    """
    envelope = parse_envelope(output)
    if envelope is None:
        return True
    data = envelope.get("data")
    error = data.get("error") if isinstance(data, dict) else None
    if not isinstance(error, dict):
        error = envelope.get("error")
    if not isinstance(error, dict):
        return True
    return error.get("recoverable") is not False


def error_code(output: str | Mapping[str, Any]) -> str:
    """Return the stable ``code`` of an error envelope.

    Args:
        output: Raw tool output string or decoded envelope mapping.

    Returns:
        The error's ``code`` (from ``data.error.code`` or top-level
        ``error.code``), or ``""`` when the output is not an error envelope.
    """
    envelope = parse_envelope(output)
    if envelope is None:
        return ""
    data = envelope.get("data")
    error = data.get("error") if isinstance(data, Mapping) else None
    if not isinstance(error, Mapping):
        error = envelope.get("error")
    if not isinstance(error, Mapping):
        return ""
    code = error.get("code")
    return code if isinstance(code, str) else ""


def _preview(text: str) -> str:
    chars = scaled_chars(PREVIEW_CHARS)
    head = text[:chars]
    tail = text[-chars:]
    omitted = len(text) - chars * 2
    if omitted <= 0:
        return text
    return f"{head}\n...[{omitted} chars omitted]...\n{tail}"


def compact_argument_error(content: str) -> str:
    """Turn a Python binding TypeError into a short, actionable message.

    LlamaIndex wraps a tool call that raised ``TypeError`` (for example
    ``shell() missing 1 required positional argument: 'commands'``) as a
    raw error string. The model retries better when told which argument
    is missing and that the call expects a JSON object of named fields.
    """
    if "required positional argument" not in content:
        return content
    missing = content.rsplit(":", 1)[-1].strip().strip("'\"")
    name = content.split("(", 1)[0].strip() or "tool"
    return (
        f"Invalid arguments for {name}: missing '{missing}'. "
        f"Call {name} with a JSON object that includes its required "
        "argument names (check the tool schema)."
    )


def shrink_tool_output(output: str, tool_name: str) -> tuple[str, str | None]:
    """Persist an oversized tool output and return ``(inline, path)``.

    Tool results the model reads every turn must stay small; the full text
    is written through :mod:`aria.tools._output` so the agent can page it
    with ``read_file`` instead of blowing the context window. Returns the
    input unchanged with ``None`` when it fits inline or when the tool is in
    :data:`SELF_BUDGETED_TOOLS` and already returns chunks sized for the
    model.
    """
    if tool_name in SELF_BUDGETED_TOOLS or len(output) <= scaled_chars(
        MAX_INLINE_TOOL_OUTPUT
    ):
        return output, None
    try:
        # Lazy: aria.tools imports aria.llm, so a top-level import here
        # would create a cycle.
        from aria.tools._output import write_tool_output

        path = write_tool_output(tool_name or "tool", "result", output)
    except OSError:
        logger.warning(
            f"Could not persist oversized {tool_name or 'tool'} output; "
            "returning preview only"
        )
        return _preview(output), None
    envelope_note = (
        f"[Tool output truncated: {len(output)} chars. Full output saved to "
        f"{path}; read it with read_file (offset/length) if needed.]\n"
        f"{_preview(output)}"
    )
    return envelope_note, path

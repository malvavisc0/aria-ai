"""Translate LlamaIndex workflow events into Aria ``TurnEvent`` values."""

from __future__ import annotations

import hashlib
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from llama_index.core.agent.workflow import (
    AgentOutput,
    AgentStream,
    ToolCall,
    ToolCallResult,
)
from loguru import logger

from aria.core.events import (
    AnswerDelta,
    ThinkingDelta,
    ToolCallFinished,
    ToolCallStarted,
    TurnEvent,
)


@dataclass
class StreamAccumulator:
    """Mutable result of one streamed turn.

    ``prompt_tokens`` / ``completion_tokens`` come from the last usage chunk
    the model server reported (OpenAI ``stream_options.include_usage``). The
    prompt count of the final LLM call is the best measure of how full the
    context window is after the turn.
    """

    answer_text: str = ""
    tools_called: list[str] = field(default_factory=list)
    has_thinking: bool = False
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


# The model can get stuck retrying failing tools (for example fetching URLs
# that do not resolve). These caps are enforced in code, so termination does
# not depend on the model following its instructions.
_MAX_IDENTICAL_TOOL_CALLS = 3
_MAX_CONSECUTIVE_TOOL_FAILURES = 5


class ToolBudgetError(RuntimeError):
    """Base class for deterministic end-of-turn tool budget errors."""


class RepeatedToolCallError(ToolBudgetError):
    """The model requested an identical tool call too many times in one turn."""


class ToolFailureBudgetError(ToolBudgetError):
    """Too many tool calls failed in a row."""


def _call_signature(tool_name: str | None, tool_kwargs: dict | None) -> str:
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


def _tool_signature(event: ToolCall) -> str:
    return _call_signature(event.tool_name, event.tool_kwargs)


def _output_is_error(output: str | dict[str, Any]) -> bool:
    """Detect a structured error envelope returned as a normal tool result.

    Most Aria tools signal expected failures by returning
    ``{"status": "error", ...}`` instead of raising, so
    ``ToolOutput.is_error`` stays False even though the call failed.
    """
    return isinstance(output, dict) and output.get("status") == "error"


def _error_is_recoverable(output: str | dict[str, Any]) -> bool:
    """Whether a tool-error envelope tells the caller retrying can help.

    Unknown shapes default to recoverable so a formatting change can never
    poison a call that might still succeed.
    """
    if not isinstance(output, dict):
        return True
    data = output.get("data")
    if not isinstance(data, dict):
        return True
    error = data.get("error")
    if not isinstance(error, dict):
        return True
    return error.get("recoverable") is not False


def _record_usage(accumulator: StreamAccumulator, raw: Any) -> None:
    usage: Any = (
        raw.get("usage") if isinstance(raw, dict) else getattr(raw, "usage", None)
    )
    if usage is None:
        return
    if isinstance(usage, dict):
        prompt = usage.get("prompt_tokens")
        completion = usage.get("completion_tokens")
    else:
        prompt = getattr(usage, "prompt_tokens", None)
        completion = getattr(usage, "completion_tokens", None)
    if isinstance(prompt, int) and prompt > 0:
        accumulator.prompt_tokens = prompt
    if isinstance(completion, int) and completion >= 0:
        accumulator.completion_tokens = completion


_FAMILY_VERBS = {
    ("web", "search"): "Searched the web",
    ("web", "fetch"): "Read a page",
    ("web", "youtube"): "Read a video transcript",
    ("browser", "visit"): "Opened a page in the browser",
    ("browser", "click"): "Clicked in the browser",
    ("browser", "screenshot"): "Took a screenshot",
    ("browser", "close"): "Closed the browser",
    ("documents", "convert"): "Converted a document",
    ("documents", "extract"): "Read text from an image",
    ("documents", "status"): "Checked document tools",
    ("knowledge", "status"): "Checked the knowledge hub",
    ("knowledge", "reindex"): "Reindexed the knowledge hub",
    ("memory", "store"): "Saved to memory",
    ("memory", "recall"): "Recalled from memory",
    ("memory", "search"): "Searched memory",
    ("memory", "list"): "Listed memory",
    ("memory", "update"): "Updated memory",
    ("memory", "delete"): "Deleted from memory",
    ("processes", "start"): "Started a background job",
    ("processes", "stop"): "Stopped a background job",
    ("processes", "status"): "Checked a background job",
    ("processes", "logs"): "Read job output",
    ("processes", "list"): "Listed background jobs",
    ("processes", "restart"): "Restarted a background job",
    ("processes", "signal"): "Signalled a background job",
    ("python", "run"): "Ran Python",
    ("http", "request"): "Called an API",
    ("mcp", "list"): "Listed integrations",
    ("mcp", "call"): "Used an integration",
}

_TOOL_VERBS = {
    "shell": "Ran a command",
    "read_file": "Read a file",
    "write_file": "Wrote a file",
    "edit_file": "Edited a file",
    "search_files": "Searched files",
}

# The argument that best identifies what a step touched, per call shape.
_DETAIL_KEYS = ("query", "url", "file_name", "file", "name")


def _clean(text: object) -> str:
    if not isinstance(text, str):
        return ""
    text = " ".join(text.split())
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1].strip()
    return text


def _short(text: str, limit: int = 72) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _step_label(event: ToolCall) -> str:
    """Describe a tool call in plain words: what Aria did, then on what.

    ``web search`` with ``{"query": "solid-state 2026"}`` becomes
    ``Searched the web — "solid-state 2026"``. Unknown shapes fall back to the
    model's own ``reason``, then the tool name.
    """
    tool_name = (event.tool_name or "").strip() or "tool"
    kwargs = event.tool_kwargs or {}
    reason = _clean(kwargs.get("reason"))
    verb = _TOOL_VERBS.get(tool_name)
    args: dict[str, Any] = {}
    if tool_name == "ax":
        family = _clean(kwargs.get("family")).lower()
        command = _clean(kwargs.get("command")).lower()
        raw_args = kwargs.get("args")
        args = raw_args if isinstance(raw_args, dict) else {}
        verb = _FAMILY_VERBS.get((family, command))
        if family == "help":
            verb = "Checked the command reference"
    elif tool_name in ("read_file", "write_file", "edit_file"):
        args = {"file_name": kwargs.get("file_name")}
    elif tool_name == "search_files":
        args = {"query": kwargs.get("pattern")}
    elif tool_name == "shell":
        commands = kwargs.get("commands")
        args = {"query": commands if isinstance(commands, str) else ""}
    if verb is None:
        return _short(reason) if reason else tool_name

    detail = ""
    for key in _DETAIL_KEYS:
        value = args.get(key)
        if isinstance(value, list):
            value = ", ".join(str(item) for item in value[:3])
        if value := _clean(value):
            if key in ("file_name", "file"):
                value = value.rsplit("/", 1)[-1]
            detail = f'"{value}"' if key == "query" else value
            break
    return _short(f"{verb} — {detail}" if detail else verb)


def _tool_output(tool_output: Any) -> str | dict[str, Any]:
    blocks = getattr(tool_output, "blocks", None) or []
    texts = [getattr(block, "text", None) for block in blocks]
    text = "".join(t for t in texts if isinstance(t, str))
    if not text:
        text = str(getattr(tool_output, "raw_output", "") or "")
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return text
    return parsed if isinstance(parsed, dict) else text


def _tool_is_error(tool_output: Any) -> bool:
    return bool(getattr(tool_output, "is_error", False))


async def stream_agent_response(
    handler: Any,
    accumulator: StreamAccumulator,
) -> AsyncIterator[TurnEvent]:
    """Yield events from *handler* and fill *accumulator* with the result.

    On an exception after content was emitted, ``accumulator.answer_text``
    contains the partial answer and the exception is re-raised.
    """
    answer_parts: list[str] = []
    thinking_parts: list[str] = []
    content_emitted = False
    call_counts: dict[str, int] = {}
    blocked_calls: set[str] = set()
    consecutive_failures = 0

    try:
        async for event in handler.stream_events():
            if isinstance(event, ToolCall):
                signature = _tool_signature(event)
                if signature in blocked_calls:
                    raise RepeatedToolCallError(
                        "Stopped because this exact tool call already failed "
                        f"with a non-recoverable error: {_step_label(event)}. "
                        "Retrying it cannot succeed; try a different approach "
                        "or ask the user."
                    )
                count = call_counts.get(signature, 0) + 1
                call_counts[signature] = count
                accumulator.tools_called.append(event.tool_name or "unknown")
                if count > _MAX_IDENTICAL_TOOL_CALLS:
                    raise RepeatedToolCallError(
                        f"Stopped after the model repeated the same tool call "
                        f"{count} times: {_step_label(event)}. The result is "
                        "not changing, so retrying the same call cannot help. "
                        "Try a different approach or ask the user."
                    )
                yield ToolCallStarted(
                    tool_id=event.tool_id or "",
                    name=event.tool_name or "tool",
                    label=_step_label(event),
                    arguments=dict(event.tool_kwargs or {}),
                )
                continue

            if isinstance(event, ToolCallResult):
                output = _tool_output(event.tool_output)
                is_error = _tool_is_error(event.tool_output) or _output_is_error(output)
                yield ToolCallFinished(
                    tool_id=event.tool_id or "",
                    output=output,
                    is_error=is_error,
                )
                if is_error:
                    if not _error_is_recoverable(output):
                        blocked_calls.add(
                            _call_signature(event.tool_name, event.tool_kwargs)
                        )
                    consecutive_failures += 1
                    if consecutive_failures >= _MAX_CONSECUTIVE_TOOL_FAILURES:
                        raise ToolFailureBudgetError(
                            f"Stopped after {consecutive_failures} consecutive "
                            "tool failures. The tools kept returning errors; "
                            "try a simpler request or check the failing input."
                        )
                else:
                    consecutive_failures = 0
                continue

            if isinstance(event, AgentStream):
                _record_usage(accumulator, event.raw)
                if event.thinking_delta:
                    accumulator.has_thinking = True
                    thinking_parts.append(event.thinking_delta)
                    yield ThinkingDelta(event.thinking_delta)
                if event.delta:
                    content_emitted = True
                    answer_parts.append(event.delta)
                    yield AnswerDelta(event.delta)
                continue

            if isinstance(event, AgentOutput) and not content_emitted:
                final = event.response.content or ""
                if final.strip() and final.strip() != "".join(thinking_parts).strip():
                    content_emitted = True
                    answer_parts.append(final)
                    yield AnswerDelta(final)

        handler_result = await handler
        if not content_emitted:
            final = getattr(handler_result.response, "content", None) or ""
            if final.strip() and final.strip() != "".join(thinking_parts).strip():
                content_emitted = True
                answer_parts.append(final)
                yield AnswerDelta(final)

        if not content_emitted:
            logger.warning("No assistant output emitted for message.")
            fallback = (
                "I wasn't able to generate a response. "
                "Please try rephrasing your request."
            )
            answer_parts.append(fallback)
            yield AnswerDelta(fallback)

    except Exception:
        raise
    finally:
        accumulator.answer_text = "".join(answer_parts).strip()

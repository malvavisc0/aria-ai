"""Translate LlamaIndex workflow events into Aria ``TurnEvent`` values."""

from __future__ import annotations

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
    emitted: bool = False
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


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
    ("web", "visit"): "Opened a page in the browser",
    ("web", "click"): "Clicked in the browser",
    ("web", "close"): "Closed the browser",
    ("web", "weather"): "Checked the weather",
    ("web", "youtube"): "Read a video transcript",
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
    ("dev", "run"): "Ran Python",
    ("http", "request"): "Called an API",
    ("finance", "stock"): "Looked up a stock",
    ("finance", "company"): "Looked up a company",
    ("finance", "news"): "Read market news",
    ("voice", "transcribe"): "Transcribed audio",
    ("mcp", "list"): "Listed integrations",
    ("mcp", "call"): "Used an integration",
    ("check", "extras"): "Checked installed tools",
}

_TOOL_VERBS = {
    "shell": "Ran a command",
    "read_file": "Read a file",
    "write_file": "Wrote a file",
    "edit_file": "Edited a file",
    "list_files": "Listed files",
    "search_files": "Searched files",
    "reasoning": "Thought it through",
}

# The argument that best identifies what a step touched, per call shape.
_DETAIL_KEYS = ("query", "url", "file_name", "file", "name", "ticker", "location")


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
        if family == "imdb":
            verb = "Looked up film data"
        if family == "help":
            verb = "Checked the command reference"
    elif tool_name in ("read_file", "write_file", "edit_file"):
        args = {"file_name": kwargs.get("file_name")}
    elif tool_name in ("list_files", "search_files"):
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
    if tool_name == "reasoning":
        detail = ""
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

    try:
        async for event in handler.stream_events():
            if isinstance(event, ToolCall):
                accumulator.tools_called.append(event.tool_name or "unknown")
                yield ToolCallStarted(
                    tool_id=event.tool_id or "",
                    name=event.tool_name or "tool",
                    label=_step_label(event),
                    arguments=dict(event.tool_kwargs or {}),
                )
                continue

            if isinstance(event, ToolCallResult):
                yield ToolCallFinished(
                    tool_id=event.tool_id or "",
                    output=_tool_output(event.tool_output),
                    is_error=_tool_is_error(event.tool_output),
                )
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
        if answer_parts:
            accumulator.answer_text = "".join(answer_parts).strip()
        raise
    finally:
        accumulator.answer_text = "".join(answer_parts).strip()
        accumulator.emitted = bool(answer_parts)

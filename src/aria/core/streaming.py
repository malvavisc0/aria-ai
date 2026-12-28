"""Translate LlamaIndex workflow events into Aria ``TurnEvent`` values."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any

from llama_index.core.agent.workflow import (
    AgentInput,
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
from aria.llm._guards import (
    MAX_CONSECUTIVE_TOOL_FAILURES,
    error_code,
    output_is_error,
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


class ToolBudgetError(RuntimeError):
    """Base class for deterministic end-of-turn tool budget errors."""


class ToolFailureBudgetError(ToolBudgetError):
    """Too many tool calls failed in a row."""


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


# Error codes the model can correct from the error message itself (a
# wrong argument name, a missing field) or that were already counted once:
# they must not burn the outage budget. A model that fumbles one argument
# name should get its correction feedback, not a dead turn.
_NON_OUTAGE_ERROR_CODES = frozenset({"invalid_args", "host_unreachable"})


def _counts_as_failure(output: str | dict[str, Any]) -> bool:
    """Whether this failed tool result should count toward the outage cap."""
    return error_code(output) not in _NON_OUTAGE_ERROR_CODES


def _paragraph_break_after_tool(answer_parts: list[str]) -> str:
    """Separator between pre-tool narration and the post-tool answer.

    Models often stream "Let me verify X before comparing." and then call a
    tool; the next step's answer starts immediately with no whitespace, so
    the rendered markdown glues the two together. Return a blank-line break
    unless the text already ends with one.
    """
    text = "".join(answer_parts)
    if not text.strip() or text.endswith("\n\n"):
        return ""
    if text.endswith("\n"):
        return "\n"
    return "\n\n"


async def stream_agent_response(
    handler: Any,
    accumulator: StreamAccumulator,
) -> AsyncGenerator[TurnEvent, None]:
    """Yield events from *handler* and fill *accumulator* with the result.

    On an exception after content was emitted, ``accumulator.answer_text``
    contains the partial answer and the exception is re-raised.
    """
    answer_parts: list[str] = []
    thinking_parts: list[str] = []
    content_emitted = False
    consecutive_failures = 0
    # Set after a final answer (no tool calls) was emitted: if steering made
    # the workflow run another step, the next AgentInput separates answers.
    answer_complete = False
    # Models can narrate before invoking a tool; the next step's answer needs
    # a paragraph break so it does not run straight into that narration.
    separator_pending = False

    try:
        async for event in handler.stream_events():
            if isinstance(event, ToolCall):
                accumulator.tools_called.append(event.tool_name or "unknown")
                if content_emitted and "".join(answer_parts).strip():
                    separator_pending = True
                yield ToolCallStarted(
                    tool_id=event.tool_id or "",
                    name=event.tool_name or "tool",
                    label=_step_label(event),
                    arguments=dict(event.tool_kwargs or {}),
                )
                continue

            if isinstance(event, ToolCallResult):
                output = _tool_output(event.tool_output)
                is_error = _tool_is_error(event.tool_output) or output_is_error(output)
                yield ToolCallFinished(
                    tool_id=event.tool_id or "",
                    output=output,
                    is_error=is_error,
                )
                if is_error and _counts_as_failure(output):
                    consecutive_failures += 1
                    if consecutive_failures >= MAX_CONSECUTIVE_TOOL_FAILURES:
                        raise ToolFailureBudgetError(
                            f"Stopped after {consecutive_failures} consecutive "
                            "tool failures. The tools kept returning errors; "
                            "try a simpler request or check the failing input."
                        )
                elif not is_error:
                    consecutive_failures = 0
                continue

            if isinstance(event, AgentInput):
                if answer_complete and content_emitted:
                    answer_parts.append("\n\n")
                    yield AnswerDelta("\n\n")
                answer_complete = False
                continue

            if isinstance(event, AgentStream):
                _record_usage(accumulator, event.raw)
                if event.thinking_delta:
                    accumulator.has_thinking = True
                    thinking_parts.append(event.thinking_delta)
                    yield ThinkingDelta(event.thinking_delta)
                if event.delta:
                    if separator_pending:
                        separator_pending = False
                        separator = _paragraph_break_after_tool(answer_parts)
                        if separator:
                            answer_parts.append(separator)
                            yield AnswerDelta(separator)
                    content_emitted = True
                    answer_parts.append(event.delta)
                    yield AnswerDelta(event.delta)
                continue

            if isinstance(event, AgentOutput):
                if event.tool_calls:
                    if content_emitted and "".join(answer_parts).strip():
                        separator_pending = True
                else:
                    answer_complete = True
                if not content_emitted:
                    final = event.response.content or ""
                    if final.strip() and (
                        final.strip() != "".join(thinking_parts).strip()
                    ):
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

    finally:
        accumulator.answer_text = "".join(answer_parts).strip()

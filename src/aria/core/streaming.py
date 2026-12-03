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
    """Mutable result of one streamed turn."""

    answer_text: str = ""
    tools_called: list[str] = field(default_factory=list)
    has_thinking: bool = False
    emitted: bool = False


def _step_label(event: ToolCall) -> str:
    tool_name = (event.tool_name or "").strip() or "tool"
    label = (event.tool_kwargs or {}).get("reason")
    if isinstance(label, str):
        label = label.strip()
        if len(label) >= 2 and label.startswith('"') and label.endswith('"'):
            label = label[1:-1].strip()
    else:
        label = tool_name
    return label or tool_name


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

"""Plain-word step labels and usage capture for streamed turns."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from llama_index.core.agent.workflow import (
    AgentStream,
    ToolCall,
    ToolCallResult,
)
from llama_index.core.tools.types import ToolOutput

from aria.core.streaming import (
    StreamAccumulator,
    ToolFailureBudgetError,
    _record_usage,
    _step_label,
    stream_agent_response,
)


def _call(tool: str, **kwargs: Any) -> ToolCall:
    return ToolCall(tool_name=tool, tool_kwargs=kwargs, tool_id="t1")


@pytest.mark.parametrize(
    ("call", "label"),
    [
        (
            _call(
                "ax",
                reason="find recent work",
                family="web",
                command="search",
                args={"query": "solid-state battery 2026"},
            ),
            'Searched the web — "solid-state battery 2026"',
        ),
        (
            _call(
                "ax",
                reason="read it",
                family="web",
                command="fetch",
                args={"url": "https://example.org/a"},
            ),
            "Read a page — https://example.org/a",
        ),
        (
            _call(
                "ax",
                reason="open it",
                family="browser",
                command="visit",
                args={"url": "https://example.org/a"},
            ),
            "Opened a page in the browser — https://example.org/a",
        ),
        (
            _call(
                "ax",
                reason="compute it",
                family="python",
                command="run",
                args={"code": "print(1)"},
            ),
            "Ran Python",
        ),
        (
            _call(
                "ax",
                reason="r",
                family="documents",
                command="convert",
                args={"file_name": "/home/me/papers/cell-yield.pdf"},
            ),
            "Converted a document — cell-yield.pdf",
        ),
        (
            _call(
                "ax",
                reason="r",
                family="processes",
                command="start",
                args={"name": "crawl-arxiv", "command": "python crawl.py"},
            ),
            "Started a background job — crawl-arxiv",
        ),
        (
            _call("ax", reason="r", family="documents", command="status", args={}),
            "Checked document tools",
        ),
        (
            _call("read_file", reason="r", file_name="/tmp/notes.md"),
            "Read a file — notes.md",
        ),
        (_call("shell", reason="r", commands="ls -la"), 'Ran a command — "ls -la"'),
    ],
)
def test_step_labels_say_what_happened_in_plain_words(call: ToolCall, label: str):
    assert _step_label(call) == label


def test_unknown_shapes_fall_back_to_reason_then_tool_name():
    assert (
        _step_label(_call("ax", reason='"Check the thing"', family="nope", command="x"))
        == "Check the thing"
    )
    assert _step_label(_call("mystery")) == "mystery"


def test_long_details_are_shortened():
    label = _step_label(
        _call(
            "ax", reason="r", family="web", command="search", args={"query": "x" * 200}
        )
    )
    assert len(label) == 72 and label.endswith("…")


@pytest.mark.parametrize(
    "raw",
    [
        {"usage": {"prompt_tokens": 6100, "completion_tokens": 412}},
        SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=6100, completion_tokens=412)
        ),
    ],
)
def test_usage_chunk_is_recorded(raw: object):
    accumulator = StreamAccumulator()
    _record_usage(accumulator, {"usage": None})
    _record_usage(accumulator, raw)
    assert (accumulator.prompt_tokens, accumulator.completion_tokens) == (6100, 412)


async def test_stream_keeps_the_last_reported_usage():
    class Handler:
        async def stream_events(self):
            for prompt in (5000, 6100):
                yield AgentStream(
                    delta="hi",
                    response="hi",
                    current_agent_name="aria",
                    tool_calls=[],
                    raw={"usage": {"prompt_tokens": prompt, "completion_tokens": 9}},
                )

        def __await__(self):
            async def done():
                return SimpleNamespace(response=SimpleNamespace(content="hihi"))

            return done().__await__()

    accumulator = StreamAccumulator()
    events = [event async for event in stream_agent_response(Handler(), accumulator)]
    assert events and accumulator.prompt_tokens == 6100


def _tool_result(
    tool: str,
    kwargs: dict[str, Any],
    *,
    error: bool,
    recoverable: bool = True,
    tool_id: str = "t1",
) -> ToolCallResult:
    payload: dict[str, Any] = {"status": "error" if error else "success", "tool": tool}
    if error:
        payload["data"] = {"error": {"code": "test_error", "recoverable": recoverable}}
    content = json.dumps(payload)
    return ToolCallResult(
        tool_name=tool,
        tool_kwargs=kwargs,
        tool_id=tool_id,
        tool_output=ToolOutput(
            content=content,
            tool_name=tool,
            raw_input=kwargs,
            raw_output=content,
            # Tools return error envelopes instead of raising, so the
            # envelope status -- not ToolOutput.is_error -- must drive this.
            is_error=False,
        ),
        return_direct=False,
    )


async def test_consecutive_tool_failures_stop_the_turn():
    """Five different failing calls in a row end the turn deterministically."""

    class Handler:
        async def stream_events(self):
            for index in range(5):
                kwargs = {"reason": f"attempt {index}", "url": f"https://bad/{index}"}
                yield ToolCall(tool_name="ax", tool_kwargs=kwargs, tool_id=f"t{index}")
                yield _tool_result("ax", kwargs, error=True)

        def __await__(self):
            async def done():
                return SimpleNamespace(response=SimpleNamespace(content=""))

            return done().__await__()

    with pytest.raises(ToolFailureBudgetError, match="5 consecutive tool failures"):
        async for _ in stream_agent_response(Handler(), StreamAccumulator()):
            pass


async def test_a_success_resets_the_failure_streak():
    """Isolated failures are allowed; only consecutive failures trip the cap."""

    class Handler:
        async def stream_events(self):
            index = 0
            for _ in range(4):
                kwargs = {"reason": f"bad {index}", "url": f"https://bad/{index}"}
                yield ToolCall(tool_name="ax", tool_kwargs=kwargs, tool_id=f"t{index}")
                yield _tool_result("ax", kwargs, error=True)
                index += 1
            kwargs = {"reason": "good", "url": "https://good/1"}
            yield ToolCall(tool_name="ax", tool_kwargs=kwargs, tool_id="good")
            yield _tool_result("ax", kwargs, error=False, tool_id="good")
            for _ in range(4):
                kwargs = {"reason": f"bad {index}", "url": f"https://bad/{index}"}
                yield ToolCall(tool_name="ax", tool_kwargs=kwargs, tool_id=f"t{index}")
                yield _tool_result("ax", kwargs, error=True)
                index += 1

        def __await__(self):
            async def done():
                return SimpleNamespace(response=SimpleNamespace(content="done"))

            return done().__await__()

    events = [
        event async for event in stream_agent_response(Handler(), StreamAccumulator())
    ]
    assert events


async def test_answer_continued_after_steering_is_separated():
    """A second LLM step after a final answer (steering) starts a new paragraph."""
    from llama_index.core.agent.workflow import AgentInput, AgentOutput
    from llama_index.core.base.llms.types import ChatMessage, MessageRole

    user_msg = ChatMessage(role=MessageRole.USER, content="go")

    class Handler:
        async def stream_events(self):
            yield AgentInput(input=[user_msg], current_agent_name="Aria")
            yield AgentStream(
                delta="first", response="first", current_agent_name="Aria"
            )
            yield AgentOutput(
                response=ChatMessage(role=MessageRole.ASSISTANT, content="first"),
                current_agent_name="Aria",
                tool_calls=[],
            )
            yield AgentInput(input=[user_msg], current_agent_name="Aria")
            yield AgentStream(
                delta="second", response="second", current_agent_name="Aria"
            )
            yield AgentOutput(
                response=ChatMessage(role=MessageRole.ASSISTANT, content="second"),
                current_agent_name="Aria",
                tool_calls=[],
            )

        def __await__(self):
            async def done():
                return AgentOutput(
                    response=ChatMessage(role=MessageRole.ASSISTANT, content="second"),
                    current_agent_name="Aria",
                    tool_calls=[],
                )

            return done().__await__()

    accumulator = StreamAccumulator()
    events = [event async for event in stream_agent_response(Handler(), accumulator)]
    assert accumulator.answer_text == "first\n\nsecond"
    assert any(getattr(e, "text", "") == "\n\n" for e in events)


async def test_answer_after_tool_step_starts_new_paragraph():
    """Pre-tool narration and the post-tool answer get a paragraph break."""
    from llama_index.core.agent.workflow import AgentInput, AgentOutput
    from llama_index.core.base.llms.types import ChatMessage, MessageRole
    from llama_index.core.llms.llm import ToolSelection

    user_msg = ChatMessage(role=MessageRole.USER, content="go")

    class Handler:
        async def stream_events(self):
            yield AgentInput(input=[user_msg], current_agent_name="Aria")
            yield AgentStream(
                delta="let me check", response="let me check", current_agent_name="Aria"
            )
            yield AgentOutput(
                response=ChatMessage(
                    role=MessageRole.ASSISTANT, content="let me check"
                ),
                current_agent_name="Aria",
                tool_calls=[
                    ToolSelection(tool_id="t1", tool_name="ax", tool_kwargs={})
                ],
            )
            yield AgentInput(input=[user_msg], current_agent_name="Aria")
            yield AgentStream(
                delta="it is 42", response="it is 42", current_agent_name="Aria"
            )
            yield AgentOutput(
                response=ChatMessage(role=MessageRole.ASSISTANT, content="it is 42"),
                current_agent_name="Aria",
                tool_calls=[],
            )

        def __await__(self):
            async def done():
                return AgentOutput(
                    response=ChatMessage(
                        role=MessageRole.ASSISTANT, content="it is 42"
                    ),
                    current_agent_name="Aria",
                    tool_calls=[],
                )

            return done().__await__()

    accumulator = StreamAccumulator()
    events = [event async for event in stream_agent_response(Handler(), accumulator)]
    assert accumulator.answer_text == "let me check\n\nit is 42"
    assert any(getattr(e, "text", "") == "\n\n" for e in events)


def _error_result_with_code(code: str, tool_id: str) -> ToolCallResult:
    content = json.dumps(
        {
            "status": "error",
            "tool": "ax",
            "data": {"error": {"code": code, "recoverable": False}},
        }
    )
    return ToolCallResult(
        tool_name="ax",
        tool_kwargs={},
        tool_id=tool_id,
        tool_output=ToolOutput(
            content=content,
            tool_name="ax",
            raw_input={},
            raw_output=content,
            is_error=True,
        ),
        return_direct=False,
    )


async def test_correctable_and_dead_host_errors_do_not_burn_the_budget():
    """invalid_args and host_unreachable are not tool outages."""

    class Handler:
        async def stream_events(self):
            codes = ["invalid_args", "host_unreachable"] * 4  # 8 non-outage
            for index, code in enumerate(codes):
                yield ToolCall(
                    tool_name="ax", tool_kwargs={"i": index}, tool_id=f"t{index}"
                )
                yield _error_result_with_code(code, f"t{index}")
            yield AgentStream(delta="done", response="done", current_agent_name="aria")

        def __await__(self):
            async def done():
                return SimpleNamespace(response=SimpleNamespace(content="done"))

            return done().__await__()

    events = [
        event async for event in stream_agent_response(Handler(), StreamAccumulator())
    ]
    assert events

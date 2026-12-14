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

from aria.core.events import ToolCallStarted
from aria.core.streaming import (
    RepeatedToolCallError,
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


async def test_repeated_identical_tool_calls_stop_the_turn():
    class Handler:
        async def stream_events(self):
            for index in range(4):
                yield ToolCall(
                    tool_name="shell",
                    tool_kwargs={"commands": "curl https://bad.invalid"},
                    tool_id=f"t{index}",
                )

        def __await__(self):
            async def done():
                return SimpleNamespace(response=SimpleNamespace(content=""))

            return done().__await__()

    accumulator = StreamAccumulator()
    started = []

    with pytest.raises(RepeatedToolCallError, match="repeated the same tool call 4"):
        async for event in stream_agent_response(Handler(), accumulator):
            started.append(event)

    assert len(started) == 3
    assert accumulator.tools_called == ["shell", "shell", "shell", "shell"]


async def test_different_tool_arguments_are_not_repeats():
    class Handler:
        async def stream_events(self):
            for index in range(5):
                yield ToolCall(
                    tool_name="shell",
                    tool_kwargs={"commands": f"echo {index}"},
                    tool_id=f"t{index}",
                )

        def __await__(self):
            async def done():
                return SimpleNamespace(response=SimpleNamespace(content="done"))

            return done().__await__()

    accumulator = StreamAccumulator()
    events = [event async for event in stream_agent_response(Handler(), accumulator)]

    assert len([event for event in events if isinstance(event, ToolCallStarted)]) == 5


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


async def test_non_recoverable_failure_blocks_an_identical_retry():
    """The tool's recoverable=false verdict is enforced, not just suggested."""

    class Handler:
        async def stream_events(self):
            kwargs = {"reason": "fetch", "url": "https://bad.invalid/x"}
            yield ToolCall(tool_name="ax", tool_kwargs=kwargs, tool_id="t1")
            yield _tool_result("ax", kwargs, error=True, recoverable=False)
            yield ToolCall(tool_name="ax", tool_kwargs=kwargs, tool_id="t2")

        def __await__(self):
            async def done():
                return SimpleNamespace(response=SimpleNamespace(content=""))

            return done().__await__()

    with pytest.raises(RepeatedToolCallError, match="non-recoverable"):
        async for _ in stream_agent_response(Handler(), StreamAccumulator()):
            pass


async def test_reason_wording_does_not_hide_a_repeat():
    """The model may rephrase `reason`; it is not part of the call identity."""

    class Handler:
        async def stream_events(self):
            for index in range(4):
                yield ToolCall(
                    tool_name="shell",
                    tool_kwargs={
                        "reason": f"attempt number {index}",
                        "commands": "curl https://bad.invalid",
                    },
                    tool_id=f"t{index}",
                )

        def __await__(self):
            async def done():
                return SimpleNamespace(response=SimpleNamespace(content=""))

            return done().__await__()

    with pytest.raises(RepeatedToolCallError):
        async for _ in stream_agent_response(Handler(), StreamAccumulator()):
            pass

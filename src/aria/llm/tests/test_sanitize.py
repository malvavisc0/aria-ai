"""Tests for aria.llm._sanitize — malformed tool-call argument recovery.

These lock in the safety net that cleans up malformed ``function.arguments``
before they reach vLLM.  The streaming generator stores raw args and defers
cleanup to :func:`_sanitize_messages` (next-turn replay) and
``get_tool_calls_from_response`` (same-turn execution), so these tests pin
that cleanup path rather than the generator.
"""

from __future__ import annotations

import json

from llama_index.core.base.llms.types import (
    ChatMessage,
    MessageRole,
    TextBlock,
    ToolCallBlock,
)

from aria.llm._sanitize import (
    _sanitize_messages,
    _sanitize_tool_call_args,
)

_MALFORMED_INPUTS = [
    '{"reason": "partial',  # truncated, no closing quote/brace
    '{"a": 1} {"b": 2}',  # two concatenated JSON objects
    '{"a": 1} trailing garbage',  # trailing non-JSON
    "hello world",  # pure non-JSON text
    "",  # empty
]


class TestSanitizeToolCallArgs:
    """Malformed JSON arguments must recover to a JSON-safe dict, never raise."""

    def test_returns_dict_for_every_malformed_input(self) -> None:
        for raw in _MALFORMED_INPUTS:
            result = _sanitize_tool_call_args(raw)
            assert isinstance(result, dict)
            # The recovered value must itself be JSON-serialisable.
            json.dumps(result)

    def test_valid_dict_passes_through(self) -> None:
        obj = {"reason": "do work", "count": 3}
        assert _sanitize_tool_call_args(obj) is obj

    def test_valid_string_is_parsed(self) -> None:
        assert _sanitize_tool_call_args('{"reason": "ok"}') == {"reason": "ok"}

    def test_partial_key_value_fragments_are_dropped(self) -> None:
        """A truncated argument set must not be executed with guessed fields."""
        raw = '{"file_name": "/tmp/x", "contents": "abc'
        assert _sanitize_tool_call_args(raw) == {}


class TestSanitizeMessagesReplaySafety:
    """A stored message with malformed tool kwargs must be sanitised on replay."""

    def _message(self, tool_kwargs: str) -> ChatMessage:
        return ChatMessage(
            role=MessageRole.ASSISTANT,
            blocks=[
                ToolCallBlock(
                    tool_call_id="t1",
                    tool_kwargs=tool_kwargs,
                    tool_name="ax",
                )
            ],
        )

    def test_malformed_tool_kwargs_becomes_valid_json(self) -> None:
        msg = self._message('{"reason": "partial')
        sanitized = _sanitize_messages([msg])

        block = sanitized[0].blocks[0]
        assert isinstance(block, ToolCallBlock)
        assert isinstance(block.tool_kwargs, str)
        json.loads(block.tool_kwargs)  # must not raise on replay

    def test_concatenated_objects_becomes_valid_json(self) -> None:
        msg = self._message('{"a": 1} {"b": 2}')
        sanitized = _sanitize_messages([msg])

        block = sanitized[0].blocks[0]
        assert isinstance(block, ToolCallBlock)
        assert isinstance(block.tool_kwargs, str)
        # Must be valid JSON so vLLM's replay json.loads() cannot crash; the
        # exact recovery (first object) is not the guarantee under test.
        json.loads(block.tool_kwargs)

    def test_clean_message_is_unchanged(self) -> None:
        msg = self._message('{"reason": "ok", "family": "mcp"}')
        sanitized = _sanitize_messages([msg])

        assert sanitized[0] is msg

    def test_compact_json_arguments_are_not_reformatted(self) -> None:
        """Valid compact JSON must pass through byte-identical.

        Re-serializing (adding spaces) would mark every compact vLLM
        tool call as "changed" and force a message rebuild.
        """
        msg = self._message('{"reason":"ok","family":"mcp"}')
        sanitized = _sanitize_messages([msg])

        assert sanitized[0] is msg

    def test_rebuilt_message_keeps_tool_blocks_with_text(self) -> None:
        """A repaired message preserves text AND tool-call blocks.

        Passing content= to ChatMessage rebuilds blocks from text alone,
        which would silently drop the tool calls being sanitized.
        """
        msg = ChatMessage(
            role=MessageRole.ASSISTANT,
            blocks=[
                TextBlock(text="calling the tool"),
                ToolCallBlock(
                    tool_call_id="t1",
                    tool_kwargs='{"reason": "partial',
                    tool_name="ax",
                ),
            ],
        )
        sanitized = _sanitize_messages([msg])

        block_types = [type(b) for b in sanitized[0].blocks]
        assert block_types == [TextBlock, ToolCallBlock]
        assert sanitized[0].content == "calling the tool"
        # The repaired arguments must parse as valid JSON.
        repaired = sanitized[0].blocks[1]
        assert isinstance(repaired, ToolCallBlock)
        kwargs = repaired.tool_kwargs
        assert isinstance(kwargs, str)
        assert isinstance(json.loads(kwargs), dict)

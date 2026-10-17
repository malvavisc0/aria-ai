from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from aria.web import message_pipeline as pipeline
from aria.web.tests._message_pipeline_helpers import _mock_message


class TestRoutePipelineError:
    """Tests for _route_pipeline_error — error-to-user-message routing."""

    def test_context_overflow_message(self) -> None:
        """Substring 'maximum context length' maps to overflow message."""
        msg = pipeline._route_pipeline_error(
            "This model's maximum context length is 32768 tokens."
        )
        assert "context window" in msg
        assert "new conversation" in msg

    def test_generic_message_for_unknown_error(self) -> None:
        """Anything else maps to the generic retry message."""
        msg = pipeline._route_pipeline_error("Connection refused")
        assert msg == "An error occurred. Please try again."

    def test_case_insensitive_match(self) -> None:
        """Matching is case-insensitive."""
        msg = pipeline._route_pipeline_error("MAXIMUM CONTEXT LENGTH exceeded")
        assert "context window" in msg

    def test_empty_string_returns_generic(self) -> None:
        """Empty error string falls through to generic."""
        assert (
            pipeline._route_pipeline_error("") == "An error occurred. Please try again."
        )


class TestStreamFailure:
    """Tests for interrupted streams that never emitted a token."""

    @pytest.mark.asyncio
    async def test_failed_stream_before_tokens_skips_remove(self, monkeypatch) -> None:
        """A failed turn where no tokens were streamed must not call remove()
        (nothing to remove — the message was never sent to the frontend).

        A separate error cl.Message is sent by _fail_turn; that uses its own
        mock, so we only assert on the streaming output mock.
        """
        from aria.config.models import Chat as ChatConfigCls

        monkeypatch.setattr(ChatConfigCls.__dict__["max_iteration"], "_value", 10)
        mark_mock = AsyncMock()
        monkeypatch.setattr(pipeline, "_mark_message_processed", mark_mock)
        monkeypatch.setattr(pipeline, "_rollback_memory", AsyncMock())
        object.__setattr__(pipeline._state, "agents_workflow", MagicMock())
        object.__setattr__(pipeline._state, "validate_initialized", lambda: None)
        monkeypatch.setattr(
            pipeline,
            "handle_message",
            AsyncMock(return_value=("prompt", {})),
        )
        monkeypatch.setattr(
            pipeline,
            "stream_agent_response",
            AsyncMock(side_effect=RuntimeError("boom")),
        )
        monkeypatch.setattr(
            pipeline.cl,
            "user_session",
            SimpleNamespace(
                get=lambda k: MagicMock(
                    session_id="thread-1",
                    aget=AsyncMock(return_value=[]),
                    aget_all=AsyncMock(return_value=[]),
                ),
                set=lambda k, v: None,
            ),
        )

        outputs = []

        def _make_message(**kw):
            m = MagicMock()
            m.send = AsyncMock()
            m.update = AsyncMock()
            m.remove = AsyncMock()
            m.streaming = False
            outputs.append(m)
            return m

        monkeypatch.setattr(pipeline.cl, "Message", _make_message)
        monkeypatch.setattr(pipeline.cl, "ErrorMessage", _make_message)

        message = _mock_message(
            id="msg-1",
            content="Hello",
            command=None,
            thread_id="thread-1",
            elements=[],
            metadata={},
        )

        await pipeline.on_message_handler(message)

        # First Message is the unsent streaming output; the second is the
        # error notice sent by _fail_turn.
        streaming_output = outputs[0]
        streaming_output.send.assert_not_awaited()
        streaming_output.remove.assert_not_awaited()
        streaming_output.update.assert_not_awaited()

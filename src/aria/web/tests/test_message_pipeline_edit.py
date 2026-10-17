from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from aria.web import message_pipeline as pipeline
from aria.web.tests._message_pipeline_helpers import _mock_message


class TestEditDetection:
    """Tests for metadata-based edit detection."""

    @pytest.mark.asyncio
    async def test_mark_message_processed(self, monkeypatch) -> None:
        """_mark_message_processed persists _aria_processed in metadata."""
        created_steps = []
        mock_data_layer = MagicMock()
        mock_data_layer.create_step = AsyncMock(
            side_effect=lambda d: created_steps.append(d)
        )
        monkeypatch.setattr(
            pipeline,
            "get_data_layer_handler",
            lambda: mock_data_layer,
        )

        message = MagicMock()
        message.id = "msg-1"
        message.metadata = {"location": "http://localhost"}
        message.to_dict.return_value = {
            "id": "msg-1",
            "type": "user_message",
            "output": "Hello",
            "metadata": {"location": "http://localhost"},
        }

        await pipeline._mark_message_processed(message)

        assert len(created_steps) == 1
        meta = created_steps[0]["metadata"]
        assert meta["processed"] is True
        assert meta["location"] == "http://localhost"
        # All default keys are always present
        assert meta["tools_called"] == []
        assert meta["has_thinking"] is False
        assert meta["prompt_enhanced"] is False
        assert meta["attachments"] == []
        assert meta["error"] == ""

    @pytest.mark.asyncio
    async def test_mark_message_processed_writes_flag_in_memory(
        self, monkeypatch
    ) -> None:
        """The processed flag is written onto the in-memory message too.

        Chainlit's ``edit_message`` mutates the same object and re-invokes
        ``on_message``, so the flag must live on ``message.metadata`` for a
        same-session edit to be detected.
        """
        mock_data_layer = MagicMock()
        mock_data_layer.create_step = AsyncMock()
        monkeypatch.setattr(pipeline, "get_data_layer_handler", lambda: mock_data_layer)

        message = MagicMock()
        message.id = "msg-1"
        message.metadata = {"location": "http://localhost"}
        message.to_dict.return_value = {"id": "msg-1", "metadata": {}}

        await pipeline._mark_message_processed(message)

        assert message.metadata["processed"] is True
        assert message.metadata["location"] == "http://localhost"

    @pytest.mark.asyncio
    async def test_workflow_init_takes_edit_branch_when_flag_in_memory(
        self, monkeypatch
    ) -> None:
        """``_workflow_init`` reads the flag off ``message.metadata``, so a
        same-session redelivery (flag already written in-memory) triggers
        the edit reset."""
        reset_called: list[str] = []

        async def mock_reset(thread_id: str) -> Any:
            reset_called.append(thread_id)
            return MagicMock()

        monkeypatch.setattr(pipeline, "_reset_memory_for_edit", mock_reset)
        monkeypatch.setattr(pipeline, "_sanitize_memory", AsyncMock())
        monkeypatch.setattr(
            pipeline, "handle_message", AsyncMock(return_value=("prompt", {}))
        )

        mock_memory = MagicMock()
        mock_memory.session_id = "thread-1"
        mock_session = {"memory": mock_memory}
        monkeypatch.setattr(
            pipeline.cl,
            "user_session",
            SimpleNamespace(
                get=lambda k: mock_session.get(k),
                set=lambda k, v: mock_session.__setitem__(k, v),
            ),
        )

        message = _mock_message(
            id="msg-1",
            content="Edited",
            thread_id="thread-1",
            metadata={"processed": True},
        )

        await pipeline._workflow_init(message)

        assert reset_called == ["thread-1"]

    @pytest.mark.asyncio
    async def test_edit_detected_when_processed_flag_set(self, monkeypatch) -> None:
        """on_message_handler detects edit via _aria_processed metadata."""
        # Track whether _reset_memory_for_edit was called
        reset_called = []
        mock_memory = MagicMock()
        mock_memory.session_id = "thread-1"
        mock_memory.aget = AsyncMock(return_value=[])
        mock_memory.set = MagicMock()

        async def mock_reset(thread_id):
            reset_called.append(thread_id)
            return mock_memory

        monkeypatch.setattr(pipeline, "_reset_memory_for_edit", mock_reset)
        monkeypatch.setattr(pipeline, "_mark_message_processed", AsyncMock())

        # Mock all the dependencies — use object.__setattr__ to bypass
        # Pydantic's frozen/strict __setattr__ on AppState.
        mock_workflow = MagicMock()
        object.__setattr__(pipeline._state, "agents_workflow", mock_workflow)
        object.__setattr__(
            pipeline._state,
            "validate_initialized",
            lambda: None,
        )

        # Mock handle_message
        monkeypatch.setattr(
            pipeline,
            "handle_message",
            AsyncMock(return_value=("prompt", {})),
        )

        # Mock user_session
        mock_session = {"memory": mock_memory}
        monkeypatch.setattr(
            pipeline.cl,
            "user_session",
            SimpleNamespace(
                get=lambda k: mock_session.get(k),
                set=lambda k, v: mock_session.__setitem__(k, v),
            ),
        )

        # Mock the workflow run + streaming
        monkeypatch.setattr(
            pipeline,
            "stream_agent_response",
            AsyncMock(return_value=(True, {}, "")),
        )

        mock_handler = MagicMock()
        workflow = pipeline._state.agents_workflow
        assert workflow is not None
        workflow.run = MagicMock(return_value=mock_handler)

        # Mock cl.Message for output
        mock_output = MagicMock()
        mock_output.send = AsyncMock()
        mock_output.update = AsyncMock()
        mock_output.remove = AsyncMock()
        monkeypatch.setattr(
            pipeline.cl,
            "Message",
            lambda **kw: mock_output,
        )
        monkeypatch.setattr(
            pipeline.cl,
            "ErrorMessage",
            lambda **kw: SimpleNamespace(send=AsyncMock()),
        )

        # Create message WITH processed (simulating edit)
        message = _mock_message(
            id="msg-1",
            content="Edited hello",
            command=None,
            thread_id="thread-1",
            elements=[],
            metadata={"processed": True},
        )

        await pipeline.on_message_handler(message)

        assert reset_called == ["thread-1"]

    @pytest.mark.asyncio
    async def test_no_reset_on_first_message(self, monkeypatch) -> None:
        """on_message_handler does NOT reset memory on first message."""
        reset_called = []

        async def mock_reset(thread_id):
            reset_called.append(thread_id)
            return MagicMock()

        monkeypatch.setattr(pipeline, "_reset_memory_for_edit", mock_reset)
        monkeypatch.setattr(pipeline, "_mark_message_processed", AsyncMock())

        mock_workflow = MagicMock()
        object.__setattr__(pipeline._state, "agents_workflow", mock_workflow)
        object.__setattr__(pipeline._state, "validate_initialized", lambda: None)
        monkeypatch.setattr(
            pipeline,
            "handle_message",
            AsyncMock(return_value=("prompt", {})),
        )

        mock_memory = MagicMock()
        mock_memory.session_id = "thread-1"
        mock_memory.aget = AsyncMock(return_value=[])
        mock_memory.set = MagicMock()
        mock_session = {"memory": mock_memory}
        monkeypatch.setattr(
            pipeline.cl,
            "user_session",
            SimpleNamespace(
                get=lambda k: mock_session.get(k),
                set=lambda k, v: mock_session.__setitem__(k, v),
            ),
        )

        monkeypatch.setattr(
            pipeline,
            "stream_agent_response",
            AsyncMock(return_value=(True, {}, "")),
        )

        mock_handler = MagicMock()
        workflow = pipeline._state.agents_workflow
        assert workflow is not None
        workflow.run = MagicMock(return_value=mock_handler)

        mock_output = MagicMock()
        mock_output.send = AsyncMock()
        mock_output.update = AsyncMock()
        mock_output.remove = AsyncMock()
        monkeypatch.setattr(
            pipeline.cl,
            "Message",
            lambda **kw: mock_output,
        )
        monkeypatch.setattr(
            pipeline.cl,
            "ErrorMessage",
            lambda **kw: SimpleNamespace(send=AsyncMock()),
        )

        # First message — no processed in metadata
        message = _mock_message(
            id="msg-1",
            content="Hello",
            command=None,
            thread_id="thread-1",
            elements=[],
            metadata={},
        )

        await pipeline.on_message_handler(message)

        assert reset_called == []

"""Tests for aria.llm.memory.

Verifies that ``BackgroundFlushMemory`` keeps the chat-store write
on the awaited path while running the expensive ``_manage_queue``
waterfall as a background task, never drops a flush that was
requested while another was in flight, refuses the sync API, and
that ``IdempotentVectorMemoryBlock`` derives stable node IDs from the
message text so re-embedding the same content does not accumulate
duplicates.
"""

from __future__ import annotations

import asyncio
from typing import Any, Sequence, cast

import pytest
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.base.llms.types import ChatMessage, MessageRole, TextBlock
from llama_index.core.memory import Memory, VectorMemoryBlock
from llama_index.core.schema import BaseNode, TextNode
from llama_index.core.vector_stores.types import (
    BasePydanticVectorStore,
    VectorStoreQueryResult,
)

from aria.llm.memory import (
    BackgroundFlushMemory,
    IdempotentVectorMemoryBlock,
    _await_task,
    _hash_node_id,
)


def _msg(role: MessageRole, text: str) -> ChatMessage:
    return ChatMessage(role=role, blocks=[TextBlock(text=text)])


class _FakeEmbedding(BaseEmbedding):
    """Embedding stub that returns a deterministic float vector."""

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return [float(len(query))]

    def _get_query_embedding(self, query: str) -> list[float]:
        return [float(len(query))]

    def _get_text_embedding(self, text: str) -> list[float]:
        return [float(len(text))]


class _RecordingVectorStore(BasePydanticVectorStore):
    """Vector store stub that records every inserted TextNode."""

    def __init__(self, stores_text: bool = True) -> None:
        super().__init__(stores_text=stores_text)
        self._nodes: list[TextNode] = []
        self._queries: list[Any] = []

    @property
    def nodes(self) -> list[TextNode]:
        return self._nodes

    @property
    def queries(self) -> list[Any]:
        return self._queries

    @property
    def client(self) -> None:
        return None

    async def async_add(self, nodes: Sequence[BaseNode], **_: Any) -> list[str]:
        self._nodes.extend(cast(Sequence[TextNode], nodes))
        return [n.node_id for n in nodes]

    def add(self, nodes: Sequence[BaseNode], **_: Any) -> list[str]:
        self._nodes.extend(cast(Sequence[TextNode], nodes))
        return [n.node_id for n in nodes]

    def get_nodes(
        self,
        node_ids: list[str] | None = None,
        filters: Any = None,
    ) -> list[BaseNode]:
        del filters
        if node_ids is None:
            return list(self._nodes)
        wanted = set(node_ids)
        return [node for node in self._nodes if node.node_id in wanted]

    def query(self, *args: Any, **kwargs: Any) -> Any:
        return None

    async def aquery(self, query: Any, **kwargs: Any) -> Any:
        self.queries.append(query)
        return VectorStoreQueryResult(nodes=[], similarities=[])

    def delete(self, *args: Any, **kwargs: Any) -> None:
        return None


class TestIdempotentVectorBlock:
    """Re-inserting identical content reuses the same node ID."""

    @pytest.mark.asyncio
    async def test_assigns_deterministic_node_id(self) -> None:
        store = _RecordingVectorStore()
        block = IdempotentVectorMemoryBlock(
            name="vector_memory",
            vector_store=store,
            embed_model=_FakeEmbedding(),
        )
        msgs = [_msg(MessageRole.USER, "hi")]
        await block._aput(msgs)
        await block._aput(msgs)

        assert len(store.nodes) == 1
        assert store.nodes[0].node_id == _hash_node_id(
            "<message role='user'>hi</message>"
        )

    @pytest.mark.asyncio
    async def test_dedupes_identical_messages_in_one_batch(self) -> None:
        store = _RecordingVectorStore()
        block = IdempotentVectorMemoryBlock(
            name="vector_memory",
            vector_store=store,
            embed_model=_FakeEmbedding(),
        )

        await block._aput([_msg(MessageRole.USER, "hi"), _msg(MessageRole.USER, "hi")])

        assert len(store.nodes) == 1

    @pytest.mark.asyncio
    async def test_skips_empty_messages(self) -> None:
        store = _RecordingVectorStore()
        block = IdempotentVectorMemoryBlock(
            name="vector_memory",
            vector_store=store,
            embed_model=_FakeEmbedding(),
        )
        await block._aput([])
        assert store.nodes == []

    @pytest.mark.asyncio
    async def test_skips_tool_messages(self) -> None:
        """Tool-role JSON must never reach the vector store.

        Tool outputs are multi-KB JSON blobs: embedding them dominates
        flush time and they surface as noise in every retrieval.
        """
        store = _RecordingVectorStore()
        block = IdempotentVectorMemoryBlock(
            name="vector_memory",
            vector_store=store,
            embed_model=_FakeEmbedding(),
        )
        await block._aput(
            [
                _msg(MessageRole.USER, "find me a widget"),
                _msg(MessageRole.TOOL, '{"status": "error", "data": {"huge": true}}'),
                _msg(MessageRole.ASSISTANT, "the widget is in aisle 3"),
            ]
        )
        assert len(store.nodes) == 2
        assert all("role='tool'" not in n.text for n in store.nodes)

    @pytest.mark.asyncio
    async def test_attaches_session_id_via_additional_kwargs(self) -> None:
        """The base ``aput`` wrapper injects session_id into additional_kwargs."""
        store = _RecordingVectorStore()
        block = IdempotentVectorMemoryBlock(
            name="vector_memory",
            vector_store=store,
            embed_model=_FakeEmbedding(),
        )
        msg = _msg(MessageRole.USER, "hi")
        msg.additional_kwargs["session_id"] = "thread-abc"
        await block._aput([msg])
        assert store.nodes[0].metadata["session_id"] == "thread-abc"

    @pytest.mark.asyncio
    async def test_session_id_does_not_leak_into_text(self) -> None:
        """session_id must be popped — it must not appear in the node text.

        If it leaked, it would pollute both the embedding and the
        content hash, degrading retrieval and breaking idempotency
        across sessions.
        """
        store = _RecordingVectorStore()
        block = IdempotentVectorMemoryBlock(
            name="vector_memory",
            vector_store=store,
            embed_model=_FakeEmbedding(),
        )
        msg = _msg(MessageRole.USER, "hi")
        msg.additional_kwargs["session_id"] = "thread-abc"
        await block._aput([msg])
        assert "session_id" not in store.nodes[0].text
        assert "thread-abc" not in store.nodes[0].text

    @pytest.mark.asyncio
    async def test_text_matches_base_vector_block(self) -> None:
        """Guard: each per-message node text must match the base class.

        ``IdempotentVectorMemoryBlock._aput`` builds one node per message
        with a hash-based node ID, reimplementing the base extraction
        loop.  If the text formatting drifts from upstream
        ``VectorMemoryBlock._aput``, dedup and retrieval consistency break
        silently.  This test asserts each node text is byte-identical to
        the base class's per-message node for representative inputs.
        """
        msgs = [
            _msg(MessageRole.USER, "hello world"),
            _msg(MessageRole.ASSISTANT, "hi there"),
        ]
        msgs[0].additional_kwargs["session_id"] = "t1"
        msgs[1].additional_kwargs["extra"] = "data"

        base_store = _RecordingVectorStore()
        base_block = VectorMemoryBlock(
            name="vector_memory",
            vector_store=base_store,
            embed_model=_FakeEmbedding(),
        )
        idem_store = _RecordingVectorStore()
        idem_block = IdempotentVectorMemoryBlock(
            name="vector_memory",
            vector_store=idem_store,
            embed_model=_FakeEmbedding(),
        )

        for msg in msgs:
            await base_block._aput([msg])
            await idem_block._aput([msg])

        assert len(idem_store.nodes) == 2
        for base_node, idem_node in zip(base_store.nodes, idem_store.nodes):
            assert base_node.text == idem_node.text

    @pytest.mark.asyncio
    async def test_no_duplicate_ids_across_batches(self) -> None:
        """Same content yields the same node ID across different batches.

        A batch flush and a replay of the same turns as a different-sized
        list must hash to identical IDs so Chroma's idempotent ``add``
        drops the re-insert instead of appending a duplicate.
        """
        store = _RecordingVectorStore()
        block = IdempotentVectorMemoryBlock(
            name="vector_memory",
            vector_store=store,
            embed_model=_FakeEmbedding(),
        )
        user = _msg(MessageRole.USER, "same turn")
        assistant = _msg(MessageRole.ASSISTANT, "same reply")

        await block._aput([user, assistant])
        await block._aput([user])
        await block._aput([assistant])

        ids = [n.node_id for n in store.nodes]
        assert len(ids) == 2
        assert len(set(ids)) == 2


class TestVectorRetrievalQuery:
    """Retrieval queries use the latest user text, capped in length."""

    @staticmethod
    def _make_block() -> tuple[_RecordingVectorStore, IdempotentVectorMemoryBlock]:
        store = _RecordingVectorStore()
        block = IdempotentVectorMemoryBlock(
            name="vector_memory",
            vector_store=store,
            embed_model=_FakeEmbedding(),
        )
        return store, block

    @pytest.mark.asyncio
    async def test_queries_with_latest_user_text(self) -> None:
        store, block = self._make_block()
        await block._aget(
            [
                _msg(MessageRole.USER, "the earlier question"),
                _msg(MessageRole.ASSISTANT, "huge tool json as trailing message"),
                _msg(MessageRole.USER, "and what about X?"),
                _msg(MessageRole.ASSISTANT, "trailing answer"),
            ]
        )
        assert store.queries[-1].query_str == "and what about X?"

    @pytest.mark.asyncio
    async def test_caps_query_length(self) -> None:
        store, block = self._make_block()
        await block._aget([_msg(MessageRole.USER, "q" * 5000)])
        assert store.queries[-1].query_str == "q" * 200
        assert store.queries[-1].query_embedding == [200.0]

    @pytest.mark.asyncio
    async def test_no_user_text_skips_retrieval(self) -> None:
        store, block = self._make_block()
        result = await block._aget([_msg(MessageRole.ASSISTANT, "hi")])
        assert result == ""
        assert store.queries == []

    @pytest.mark.asyncio
    async def test_filters_session_without_mutating_query_kwargs(self) -> None:
        store, block = self._make_block()
        await block._aget([_msg(MessageRole.USER, "hello")], session_id="thread-1")

        filters = store.queries[-1].filters
        assert filters is not None
        assert any(
            getattr(item, "key", None) == "session_id"
            and getattr(item, "value", None) == "thread-1"
            for item in filters.filters
        )
        assert "filters" not in block.query_kwargs


class TestVectorRetrievalTruncation:
    """Recalled nodes are capped so long old messages stay thin."""

    @pytest.mark.asyncio
    async def test_long_retrieved_node_is_truncated(self) -> None:
        class _ResultStore(_RecordingVectorStore):
            async def aquery(self, query: Any, **kwargs: Any) -> Any:
                self.queries.append(query)
                return VectorStoreQueryResult(
                    nodes=[
                        TextNode(
                            text="<message role='user'>" + "x" * 5000 + "</message>"
                        )
                    ],
                    similarities=[0.9],
                )

        store = _ResultStore(stores_text=True)
        block = IdempotentVectorMemoryBlock(
            name="vector_memory",
            vector_store=store,
            embed_model=_FakeEmbedding(),
        )
        result = await block._aget([_msg(MessageRole.USER, "query")])
        assert "chars omitted" in result
        assert len(result) < 1000


class TestBackgroundFlushMemory:
    """``aput`` writes to the chat store but never awaits the waterfall."""

    @staticmethod
    def _make_inner() -> tuple[Memory, Any]:
        """Build a real Memory whose _manage_queue is patched."""

        async def slow_manage(self: Memory) -> None:
            await asyncio.sleep(1.0)

        manage = slow_manage
        inner = Memory.from_defaults(session_id="t1", token_limit=10_000)
        inner._manage_queue = manage.__get__(inner, Memory)
        return inner, manage

    @pytest.mark.asyncio
    async def test_aput_does_not_await_manage_queue(self) -> None:
        inner, _manage = self._make_inner()
        wrapper = BackgroundFlushMemory(inner)

        start = asyncio.get_event_loop().time()
        await wrapper.aput(_msg(MessageRole.USER, "hi"))
        elapsed = asyncio.get_event_loop().time() - start

        assert elapsed < 0.1, (
            f"aput must not block on _manage_queue; took {elapsed:.2f}s"
        )

    @pytest.mark.asyncio
    async def test_aput_writes_to_chat_store(self) -> None:
        inner, _manage = self._make_inner()
        wrapper = BackgroundFlushMemory(inner)

        await wrapper.aput(_msg(MessageRole.USER, "hi"))
        msgs = await inner.sql_store.get_messages(inner.session_id)
        assert [m.content for m in msgs] == ["hi"]

    @pytest.mark.asyncio
    async def test_aput_messages_does_not_await_manage_queue(self) -> None:
        inner, _manage = self._make_inner()
        wrapper = BackgroundFlushMemory(inner)

        start = asyncio.get_event_loop().time()
        await wrapper.aput_messages(
            [_msg(MessageRole.USER, "a"), _msg(MessageRole.ASSISTANT, "b")]
        )
        elapsed = asyncio.get_event_loop().time() - start

        assert elapsed < 0.1, (
            f"aput_messages must not block on _manage_queue; took {elapsed:.2f}s"
        )

    @pytest.mark.asyncio
    async def test_drain_awaits_in_flight_flush(self) -> None:
        inner, _manage = self._make_inner()
        wrapper = BackgroundFlushMemory(inner)

        wrapper._schedule_manage()
        await wrapper.drain()
        assert wrapper._current is None or wrapper._current.done()

    @pytest.mark.asyncio
    async def test_drain_catches_stragglers_added_during_flush(self) -> None:
        """drain() must re-run _manage_queue to catch messages added
        during an in-flight flush — _manage_queue snapshots the store
        once, so those messages would otherwise be lost at shutdown."""
        call_count = 0

        async def counting_manage(self: Memory) -> None:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                await asyncio.sleep(0.05)

        inner = Memory.from_defaults(session_id="t1", token_limit=10_000)
        inner._manage_queue = counting_manage.__get__(inner, Memory)
        wrapper = BackgroundFlushMemory(inner)

        wrapper._schedule_manage()
        await wrapper.drain()
        assert call_count >= 2, "drain must re-run _manage_queue after awaiting"

    @pytest.mark.asyncio
    async def test_only_one_flush_in_flight(self) -> None:
        """Multiple back-to-back aput calls do not queue parallel tasks."""
        inner, _manage = self._make_inner()
        wrapper = BackgroundFlushMemory(inner)

        await wrapper.aput(_msg(MessageRole.USER, "a"))
        first_task = wrapper._current
        assert first_task is not None
        await wrapper.aput(_msg(MessageRole.USER, "b"))
        await wrapper.aput(_msg(MessageRole.USER, "c"))

        assert wrapper._current is first_task
        first_task.cancel()
        try:
            await first_task
        except BaseException:
            pass

    @pytest.mark.asyncio
    async def test_flush_requested_mid_flight_is_replayed(self) -> None:
        """A flush requested while one is running must not be dropped.

        Without the dirty flag the second request is discarded, leaving
        the queue over budget until some later turn happens to schedule
        a flush.
        """
        calls = 0
        started = asyncio.Event()

        async def slow_manage(self: Memory) -> None:
            nonlocal calls
            calls += 1
            started.set()
            await asyncio.sleep(0.05)

        inner = Memory.from_defaults(session_id="t1", token_limit=10_000)
        inner._manage_queue = slow_manage.__get__(inner, Memory)
        wrapper = BackgroundFlushMemory(inner)

        await wrapper.aput(_msg(MessageRole.USER, "a"))
        await started.wait()
        await wrapper.aput(_msg(MessageRole.USER, "b"))
        assert wrapper._dirty is True

        await wrapper.drain()
        assert calls >= 2, "mid-flight flush request must be replayed"

    @pytest.mark.asyncio
    async def test_background_flush_failure_is_logged_not_raised(self) -> None:
        """A failing flush must not surface as an unretrieved task error."""

        async def failing_manage(self: Memory) -> None:
            raise RuntimeError("boom")

        inner = Memory.from_defaults(session_id="t1", token_limit=10_000)
        inner._manage_queue = failing_manage.__get__(inner, Memory)
        wrapper = BackgroundFlushMemory(inner)

        await wrapper.aput(_msg(MessageRole.USER, "a"))
        await wrapper.drain()  # must not raise
        assert wrapper._current is not None
        assert wrapper._current.done()

    @pytest.mark.asyncio
    async def test_schedule_embed_puts_to_blocks_without_queueing(self) -> None:
        """Dropped resume turns reach the vector block, not the live queue."""
        store = _RecordingVectorStore()
        block = IdempotentVectorMemoryBlock(
            name="vector_memory",
            vector_store=store,
            embed_model=_FakeEmbedding(),
        )
        inner = Memory.from_defaults(
            session_id="t1", token_limit=10_000, memory_blocks=[block]
        )
        wrapper = BackgroundFlushMemory(inner)

        wrapper.schedule_embed([_msg(MessageRole.USER, "old turn")])
        await wrapper.drain()

        assert len(store.nodes) == 1
        assert "old turn" in store.nodes[0].text
        assert await inner.aget_all() == []

    @pytest.mark.asyncio
    async def test_schedule_embed_ignores_empty(self) -> None:
        inner, _manage = self._make_inner()
        wrapper = BackgroundFlushMemory(inner)
        wrapper.schedule_embed([])
        assert not wrapper._embeds

    @pytest.mark.asyncio
    async def test_sync_api_is_refused(self) -> None:
        """Sync methods must fail loudly instead of blocking on the waterfall."""
        inner, _manage = self._make_inner()
        wrapper = BackgroundFlushMemory(inner)

        for name in ("get", "get_all", "put", "put_messages", "set", "reset"):
            with pytest.raises(RuntimeError, match="async memory API only"):
                getattr(wrapper, name)()

    @pytest.mark.asyncio
    async def test_delegates_arbitrary_attributes(self) -> None:
        inner, _manage = self._make_inner()
        wrapper = BackgroundFlushMemory(inner)
        assert wrapper.session_id == inner.session_id

    @pytest.mark.asyncio
    async def test_estimate_token_count_delegates_to_inner(self) -> None:
        """Regression: ``aria.core.memory`` trims through this public method.
        It must match the inner Memory's token estimate for a real message
        (the pre-wrapper code reached into ``_estimate_token_count`` directly,
        which fails when the wrapper intercepts the attribute lookup)."""
        inner, _manage = self._make_inner()
        wrapper = BackgroundFlushMemory(inner)
        message = _msg(MessageRole.USER, "count my tokens")

        assert wrapper.estimate_token_count(message) == (
            inner._estimate_token_count(message)
        )
        assert wrapper.estimate_token_count(message) > 0


class TestAwaitTask:
    """Cancellation semantics of the background-task await helper."""

    @pytest.mark.asyncio
    async def test_propagates_caller_cancellation(self) -> None:
        release = asyncio.Event()

        async def _block() -> None:
            await release.wait()

        inner = asyncio.create_task(_block())
        caller = asyncio.create_task(_await_task(inner, "failed"))
        # Cancel after the caller has suspended on inner.
        asyncio.get_running_loop().call_soon(caller.cancel)

        with pytest.raises(asyncio.CancelledError):
            await caller
        with pytest.raises(asyncio.CancelledError):
            await inner

    @pytest.mark.asyncio
    async def test_ignores_self_cancelled_task(self) -> None:
        inner = asyncio.create_task(asyncio.Event().wait())
        inner.cancel()
        await _await_task(inner, "failed")

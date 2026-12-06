"""Per-conversation memory creation and history restoration.

The memory queue keeps recent turns; older turns are flushed to Chroma by
``BackgroundFlushMemory``. Restoring a thread trims the tail to the queue
budget and re-embeds dropped turns idempotently.
"""

from __future__ import annotations

import asyncio

from loguru import logger

from aria.config.models import Embeddings as EmbeddingsConfig
from aria.core.history import (
    _history_fingerprint,
    _sanitize_chat_history,
    _trim_to_budget,
    messages_to_chat_history,
)
from aria.core.state import _state
from aria.core.store.store import ConversationStore, MessageRecord
from aria.llm import get_default_memory
from aria.llm.memory import BackgroundFlushMemory, wrap_memory

_RESUME_BUDGET_HEADROOM = 0.9


def _effective_token_limit() -> int:
    """Memory queue budget clamped to the served context window.

    ``EmbeddingsConfig.token_limit`` derives from the config-time window
    estimate; when startup learned the endpoint actually serves a smaller
    window, the queue budget must not exceed what the model really allows
    or turns hard-fail with ``context_length_exceeded``.
    """
    limit = EmbeddingsConfig.token_limit
    served = _state.context_window
    if served is not None and served < limit:
        return served
    return limit


def create_memory(thread_id: str) -> BackgroundFlushMemory:
    """Create a new conversation memory instance for *thread_id*."""
    if not thread_id:
        raise ValueError("thread_id cannot be None or empty")

    vector_db = _state.vector_db
    assert vector_db is not None
    embed_model = _state.embeddings
    assert embed_model is not None
    return wrap_memory(
        get_default_memory(
            vector_db=vector_db,
            thread_id=thread_id,
            embed_model=embed_model,
            token_limit=_effective_token_limit(),
        )
    )


async def drain_memory(memory: BackgroundFlushMemory | None) -> None:
    """Await outstanding background flush work before discarding *memory*."""
    if memory is None:
        return
    try:
        await memory.drain()
    except Exception:
        logger.warning("Failed to drain background memory flush", exc_info=True)


async def wait_for_initialization(timeout: float = 30.0) -> bool:
    """Wait for the application state to be fully initialized."""
    try:
        await asyncio.wait_for(_state.startup_event.wait(), timeout=timeout)
        return True
    except TimeoutError:
        return False


async def _rollback_memory(memory: BackgroundFlushMemory | None) -> None:
    """Repair dangling/partial turns left by a failed workflow run."""
    if memory is None:
        return
    try:
        messages = await memory.aget_all()
        if not messages:
            return
        before = _history_fingerprint(messages)
        repaired = _sanitize_chat_history(messages)
        after = _history_fingerprint(repaired)
        if before != after:
            logger.debug(
                "Rolling back dangling/partial turn from memory "
                f"({len(messages)} → {len(repaired)} messages)"
            )
            await memory.aset(repaired)
    except Exception:
        logger.warning("Failed to rollback memory", exc_info=True)


async def _reset_memory_for_edit(
    thread_id: str,
    store: ConversationStore,
) -> BackgroundFlushMemory:
    """Reset and rebuild memory after a message edit."""
    try:
        if _state.vector_db is not None:
            await asyncio.to_thread(_state.vector_db.delete_collection, thread_id)
    except Exception:
        logger.debug(
            f"Could not delete vector collection for {thread_id}",
            exc_info=True,
        )

    messages = await asyncio.to_thread(store.get_messages, thread_id)
    if not messages:
        raise KeyError(f"Conversation {thread_id} has no messages to restore")
    return await restore_chat_history(thread_id, messages)


async def restore_chat_history(
    thread_id: str,
    messages: list[MessageRecord],
) -> BackgroundFlushMemory:
    """Restore conversation history from persisted messages."""
    memory = create_memory(thread_id)

    # The current turn's user row is already persisted by the engine and is
    # re-added by the workflow via ``aput``; keeping it here would make the
    # model see the same user message twice.
    chat_history = messages_to_chat_history(messages, drop_trailing_user=True)

    budget = int(
        _effective_token_limit()
        * EmbeddingsConfig.chat_history_token_ratio
        * _RESUME_BUDGET_HEADROOM
    )
    trimmed = _trim_to_budget(chat_history, budget, memory.estimate_token_count)
    dropped = chat_history[: len(chat_history) - len(trimmed)]
    logger.debug(
        f"Trimmed chat history: {len(chat_history)} → {len(trimmed)} "
        f"messages (budget={budget} tok, {len(dropped)} dropped)"
    )
    if trimmed:
        await memory.aset(trimmed)

    memory.schedule_embed(dropped)
    logger.info(f"Restored {len(trimmed)} messages for thread {thread_id}")
    return memory

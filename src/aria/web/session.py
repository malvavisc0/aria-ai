"""Session management for the Aria web UI.

This module provides functions for:
- Creating and managing conversation memory per thread
- Waiting for application initialization
- Restoring chat history when resuming a session

These utilities support the Chainlit chat interface by managing
persistent conversation state across messages and sessions.
"""

from __future__ import annotations

from chainlit.types import ThreadDict
from llama_index.core.base.llms.types import ChatMessage
from loguru import logger

from aria.config.models import Embeddings as EmbeddingsConfig
from aria.llm import get_default_memory
from aria.llm.memory import BackgroundFlushMemory, wrap_memory
from aria.web.attachments import extract_file_paths, extract_image_data
from aria.web.history import (
    _collect_conversation_steps,
    _history_fingerprint,
    _sanitize_chat_history,
    _step_to_chat_message,
    _trim_to_budget,
)
from aria.web.state import _state

__all__ = ["extract_file_paths", "extract_image_data"]

# Fraction of the memory queue budget used when restoring history on
# resume.  Filling the budget exactly would make the very next message
# cross the waterfall threshold and re-embed turns that are already
# stored, so the restored tail is deliberately kept below it.
_RESUME_BUDGET_HEADROOM = 0.9


def create_memory(thread_id: str) -> BackgroundFlushMemory:
    """Create a new conversation memory instance for a thread.

    Returns a :class:`BackgroundFlushMemory` wrapper that delegates
    every ``Memory`` call but runs the embedding waterfall
    (``_manage_queue``) as a background task so live turns never
    block on the ~18s/batch flush cost.  See
    ``aria.web.memory_flush`` and ``docs/fix-chat-resume-freeze.md``.

    Args:
        thread_id: Unique identifier for the conversation thread.

    Returns:
        Memory instance for the thread.

    Raises:
        ValueError: If thread_id is None or empty.
    """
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
            token_limit=EmbeddingsConfig.token_limit,
        )
    )


async def drain_memory(memory: BackgroundFlushMemory | None) -> None:
    """Await outstanding background flush work before discarding *memory*.

    Must be called every time a memory instance is dropped or replaced
    (session end, thread switch, edit reset).  Without it the in-flight
    ``_manage_queue`` task is orphaned and those turns are never
    embedded into Chroma, so they are lost once the trimmed history no
    longer contains them.

    Never raises: a failed drain must not break the surrounding
    lifecycle event.
    """
    if memory is None:
        return
    try:
        await memory.drain()
    except Exception:
        logger.warning("Failed to drain background memory flush", exc_info=True)


async def wait_for_initialization(timeout: float = 30.0) -> bool:
    """Wait for the application state to be fully initialized.

    Args:
        timeout: Maximum time to wait in seconds (default: 30.0).

    Returns:
        bool: True if initialization completed, False if timeout reached.
    """
    import asyncio

    try:
        await asyncio.wait_for(_state.startup_event.wait(), timeout=timeout)
        return True
    except asyncio.TimeoutError:
        return False


async def _sanitize_memory(memory: BackgroundFlushMemory) -> None:
    """Ensure memory chat history has valid user/assistant alternation.

    After a failed live turn the ``Memory`` chat store may contain a
    trailing user message with no matching assistant reply (or other
    alternation violations).  This normalises the history so the next
    model invocation sees strictly alternating roles.

    Reads via ``memory.aget_all()`` (raw chat store, no injected vector
    context) and writes via ``memory.aset()`` (replaces without running
    the token-limit waterfall).  Both are required: ``aget`` would
    splice the retrieved block output into the last user message and a
    subsequent ``set`` would persist that injected blob permanently.
    """
    messages = await memory.aget_all()
    if not messages:
        return
    before = _history_fingerprint(messages)
    sanitized = _sanitize_chat_history(messages)
    after = _history_fingerprint(sanitized)
    if before != after:
        logger.debug(
            f"Sanitized memory chat history: {len(messages)} → "
            f"{len(sanitized)} messages (repaired alternation)"
        )
        await memory.aset(sanitized)


async def _rollback_memory(memory: BackgroundFlushMemory | None) -> None:
    """Repair dangling state left by a failed workflow run.

    When an LLM/infrastructure error occurs after ``AgentWorkflow.run()``
    has begun persisting a turn, the memory may end with:

    * a dangling user message (no assistant reply), breaking alternation; or
    * an assistant message advertising tool calls whose matching ``tool``
      responses are missing (or only partially present), breaking
      Mistral's "same number of function calls and responses" invariant.

    Routing through :func:`_sanitize_chat_history` repairs all of these in
    one pass so the next turn sees a structurally valid history.
    """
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


class _EditThreadMissingError(RuntimeError):
    """Raised when a thread cannot be found while applying a message edit."""


async def _reset_memory_for_edit(
    thread_id: str,
) -> BackgroundFlushMemory:
    """Reset and rebuild memory after a message edit.

    Deletes the vector collection for the thread, creates fresh
    memory, and restores chat history from the persisted thread
    data (which Chainlit has already updated with the edited
    content).

    Raises:
        _EditThreadMissingError: If the thread no longer exists in the
            data layer.  An edit against a missing thread would silently
            wipe the conversation's memory, so we abort instead.
    """
    from aria.web.hooks import get_data_layer_handler

    try:
        if _state.vector_db is not None:
            _state.vector_db.delete_collection(thread_id)
    except Exception:
        logger.debug(
            f"Could not delete vector collection for {thread_id}",
            exc_info=True,
        )

    data_layer = get_data_layer_handler()
    thread = await data_layer.get_thread(thread_id)
    if not thread:
        raise _EditThreadMissingError(
            f"Thread {thread_id} not found; cannot apply edit to a thread "
            "that no longer exists."
        )
    return await restore_chat_history(thread)


async def restore_chat_history(thread: ThreadDict) -> BackgroundFlushMemory:
    """Restore conversation history from a thread dictionary.

    Creates memory for the thread and populates it with messages
    from the thread's history.

    Steps are collected by ``type`` rather than position because
    ``get_thread()`` returns every persisted step (thinking/tool/run
    steps included) as one flat list ordered by ``createdAt``.
    The history is then sanitised to guarantee strictly alternating
    ``user → assistant`` roles required by the LLM API.

    Args:
        thread: Thread dictionary containing conversation steps.

    Returns:
        Populated memory instance for the thread.

    Raises:
        ValueError: If thread does not contain a valid 'id' field.
    """
    thread_id = thread.get("id")
    if not thread_id:
        raise ValueError("Thread dictionary must contain a valid 'id' field")

    thread_name = thread.get("name", "Unnamed")
    logger.debug(f"Restoring chat history for thread {thread_id} ({thread_name})")

    chat_steps = thread.get("steps", [])
    logger.debug(f"Thread contains {len(chat_steps)} total steps")

    conversation_steps = _collect_conversation_steps(chat_steps)
    logger.debug(f"Found {len(conversation_steps)} conversation messages")

    memory = create_memory(thread_id)

    raw_history: list[ChatMessage] = [
        msg
        for msg in (_step_to_chat_message(step) for step in conversation_steps)
        if msg is not None
    ]

    chat_history = _sanitize_chat_history(raw_history, drop_trailing_user=False)
    if len(raw_history) != len(chat_history):
        logger.debug(
            f"Sanitised chat history: {len(raw_history)} → {len(chat_history)} "
            f"messages (removed non-alternating roles)"
        )

    # Trim to the memory queue budget so the first aput stays free.
    # Without trimming, the full history exceeds the token budget and
    # triggers the embedding waterfall (~18s) on every resume.  The
    # headroom keeps the restored tail just below the threshold so the
    # first new message does not immediately re-cross it.
    budget = int(
        EmbeddingsConfig.token_limit
        * EmbeddingsConfig.chat_history_token_ratio
        * _RESUME_BUDGET_HEADROOM
    )
    trimmed = _trim_to_budget(chat_history, budget, memory._estimate_token_count)
    dropped = chat_history[: len(chat_history) - len(trimmed)]
    logger.debug(
        f"Trimmed chat history: {len(chat_history)} → {len(trimmed)} "
        f"messages (budget={budget} tok, {len(dropped)} dropped)"
    )
    if trimmed:
        await memory.aset(trimmed)

    # The dropped turns must still be retrievable.  They are only in
    # Chroma if a previous session flushed them, which is not guaranteed
    # if that session was killed before it could drain.  Re-embedding is
    # idempotent (content-hashed node IDs), so replaying them costs
    # nothing when they are already stored.
    memory.schedule_embed(dropped)

    logger.info(f"Restored {len(trimmed)} messages for thread {thread_id}")
    return memory

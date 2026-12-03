"""Generate concise conversation titles via a lightweight utility call."""

from __future__ import annotations

import asyncio

from loguru import logger

from aria.core.store.store import ConversationStore
from aria.llm.utility import utility_completion

_TITLE_SYSTEM_PROMPT = (
    "Generate a concise title (max 6 words) for the conversation below. "
    "Return only the title text — no quotes, no trailing punctuation, "
    "no explanation."
)
_MAX_TITLE_CHARS = 80


async def generate_thread_title(
    user_message: str,
    assistant_reply: str,
) -> str | None:
    """Return a short title, or ``None`` on any failure."""
    title = await utility_completion(
        messages=[
            {"role": "system", "content": _TITLE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"User: {user_message}\n\nAssistant: {assistant_reply}",
            },
        ],
        max_tokens=50,
        temperature=0.1,
        timeout=15.0,
    )
    title = title.strip()
    if not title:
        return None
    return title[:_MAX_TITLE_CHARS]


async def maybe_title_thread(
    thread_id: str,
    user_message: str,
    assistant_reply: str,
    store: ConversationStore,
) -> str | None:
    """Generate and persist a title; return it, or ``None`` on failure."""
    try:
        title = await generate_thread_title(user_message, assistant_reply)
        if not title:
            logger.debug("Thread title generation returned empty; keeping default")
            return None
        # Blocking SQLite commit; the engine awaits this from its event loop.
        await asyncio.to_thread(store.rename_conversation, thread_id, title)
        logger.info(f"Renamed thread {thread_id} → '{title}'")
        return title
    except Exception as exc:
        logger.warning(f"Thread title generation failed for {thread_id}: {exc}")
        return None

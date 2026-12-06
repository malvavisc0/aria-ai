"""Generate concise conversation titles via a lightweight utility call."""

from __future__ import annotations

import asyncio
import re
import unicodedata

from loguru import logger

from aria.core.store.store import ConversationStore
from aria.llm.utility import utility_completion

_TITLE_SYSTEM_PROMPT = (
    "You name conversations for Aria, a local research assistant.\n"
    "Read the user's message and return a short title for that request.\n"
    "Rules:\n"
    "- Use 3 to 6 words, in plain title case.\n"
    "- Describe the user's topic, not Aria's reply.\n"
    "- Never quote or copy the assistant's greeting or first sentence.\n"
    "- Do not start with I, I'm, Here, Sure, or Assistant.\n"
    "- Return only the title: no Markdown, asterisks, quotes, emoji, colons, "
    "commas, or ending punctuation.\n"
    "Examples:\n"
    "User: who are you? => About Aria\n"
    "User: give me the command to get the model of the RAM DIMMs => "
    "RAM DIMM Model Command\n"
    "User: recommend a recent sci-fi movie => Recent Sci-Fi Recommendation"
)
_MAX_TITLE_CHARS = 80
_MAX_TITLE_WORDS = 8
_BAD_TITLE_START = re.compile(
    r"^(?:i(?:'m| am)|here(?:'s| is)|sure|certainly|of course|as an?\b|assistant\b)",
    re.IGNORECASE,
)
_BAD_TITLE_PHRASES = ("local research assistant", "research assistant")
_MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_HTML_TAG = re.compile(r"<[^>]+>")


def _clean_title(raw: str) -> str:
    """Remove Markdown, decoration, and stray punctuation from a title."""
    text = raw.strip().splitlines()[0] if raw.strip() else ""
    text = _MARKDOWN_LINK.sub(r"\1", text)
    text = _HTML_TAG.sub("", text)
    text = re.sub(r"[*_`~]+", "", text)
    text = re.sub(r"^\s*(?:#{1,6}|>|[-+•])\s*", "", text)
    text = "".join(char for char in text if unicodedata.category(char) != "So")
    text = re.sub(r"\s+", " ", text)
    text = text.strip(" \t\r\n.,;:!?…\"'‘’“”`*_()[]{}<>–—-")
    return re.sub(r"\s+", " ", text)


def _fallback_title(user_message: str) -> str | None:
    """Build a clean title from the user's own words when the model misbehaves."""
    text = _clean_title(user_message)
    words = text.split()
    if not words:
        return None
    title = " ".join(words[:6])
    return title[:1].upper() + title[1:] if title else None


def _is_bad_title(title: str) -> bool:
    lowered = title.lower()
    return bool(
        not title
        or len(title.split()) > _MAX_TITLE_WORDS
        or _BAD_TITLE_START.match(title)
        or any(phrase in lowered for phrase in _BAD_TITLE_PHRASES)
    )


async def generate_thread_title(
    user_message: str,
    assistant_reply: str,
) -> str | None:
    """Return a short title, or ``None`` on any failure."""
    # Deliberately do not send the assistant reply: small utility models tend
    # to copy its opening line, producing titles like Aria's own greeting.
    del assistant_reply
    title = await utility_completion(
        messages=[
            {"role": "system", "content": _TITLE_SYSTEM_PROMPT},
            {"role": "user", "content": f"User: {user_message}"},
        ],
        max_tokens=50,
        temperature=0.1,
        timeout=15.0,
    )
    cleaned = _clean_title(title)
    if _is_bad_title(cleaned):
        return _fallback_title(user_message)
    if len(cleaned) > _MAX_TITLE_CHARS:
        cleaned = cleaned[:_MAX_TITLE_CHARS].rsplit(" ", 1)[0].strip()
    return cleaned or None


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

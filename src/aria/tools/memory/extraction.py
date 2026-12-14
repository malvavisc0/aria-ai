"""Automatic memory extraction from finished turns.

OpenClaw-style capture: after a turn, ask the utility model to pull durable
user facts, preferences, and project context out of the exchange, then
upsert them under deterministic ``auto:<topic>`` keys. This is deliberately
narrow — the assistant's own claims and world knowledge are not user facts.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
import uuid
from typing import Any

from loguru import logger

from aria.config.api import Memory as MemoryConfig
from aria.llm.utility import json_object, utility_completion
from aria.tools.memory.database import get_database

_MIN_TURN_CHARS = 40
_MAX_VALUE_CHARS = 600


def _clean(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _slug(text: str) -> str:
    """Unicode-aware key slug; hash keys with no word characters."""
    slug = re.sub(r"[^\w]+", "-", text.lower(), flags=re.UNICODE).strip("-_")
    if not slug:
        slug = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
    return slug[:60]


async def extract_memories(
    user_text: str, assistant_text: str, max_items: int = 3
) -> list[dict[str, Any]]:
    """Return durable user facts/preferences worth remembering."""
    prompt = (
        "Extract durable facts about the USER or their projects from this "
        "exchange. Only include things the user stated or clearly confirmed: "
        "preferences, constraints, names, tools, conventions, ongoing goals. "
        "Do NOT store assistant claims, world knowledge, one-off task details, "
        "addresses, credentials, or secrets. Each item needs a short stable "
        "topic key, the fact, and a confidence from 0 to 1. "
        'Return JSON only: {"memories": [{"key": "topic", "value": "fact", '
        '"confidence": 0.8}]}. Return {"memories": []} if nothing is durable.\n\n'
        f"User:\n{user_text[:4000]}\n\nAssistant:\n{assistant_text[:4000]}"
    )
    try:
        raw = await utility_completion(
            messages=[
                {
                    "role": "system",
                    "content": "You extract user memory. Output JSON only.",
                },
                {"role": "user", "content": prompt},
            ],
            max_tokens=600,
            temperature=0.1,
            timeout=MemoryConfig.extraction_timeout,
        )
        data = json_object(raw)
    except Exception as exc:
        logger.debug(f"memory extraction failed: {exc}")
        return []
    memories: list[dict[str, Any]] = []
    for item in data.get("memories", []):
        if not isinstance(item, dict):
            continue
        key = _clean(item.get("key"))
        value = _clean(item.get("value"))[:_MAX_VALUE_CHARS]
        try:
            confidence = float(item.get("confidence", 0))
        except (TypeError, ValueError):
            confidence = 0.0
        if not key or len(value) < 8:
            continue
        if confidence < MemoryConfig.extract_min_confidence:
            continue
        memories.append(
            {
                "key": f"auto:{_slug(key)}",
                "value": value,
                "tags": ["auto"],
                "confidence": confidence,
            }
        )
        if len(memories) >= max_items:
            break
    return memories


async def remember_turn(agent_id: str, user_text: str, assistant_text: str) -> int:
    """Extract and persist durable memories for one turn; return the count."""
    if len(f"{user_text} {assistant_text}".strip()) < _MIN_TURN_CHARS:
        return 0
    memories = await extract_memories(user_text, assistant_text)
    if not memories:
        return 0

    def _persist() -> None:
        db = get_database()
        for memory in memories:
            try:
                db.upsert(
                    uuid.uuid4().hex,
                    agent_id,
                    memory["key"],
                    memory["value"],
                    memory.get("tags"),
                )
            except Exception as exc:
                logger.warning(f"memory upsert failed for {memory['key']}: {exc}")

    await asyncio.to_thread(_persist)
    logger.debug(f"Auto-memory captured {len(memories)} item(s)")
    return len(memories)


def _overlap_score(entry: dict[str, Any], terms: list[str]) -> int:
    """Count query terms matched by a word (or its prefix) in the entry.

    Word-prefix matching rather than raw substring matching: "citation"
    matches "citations" but "the" does not match "other".
    """
    haystack = f"{entry.get('key', '')} {entry.get('value', '')}".lower()
    words = re.findall(r"[a-z0-9][a-z0-9_-]{2,}", haystack)
    return sum(1 for term in terms if any(word.startswith(term) for word in words))


def relevant_memories(
    agent_id: str,
    prompt: str,
    max_results: int | None = None,
    *,
    require_overlap: bool = False,
) -> list[dict[str, Any]]:
    """Find memory entries whose keys/values overlap with *prompt*.

    Entries are ranked by query-term overlap, then recency. When nothing
    overlaps directly, a single recent auto-captured fact may still be
    injected so durable preferences surface for differently-worded
    requests; with *require_overlap* (first message of a new thread) that
    fallback is skipped.
    """
    terms = list(
        dict.fromkeys(
            token
            for token in re.findall(r"[A-Za-z0-9][A-Za-z0-9_-]{2,}", prompt.lower())
            if len(token) >= 3
        )
    )
    if not terms:
        return []
    limit = max_results or MemoryConfig.inject_top_k
    if limit <= 0:
        return []
    try:
        db = get_database()
        # Fetch a slightly wider set so scoring can re-rank by overlap.
        matches = db.search_terms(agent_id, terms, limit * 3)
        scored: list[tuple[int, int, dict[str, Any]]] = []
        for index, entry in enumerate(matches):
            scored.append((_overlap_score(entry, terms), -index, entry))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        ranked = [entry for score, _, entry in scored if score > 0][:limit]
        if not ranked and not require_overlap:
            recent = db.list_entries(agent_id, tags=["auto"], max_results=1)
            ranked = recent[:1]
        return ranked
    except Exception as exc:
        logger.debug(f"memory injection search failed: {exc}")
        return []


__all__ = ["extract_memories", "remember_turn", "relevant_memories"]

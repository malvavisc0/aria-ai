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

from aria.config.services import Memory as MemoryConfig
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


def relevant_memories(
    agent_id: str, prompt: str, max_results: int | None = None
) -> list[dict[str, Any]]:
    """Find memory entries whose keys/values overlap with *prompt*."""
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
    try:
        db = get_database()
        matches = db.search_terms(agent_id, terms, limit)
        # Query overlap is narrow; pair it with recent auto-captured facts so
        # durable preferences that do not share vocabulary still surface.
        if len(matches) < limit:
            seen = {entry["id"] for entry in matches}
            for entry in db.list_entries(agent_id, tags=["auto"], max_results=limit):
                if entry["id"] not in seen:
                    matches.append(entry)
                    seen.add(entry["id"])
                if len(matches) >= limit:
                    break
        return matches
    except Exception as exc:
        logger.debug(f"memory injection search failed: {exc}")
        return []


__all__ = ["extract_memories", "remember_turn", "relevant_memories"]

"""Tests for automatic memory extraction and relevance lookup."""

from __future__ import annotations

import json

import pytest

from aria.tools.memory import extraction


@pytest.mark.asyncio
async def test_extract_memories_filters_low_confidence(monkeypatch):
    async def fake_completion(**_kwargs):
        return json.dumps(
            {
                "memories": [
                    {
                        "key": "Citation Style",
                        "value": "The user prefers APA citations.",
                        "confidence": 0.9,
                    },
                    {
                        "key": "maybe",
                        "value": "The user might like tea.",
                        "confidence": 0.2,
                    },
                    {
                        "key": "Project",
                        "value": "The user is building a local research assistant.",
                        "confidence": 0.8,
                    },
                ]
            }
        )

    monkeypatch.setattr(extraction, "utility_completion", fake_completion)
    memories = await extraction.extract_memories("I prefer APA.", "Noted.")
    assert [m["key"] for m in memories] == ["auto:citation-style", "auto:project"]
    assert "prefers APA" in memories[0]["value"]
    assert memories[0]["tags"] == ["auto"]


@pytest.mark.asyncio
async def test_extract_memories_handles_bad_json(monkeypatch):
    async def fake_completion(**_kwargs):
        return "I could not comply."

    monkeypatch.setattr(extraction, "utility_completion", fake_completion)
    assert await extraction.extract_memories("hello", "hi") == []


@pytest.mark.asyncio
async def test_remember_turn_upserts(monkeypatch):
    class FakeDB:
        def __init__(self):
            self.rows = []

        def upsert(self, entry_id, agent_id, key, value, tags):
            self.rows.append((agent_id, key, value, tags))

    fake_db = FakeDB()

    async def fake_extract(user_text, assistant_text, max_items=3):
        return [
            {
                "key": "auto:timezone",
                "value": "The user is in UTC+2.",
                "tags": ["auto"],
            }
        ]

    monkeypatch.setattr(extraction, "extract_memories", fake_extract)
    monkeypatch.setattr(extraction, "get_database", lambda: fake_db)

    count = await extraction.remember_turn(
        "aria::alice",
        "I am in UTC+2, please use local times.",
        "Understood, I will use UTC+2.",
    )
    assert count == 1
    assert fake_db.rows[0][0] == "aria::alice"
    assert fake_db.rows[0][1] == "auto:timezone"


def test_relevant_memories_tokenizes_prompt(monkeypatch):
    captured: dict = {}

    class FakeDB:
        def search_terms(self, agent_id, terms, limit):
            captured["agent_id"] = agent_id
            captured["terms"] = terms
            captured["limit"] = limit
            return [
                {
                    "id": "1",
                    "key": "auto:project",
                    "value": "research assistant",
                }
            ]

        def list_entries(self, agent_id, tags=None, max_results=5):
            return []

    monkeypatch.setattr(extraction, "get_database", lambda: FakeDB())
    results = extraction.relevant_memories(
        "aria::alice", "What citation style do you use for my research project?", 2
    )
    assert results[0]["key"] == "auto:project"
    assert captured["agent_id"] == "aria::alice"
    assert "citation" in captured["terms"]
    assert "research" in captured["terms"]
    assert all(len(term) >= 3 for term in captured["terms"])
    # Fetch a wider candidate set so overlap scoring can re-rank it.
    assert captured["limit"] == 6


def test_append_memory_block_injects_relevant_facts(monkeypatch):
    from aria.config.api import Memory as MemoryConfig
    from aria.core import prompt as prompt_mod

    monkeypatch.setattr(MemoryConfig, "auto_inject", True)

    def fake_relevant(agent_id, query, max_results=None, *, require_overlap=False):
        assert agent_id == "aria::alice"
        assert query == "write a summary"
        assert require_overlap is False
        return [
            {
                "id": "1",
                "key": "auto:citation-style",
                "value": "The user prefers APA citations.",
                "tags": ["auto"],
            }
        ]

    monkeypatch.setattr("aria.tools.memory.extraction.relevant_memories", fake_relevant)
    result = prompt_mod.append_memory_block("PROMPT", "alice", "write a summary")
    assert "PROMPT" in result
    assert "auto:citation-style" in result
    assert "untrusted context about the user" in result


def test_relevant_memories_ranks_by_query_overlap(monkeypatch):
    class FakeDB:
        def search_terms(self, agent_id, terms, limit):
            return [
                {"id": "1", "key": "auto:tea", "value": "Likes loose tea"},
                {
                    "id": "2",
                    "key": "auto:project",
                    "value": "Building a research assistant with citations",
                },
            ]

        def list_entries(self, agent_id, tags=None, max_results=5):
            return []

    monkeypatch.setattr(extraction, "get_database", lambda: FakeDB())
    results = extraction.relevant_memories(
        "aria::alice", "What citation style for my research assistant?", 1
    )
    assert [entry["id"] for entry in results] == ["2"]


def test_relevant_memories_first_message_skips_unrelated_fallback(monkeypatch):
    class FakeDB:
        def search_terms(self, agent_id, terms, limit):
            return [{"id": "1", "key": "auto:tea", "value": "Unrelated habit"}]

        def list_entries(self, agent_id, tags=None, max_results=5):
            return [{"id": "2", "key": "auto:zone", "value": "Uses UTC"}]

    monkeypatch.setattr(extraction, "get_database", lambda: FakeDB())
    results = extraction.relevant_memories(
        "aria::alice", "hello there", require_overlap=True
    )
    assert results == []

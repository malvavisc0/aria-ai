"""Tests for academic source connectors."""

from __future__ import annotations

import json

import pytest

from aria.tools.search import academic


def test_parse_sources():
    assert academic._parse_sources(None) == ["arxiv", "pubmed"]
    assert academic._parse_sources("arxiv, pubmed") == ["arxiv", "pubmed"]
    assert academic._parse_sources(["nope", "arxiv"]) == ["arxiv"]
    assert academic._parse_sources("nope") == []


@pytest.mark.asyncio
async def test_academic_search_dedupes_and_merges(monkeypatch):
    async def fake_run_source(client, source, query, max_results):
        if source == "arxiv":
            return [
                {
                    "title": "Paper One",
                    "url": "https://arxiv.org/abs/1",
                    "abstract": "Abstract one.",
                    "source": "arxiv",
                    "year": "2025",
                    "authors": ["A"],
                    "venue": "arXiv",
                    "citations": None,
                }
            ]
        if source == "pubmed":
            return [
                {
                    "title": "Paper One",
                    "url": "https://arxiv.org/abs/1",
                    "abstract": "",
                    "source": "pubmed",
                    "year": "2025",
                    "authors": ["A"],
                    "venue": "Journal",
                    "citations": None,
                },
                {
                    "title": "Paper Two",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/2/",
                    "abstract": "",
                    "source": "pubmed",
                    "year": "2024",
                    "authors": ["B"],
                    "venue": "Journal",
                    "citations": None,
                },
            ]
        raise RuntimeError("boom")

    monkeypatch.setattr(academic, "_run_source", fake_run_source)
    response = await academic.academic_search(
        reason="test", query="crispr", sources="arxiv,pubmed", max_results=3
    )
    payload = json.loads(response)
    data = payload["data"]
    assert data["sources_used"] == ["arxiv", "pubmed"]
    assert data["count"] == 2
    assert {item["url"] for item in data["results"]} == {
        "https://arxiv.org/abs/1",
        "https://pubmed.ncbi.nlm.nih.gov/2/",
    }


@pytest.mark.asyncio
async def test_academic_search_rejects_empty_query():
    response = await academic.academic_search(reason="test", query="  ")
    payload = json.loads(response)
    assert payload["data"]["error"]["code"] == "missing_query"

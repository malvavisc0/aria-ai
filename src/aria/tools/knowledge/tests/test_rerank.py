"""Tests for the in-process knowledge reranker."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from aria.server.knowledge_hub import _rerank


def _settings(enabled: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        rerank_enabled=enabled,
        rerank_model="test/fastembed-reranker",
        rerank_cache_dir="",
    )


def _hits() -> list[dict]:
    return [
        {"id": "a", "text": "alpha", "source": "a.md"},
        {"id": "b", "text": "beta", "source": "b.md"},
    ]


@pytest.mark.asyncio
async def test_rerank_disabled_is_passthrough():
    hits = _hits()
    assert await _rerank("q", hits, 2, _settings(enabled=False)) == hits


@pytest.mark.asyncio
async def test_rerank_orders_and_normalises(monkeypatch):
    class FakeModel:
        def rerank(self, query, documents):
            assert query == "q"
            assert documents == ["alpha", "beta"]
            return iter([0.1, 4.0])

    async def fake_get_model(_settings):
        return FakeModel()

    monkeypatch.setattr(
        "aria.server.knowledge_hub._get_fastembed_model", fake_get_model
    )
    ranked = await _rerank("q", _hits(), 2, _settings())
    assert [hit["id"] for hit in ranked] == ["b", "a"]
    assert 0.0 < ranked[0]["rerank_score"] < 1.0
    assert ranked[0]["rerank_score"] > 0.9
    assert ranked[1]["rerank_score"] < 0.6


@pytest.mark.asyncio
async def test_rerank_failure_falls_back(monkeypatch):
    async def fake_get_model(_settings):
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(
        "aria.server.knowledge_hub._get_fastembed_model", fake_get_model
    )
    hits = _hits()
    assert await _rerank("q", hits, 2, _settings()) == hits


@pytest.mark.asyncio
async def test_knowledge_search_requires_enabled_hub(monkeypatch):
    from aria.config.services import KnowledgeHub
    from aria.tools.knowledge.functions import knowledge_search

    monkeypatch.setattr(KnowledgeHub, "enabled", False)
    response = await knowledge_search(reason="test", query="anything")
    assert "hub_disabled" in response


def test_preload_reranker_skips_when_hub_disabled(monkeypatch):
    from aria.config.services import KnowledgeHub
    from aria.server.knowledge_hub import preload_reranker_sync

    monkeypatch.setattr(KnowledgeHub, "enabled", False)
    assert preload_reranker_sync() is False


def test_preload_reranker_skips_when_rerank_disabled(monkeypatch):
    from aria.config.services import KnowledgeHub
    from aria.server.knowledge_hub import preload_reranker_sync

    monkeypatch.setattr(KnowledgeHub, "enabled", True)
    monkeypatch.setattr(KnowledgeHub, "rerank_enabled", False)
    assert preload_reranker_sync() is False


def test_preload_reranker_downloads_and_caches(monkeypatch, tmp_path):
    import aria.server.knowledge_hub as hub
    from aria.config.services import KnowledgeHub

    loaded = []

    class FakeEncoder:
        def __init__(self, model_name, cache_dir):
            loaded.append((model_name, cache_dir))

    monkeypatch.setattr(KnowledgeHub, "enabled", True)
    monkeypatch.setattr(KnowledgeHub, "rerank_enabled", True)
    monkeypatch.setattr(KnowledgeHub, "rerank_model", "org/tiny-reranker")
    monkeypatch.setattr(KnowledgeHub, "rerank_cache_dir", str(tmp_path))
    monkeypatch.setattr("fastembed.rerank.cross_encoder.TextCrossEncoder", FakeEncoder)
    monkeypatch.setattr(hub, "_FASTEMBED_MODEL", None)
    monkeypatch.setattr(hub, "_FASTEMBED_KEY", None)

    assert hub.preload_reranker_sync() is True
    assert loaded == [("org/tiny-reranker", str(tmp_path))]
    assert hub._FASTEMBED_KEY == ("org/tiny-reranker", str(tmp_path))

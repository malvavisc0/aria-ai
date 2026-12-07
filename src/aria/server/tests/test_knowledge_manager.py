"""Tests for TUI-facing knowledge document management."""

from __future__ import annotations

from pathlib import Path

import pytest

import aria.server.knowledge_hub as hub
from aria.config.api import KnowledgeHub
from aria.server.knowledge_hub import add_document, list_documents, remove_document


@pytest.fixture
def knowledge_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "knowledge"
    monkeypatch.setattr(KnowledgeHub, "enabled", True)
    monkeypatch.setattr(KnowledgeHub, "dir", str(root))

    async def fake_reindex(force: bool = False) -> dict:
        return {"indexed": 1, "skipped": [], "forced": force}

    monkeypatch.setattr(hub.KnowledgeHubIndexer, "reindex", fake_reindex)
    return root


async def test_add_copies_and_reindexes(knowledge_root: Path, tmp_path: Path) -> None:
    source = tmp_path / "paper.pdf"
    source.write_bytes(b"%PDF")

    result = await add_document(source)

    assert result["added"] == "paper.pdf"
    assert (knowledge_root / "paper.pdf").read_bytes() == b"%PDF"


async def test_add_rejects_duplicate(knowledge_root: Path, tmp_path: Path) -> None:
    source = tmp_path / "paper.pdf"
    source.write_bytes(b"%PDF")
    knowledge_root.mkdir(parents=True)
    (knowledge_root / source.name).write_bytes(b"old")

    result = await add_document(source)

    assert "already exists" in result["error"]


async def test_remove_deletes_and_reindexes(knowledge_root: Path) -> None:
    knowledge_root.mkdir(parents=True)
    target = knowledge_root / "old.txt"
    target.write_text("old")

    result = await remove_document("old.txt")

    assert result["removed"] == "old.txt"
    assert not target.exists()


async def test_remove_rejects_traversal(knowledge_root: Path) -> None:
    knowledge_root.mkdir(parents=True)
    (knowledge_root.parent / "outside.txt").write_text("outside")

    result = await remove_document("../outside.txt")

    assert "outside" in result["error"]


async def test_list_documents_includes_pending_files(
    knowledge_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    knowledge_root.mkdir(parents=True)
    (knowledge_root / "new.txt").write_text("new")
    monkeypatch.setattr(hub, "_load_state_cache", lambda: {})

    docs = await list_documents()

    assert docs == [{"path": "new.txt", "size": 3, "state": "pending", "reason": None}]

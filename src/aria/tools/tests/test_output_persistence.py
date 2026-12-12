"""Tests for large tool-output persistence."""

import json
from pathlib import Path

from aria.tools._output import persist_items, preview_items


def test_preview_items_is_bounded():
    items = [{"i": i, "text": "x" * 1000} for i in range(50)]
    preview, shortened = preview_items(items)
    assert shortened is True
    assert len(preview) < len(items)
    assert len(preview) <= 20


def test_small_list_stays_inline():
    items = [{"i": i} for i in range(3)]
    preview, path, shortened = persist_items("test", "items", items)
    assert preview == items
    assert path is None
    assert shortened is False


def test_large_list_is_persisted_in_full(tmp_path, monkeypatch):
    output = tmp_path / "items.txt"

    def fake_write(tool: str, suffix: str, content: str) -> str:
        output.write_text(content, encoding="utf-8")
        return str(output)

    monkeypatch.setattr("aria.tools._output.write_tool_output", fake_write)

    items = [{"i": i, "text": "x" * 100} for i in range(500)]
    preview, path, shortened = persist_items("test", "items", items)

    assert path is not None
    assert path == str(output)
    assert shortened is True
    assert len(preview) < len(items)
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(items)
    assert json.loads(lines[-1])["i"] == 499

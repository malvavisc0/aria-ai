"""Smoke tests for the small-tool-output contract.

Long tool output must never be returned inline: tools either return a bounded
chunk/snippet or persist the full payload to a file and return its path. These
tests exercise each long-output path end to end and assert that the model
sees a small result and that the full data remains reachable from disk.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from aria.config.api import Search as SearchConfig
from aria.llm._guards import MAX_INLINE_TOOL_OUTPUT, shrink_tool_output
from aria.tools import _output
from aria.tools.files.read_ops import read_file
from aria.tools.files.search_ops import search_files
from aria.tools.process.launch import _MAX_LOG_BYTES, _read_log_tail
from aria.tools.search import webserp
from aria.tools.shell.execution import _HEAD_TAIL_PREVIEW, _build_response

_INLINE_RESULT_LIMIT = 6_000  # chars of JSON the model may see for one call
_READ_RESULT_LIMIT = 10_000  # read_file carries an 8k-char chunk + envelope


@pytest.fixture
def output_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect tool output persistence into a temp folder."""
    monkeypatch.setattr(_output, "BASE_DIR", tmp_path)
    return tmp_path


@pytest.fixture
def big_page(tmp_path: Path) -> Path:
    """A 400-line markdown page with one 60k-char minified line."""
    path = tmp_path / "page.md"
    lines = [
        f"## Section {i} " + ("Paragraph text about requirements. " * 12)
        for i in range(400)
    ]
    lines[120] = "BEFORE " + "x" * 30_000 + " NEEDLE " + "y" * 30_000 + " AFTER"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def test_read_file_returns_a_small_chunk_that_pages_without_gaps(
    big_page: Path,
) -> None:
    """read_file must stay under the inline budget and page with next_offset."""
    raw = read_file(reason="smoke", file_name=str(big_page))
    payload = json.loads(raw)["data"]

    assert len(raw) < _READ_RESULT_LIMIT
    assert payload["chars_returned"] <= 8_000
    assert payload["has_more"] is True
    assert payload["next_offset"] == payload["lines_returned"]

    # Following next_offset continues where the previous chunk ended.
    nxt = json.loads(
        read_file(
            reason="smoke",
            file_name=str(big_page),
            offset=payload["next_offset"],
            length=payload["lines_returned"] + 5,
        )
    )["data"]
    assert nxt["offset"] == payload["lines_returned"]
    assert nxt["lines"][0].startswith("## Section")


def test_read_file_truncates_an_oversized_line_and_keeps_the_result_small(
    big_page: Path,
) -> None:
    """A 60k-char line must come back as a bounded snippet with a notice."""
    raw = read_file(reason="smoke", file_name=str(big_page), offset=120, length=1)
    line = json.loads(raw)["data"]["lines"][0]

    assert len(raw) < _INLINE_RESULT_LIMIT
    assert "truncated" in line
    assert len(line) < 3_000


def test_search_files_single_match_is_small_even_on_a_huge_line(
    big_page: Path, output_dir: Path
) -> None:
    """One hit inside a 60k-char line comes back as a short window snippet."""
    raw = search_files(
        reason="smoke",
        mode="content",
        pattern="NEEDLE",
        path=str(big_page.parent),
    )
    payload = json.loads(raw)["data"]

    assert len(raw) < _INLINE_RESULT_LIMIT
    assert payload["total_matches"] == 1
    assert payload["matches"], "single small match stays inline"
    hit = payload["matches"][0]
    assert "NEEDLE" in hit["line_content"]
    assert len(hit["line_content"]) < 1_000
    assert "results_file" not in payload


def test_search_files_many_matches_are_persisted_with_a_small_preview(
    big_page: Path, output_dir: Path
) -> None:
    """A large match set is persisted; the model gets only a small preview."""
    raw = search_files(
        reason="smoke",
        mode="content",
        pattern="requirements",
        path=str(big_page.parent),
    )
    payload = json.loads(raw)["data"]

    assert len(raw) < _INLINE_RESULT_LIMIT
    assert payload["total_matches"] >= 300
    assert payload["preview_count"] <= 10
    assert len(json.dumps(payload["matches"])) <= _output.PREVIEW_CHARS
    assert payload["preview_truncated"] is True

    assert payload["results_file"]
    full_lines = Path(payload["results_file"]).read_text(encoding="utf-8").splitlines()
    assert len(full_lines) == payload["total_matches"]
    assert all(len(json.loads(line)["line_content"]) < 1_000 for line in full_lines[:5])


def test_persist_items_boundary_persists_and_keeps_preview_small(
    output_dir: Path,
) -> None:
    """Lists above 4k chars go to a file; preview is <= 2k chars and <= 10 items."""
    items = [
        {"url": f"https://example.com/{i}", "title": f"R{i}", "content": "c" * 800}
        for i in range(20)
    ]
    preview, path, shortened = _output.persist_items("smoke", "results", items)

    assert path is not None and Path(path).exists()
    assert shortened is True
    assert len(preview) <= 10
    assert len(json.dumps(preview)) <= _output.PREVIEW_CHARS
    # The file holds every item intact.
    persisted = [json.loads(line) for line in Path(path).read_text().splitlines()]
    assert persisted == items

    # Small lists stay inline with no file.
    small_preview, small_path, small_shortened = _output.persist_items(
        "smoke", "items", [{"i": 1}, {"i": 2}]
    )
    assert small_path is None and small_shortened is False and small_preview


def test_preview_items_never_exceeds_budget_for_one_huge_item(output_dir: Path) -> None:
    """A single item larger than the preview budget yields no inline preview."""
    preview, path, shortened = _output.persist_items(
        "smoke", "huge", [{"content": "x" * 10_000}]
    )
    assert path is not None
    assert shortened is True
    assert preview == []


def test_process_log_tail_is_bounded(tmp_path: Path) -> None:
    """A multi-megabyte log returns only a small tail."""
    log = tmp_path / "proc.log"
    log.write_text(("line of output\n" * 200_000), encoding="utf-8")

    tail = _read_log_tail(str(log))
    assert len(tail.encode("utf-8")) <= _MAX_LOG_BYTES + 20
    assert len(tail) < 3_000


def test_workflow_backstop_persists_outputs_above_8k(output_dir: Path) -> None:
    """The generic shrinker is a backstop: >8k becomes a path + tiny preview."""
    inline, saved = shrink_tool_output("z" * 20_000, "shell")
    assert saved is not None and Path(saved).exists()
    assert len(inline) < 2_000
    assert MAX_INLINE_TOOL_OUTPUT == 8_000


def test_read_file_is_exempt_from_the_generic_backstop() -> None:
    """read_file's own 8k budgeting must not be second-guessed by the shrinker."""
    body = "x" * 20_000
    inline, saved = shrink_tool_output(body, "read_file")
    assert saved is None
    assert inline == body


def _mock_tavily(results: list[dict[str, Any]]) -> MagicMock:
    """Build a fake httpx response for the Tavily search endpoint."""
    response = MagicMock()
    response.json.return_value = {"results": results}
    response.raise_for_status.return_value = None
    return response


def _webserp_search(
    monkeypatch: pytest.MonkeyPatch,
    results: list[dict[str, Any]],
    max_results: int,
) -> str:
    """Run web_search against a mocked Tavily response and reset state."""
    monkeypatch.setattr(SearchConfig, "tavily_api_key", "tvly-smoke")
    webserp._reset_state()
    try:
        with patch(
            "aria.tools.search.webserp.httpx.post",
            return_value=_mock_tavily(results),
        ):
            return webserp.web_search(
                "smoke", query="smoke query", max_results=max_results
            )
    finally:
        webserp._reset_state()


def test_web_search_trims_finding_snippets_and_keeps_small_sets_inline(
    output_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """5 findings with 1.2k content stay inline as ~320-char snippets."""
    results = [
        {
            "title": f"Result {i}",
            "url": f"https://example.com/{i}",
            "content": "details " * 150,  # 1,200 chars
        }
        for i in range(5)
    ]
    raw = _webserp_search(monkeypatch, results, 5)
    assert len(raw) < _INLINE_RESULT_LIMIT
    payload = json.loads(raw)
    assert payload["status"] == "success"
    data = payload["data"]
    assert data["count"] == 5
    assert "results_file" not in data
    assert len(data["findings"]) == 5
    assert all(len(f["content"]) <= 321 for f in data["findings"])
    assert all(f["title"].startswith("Result") for f in data["findings"])
    assert "snippet" in data["hint"]


def test_web_search_persists_large_trimmed_sets_with_small_preview(
    output_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """20 findings persist; inline preview stays <= 2k chars."""
    results = [
        {
            "title": f"Result {i}",
            "url": f"https://example.com/{i}",
            "content": "details " * 150,
        }
        for i in range(20)
    ]
    raw = _webserp_search(monkeypatch, results, 20)
    assert len(raw) < _INLINE_RESULT_LIMIT
    data = json.loads(raw)["data"]
    assert data["count"] == 20
    assert data["preview_count"] <= 10
    assert len(json.dumps(data["findings"])) <= _output.PREVIEW_CHARS
    assert data["results_file"]
    persisted = Path(data["results_file"]).read_text().splitlines()
    assert len(persisted) == 20
    assert all(len(json.loads(line)["content"]) <= 321 for line in persisted[:3])


def test_preview_budget_can_be_raised_for_knowledge_and_memory(
    output_dir: Path,
) -> None:
    """Knowledge/memory search ask for a 4k preview to show 2-3 chunks."""
    items = [
        {"content": "c" * 900, "source": f"doc{i}.md", "score": 0.9} for i in range(10)
    ]
    default_preview, _, _ = _output.persist_items("smoke", "a", items)
    wide_preview, _, _ = _output.persist_items("smoke", "b", items, preview_chars=4_000)
    assert len(default_preview) < len(wide_preview)
    assert len(json.dumps(wide_preview)) <= 4_000
    assert len(wide_preview) >= 2


def test_search_files_tree_preview_is_size_bounded(
    tmp_path: Path, output_dir: Path
) -> None:
    """A huge directory tree persists fully; the inline preview stays small."""
    tree_root = tmp_path / "project"
    for d in range(25):
        sub = tree_root / f"module_{d:02d}"
        sub.mkdir(parents=True)
        for f in range(25):
            (sub / f"file_with_a_reasonably_long_name_{f:02d}.txt").write_text("x")

    raw = search_files(reason="smoke", mode="tree", path=str(tree_root), max_depth=3)
    payload = json.loads(raw)["data"]

    assert len(raw) < 6_000
    assert payload["total_files"] == 625
    assert payload["tree_file"]
    assert payload["preview_truncated"] is True
    assert len(Path(payload["tree_file"]).read_text(encoding="utf-8")) > 20_000


def test_shell_response_previews_and_persists_large_output(output_dir: Path) -> None:
    """Shell output is saved to files; only short head/tail previews are inline."""
    stdout = "o" * 100_000
    stderr = "e" * 100_000
    response = _build_response("cat big", stdout=stdout, stderr=stderr, return_code=0)
    data = response["data"]

    assert len(json.dumps(response)) < _INLINE_RESULT_LIMIT
    assert Path(data["stdout_file"]).read_text() == stdout
    assert Path(data["stderr_file"]).read_text() == stderr
    assert len(data["stdout_head_tail"]) <= _HEAD_TAIL_PREVIEW * 2 + 100
    assert len(data["stderr_head_tail"]) <= _HEAD_TAIL_PREVIEW * 2 + 100


def _set_scale(monkeypatch: pytest.MonkeyPatch, scale: float) -> None:
    """Force the context-window scale used by aria.core.budget."""
    monkeypatch.setattr("aria.core.budget.output_scale", lambda: scale)


def test_read_file_budget_shrinks_for_small_served_window(
    big_page: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a 16K-token window read_file chunks and line caps scale to 0.25x."""
    _set_scale(monkeypatch, 0.25)
    raw = read_file(reason="smoke", file_name=str(big_page))
    payload = json.loads(raw)["data"]

    assert payload["chars_returned"] <= 2_000
    assert len(raw) < 4_000

    long_line_raw = read_file(
        reason="smoke", file_name=str(big_page), offset=120, length=1
    )
    line = json.loads(long_line_raw)["data"]["lines"][0]
    assert "truncated" in line
    assert len(line) < 1_000


def test_persist_budget_shrinks_for_small_served_window(
    output_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Persist threshold and preview scale with the served window."""
    _set_scale(monkeypatch, 0.25)
    items = [{"content": "c" * 150} for _ in range(10)]
    preview, path, shortened = _output.persist_items("smoke", "small", items)
    assert path is not None
    assert shortened is True
    assert len(json.dumps(preview)) <= 500

    wide_preview, wide_path, _ = _output.persist_items(
        "smoke", "wide", items, wide_preview=True
    )
    assert wide_path is not None
    assert wide_preview
    assert len(json.dumps(wide_preview)) <= 1_000


def test_workflow_backstop_shrinks_for_small_served_window(
    output_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The backstop threshold and preview follow the served window too."""
    _set_scale(monkeypatch, 0.25)
    inline, saved = shrink_tool_output("z" * 3_000, "shell")
    assert saved is not None
    assert "Tool output truncated" in inline
    assert len(inline) < 1_000

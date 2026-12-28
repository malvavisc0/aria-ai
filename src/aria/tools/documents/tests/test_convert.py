"""Tests for documents convert: docling OOM fallback and empty markitdown."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import aria.tools.documents.functions as doc_functions
from aria.config.pdf import Pdf


def _parse(result: str) -> dict[str, Any]:
    return json.loads(result)["data"]


def _fake_markitdown(monkeypatch: pytest.MonkeyPatch, text: str) -> None:
    class _Result:
        text_content = text

    class _MarkItDown:
        def convert(self, _path: str) -> _Result:
            return _Result()

    monkeypatch.setattr("markitdown.MarkItDown", _MarkItDown)


def test_docling_auto_device_uses_cpu_when_vram_is_low(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the chat engine holding the GPU, auto device must not pick cuda."""
    monkeypatch.setattr(Pdf, "vlm_device", "auto")
    monkeypatch.setattr("aria.scripts.docling.detect_device", lambda: "cuda")
    monkeypatch.setattr("aria.helpers.nvidia.get_free_vram_per_gpu", lambda: [500])
    assert doc_functions._docling_device() == "cpu"

    monkeypatch.setattr("aria.helpers.nvidia.get_free_vram_per_gpu", lambda: [8000])
    assert doc_functions._docling_device() == "cuda"


def _docling_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    shim = tmp_path / "docling"
    shim.write_text("#!/bin/sh\n")
    monkeypatch.setattr(doc_functions, "_worker_shim", lambda: shim)
    monkeypatch.setattr(doc_functions, "_warn_if_model_uncached", lambda: None)
    monkeypatch.setattr(
        doc_functions, "_unique_path", lambda stem: tmp_path / f"{stem}.md"
    )
    return tmp_path / "scan.pdf"


def test_docling_cuda_failure_retries_on_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pdf = _docling_env(monkeypatch, tmp_path)
    pdf.write_bytes(b"%PDF-1.4\n")
    monkeypatch.setattr(doc_functions, "_docling_device", lambda: "cuda")
    devices: list[str] = []

    def fake_convert(paths: Any, **kwargs: Any) -> dict[str, Any]:
        devices.append(kwargs["device"])
        if kwargs["device"] == "cuda":
            return {
                "ok": False,
                "error": "RuntimeError: Pipeline VlmPipeline failed | logged: "
                "CUDA out of memory",
            }
        return {
            "ok": True,
            "pages": 1,
            "duration_ms": 5,
            "model": "m",
            "device": "cpu",
        }

    monkeypatch.setattr("aria.tools.documents._subprocess.convert", fake_convert)
    data = _parse(doc_functions._convert_docling(pdf, "test", explicit=False))

    assert "error" not in data
    assert data["metadata"]["device"] == "cpu"
    assert devices == ["cuda", "cpu"]


def test_docling_failure_and_empty_markitdown_reports_both(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A scanned PDF with docling failing must not return success + 0 bytes."""
    pdf = _docling_env(monkeypatch, tmp_path)
    pdf.write_bytes(b"%PDF-1.4\n")
    monkeypatch.setattr(doc_functions, "_docling_device", lambda: "cuda")
    _fake_markitdown(monkeypatch, "")

    def always_fail(paths: Any, **kwargs: Any) -> dict[str, Any]:
        return {"ok": False, "error": f"{kwargs['device']}: CUDA out of memory"}

    monkeypatch.setattr("aria.tools.documents._subprocess.convert", always_fail)
    data = _parse(doc_functions._convert_docling(pdf, "test", explicit=False))

    assert data["error"]["code"] == "empty_conversion"
    message = data["error"]["message"]
    assert "markitdown extracted no text" in message
    assert "CUDA out of memory" in message
    assert "granite-docling" in data["error"]["how_to_fix"]


def test_markitdown_empty_result_is_an_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fake_markitdown(monkeypatch, "   \n")
    pdf = tmp_path / "scan.pdf"
    pdf.write_bytes(b"%PDF")
    data = _parse(doc_functions._convert_markitdown(pdf, "test", note="detail"))

    assert data["error"]["code"] == "empty_conversion"
    assert "detail" in data["error"]["message"]
    assert not any(tmp_path.glob("*.md"))


def test_markitdown_non_empty_result_still_succeeds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fake_markitdown(monkeypatch, "hello\nworld\n")
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF")
    monkeypatch.setattr(
        doc_functions, "_unique_path", lambda stem: tmp_path / f"{stem}.md"
    )
    data = _parse(doc_functions._convert_markitdown(pdf, "test"))

    assert "error" not in data
    assert data["metadata"]["lines"] == 2
    assert data["metadata"]["chars"] == 12
    assert Path(data["file_path"]).read_text() == "hello\nworld\n"

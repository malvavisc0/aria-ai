"""Tests for the docling device resolver."""

from __future__ import annotations

import pytest

from aria.config.pdf import Pdf
from aria.scripts.docling import DOCLING_MIN_FREE_VRAM_MB, resolve_device


def test_explicit_device_is_used_as_is(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Pdf, "vlm_device", "cpu")
    monkeypatch.setattr("aria.helpers.nvidia.get_free_vram_per_gpu", lambda: [10_000])
    assert resolve_device() == "cpu"


def test_auto_uses_cpu_when_free_vram_is_below_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(Pdf, "vlm_device", "auto")
    monkeypatch.setattr("aria.scripts.docling.detect_device", lambda: "cuda")
    monkeypatch.setattr(
        "aria.helpers.nvidia.get_free_vram_per_gpu",
        lambda: [DOCLING_MIN_FREE_VRAM_MB - 1],
    )
    assert resolve_device() == "cpu"


def test_auto_uses_cuda_when_enough_vram_is_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(Pdf, "vlm_device", "auto")
    monkeypatch.setattr("aria.scripts.docling.detect_device", lambda: "cuda")
    monkeypatch.setattr(
        "aria.helpers.nvidia.get_free_vram_per_gpu",
        lambda: [DOCLING_MIN_FREE_VRAM_MB + 500],
    )
    assert resolve_device() == "cuda"

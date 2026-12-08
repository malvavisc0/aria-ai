"""Shared helpers for the download test modules."""

import importlib.util
import json

import pytest

_markitdown_available = importlib.util.find_spec("markitdown") is not None
try:
    if _markitdown_available:
        import markitdown  # noqa: F401
except Exception:
    _markitdown_available = False

_needs_markitdown = pytest.mark.skipif(
    not _markitdown_available,
    reason="markitdown not fully importable (missing onnxruntime?)",
)


def _response_data(raw: str) -> dict:
    return json.loads(raw)["data"]


def _response_error(raw: str) -> str:
    return json.loads(raw)["data"]["error"]["message"]

"""Tests for aria.core.vllm_lifecycle — served context window resolution."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from aria.core import vllm_lifecycle
from aria.core.state import get_state
from aria.llm.tests.helpers import patch_llm_config


async def test_resolve_context_window_records_served_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_llm_config(monkeypatch)
    llm = SimpleNamespace(context_window=131072)
    monkeypatch.setattr(get_state(), "llm", llm)
    monkeypatch.setattr(get_state(), "context_window", None)

    async def fake_fetch(*args: object, **kwargs: object) -> int | None:
        return 32768

    monkeypatch.setattr(vllm_lifecycle, "fetch_context_window", fake_fetch)
    await vllm_lifecycle._resolve_context_window()
    assert get_state().context_window == 32768
    assert llm.context_window == 32768


async def test_resolve_context_window_keeps_llm_window_when_unadvertised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_llm_config(monkeypatch)
    llm = SimpleNamespace(context_window=131072)
    monkeypatch.setattr(get_state(), "llm", llm)
    monkeypatch.setattr(get_state(), "context_window", None)

    async def fake_fetch(*args: object, **kwargs: object) -> int | None:
        return None

    monkeypatch.setattr(vllm_lifecycle, "fetch_context_window", fake_fetch)
    await vllm_lifecycle._resolve_context_window()
    assert get_state().context_window is None
    assert llm.context_window == 131072


async def test_resolve_context_window_reuses_preloaded_probe_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_llm_config(monkeypatch)
    monkeypatch.setattr(get_state(), "context_window", None)

    async def fail_fetch(*args: object, **kwargs: object) -> int | None:
        raise AssertionError("preloaded payload must skip the HTTP probe")

    monkeypatch.setattr(vllm_lifecycle, "fetch_context_window", fail_fetch)
    await vllm_lifecycle._resolve_context_window(
        {"data": [{"id": "test-model", "max_model_len": 8192}]}
    )
    assert get_state().context_window == 8192


class _FakeResp:
    def __init__(self, status_code: int, payload: dict[str, Any] | None = None) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> dict[str, Any]:
        assert self._payload is not None, "JSON body expected on this response"
        return self._payload


class _FakeClient:
    """Answers ``/health`` with 404 and ``/models`` with a payload."""

    async def __aenter__(self) -> _FakeClient:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def get(self, url: str, headers: dict[str, str] | None = None) -> _FakeResp:
        if url.endswith("/health"):
            return _FakeResp(404)
        return _FakeResp(200, {"data": [{"id": "m", "max_model_len": 4096}]})


class _FakeHealthOnlyClient:
    """Answers ``/health`` with 200 (vLLM-style endpoint, no payload)."""

    async def __aenter__(self) -> _FakeHealthOnlyClient:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def get(self, url: str, headers: dict[str, str] | None = None) -> _FakeResp:
        assert url.endswith("/health")
        return _FakeResp(200)


async def test_probe_remote_vllm_returns_models_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_llm_config(monkeypatch)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: _FakeClient())
    ready, payload = await vllm_lifecycle._probe_remote_vllm("http://host/v1")
    assert ready
    assert payload == {"data": [{"id": "m", "max_model_len": 4096}]}


async def test_probe_remote_vllm_health_first_has_no_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_llm_config(monkeypatch)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: _FakeHealthOnlyClient())
    ready, payload = await vllm_lifecycle._probe_remote_vllm("http://host/v1")
    assert ready
    assert payload is None

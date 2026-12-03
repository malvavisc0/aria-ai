"""Tests for aria.llm.context_window — served context window probing.

Verifies that ``fetch_context_window`` reads the ``/models`` payload of an
OpenAI-compatible endpoint (vLLM's ``max_model_len``, OpenRouter-style
``context_length``), matches the model by id or root, and degrades to
``None`` instead of raising when the endpoint is unreachable or silent.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import httpx
import pytest

from aria.llm.context_window import fetch_context_window, resolve_window
from aria.llm.tests.helpers import mock_httpx_get_client


def _models_response(payload: dict) -> MagicMock:
    """Mock a ``GET /models`` response with the given JSON body."""
    resp = MagicMock()
    resp.raise_for_status = MagicMock()
    resp.json.return_value = payload
    return resp


async def test_reads_vllm_max_model_len() -> None:
    client = mock_httpx_get_client(
        _models_response(
            {"data": [{"id": "qwen-test", "object": "model", "max_model_len": 32768}]}
        )
    )
    window = await fetch_context_window(
        "http://test:9090/v1", "qwen-test", api_key="sk-test", client=client
    )
    assert window == 32768
    client.get.assert_awaited_once_with(
        "http://test:9090/v1/models", headers={"Authorization": "Bearer sk-test"}
    )


async def test_falls_back_to_openrouter_context_length() -> None:
    client = mock_httpx_get_client(
        _models_response({"data": [{"id": "m", "context_length": 128000}]})
    )
    window = await fetch_context_window("http://host/v1", "m", client=client)
    assert window == 128000


async def test_matches_root_when_id_differs() -> None:
    client = mock_httpx_get_client(
        _models_response(
            {"data": [{"id": "org/m", "root": "m", "max_context_length": 8192}]}
        )
    )
    window = await fetch_context_window("http://host/v1", "m", client=client)
    assert window == 8192


async def test_single_model_entry_used_even_when_name_differs() -> None:
    client = mock_httpx_get_client(
        _models_response({"data": [{"id": "served-as", "max_model_len": 65536}]})
    )
    window = await fetch_context_window("http://host/v1", "requested", client=client)
    assert window == 65536


async def test_returns_none_when_model_absent_among_many() -> None:
    client = mock_httpx_get_client(
        _models_response(
            {
                "data": [
                    {"id": "a", "max_model_len": 1024},
                    {"id": "b", "max_model_len": 2048},
                ]
            }
        )
    )
    window = await fetch_context_window("http://host/v1", "c", client=client)
    assert window is None


async def test_returns_none_without_window_field() -> None:
    client = mock_httpx_get_client(
        _models_response({"data": [{"id": "m", "object": "model"}]})
    )
    window = await fetch_context_window("http://host/v1", "m", client=client)
    assert window is None


async def test_returns_none_on_unreachable_endpoint() -> None:
    client = mock_httpx_get_client(httpx.ConnectError("refused"))
    window = await fetch_context_window("http://host/v1", "m", client=client)
    assert window is None


async def test_owned_client_used_when_none_provided(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = mock_httpx_get_client(
        _models_response({"data": [{"id": "m", "max_model_len": 4096}]})
    )
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client)
    window = await fetch_context_window("http://host/v1", "m")
    assert window == 4096


def test_resolve_window_reads_payload_without_fetching() -> None:
    window = resolve_window(
        {"data": [{"id": "m", "object": "model", "max_model_len": 16384}]}, "m"
    )
    assert window == 16384

"""Tests for the chat-endpoint reachability probe."""

from __future__ import annotations

from unittest.mock import MagicMock

import httpx
import openai
import pytest

from aria.llm.health import (
    EndpointStatus,
    check_endpoint,
    clear_endpoint_cache,
    display_url,
    is_transport_failure,
)
from aria.llm.tests.helpers import mock_httpx_get_client


def _headers() -> dict[str, str]:
    from aria.config.api import Vllm as VllmConfig

    return {"Authorization": f"Bearer {VllmConfig.api_key}"}


class TestCheckEndpoint:
    """``check_endpoint`` — one short probe of ``GET {base}/models``."""

    async def test_reachable_when_server_answers(self) -> None:
        client = mock_httpx_get_client(MagicMock(status_code=200))

        status = await check_endpoint("http://host:8000/v1", client=client)

        assert status == EndpointStatus(
            url="http://host:8000/v1", reachable=True, detail="HTTP 200"
        )
        client.get.assert_awaited_once_with(
            "http://host:8000/v1/models", timeout=2.0, headers=_headers()
        )

    async def test_strips_trailing_slash_from_base(self) -> None:
        client = mock_httpx_get_client(MagicMock(status_code=200))

        status = await check_endpoint("http://host:8000/v1/", client=client)

        assert status.url == "http://host:8000/v1"
        client.get.assert_awaited_once_with(
            "http://host:8000/v1/models", timeout=2.0, headers=_headers()
        )

    async def test_reachable_even_when_server_rejects(self) -> None:
        client = mock_httpx_get_client(MagicMock(status_code=503))

        status = await check_endpoint("http://host:8000/v1", client=client)

        assert status.reachable is True
        assert status.authorized is True
        assert status.detail == "HTTP 503"

    async def test_unauthorized_response_marks_credentials_rejected(self) -> None:
        client = mock_httpx_get_client(MagicMock(status_code=401))

        status = await check_endpoint("http://host:8000/v1", client=client)

        assert status.reachable is True
        assert status.authorized is False
        assert status.usable is False
        assert status.failed is True
        assert "unauthorized" in status.detail

    async def test_unreachable_on_connect_error(self) -> None:
        client = mock_httpx_get_client(httpx.ConnectError("connection refused"))

        status = await check_endpoint("http://host:8000/v1", client=client)

        assert status.reachable is False
        assert status.failed is True
        assert "connection refused" in status.detail

    async def test_inconclusive_on_timeout(self) -> None:
        client = mock_httpx_get_client(httpx.ConnectTimeout("timed out"))

        status = await check_endpoint("http://host:8000/v1", client=client)

        assert status.reachable is None
        assert status.failed is False
        assert "timed out" in status.detail

    async def test_inconclusive_on_malformed_url(self) -> None:
        status = await check_endpoint("http://host:abc/v1")

        assert status.reachable is None
        assert status.failed is False
        assert status.url == "http://host:abc/v1"

    async def test_missing_configuration_is_reported_not_raised(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from aria.config.models import Chat as ChatConfig

        class MissingUrl:
            def __get__(self, _obj: object, _owner: type | None = None) -> str:
                raise ValueError(
                    "Required environment variable 'CHAT_OPENAI_API' is not set"
                )

        monkeypatch.setattr(ChatConfig, "api_url", MissingUrl())

        status = await check_endpoint()

        assert status.url == ""
        assert status.reachable is None
        assert status.failed is False
        assert "CHAT_OPENAI_API" in status.detail


class TestEndpointCache:
    """The opt-in cache exists to keep consecutive turns off /models."""

    def setup_method(self) -> None:
        clear_endpoint_cache()

    def teardown_method(self) -> None:
        clear_endpoint_cache()

    async def test_reuses_a_healthy_verdict(self) -> None:
        client = mock_httpx_get_client(MagicMock(status_code=200))

        first = await check_endpoint("http://host:8000/v1", client=client, cache=True)
        second = await check_endpoint("http://host:8000/v1", client=client, cache=True)

        assert first == second
        assert client.get.await_count == 1

    async def test_does_not_cache_definitive_failures(self) -> None:
        client = mock_httpx_get_client(httpx.ConnectError("refused"))

        await check_endpoint("http://host:8000/v1", client=client, cache=True)
        await check_endpoint("http://host:8000/v1", client=client, cache=True)

        assert client.get.await_count == 2

    async def test_does_not_cache_rejected_credentials(self) -> None:
        client = mock_httpx_get_client(MagicMock(status_code=401))

        await check_endpoint("http://host:8000/v1", client=client, cache=True)
        await check_endpoint("http://host:8000/v1", client=client, cache=True)

        assert client.get.await_count == 2


class TestDisplayUrl:
    """``display_url`` — strip credentials and query strings for display."""

    def test_strips_userinfo(self) -> None:
        assert display_url("https://user:secret@host:8000/v1") == "https://host:8000/v1"

    def test_strips_query_and_fragment(self) -> None:
        assert display_url("https://host/v1?api_key=secret#x") == "https://host/v1"

    def test_unparseable_url_is_returned_unchanged(self) -> None:
        assert display_url("") == ""


class TestIsTransportFailure:
    """``is_transport_failure`` — unwraps chat-client failures only."""

    def test_detects_connection_error(self) -> None:
        assert is_transport_failure(ConnectionError("refused")) is True

    def test_detects_httpx_transport_error(self) -> None:
        assert is_transport_failure(httpx.ConnectError("refused")) is True

    def test_walks_openai_cause_chain(self) -> None:
        # openai's SDK expects its own httpx2 request object (a transitive
        # dependency, not declared here). The test only needs any cause on
        # the SDK's APIConnectionError, so a minimal request stand-in is
        # enough; omit the argument check to avoid pinning that type.
        class _Request:
            headers: dict[str, str] = {}
            url = "http://host/v1/models"
            method = "GET"

        wrapper = RuntimeError("workflow failed")
        wrapper.__cause__ = openai.APIConnectionError(request=_Request())  # type: ignore[arg-type]

        assert is_transport_failure(wrapper) is True

    def test_detects_transport_member_of_exception_group(self) -> None:
        group = ExceptionGroup("turn failed", [ConnectionError("refused")])

        assert is_transport_failure(group) is True

    def test_ignores_unrelated_implicit_context(self) -> None:
        wrapper = RuntimeError("workflow failed")
        wrapper.__context__ = ConnectionError("tool transport failed")

        assert is_transport_failure(wrapper) is False

    def test_ignores_unrelated_explicit_cause(self) -> None:
        wrapper = RuntimeError("workflow failed")
        wrapper.__cause__ = ConnectionError("tool transport failed")

        assert is_transport_failure(wrapper) is False

    def test_other_errors_are_not_transport_failures(self) -> None:
        assert is_transport_failure(RuntimeError("boom")) is False

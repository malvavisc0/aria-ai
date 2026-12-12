"""Tests for HTTP request tool."""

import json
from unittest.mock import MagicMock, patch

import httpx

from aria.tools._network_guard import URLNotPublicError
from aria.tools.http import http_request


def _reject_url(url: str) -> str:
    raise URLNotPublicError("not public")


class TestHttpRequest:
    """Test suite for http_request tool."""

    def test_invalid_method(self):
        """Test that invalid HTTP method is rejected."""
        result = http_request("Test", method="INVALID", url="http://example.com")
        data = json.loads(result)
        assert data["status"] == "error"
        error = data["data"]["error"]
        assert error["code"] == "invalid_method"
        assert "not allowed" in error["message"]
        assert "how_to_fix" in error

    def test_private_url_is_rejected_before_request(self, monkeypatch):
        """SSRF guard failures must return url_not_public, not request_failed."""
        monkeypatch.setattr(
            "aria.tools.http.functions.validate_public_url",
            _reject_url,
        )
        result = http_request(
            "SSRF test",
            method="GET",
            url="http://127.0.0.1/",
        )
        data = json.loads(result)
        error = data["data"]["error"]
        assert error["code"] == "url_not_public"
        assert "not public" in error["message"]

    @patch("aria.tools.http.functions.httpx.Client")
    def test_successful_get_request(self, mock_client_cls):
        """Test successful GET request."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.headers = {"content-type": "application/json"}
        mock_response.text = '{"result": "ok"}'
        mock_response.url = "http://example.com/api"

        mock_client = MagicMock()
        mock_client.request.return_value = mock_response
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)
        mock_client_cls.return_value = mock_client

        result = http_request("Fetch API", method="GET", url="http://example.com/api")
        data = json.loads(result)
        assert data["data"]["status_code"] == 200
        assert data["data"]["content_type"] == "application/json"
        assert data["data"]["body_size"] == len('{"result": "ok"}')
        assert data["data"]["body_file"].endswith(".json")

    @patch("aria.tools.http.functions.httpx.Client")
    def test_timeout_error(self, mock_client_cls):
        """Test timeout handling."""
        mock_client_cls.side_effect = httpx.TimeoutException("timeout")

        result = http_request(
            "Timeout test",
            method="GET",
            url="http://example.com",
            timeout=1,
        )
        data = json.loads(result)
        error = data["data"]["error"]
        assert error["code"] == "timeout"
        assert "timed out" in error["message"].lower()

    @patch("aria.tools.http.functions.httpx.Client")
    def test_connection_error(self, mock_client_cls):
        """Test connection error handling."""
        mock_client_cls.side_effect = httpx.ConnectError("refused")

        result = http_request("Connect test", method="GET", url="http://example.com")
        data = json.loads(result)
        error = data["data"]["error"]
        assert error["code"] == "connection_failed"
        assert "connection" in error["message"].lower()

    @patch("aria.tools.http.functions.httpx.Client")
    def test_http_error_status_returns_error_envelope(self, mock_client_cls):
        """A 4xx/5xx response must report an error, not success."""
        mock_response = MagicMock()
        mock_response.status_code = 404
        mock_response.reason_phrase = "Not Found"
        mock_response.headers = {"content-type": "application/json"}
        mock_response.text = '{"error": "not found"}'
        mock_response.url = "http://example.com/missing"
        mock_response.request = MagicMock()

        mock_client = MagicMock()
        mock_client.request.return_value = mock_response
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)
        mock_client_cls.return_value = mock_client

        result = http_request("Fetch", method="GET", url="http://example.com/missing")
        data = json.loads(result)

        assert data["status"] == "error"
        error = data["data"]["error"]
        assert error["code"] == "http_error"
        assert "HTTP 404" in error["message"]
        assert data["context"]["status_code"] == 404

    @staticmethod
    def _redirect_chain(mock_client_cls, redirect_status, location):
        """Make client.request follow one redirect then return a 200."""
        redirect_response = MagicMock()
        redirect_response.status_code = redirect_status
        redirect_response.headers = {"location": location}

        final_response = MagicMock()
        final_response.status_code = 200
        final_response.headers = {"content-type": "application/json"}
        final_response.text = '{"result": "ok"}'
        final_response.url = location

        mock_client = MagicMock()
        mock_client.request.side_effect = [redirect_response, final_response]
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)
        mock_client_cls.return_value = mock_client
        return mock_client

    @patch("aria.tools.http.functions.httpx.Client")
    def test_cross_origin_redirect_strips_authorization(self, mock_client_cls):
        """Caller credentials must not be replayed to a redirect target."""
        mock_client = self._redirect_chain(
            mock_client_cls, 302, "http://other.example/landing"
        )

        result = http_request(
            "Auth redirect",
            method="GET",
            url="http://api.example/resource",
            headers={"Authorization": "Bearer secret", "Accept": "application/json"},
        )
        data = json.loads(result)

        assert data["data"]["status_code"] == 200
        first_call = mock_client.request.call_args_list[0]
        assert first_call.kwargs["headers"]["Authorization"] == "Bearer secret"
        second_call = mock_client.request.call_args_list[1]
        assert "Authorization" not in (second_call.kwargs["headers"] or {})
        assert second_call.args[0] == "GET"
        assert second_call.args[1] == "http://other.example/landing"

    @patch("aria.tools.http.functions.httpx.Client")
    def test_301_redirect_preserves_delete_method(self, mock_client_cls):
        """httpx keeps DELETE on a 301; the manual loop must too."""
        mock_client = self._redirect_chain(
            mock_client_cls, 301, "http://api.example/new-location"
        )

        result = http_request(
            "Delete redirect",
            method="DELETE",
            url="http://api.example/old-location",
            headers={"Authorization": "Bearer secret"},
        )
        data = json.loads(result)

        assert data["data"]["status_code"] == 200
        second_call = mock_client.request.call_args_list[1]
        assert second_call.args[0] == "DELETE"
        assert second_call.kwargs["content"] is None

    @patch("aria.tools.http.functions.httpx.Client")
    def test_302_redirect_converts_post_to_get(self, mock_client_cls):
        """A POST answered with 302 must be re-sent as GET without a body."""
        mock_client = self._redirect_chain(
            mock_client_cls, 302, "http://api.example/landing"
        )

        http_request(
            "Post redirect",
            method="POST",
            url="http://api.example/form",
            body='{"a": 1}',
        )

        second_call = mock_client.request.call_args_list[1]
        assert second_call.args[0] == "GET"
        assert second_call.kwargs["content"] is None

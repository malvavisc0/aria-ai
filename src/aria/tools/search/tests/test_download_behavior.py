"""End-to-end tests for the download and transcription entry points."""

import errno
import json
import os
from collections.abc import Iterator
from unittest.mock import MagicMock, Mock, patch

import httpx
import pytest

from aria.tools import _network_guard as guard
from aria.tools._network_guard import URLNotPublicError
from aria.tools.search import download, get_youtube_video_transcription
from aria.tools.search.tests._download_helpers import (
    _needs_markitdown,
    _response_data,
    _response_error,
)


def _reject_url(url: str) -> str:
    raise URLNotPublicError("not public")


def _streaming_client(mock_client_class, body: bytes, content_type: str) -> MagicMock:
    """Build an ``httpx.Client`` mock speaking the streaming API."""
    mock_response = MagicMock()
    mock_response.headers = {"content-type": content_type}
    mock_response.encoding = None
    mock_response.raise_for_status = Mock()
    mock_response.is_redirect = False
    mock_response.iter_bytes.return_value = [body]

    stream_cm = MagicMock()
    stream_cm.__enter__.return_value = mock_response
    stream_cm.__exit__.return_value = False

    mock_client = MagicMock()
    mock_client.stream.return_value = stream_cm
    mock_client.__enter__.return_value = mock_client
    mock_client.__exit__.return_value = False
    mock_client_class.return_value = mock_client
    return mock_client


class TestGetFileFromURL:
    """Test the main download function."""

    @_needs_markitdown
    @patch("aria.tools.search._download_internals.httpx.Client")
    def test_download_html_success(self, mock_client):
        """Test successful HTML download."""
        _streaming_client(
            mock_client,
            b"<html><body>Test</body></html>",
            "text/html",
        )

        # Download file
        result_json = download("Testing file download", "https://example.com")
        data = _response_data(result_json)

        # Verify response structure
        assert data["file_path"] is not None
        assert os.path.exists(data["file_path"])

        # Verify metadata
        metadata = data["metadata"]
        assert metadata["url"] == "https://example.com"
        assert metadata["content_type"] == "text/html"
        assert metadata["format"] == "html"
        assert metadata["parsed"] is True  # HTML is parsed to markdown by default
        assert "timestamp" in metadata

        # Verify file content
        with open(data["file_path"]) as f:
            content = f.read()
            assert "Test" in content

    def test_download_invalid_url(self):
        """Test download with invalid URL."""
        result_json = download("Testing file download", "not-a-url")
        err = _response_error(result_json)

        assert "Invalid URL format" in err

    def test_download_empty_url(self):
        """Test download with empty URL."""
        result_json = download("Testing file download", "")
        err = _response_error(result_json)

        assert "URL cannot be empty" in err

    def test_json_response_structure(self):
        """Test that JSON response has correct structure."""
        result_json = download("Testing file download", "invalid-url")
        data = json.loads(result_json)

        # Check required fields
        assert "status" in data
        assert "tool" in data
        assert "reason" in data
        assert "timestamp" in data
        assert "error" in data["data"]

    @patch("aria.tools.search._download_internals.httpx.Client")
    def test_download_with_different_formats(self, mock_client):
        """Test download with different output formats."""
        _streaming_client(
            mock_client,
            b"<html><body>Test</body></html>",
            "text/html",
        )

        for fmt in ["auto", "text", "html"]:
            result_json = download(
                "Testing file download", "https://example.com", output=fmt
            )
            data = _response_data(result_json)
            assert os.path.exists(data["file_path"])


class TestIntegration:
    """Integration-style tests with a mocked HTTP transport."""

    @patch("aria.tools.search._download_internals.httpx.Client")
    def test_download_example_com(self, mock_client):
        """Test download of an example.com page."""
        _streaming_client(
            mock_client,
            b"<html><body>Example Domain</body></html>",
            "text/html",
        )

        result_json = download("Testing file download", "https://www.example.com")
        data = _response_data(result_json)

        assert data["file_path"] is not None
        assert os.path.exists(data["file_path"])

        file_size = data["metadata"]["file_size"]
        assert file_size > 0

        with open(data["file_path"]) as f:
            content = f.read()
            assert len(content) > 0
            assert "Example Domain" in content

    @patch("aria.tools.search._download_internals.httpx.Client")
    def test_download_with_auto_format(self, mock_client):
        """Test download with auto format detection."""
        _streaming_client(
            mock_client,
            b"<html><body>Example Domain</body></html>",
            "text/html",
        )

        result_json = download(
            "Testing file download", "https://www.example.com", output="auto"
        )
        data = _response_data(result_json)

        assert data["metadata"]["format"] in ["html", "text", "markdown"]


class TestYouTubeTranscription:
    """Test YouTube video transcription."""

    @patch("aria.tools.search.youtube._save_content_to_file")
    @patch("aria.tools.search.youtube.YouTubeTranscriptApi")
    def test_youtube_transcription_success(self, mock_api_class, mock_save):
        """Test successful YouTube transcription."""
        mock_api = Mock()
        mock_snippets = [Mock(duration=1.0, text=f"Snippet {i}.") for i in range(5)]
        mock_transcript = Mock(snippets=mock_snippets)
        mock_api.fetch.return_value = mock_transcript
        mock_api_class.return_value = mock_api

        mock_save.return_value = ("/tmp/mock_file.txt", {"file_size": 20})

        result = get_youtube_video_transcription(
            reason="Testing YouTube transcription",
            url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        )

        data = _response_data(result)
        assert data["file_path"] == "/tmp/mock_file.txt"
        assert data["metadata"]["video_id"] == "dQw4w9WgXcQ"
        assert data["metadata"]["transcript_segments"] == 5
        assert data["metadata"]["estimated_duration"] == 5.0

        mock_api_class.assert_called_once()
        mock_api.fetch.assert_called_once_with(
            "dQw4w9WgXcQ", languages=["en"]
        )  # Should match video ID with default language
        mock_save.assert_called_once()
        # The persisted text is paragraphed prose built from snippets, not
        # the library's one-line-per-fragment TextFormatter output.
        saved_text = mock_save.call_args.args[0]
        assert "Snippet 0. Snippet 1. Snippet 2." in saved_text
        assert "\n\n" in saved_text

    def test_youtube_transcription_invalid_url(self):
        """Test YouTube transcription with invalid URL."""
        result = get_youtube_video_transcription(
            "Testing YouTube transcription", "not-a-url"
        )
        err = _response_error(result)
        assert "Invalid URL format" in err


class TestEdgeCases:
    """Test edge cases and error conditions."""

    def test_private_url_is_rejected_before_fetch(self, monkeypatch):
        """Downloads must not reach loopback/private addresses."""
        monkeypatch.setattr(
            "aria.tools.search._download_internals.validate_public_url",
            _reject_url,
        )
        result_json = download("Test", "http://127.0.0.1/file")
        payload = json.loads(result_json)
        assert payload["data"]["error"]["code"] == "url_not_public"

    def test_unresolvable_url_reports_its_own_code(self, monkeypatch):
        """A missing host is distinct from an SSRF-blocked address."""
        from aria.tools._network_guard import URLUnresolvableError

        def _unresolvable(url: str) -> str:
            raise URLUnresolvableError("Could not resolve host 'bad.invalid'")

        monkeypatch.setattr(
            "aria.tools.search._download_internals.validate_public_url",
            _unresolvable,
        )
        result_json = download("Test", "https://bad.invalid/file")
        payload = json.loads(result_json)
        error = payload["data"]["error"]
        assert error["code"] == "url_unresolvable"
        assert error["recoverable"] is False
        assert "instead of retrying" in error["how_to_fix"]

    @patch("aria.tools.search._download_internals.httpx.Client")
    def test_get_file_with_http_error(self, mock_client_class):
        """Test that a non-retryable HTTP status surfaces its code."""
        mock_response = Mock()
        mock_response.status_code = 404
        mock_response.headers = {}
        error = httpx.HTTPStatusError(
            "Not found", request=Mock(), response=mock_response
        )
        mock_response.raise_for_status.side_effect = error

        stream_cm = MagicMock()
        stream_cm.__enter__.return_value = mock_response
        stream_cm.__exit__.return_value = False

        mock_client = MagicMock()
        mock_client.stream.return_value = stream_cm
        mock_client.__enter__.return_value = mock_client
        mock_client.__exit__.return_value = False
        mock_client_class.return_value = mock_client

        result = download("Testing file download", "https://example.com/notfound")
        payload = json.loads(result)
        assert payload["status"] == "error"
        assert payload["data"]["error"]["code"] == "url_download_failed"
        message = payload["data"]["error"]["message"]
        assert "HTTP error 404" in message
        # A 404 is permanent: no retries and no identical repeat.
        assert "after 1 attempt" in message
        assert "after 3 attempts" not in message
        assert payload["data"]["error"]["recoverable"] is False

    @patch("aria.tools.search._download_internals.httpx.Client")
    def test_redirect_does_not_replay_authorization_header(self, mock_client_class):
        """A redirect hop must not carry caller credentials to another host."""
        redirect_response = MagicMock()
        redirect_response.status_code = 302
        redirect_response.headers = {"location": "http://other.example/data.txt"}

        final_response = MagicMock()
        final_response.headers = {"content-type": "text/plain"}
        final_response.encoding = None
        final_response.raise_for_status = Mock()
        final_response.iter_bytes.return_value = [b"body"]

        redirect_cm = MagicMock()
        redirect_cm.__enter__.return_value = redirect_response
        redirect_cm.__exit__.return_value = False
        final_cm = MagicMock()
        final_cm.__enter__.return_value = final_response
        final_cm.__exit__.return_value = False

        mock_client = MagicMock()
        mock_client.stream.side_effect = [redirect_cm, final_cm]
        mock_client.__enter__.return_value = mock_client
        mock_client.__exit__.return_value = False
        mock_client_class.return_value = mock_client

        result_json = download(
            "Testing auth redirect",
            "http://api.example/data.txt",
            custom_headers={"Authorization": "Bearer secret"},
        )
        payload = json.loads(result_json)
        assert payload["status"] == "success"

        first_call = mock_client.stream.call_args_list[0]
        assert first_call.kwargs["headers"]["Authorization"] == "Bearer secret"
        second_call = mock_client.stream.call_args_list[1]
        assert "Authorization" not in second_call.kwargs["headers"]
        assert second_call.args[1] == "http://other.example/data.txt"

    def test_get_file_with_invalid_format(self):
        """Test download with invalid output format."""
        result = download(
            "Testing file download",
            "https://example.com",
            output="invalid_format",
        )
        err = _response_error(result)
        assert "Unsupported format" in err

    @patch("aria.tools.search._download_internals.httpx.Client")
    def test_get_file_generic_exception(self, mock_client_class):
        """Test handling of generic exceptions."""
        mock_client = MagicMock()
        mock_client.stream.side_effect = Exception("Unexpected error")
        mock_client.__enter__.return_value = mock_client
        mock_client.__exit__.return_value = False
        mock_client_class.return_value = mock_client

        result = download("Testing file download", "https://example.com")
        err = _response_error(result)
        assert "Failed to fetch" in err


@pytest.fixture(autouse=True)
def _clear_host_memory() -> Iterator[None]:
    guard.reset_host_memory()
    yield
    guard.reset_host_memory()


def test_permanent_network_error_marks_host_and_is_not_recoverable(monkeypatch):
    """No-route failures mark the host and refuse immediate retries."""

    def fail_stream(*args, **kwargs):
        exc = httpx.ConnectError("connect failed")
        exc.__cause__ = OSError(errno.EHOSTUNREACH, "No route to host")
        raise exc

    monkeypatch.setattr(
        "aria.tools.search._download_internals.httpx.Client.stream", fail_stream
    )
    result = json.loads(download("Test", "https://no-route.invalid/page"))
    error = result["data"]["error"]
    assert error["code"] == "url_download_failed"
    assert error["recoverable"] is False
    assert "network/certificate error" in error["how_to_fix"]

    # The host is remembered: the next fetch fails fast before any request.
    called = {"n": 0}

    def counting(*args, **kwargs):
        called["n"] += 1
        return fail_stream(*args, **kwargs)

    monkeypatch.setattr(
        "aria.tools.search._download_internals.httpx.Client.stream", counting
    )
    again = json.loads(download("Test", "https://no-route.invalid/other"))
    assert again["data"]["error"]["code"] == "host_unreachable"
    assert called["n"] == 0

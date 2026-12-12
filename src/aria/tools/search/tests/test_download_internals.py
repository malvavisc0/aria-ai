"""Tests for the low-level download helper functions."""

from unittest.mock import MagicMock, Mock, patch

import httpx
import pytest

from aria.tools.search._download_internals import (
    _auto_detect_format,
    _clean_text,
    _extract_filename_from_response,
    _fetch_file,
    _get_default_headers,
    _get_file_extension,
    _is_binary_content,
    _is_html_content,
    _is_markitdown_supported,
    _validate_format,
    _validate_url,
)
from aria.tools.search.download import ContentParsingError, URLDownloadError


def _streaming_client(
    mock_client_class: Mock,
    *,
    body: bytes | Exception,
    headers: dict[str, str] | None = None,
    encoding: str | None = None,
) -> MagicMock:
    """Build an ``httpx.Client`` mock speaking the streaming API."""
    mock_response = MagicMock()
    mock_response.headers = headers or {}
    mock_response.encoding = encoding
    mock_response.raise_for_status = Mock()
    mock_response.is_redirect = False
    if isinstance(body, Exception):
        mock_response.iter_bytes.side_effect = body
    else:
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


class TestURLValidation:
    """Test URL validation functionality."""

    def test_validate_url_valid_http(self):
        """Test validation of valid HTTP URL."""
        url = "http://example.com"
        assert _validate_url(url) == url

    def test_validate_url_valid_https(self):
        """Test validation of valid HTTPS URL."""
        url = "https://example.com"
        assert _validate_url(url) == url

    def test_validate_url_empty(self):
        """Test validation of empty URL."""
        with pytest.raises(URLDownloadError, match="URL cannot be empty"):
            _validate_url("")

    def test_validate_url_invalid_scheme(self):
        """Test validation of URL with invalid scheme."""
        with pytest.raises(
            URLDownloadError, match="Only HTTP and HTTPS URLs are supported"
        ):
            _validate_url("ftp://example.com")

    def test_validate_url_malformed(self):
        """Test validation of malformed URL."""
        with pytest.raises(URLDownloadError, match="Invalid URL format"):
            _validate_url("not-a-url")


class TestFormatValidation:
    """Test output format validation."""

    def test_validate_format_valid(self):
        """Test validation of valid formats."""
        for fmt in ["markdown", "text", "html", "binary", "auto"]:
            assert _validate_format(fmt) == fmt

    def test_validate_format_invalid(self):
        """Test validation of invalid format."""
        with pytest.raises(ContentParsingError, match="Unsupported format"):
            _validate_format("invalid")


class TestContentTypeDetection:
    """Test content type detection functions."""

    def test_is_html_content(self):
        """Test HTML content detection."""
        assert _is_html_content("text/html")
        assert _is_html_content("application/xhtml+xml")
        assert not _is_html_content("text/plain")

    def test_is_binary_content(self):
        """Test binary content detection."""
        assert _is_binary_content("application/pdf")
        assert _is_binary_content("image/png")
        assert not _is_binary_content("text/plain")

    def test_is_markitdown_supported(self):
        """Test MarkItDown support detection."""
        assert _is_markitdown_supported("application/pdf")
        assert _is_markitdown_supported("application/vnd.ms-excel")
        assert not _is_markitdown_supported("image/png")

    def test_auto_detect_format(self):
        """Test automatic format detection."""
        assert _auto_detect_format("text/html") == "markdown"
        assert _auto_detect_format("application/pdf") == "markdown"
        assert _auto_detect_format("image/png") == "binary"
        assert _auto_detect_format("text/plain") == "text"


class TestUtilityFunctions:
    """Test utility functions."""

    def test_get_file_extension_from_url(self):
        """Test file extension extraction from URL."""
        ext = _get_file_extension("https://example.com/file.pdf", "application/pdf")
        assert ext == ".pdf"

    def test_get_file_extension_from_content_type(self):
        """Test file extension extraction from content type."""
        ext = _get_file_extension("https://example.com/file", "application/pdf")
        assert ext == ".pdf"

    def test_clean_text(self):
        """Test text cleaning."""
        text = "  Hello   World  \n\n  Test  "
        cleaned = _clean_text(text)
        assert "  " not in cleaned
        # Newlines survive cleaning — only runs of spaces/tabs collapse.
        assert cleaned.strip() == "Hello World \n\n Test"


class TestCleanText:
    """Test text cleaning functionality."""

    def test_clean_text_empty(self):
        """Test cleaning empty text."""
        assert _clean_text("") == ""

    def test_clean_text_whitespace(self):
        """Test cleaning whitespace."""
        text = "  Hello   World  "
        cleaned = _clean_text(text)
        assert cleaned == "Hello World"

    def test_clean_text_control_characters(self):
        """Test removal of control characters."""
        text = "Hello\x00\x01World"
        cleaned = _clean_text(text)
        assert "\x00" not in cleaned
        assert "\x01" not in cleaned


class TestHeaderGeneration:
    """Test HTTP header generation functions."""

    def test_get_default_headers(self):
        """Test default headers generation."""
        headers = _get_default_headers()
        assert "User-Agent" in headers
        assert "Accept" in headers
        assert "Accept-Language" in headers
        assert "DNT" in headers


class TestFilenameExtraction:
    """Test filename extraction from responses."""

    def test_extract_filename_from_content_disposition(self):
        """Test filename extraction from Content-Disposition header."""
        mock_response = Mock()
        mock_response.headers = {
            "content-disposition": 'attachment; filename="document.pdf"'
        }
        filename = _extract_filename_from_response(mock_response, "https://example.com")
        assert filename == "document.pdf"

    def test_extract_filename_from_url(self):
        """Test filename extraction from URL path."""
        mock_response = Mock()
        mock_response.headers = {}
        filename = _extract_filename_from_response(
            mock_response, "https://example.com/path/file.pdf"
        )
        assert filename == "file.pdf"

    def test_extract_filename_no_match(self):
        """Test filename extraction when no filename available."""
        mock_response = Mock()
        mock_response.headers = {}
        filename = _extract_filename_from_response(
            mock_response, "https://example.com/"
        )
        assert filename is None


class TestFetchFile:
    """Test file fetching with retry logic."""

    @patch("aria.tools.search._download_internals.httpx.Client")
    def test_fetch_file_success(self, mock_client_class):
        """Test successful file fetch."""
        _streaming_client(
            mock_client_class,
            body=b"Test content",
            headers={"content-type": "text/plain"},
        )

        content, content_type, filename = _fetch_file("https://example.com/test.txt")
        assert content == b"Test content"
        assert content_type == "text/plain"

    @patch("aria.tools.search._download_internals.httpx.Client")
    def test_fetch_file_size_limit_exceeded(self, mock_client_class):
        """Test file fetch with size limit exceeded."""
        _streaming_client(
            mock_client_class,
            body=b"x" * 2000,
            headers={
                "content-type": "text/plain",
                "content-length": "999999999",
            },
        )

        with pytest.raises(URLDownloadError, match="exceeds maximum"):
            _fetch_file("https://example.com", max_size=1000)

    @patch("aria.tools.search._download_internals.httpx.Client")
    @patch("aria.tools.search._download_internals.time.sleep")
    def test_fetch_file_retry_on_timeout(self, mock_sleep, mock_client_class):
        """Test retry logic on timeout."""
        mock_client = MagicMock()
        mock_client.stream.side_effect = httpx.TimeoutException("Timeout")
        mock_client.__enter__.return_value = mock_client
        mock_client.__exit__.return_value = False
        mock_client_class.return_value = mock_client

        with pytest.raises(URLDownloadError, match="Failed to fetch"):
            _fetch_file("https://example.com")

        # Should have retried
        assert mock_client.stream.call_count > 1

    @patch("aria.tools.search._download_internals.httpx.Client")
    def test_fetch_file_html_size_check(self, mock_client_class):
        """Test HTML content size checking."""
        large_html = "x" * 200_000_000  # Very large HTML
        _streaming_client(
            mock_client_class,
            body=large_html.encode("utf-8"),
            headers={"content-type": "text/html"},
        )

        with pytest.raises(URLDownloadError, match="exceeds maximum"):
            _fetch_file("https://example.com", max_size=1000)

    @patch("aria.tools.search._download_internals.httpx.Client")
    def test_fetch_file_binary_size_check(self, mock_client_class):
        """Test binary content size checking."""
        large_content = b"x" * 200_000_000
        _streaming_client(
            mock_client_class,
            body=large_content,
            headers={"content-type": "application/pdf"},
        )

        with pytest.raises(URLDownloadError, match="exceeds maximum"):
            _fetch_file("https://example.com", max_size=1000)

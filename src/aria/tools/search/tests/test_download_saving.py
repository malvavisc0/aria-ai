"""Tests for the download content-saving strategies."""

import os
import tempfile
from pathlib import Path
from unittest.mock import patch

from aria.tools.search._download_internals import (
    _resolve_download_target,
    _save_bytes_fallback,
    _save_content_to_file,
    _save_html_to_markdown,
    _save_plain_binary,
    _save_text,
)


class TestSaveContentToFile:
    """Test content saving functionality."""

    def test_save_text_content(self):
        """Test saving text content."""
        content = "Test content"
        file_path, metadata = _save_content_to_file(
            content,
            "https://example.com/test.txt",
            "text/plain",
            "text",
            download_path=None,
        )
        assert os.path.exists(file_path)
        assert metadata["format"] == "text"
        assert metadata["url"] == "https://example.com/test.txt"

    def test_save_html_content(self):
        """Test saving HTML content."""
        content = "<html><body>Test</body></html>"
        file_path, metadata = _save_content_to_file(
            content,
            "https://example.com/test.html",
            "text/html",
            "html",
            download_path=None,
        )
        assert os.path.exists(file_path)
        assert metadata["format"] == "html"

    def test_save_binary_content(self):
        """Test saving binary content."""
        content = b"\x89PNG\r\n\x1a\n"
        file_path, metadata = _save_content_to_file(
            content,
            "https://example.com/test.png",
            "image/png",
            "binary",
            download_path=None,
        )
        assert os.path.exists(file_path)
        assert metadata["format"] == "binary"

    def test_save_with_custom_path(self):
        """Test saving with custom download path."""
        with tempfile.TemporaryDirectory() as temp_dir:
            custom_path = os.path.join(temp_dir, "custom.txt")
            content = "Test"
            file_path, metadata = _save_content_to_file(
                content,
                "https://example.com/test.txt",
                "text/plain",
                "text",
                download_path=custom_path,
            )
            assert os.path.exists(file_path)
            assert "custom" in file_path

    @patch("aria.tools.search._download_internals._markitdown")
    def test_save_markitdown_supported_binary(self, mock_markitdown):
        """Test saving MarkItDown-supported binary content."""
        # Mock the markitdown conversion to avoid PDF parsing errors
        mock_markitdown.return_value = "Parsed PDF content"

        content = b"%PDF-1.4 test"
        file_path, metadata = _save_content_to_file(
            content,
            "https://example.com/test.pdf",
            "application/pdf",
            "auto",
            download_path=None,
        )
        assert os.path.exists(file_path)
        # Should create original file
        assert metadata["format"] == "binary"
        assert metadata["parsed"] is True


class TestSaveStrategies:
    """Direct tests for the extracted save strategy helpers."""

    def test_resolve_download_target_uses_original_filename(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            download_dir, base, ext = _resolve_download_target(
                temp_dir, "report.pdf", "https://example.com/x", "application/pdf"
            )
            assert download_dir == Path(temp_dir)
            assert base == "report"
            assert ext == ".pdf"

    def test_resolve_download_target_file_path(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            custom = os.path.join(temp_dir, "out.bin")
            download_dir, base, ext = _resolve_download_target(
                custom, None, "https://example.com/x", "application/octet-stream"
            )
            assert base == "out"
            assert ext == ".bin"

    def test_save_plain_binary_writes_bytes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path, metadata = _save_plain_binary(
                b"\x00\x01",
                "application/octet-stream",
                "https://example.com/x",
                ".bin",
                "data",
                Path(temp_dir),
                None,
            )
            assert os.path.exists(file_path)
            assert metadata["format"] == "binary"
            assert metadata["parsed"] is False

    def test_save_bytes_fallback_writes_bytes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path, metadata = _save_bytes_fallback(
                b"\x00\x01",
                "application/octet-stream",
                "https://example.com/x",
                ".bin",
                "data",
                Path(temp_dir),
                None,
            )
            assert os.path.exists(file_path)
            assert metadata["format"] == "binary"

    def test_save_text_text_mode(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path, metadata = _save_text(
                "hello",
                "text/plain",
                "https://example.com/x.txt",
                "text",
                ".txt",
                "content",
                Path(temp_dir),
                None,
            )
            assert metadata["format"] == "text"
            assert Path(file_path).read_text() == "hello"

    @patch("aria.tools.search._download_internals._markitdown")
    def test_save_html_to_markdown_parsed(self, mock_markitdown):
        mock_markitdown.return_value = "# Title"
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path, metadata = _save_html_to_markdown(
                "<html></html>",
                "text/html",
                "https://example.com/x.html",
                ".html",
                "page",
                Path(temp_dir),
                None,
            )
            assert metadata["format"] == "html"
            assert metadata["parsed"] is True
            assert metadata["parsed_file_path"].endswith("page.md")

    @patch("aria.tools.search._download_internals._markitdown")
    def test_save_html_to_markdown_parse_failure(self, mock_markitdown):
        mock_markitdown.side_effect = RuntimeError("boom")
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path, metadata = _save_html_to_markdown(
                "<html></html>",
                "text/html",
                "https://example.com/x.html",
                ".html",
                "page",
                Path(temp_dir),
                None,
            )
            assert metadata["parsed"] is False
            assert metadata["parse_error"] == "boom"

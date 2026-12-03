"""Tests for attachment ingestion: validation, copying, and image encoding."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

import aria.core.attachments as attachments
from aria.core.attachments import (
    _MAX_ATTACHMENT_BYTES,
    _resize_image_for_vision,
    is_image,
    mime_for,
    process_attachments,
)


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the Workspace root at a temp dir so uploads stay hermetic."""
    monkeypatch.setattr(attachments.Workspace, "path", tmp_path)
    return tmp_path


def _png_bytes(size: tuple[int, int], mode: str = "RGB") -> bytes:
    img = Image.new(mode, size, color=(255, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestProcessAttachments:
    """``process_attachments`` — copy + encode with validation."""

    def test_copies_file_into_uploads(self, workspace: Path, tmp_path: Path) -> None:
        src = tmp_path / "notes.md"
        src.write_text("hello", encoding="utf-8")

        processed, images = process_attachments([str(src)], "thread-1")

        assert len(processed) == 1
        assert (workspace / "uploads" / Path(processed[0]).name).is_file()
        assert images == []

    def test_missing_file_is_skipped(self, workspace: Path) -> None:
        processed, images = process_attachments(["/no/such/file.md"], "t")

        assert processed == []
        assert images == []

    def test_oversized_file_is_skipped(
        self, workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        src = tmp_path / "big.md"
        src.write_text("x" * 10_000, encoding="utf-8")
        monkeypatch.setattr(attachments, "_MAX_ATTACHMENT_BYTES", 100)

        processed, _ = process_attachments([str(src)], "t")

        assert processed == []
        assert 100 < _MAX_ATTACHMENT_BYTES  # guard against editing the wrong cap

    def test_image_is_encoded_for_vision(self, workspace: Path, tmp_path: Path) -> None:
        src = tmp_path / "photo.png"
        src.write_bytes(_png_bytes((32, 32)))

        processed, images = process_attachments([str(src)], "t")

        assert len(processed) == 1
        assert len(images) == 1
        assert images[0].mime_type == "image/png"
        assert images[0].name == "photo.png"
        assert images[0].base64  # non-empty payload


class TestResizeImageForVision:
    """``_resize_image_for_vision`` — long-side cap and format fidelity."""

    def test_small_image_returned_unchanged(self) -> None:
        data = _png_bytes((64, 64))

        assert _resize_image_for_vision(data) == data

    def test_large_image_is_downscaled(self) -> None:
        data = _png_bytes((2048, 1024))

        resized = _resize_image_for_vision(data)

        img = Image.open(io.BytesIO(resized))
        assert max(img.size) <= 1024

    def test_resized_png_stays_png(self) -> None:
        """Regression: Pillow drops ``format`` on resize; the original
        format must be captured before resizing so PNG bytes don't become
        a JPEG stream behind a ``image/png`` MIME label."""
        data = _png_bytes((2048, 2048))

        resized = _resize_image_for_vision(data)

        img = Image.open(io.BytesIO(resized))
        assert img.format == "PNG"

    def test_resized_rgba_png_does_not_crash(self) -> None:
        """Regression: RGBA PNGs previously failed JPEG encoding."""
        data = _png_bytes((2048, 2048), mode="RGBA")

        resized = _resize_image_for_vision(data)

        assert Image.open(io.BytesIO(resized)).size == (1024, 1024)

    def test_undecodable_bytes_pass_through(self) -> None:
        garbage = b"not an image at all"

        assert _resize_image_for_vision(garbage) == garbage


class TestHelpers:
    """``is_image`` / ``mime_for`` — extension-driven dispatch."""

    def test_is_image_accepts_known_extensions(self) -> None:
        assert is_image("a.png")
        assert is_image(Path("b.JPG"))
        assert not is_image("c.md")

    def test_mime_for_known_and_unknown(self) -> None:
        assert mime_for("a.png") == "image/png"
        assert mime_for("b.xyz") == "image/xyz"

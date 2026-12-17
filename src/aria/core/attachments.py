"""Attachment ingestion for CLI/TUI turns.

Copies user files into ``<workspace>/uploads`` and prepares image data for
the vision API. No UI objects are involved.
"""

from __future__ import annotations

import base64
import io
import shutil
import uuid
from collections.abc import Sequence
from pathlib import Path

from loguru import logger
from PIL import Image

from aria.config.folders import Workspace
from aria.core.events import ImageInput
from aria.tools.documents.functions import IMAGE_EXTENSIONS as _OCR_IMAGE_EXTENSIONS

_MAX_VISION_DIMENSION = 1024
# One attachment is listed in the prompt and read by file tools; anything
# past this is almost certainly a mistaken directory-sized file.
_MAX_ATTACHMENT_BYTES = 50 * 1024 * 1024
_IMAGE_MIME_BY_EXT = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
}
_IMAGE_EXTENSIONS = _OCR_IMAGE_EXTENSIONS | {".gif"}


def is_image(path: str | Path) -> bool:
    """Return True when *path* has a supported image extension."""
    return Path(path).suffix.lower() in _IMAGE_EXTENSIONS


def mime_for(path: str | Path) -> str:
    """Return a best-effort MIME type for an attachment."""
    ext = Path(path).suffix.lower()
    return _IMAGE_MIME_BY_EXT.get(ext, f"image/{ext.lstrip('.')}" if ext else "")


def _resize_image_for_vision(
    image_bytes: bytes, max_dim: int = _MAX_VISION_DIMENSION
) -> bytes:
    """Resize an image to *max_dim* on its longest side, if necessary."""
    try:
        img = Image.open(io.BytesIO(image_bytes))
    except Exception:
        # Undecodable image: keep the original bytes so the model or a file
        # tool can still look at it; the vision path simply degrades.
        logger.opt(exception=True).debug("Could not decode attachment as an image")
        return image_bytes

    # Pillow drops ``format`` on resized copies, so capture it up front to
    # keep the encoded bytes consistent with the original file's MIME type.
    fmt = (img.format or "JPEG").upper()

    w, h = img.size
    if w <= max_dim and h <= max_dim:
        return image_bytes

    ratio = min(max_dim / w, max_dim / h)
    new_size = (int(w * ratio), int(h * ratio))
    img = img.resize(new_size, Image.Resampling.LANCZOS)
    logger.debug(
        f"Resized image from {w}×{h} to {new_size[0]}×{new_size[1]} "
        f"for vision API (max {max_dim}px)"
    )

    buf = io.BytesIO()
    if fmt == "JPEG":
        # JPEG cannot carry an alpha channel or a palette.
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        img.save(buf, format="JPEG", quality=85)
    else:
        img.save(buf, format=fmt)
    return buf.getvalue()


def process_attachments(
    paths: Sequence[str],
    thread_id: str,
) -> tuple[list[str], list[ImageInput]]:
    """Copy attachments into the workspace and encode images for vision.

    Returns ``(processed_paths, images)``. Missing and oversized files are
    logged and skipped; a failed copy falls back to the original path.
    """
    uploads = Workspace.path / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)
    safe_thread = Path(thread_id).name or "thread"

    processed: list[str] = []
    images: list[ImageInput] = []
    for raw in paths:
        src = Path(raw).expanduser()
        if not src.is_file():
            logger.warning(f"Attachment not found: {src}")
            continue
        try:
            size = src.stat().st_size
        except OSError:
            logger.warning(f"Attachment not readable: {src}")
            continue
        if size > _MAX_ATTACHMENT_BYTES:
            logger.warning(
                f"Attachment too large ({size} bytes, cap "
                f"{_MAX_ATTACHMENT_BYTES}): {src}"
            )
            continue

        dest = uploads / f"{safe_thread}_{uuid.uuid4().hex}_{src.name}"
        try:
            shutil.copy2(src, dest)
            final_path = str(dest)
        except OSError:
            logger.warning(f"Failed to copy attachment {src} to {dest}")
            final_path = str(src)
        processed.append(final_path)

        if is_image(src):
            try:
                data = _resize_image_for_vision(src.read_bytes())
                images.append(
                    ImageInput(
                        mime_type=mime_for(src),
                        base64=base64.b64encode(data).decode("utf-8"),
                        name=src.name,
                    )
                )
            except OSError as exc:
                logger.warning(f"Failed to read image {src}: {exc}")

    return processed, images

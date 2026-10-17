"""Attachment handling for the Aria web UI.

Extracts uploaded file paths and base64-encoded image data from
Chainlit message elements, resizing oversized images for the vision
API.
"""

from __future__ import annotations

import base64
import io
import shutil
import uuid
from pathlib import Path

import chainlit as cl
from loguru import logger
from PIL import Image

from aria.config.folders import Workspace as WorkspaceConfig
from aria.tools.documents.functions import IMAGE_EXTENSIONS as _OCR_IMAGE_EXTENSIONS

# Maximum dimension (width or height) for images sent to the vision API.
# Larger images are resized to prevent processor failures in vLLM
# (e.g. Qwen3VLProcessor crashing on 3840×2160 images).
_MAX_VISION_DIMENSION = 1024

# Image MIME types for detection
_IMAGE_MIME_TYPES = {
    "image/png",
    "image/jpeg",
    "image/webp",
    "image/gif",
    "image/bmp",
    "image/tiff",
}

#: Vision accepts every OCR-able image plus gif (caption-only — gif has
#: no OCR path). Derived from the documents tool's set so the two
#: definitions cannot drift.
_IMAGE_EXTENSIONS = _OCR_IMAGE_EXTENSIONS | {".gif"}

# Extension → MIME mapping for image uploads.  Required because naive
# ``image/{ext}`` synthesis produces unregistered types such as
# ``image/jpg`` and ``image/tif`` which some vision endpoints reject.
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


def _mime_for_image(mime: str, ext: str) -> str:
    """Resolve a MIME type for an image element.

    Prefers the element's declared MIME, then a known extension mapping,
    then falls back to ``image/{ext}`` only for extensions we don't map.
    """
    if mime:
        return mime
    return _IMAGE_MIME_BY_EXT.get(ext, f"image/{ext.lstrip('.')}")


class _ElementInfo:
    """Normalised view of a Chainlit file element.

    Centralises the mime/extension/image-detection logic shared by
    :func:`extract_image_data` and :func:`extract_file_paths` so the two
    don't drift apart.
    """

    __slots__ = ("path", "mime", "name", "ext")

    def __init__(self, element) -> None:
        self.path = str(getattr(element, "path", None) or "")
        self.mime = getattr(element, "mime", "") or ""
        name = getattr(element, "name", "") or ""
        self.name = name
        self.ext = Path(name).suffix.lower() if name else Path(self.path).suffix.lower()

    @property
    def is_image(self) -> bool:
        return (self.mime in _IMAGE_MIME_TYPES) or (self.ext in _IMAGE_EXTENSIONS)


def _resize_image_for_vision(
    image_bytes: bytes, max_dim: int = _MAX_VISION_DIMENSION
) -> bytes:
    """Resize an image if it exceeds *max_dim* on either side.

    Maintains the original aspect ratio.  Returns the (possibly resized)
    image bytes as JPEG.  If the image is already within bounds the
    original bytes are returned unchanged.

    Args:
        image_bytes: Raw image file bytes.
        max_dim: Maximum allowed width or height in pixels.

    Returns:
        Image bytes, resized if necessary.
    """
    try:
        img = Image.open(io.BytesIO(image_bytes))
    except Exception:
        # Cannot open — return original bytes and let the API decide.
        return image_bytes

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
    # Preserve original format; fall back to JPEG.
    fmt = img.format or "JPEG"
    if fmt.upper() == "JPEG":
        img.save(buf, format=fmt, quality=85)
    else:
        img.save(buf, format=fmt)
    return buf.getvalue()


def extract_image_data(message: cl.Message) -> list[dict]:
    """Extract base64-encoded image data from uploaded file elements.

    Images larger than ``_MAX_VISION_DIMENSION`` on either side are
    resized before encoding to prevent processor failures in the vision
    model (e.g. Qwen3VLProcessor crashing on 3840×2160 images).

    Returns a list of dicts with keys:
        - mime_type: str (e.g. "image/jpeg")
        - base64: str (base64-encoded image data)
        - name: str (original filename)
    """
    if not message.elements:
        return []

    images = []
    for element in message.elements:
        info = _ElementInfo(element)
        if not info.path or not info.is_image:
            continue

        try:
            with open(info.path, "rb") as f:
                raw = f.read()
            raw = _resize_image_for_vision(raw)
            data = base64.b64encode(raw).decode("utf-8")
            images.append(
                {
                    "mime_type": _mime_for_image(info.mime, info.ext),
                    "base64": data,
                    "name": info.name,
                }
            )
        except OSError as e:
            logger.warning(f"Failed to read image {info.path}: {e}")

    return images


def extract_file_paths(message: cl.Message) -> list[str]:
    """Extract file paths from uploaded file elements in a message.

    Images are included: the vision caption (extract_image_data) is a
    summary, and the path lets the agent OCR the image on demand via
    ``ax documents extract``.
    """
    if not message.elements:
        return []

    uploads = WorkspaceConfig.path / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)

    paths = []
    for element in message.elements:
        info = _ElementInfo(element)
        if not info.path:
            continue

        src = Path(info.path)
        dest_name = info.name or src.name
        thread_id = getattr(message, "thread_id", None) or "thread"
        safe_thread = Path(thread_id).name
        dest = uploads / f"{safe_thread}_{uuid.uuid4().hex}_{Path(dest_name).name}"

        try:
            shutil.copy2(info.path, dest)
            paths.append(str(dest))
        except OSError:
            logger.warning(f"Failed to copy uploaded file {info.path} to {dest}")
            paths.append(info.path)
    return paths

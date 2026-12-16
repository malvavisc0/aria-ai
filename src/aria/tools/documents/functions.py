"""`ax documents` family — on-demand document → markdown conversion.

Routing:
    already-text (.txt/.md/.json/...)  → refuse, point to read_file
    office (.docx/.xlsx/...) + html    → MarkItDown, always
    pdf                               → Granite-Docling (isolated venv)
                                        when available, else MarkItDown
    image (.png/.jpg/...)             → Granite-Docling OCR (`extract`)

Output is persisted to ~/.aria/workspace/uploads/<stem>.md and the agent
reads it via `read_file` in chunks — never returned inline.
"""

import asyncio
import uuid
from pathlib import Path
from typing import Any

from loguru import logger

from aria.config.folders import Workspace
from aria.config.pdf import Pdf
from aria.tools import Reason, tool_response
from aria.tools.decorators import log_tool_call

from ._internals import resolve_doc_path

_TOOL = "documents"

TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".rst",
    ".json",
    ".csv",
    ".xml",
    ".yaml",
    ".yml",
    ".toml",
    ".log",
    ".ini",
    ".cfg",
    ".py",
    ".js",
    ".ts",
    ".sh",
}
OFFICE_EXTENSIONS = {".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx"}
_HTML_EXTENSIONS = {".html", ".htm"}
_PDF_EXTENSIONS = {".pdf"}
# Docling's IMAGE format: jpg, jpeg, png, tif, tiff, bmp, webp (no gif).
# Public: the web layer derives its image-detection set from this so the
# two never drift.
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def _ok(reason: str, data: dict[str, Any]) -> str:
    return tool_response(tool=_TOOL, reason=reason, data=data)


def _err(
    reason: str,
    code: str,
    message: str,
    recoverable: bool = True,
    how_to_fix: str | None = None,
) -> str:
    err: dict[str, Any] = {"code": code, "message": message, "recoverable": recoverable}
    if how_to_fix:
        err["how_to_fix"] = how_to_fix
    return tool_response(tool=_TOOL, reason=reason, data={"error": err})


def _output_dir() -> Path:
    d = Workspace.path / "uploads"
    d.mkdir(parents=True, exist_ok=True)
    return d


# Destinations being written right now. The exists()-check in
# _unique_path cannot see a same-process concurrent conversion of the
# same stem (both check before either writes), so in-flight paths are
# also diverted to unique names.
_inflight: set[Path] = set()


def _unique_path(stem: str) -> Path:
    dest = _output_dir() / f"{stem}.md"
    if dest.exists() or dest in _inflight:
        dest = _output_dir() / f"{stem}_{uuid.uuid4().hex[:8]}.md"
    return dest


def _convert_markitdown(fp: Path, reason: str, *, note: str | None = None) -> str:
    """In-process MarkItDown conversion → persisted .md; returns _ok/_err.

    An empty result is an error, not a success: MarkItDown has no OCR, so
    a scanned PDF yields zero chars — reporting success would send the
    model off reading an empty file.
    """
    try:
        from markitdown import MarkItDown

        md = MarkItDown().convert(str(fp)).text_content or ""
        if not md.strip():
            detail = "markitdown extracted no text"
            if note:
                detail = f"{detail} ({note})"
            return _err(
                reason,
                "empty_conversion",
                f"{fp.name}: {detail}. The document is likely a scanned/image "
                "PDF or empty.",
                how_to_fix=(
                    "Scanned PDFs need the Docling VLM: retry ax documents "
                    "convert with backend='granite-docling'; if docling is "
                    "unavailable, tell the user the PDF appears to be a scan."
                ),
            )
        dest = _unique_path(fp.stem)
        _inflight.add(dest)
        try:
            dest.write_text(md, encoding="utf-8")
        finally:
            _inflight.discard(dest)
        lines = len(md.splitlines())
        meta: dict[str, Any] = {
            "lines": lines,
            "chars": len(md),
            "backend_used": "markitdown",
        }
        if note:
            meta["note"] = note
        return _ok(reason, {"file_path": str(dest), "metadata": meta})
    except Exception as exc:
        return _err(reason, "markitdown_failed", str(exc))


def _worker_shim() -> Path:
    from aria.config.folders import Bin

    return Bin.path / "docling"


# The 258M VLM plus the CUDA context needs roughly 2-3 GB free; below this
# threshold a cuda launch is a guaranteed CUDA OOM (typically because vLLM
# is already holding the card).
_DOCLING_MIN_FREE_VRAM_MB = 2500


def _docling_device() -> str:
    """Resolve the docling device (auto → cuda|cpu).

    ``auto`` picks cuda when a GPU exists, but falls back to cpu when the
    GPU has too little free memory left (e.g. vLLM is serving the chat
    model on the same card) instead of crashing with a CUDA OOM.
    """
    device = Pdf.vlm_device
    if device == "auto":
        from aria.scripts.docling import detect_device

        device = detect_device()
    if device == "cuda":
        from aria.helpers.nvidia import get_free_vram_per_gpu

        free = get_free_vram_per_gpu()
        if free and max(free) < _DOCLING_MIN_FREE_VRAM_MB:
            logger.info(
                f"Docling: only {max(free)} MiB VRAM free "
                f"(< {_DOCLING_MIN_FREE_VRAM_MB}); using cpu"
            )
            return "cpu"
    return device


def _warn_if_model_uncached() -> None:
    """Warn when the model isn't cached — the conversion may trigger a
    multi-hundred-MB download inside the subprocess timeout."""
    if not Pdf.is_model_cached():
        logger.warning(
            "aria.tools.documents: Docling model is not cached; "
            "conversion may download it. Run: uv run aria documents download"
        )


def _convert_docling(
    paths: Path | list[Path],
    reason: str,
    *,
    explicit: bool,
    max_pages: int | None = None,
) -> str:
    """Granite-Docling via isolated subprocess. See _subprocess.convert.

    Accepts one path or a batch (one worker invocation, one model load).
    With ``explicit=False`` (auto backend), failures fall back to
    MarkItDown; ``explicit=True`` hard-fails.
    """
    from aria.tools.documents._subprocess import convert as vlm_convert

    batch = [paths] if isinstance(paths, Path) else list(paths)
    shim = _worker_shim()
    if not shim.exists():
        if explicit:
            return _err(
                reason,
                "worker_not_installed",
                "ARIA_PDF_BACKEND=granite-docling but docling worker not "
                "installed (run: uv run aria documents install)",
                how_to_fix="Run: uv run aria documents install",
            )
        logger.info(
            "aria.tools.documents: docling worker not installed; falling back to "
            "markitdown. Install with: uv run aria documents install"
        )
        return _convert_markitdown(batch[0], reason)
    _warn_if_model_uncached()
    dest = _unique_path(batch[0].stem)
    _inflight.add(dest)
    first_error = ""
    device = _docling_device()
    try:
        pages = max_pages if max_pages is not None else Pdf.vlm_max_pages
        res = vlm_convert(
            batch,
            output_path=dest,
            model_id=Pdf.vlm_model_id,
            device=device,
            max_pages=pages,
            timeout=Pdf.vlm_timeout_seconds,
        )
        if not res.get("ok") and device != "cpu" and not explicit:
            # GPU OOM / CUDA error (often vLLM holds the card): one retry on
            # CPU is slow (tens of seconds per page) but reads the scan.
            first_error = str(res.get("error", "unknown"))
            logger.info(
                f"VLM conversion failed on {device} ({first_error}); retrying on cpu"
            )
            res = vlm_convert(
                batch,
                output_path=dest,
                model_id=Pdf.vlm_model_id,
                device="cpu",
                max_pages=pages,
                timeout=Pdf.vlm_timeout_seconds,
            )
    finally:
        _inflight.discard(dest)
    if not res.get("ok"):
        error = str(res.get("error", "unknown"))
        if first_error and first_error not in error:
            error = f"{device}: {first_error}; cpu: {error}"
        if not explicit:
            logger.info(f"VLM conversion failed ({error}); falling back to markitdown")
            return _convert_markitdown(
                batch[0],
                reason,
                note=(
                    f"granite-docling failed: {error}; max_pages not honored "
                    "by markitdown fallback"
                ),
            )
        return _err(reason, "vlm_failed", error)
    meta: dict[str, Any] = {
        "pages": res.get("pages"),
        "backend_used": "granite-docling",
        "device": res.get("device"),
        "duration_ms": res.get("duration_ms"),
        "model": res.get("model"),
    }
    if res.get("files"):
        meta["files"] = res["files"]
    return _ok(reason, {"file_path": str(dest), "metadata": meta})


def _status_data() -> dict[str, Any]:
    """Query worker state — runs in a thread from :func:`status`."""
    from aria.config.folders import Bin
    from aria.config.pdf import DoclingVenv
    from aria.scripts.docling import detect_device, is_installed

    installed = is_installed()
    device = Pdf.vlm_device
    if device == "auto":
        device = detect_device()
    model_path = str(Pdf.model_path) if Pdf.model_path else "(HuggingFace cache)"
    return {
        "installed": installed,
        "model_cached": Pdf.is_model_cached(),
        "model_path": model_path,
        "device": device,
        "venv": str(DoclingVenv.get_venv_path()),
        "shim": str(Bin.path / "docling"),
    }


@log_tool_call
async def convert(
    reason: Reason,
    action: str,
    file_name: str,
    backend: str | None = None,
    max_pages: int | None = None,
) -> str:
    """Convert a document to a persisted markdown file.

    Routing: already-text → refuse (use read_file); office/HTML →
    MarkItDown; PDF → Granite-Docling when available, else MarkItDown.
    ``backend`` only affects PDF routing.

    Args:
        reason: Why you are converting this document.
        action: Injected by the ax dispatcher ("convert").
        file_name: Absolute path to the document (same convention as read_file).
        backend: auto|granite-docling|markitdown. Defaults to ARIA_PDF_BACKEND.
        max_pages: Override ARIA_DOCLING_MAX_PAGES for this PDF.

    Returns:
        JSON with {file_path, metadata}. Content is persisted to disk —
        read it with read_file (offset/length/max_lines).
    """
    try:
        fp = resolve_doc_path(file_name)
    except Exception as exc:
        return _err(reason, "path_error", str(exc))

    ext = fp.suffix.lower()
    if ext in TEXT_EXTENSIONS:
        return _err(
            reason,
            "already_text",
            f"{fp.name} is already a text file; use read_file directly",
            how_to_fix="Call read_file with this path directly.",
        )
    if fp.stat().st_size > Pdf.max_file_mb * 1024 * 1024:
        return _err(reason, "too_large", f"exceeds {Pdf.max_file_mb} MB limit")
    if ext in OFFICE_EXTENSIONS or ext in _HTML_EXTENSIONS:
        return await asyncio.to_thread(_convert_markitdown, fp, reason)
    if ext in _PDF_EXTENSIONS:
        be = (backend or Pdf.backend).lower()
        if be not in ("auto", "granite-docling", "markitdown"):
            return _err(reason, "invalid_backend", f"unknown backend: {be}")
        if be == "markitdown":
            return await asyncio.to_thread(_convert_markitdown, fp, reason)
        try:
            return await asyncio.to_thread(
                _convert_docling,
                fp,
                reason,
                explicit=(be == "granite-docling"),
                max_pages=max_pages,
            )
        except Exception as exc:
            # Mirror the markitdown path: tool failures return a
            # structured error, never a raw traceback (§7).
            return _err(reason, "conversion_error", str(exc))
    return _err(reason, "unsupported", f"unsupported extension: {ext}")


@log_tool_call
async def extract(reason: Reason, action: str, file_name: str | list[str]) -> str:
    """Extract text from image(s) via OCR, persisted to a markdown file.

    Images (png/jpg/jpeg/webp/bmp/tif/tiff) are OCR'd by Granite-Docling.
    Pass a single path or a list — a batch is converted in one worker
    invocation (one model load) into one markdown file. PDFs and scanned
    documents use ``convert`` — same OCR engine. No MarkItDown fallback:
    it cannot OCR images, so a missing worker is a hard error.

    Args:
        reason: Why you are extracting text from this image.
        action: Injected by the ax dispatcher ("extract").
        file_name: Absolute path (or list of paths) to the image(s).

    Returns:
        JSON with {file_path, metadata}. Content is persisted to disk —
        read it with read_file (offset/length/max_lines).
    """
    names = [file_name] if isinstance(file_name, str) else list(file_name)
    if not names:
        return _err(reason, "missing_file", "file_name is required")
    batch: list[Path] = []
    for name in names:
        try:
            fp = resolve_doc_path(name)
        except Exception as exc:
            return _err(reason, "path_error", str(exc))
        ext = fp.suffix.lower()
        if ext not in IMAGE_EXTENSIONS:
            return _err(
                reason,
                "not_an_image",
                f"unsupported image extension: {ext}",
                how_to_fix=(
                    f"extract OCRs {', '.join(sorted(IMAGE_EXTENSIONS))}. "
                    ".gif has no OCR path — use the vision summary. "
                    "For PDF/office/HTML use convert."
                ),
            )
        if fp.stat().st_size > Pdf.max_file_mb * 1024 * 1024:
            return _err(
                reason, "too_large", f"{fp.name} exceeds {Pdf.max_file_mb} MB limit"
            )
        batch.append(fp)
    try:
        return await asyncio.to_thread(_convert_docling, batch, reason, explicit=True)
    except Exception as exc:
        return _err(reason, "conversion_error", str(exc))


@log_tool_call
async def status(reason: Reason, action: str) -> str:
    """Report the Granite-Docling worker state.

    Args:
        reason: Required. Brief explanation of why you need the status.
        action: Must be ``"status"``.

    Returns:
        JSON with ``installed`` (bool, cheap FS check), ``model_cached``
        (bool, FS snapshot check — no torch load), ``device`` (resolved
        auto→cuda|cpu), and venv + shim paths.
    """
    data = await asyncio.to_thread(_status_data)
    return _ok(reason, data)

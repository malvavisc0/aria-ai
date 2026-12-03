"""Turn answer text into local artifacts and fetched citations.

This is the UI-agnostic rendering layer. It returns
:class:`aria.core.events.Artifact` records; frontends decide how to show them.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlsplit

from loguru import logger

from aria.config.folders import Workspace
from aria.core.citations import fetch_citations, truncate_text
from aria.core.events import Artifact

_MAX_NAME = 80

BACKTICK_PATH_RE = re.compile(
    r"`((?:~/|/)[^`]+\."
    r"(?:md|txt|rst|py|js|ts|json|csv|html?|css|ya?ml|toml|xml|log|sh|tex"
    r"|sql|go|rs|c|cpp|java|rb"
    r"|png|jpe?g|gif|webp|svg|pdf|wav|mp3|mp4))`"
)
STANDALONE_PATH_RE = re.compile(
    r"^\s*(?:\w[\w\s]*:\s*)?((?:~/|/)\S+\."
    r"(?:md|txt|rst|py|js|ts|json|csv|html?|css|ya?ml|toml|xml|log|sh|tex"
    r"|sql|go|rs|c|cpp|java|rb"
    r"|png|jpe?g|gif|webp|svg|pdf|wav|mp3|mp4))\s*$",
    re.MULTILINE,
)
LINK_RE = re.compile(r"\[([^\]]*)\]\(([^)]+)\)")
BARE_URL_RE = re.compile(r"https?://[^\s<>\[\]\"'`]+")
FENCE_RE = re.compile(r"```[\s\S]*?```")

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg"}
_PDF_EXTS = {".pdf"}
_TEXT_EXTS = {
    ".md",
    ".txt",
    ".rst",
    ".py",
    ".js",
    ".ts",
    ".json",
    ".csv",
    ".yaml",
    ".yml",
    ".toml",
    ".xml",
    ".log",
    ".sh",
    ".css",
    ".html",
    ".htm",
    ".tex",
    ".sql",
    ".go",
    ".rs",
    ".c",
    ".cpp",
    ".java",
    ".rb",
}
_AUDIO_EXTS = {".wav", ".mp3", ".mp4"}
_MIME_BY_EXT = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".svg": "image/svg+xml",
    ".pdf": "application/pdf",
    ".md": "text/markdown",
    ".txt": "text/plain",
    ".json": "application/json",
    ".csv": "text/csv",
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".mp4": "video/mp4",
}
_LANG_BY_EXT = {
    ".py": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".json": "json",
    ".csv": "csv",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".xml": "xml",
    ".sh": "bash",
    ".css": "css",
    ".html": "html",
    ".htm": "html",
    ".tex": "latex",
    ".sql": "sql",
    ".go": "go",
    ".rs": "rust",
    ".c": "c",
    ".cpp": "cpp",
    ".java": "java",
    ".rb": "ruby",
}


class CitationRef(NamedTuple):
    """A URL cited in the answer."""

    name: str | None
    url: str


def _link_name(raw: str) -> str | None:
    name = " ".join(raw.split())
    if not name or name.startswith(("http://", "https://", "/")):
        return None
    return name[:_MAX_NAME]


def _fallback_name(url: str) -> str:
    parts = urlsplit(url)
    return Path(parts.path).name or parts.hostname or url


def _trim_bare_url(text: str, match: re.Match[str]) -> str:
    url = match.group(0).rstrip(".,;:!?")
    for marker in ("**", "__", "*"):
        if text[
            max(0, match.start() - len(marker)) : match.start()
        ] == marker and url.endswith(marker):
            url = url[: -len(marker)]
            break
    while url.endswith(")") and url.count(")") > url.count("("):
        url = url[:-1]
    return url


def extract_renderable_items(text: str) -> tuple[list[str], list[CitationRef]]:
    """Extract existing local paths and remote citation URLs from *text*."""
    raw_targets: list[CitationRef] = []

    for match in LINK_RE.finditer(text):
        raw_targets.append(CitationRef(_link_name(match.group(1)), match.group(2)))
    for match in BACKTICK_PATH_RE.finditer(text):
        raw_targets.append(CitationRef(None, match.group(1)))
    for match in STANDALONE_PATH_RE.finditer(text):
        raw_targets.append(CitationRef(None, match.group(1)))

    bare_text = FENCE_RE.sub(" ", text)
    for match in BARE_URL_RE.finditer(bare_text):
        raw_targets.append(CitationRef(None, _trim_bare_url(bare_text, match)))

    paths: list[str] = []
    refs: list[CitationRef] = []
    seen: set[str] = set()
    for ref in raw_targets:
        target = ref.url
        if target in seen:
            continue
        seen.add(target)
        if target.startswith(("http://", "https://")):
            refs.append(ref)
        else:
            expanded = str(Path(target).expanduser())
            if Path(expanded).is_file():
                paths.append(expanded)
    return paths, refs


_MODEL_SOURCES_RE = re.compile(r"\n+\*\*Sources?:\*\*[^\n]*$", re.IGNORECASE)


def strip_model_sources(text: str) -> str:
    """Remove a trailing model-generated ``**Sources:**`` line."""
    return _MODEL_SOURCES_RE.sub("", text).rstrip()


def sources_footer(names: list[str]) -> str:
    """Trailing ``**Sources:**`` line for the answer."""
    return "\n\n**Sources:** " + " · ".join(names) if names else ""


def language_for(path: str | Path) -> str:
    """Return a syntax-highlighting language hint for *path*."""
    return _LANG_BY_EXT.get(Path(path).suffix.lower(), "")


def _kind_for(ext: str) -> str:
    if ext in _IMAGE_EXTS:
        return "image"
    if ext in _PDF_EXTS:
        return "pdf"
    if ext in _AUDIO_EXTS:
        return "audio"
    if ext in _TEXT_EXTS:
        return "text"
    return "file"


def local_artifact(path: str) -> Artifact:
    """Build an :class:`Artifact` for an existing local file."""
    file_path = Path(path)
    ext = file_path.suffix.lower()
    try:
        size = file_path.stat().st_size
    except OSError:
        size = None
    return Artifact(
        kind=_kind_for(ext),
        name=file_path.name,
        path=str(file_path),
        mime=_MIME_BY_EXT.get(ext),
        size=size,
    )


def _safe_slug(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", name).strip("-")
    return slug[:60] or "citation"


def _local_artifacts(paths: Sequence[str]) -> list[Artifact]:
    """Build artifacts for local files (blocking stat calls; thread-friendly)."""
    return [local_artifact(path) for path in paths]


def _save_citation(
    name: str,
    url: str,
    content_type: str,
    text: str | None,
    body: bytes | None,
    source_url: str | None,
) -> Artifact:
    directory = Workspace.path / "citations"
    directory.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:8]
    if body is not None:
        suffix = ".pdf"
        data = body
    else:
        suffix = ".md"
        data = truncate_text(text or "").encode("utf-8")
    path = directory / f"{_safe_slug(name)}_{digest}{suffix}"
    try:
        path.write_bytes(data)
        size = len(data)
        local_path = str(path)
    except OSError:
        # Best-effort artifact: the answer text keeps the markdown link.
        logger.debug(f"Failed to write citation body for {url}", exc_info=True)
        local_path = None
        size = None
    # The persisted URL must identify the link in the answer, even after a redirect.
    return Artifact(
        kind="citation",
        name=name,
        path=local_path,
        url=source_url or url,
        mime=content_type,
        size=size,
    )


async def create_artifacts(
    paths: Sequence[str], refs: Sequence[CitationRef]
) -> tuple[list[Artifact], list[str]]:
    """Build local artifacts and fetch citations.

    Returns ``(artifacts, citation_names)``. Failed fetches are dropped; the
    answer's markdown link remains clickable.
    """
    # stat/mkdir/write are blocking file work: keep them off the event loop.
    artifacts = await asyncio.to_thread(_local_artifacts, list(paths))
    fetched = await fetch_citations(
        [(ref.name or _fallback_name(ref.url), ref.url) for ref in refs]
    )
    names: list[str] = []
    for citation in fetched:
        artifacts.append(
            await asyncio.to_thread(
                _save_citation,
                citation.name,
                citation.url,
                citation.content_type,
                citation.text,
                citation.body,
                citation.source_url,
            )
        )
        names.append(citation.name)
    return artifacts, names

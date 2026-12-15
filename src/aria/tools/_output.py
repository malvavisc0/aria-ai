"""Shared tool output persistence helpers.

Tools that produce large output write it to a file under ``BASE_DIR`` and
return the path, so the agent can read it in chunks via ``read_file``.

This module owns the file layout, naming convention, and retention cleanup
so individual tools don't reimplement the same pattern.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from aria.core.budget import scaled_chars, scaled_items
from aria.tools.constants import BASE_DIR

# Retention: files older than this are pruned on each write.
_RETENTION_DAYS = 7

# Upper bounds for a 64K-token served context window. Responses above
# PERSIST_THRESHOLD are persisted to a file and replaced by a preview.
# Small responses stay inline so callers keep the full data. Inline
# payloads must stay small for a local model: a few thousand chars, never
# tens of thousands. On a smaller served window these budgets shrink with
# it (see aria.core.budget); anything longer is read from the persisted
# file with read_file.
PERSIST_THRESHOLD = 4_000
PREVIEW_ITEMS = 10
PREVIEW_CHARS = 2_000
WIDE_PREVIEW_CHARS = 4_000


def write_tool_output(tool: str, suffix: str, content: str) -> str:
    """Write *content* to a timestamped file and return the path.

    Args:
        tool: Tool name (used as subdirectory under ``BASE_DIR``).
        suffix: Filename suffix (e.g. ``"stdout"``).
        content: Text to persist.

    Returns:
        Absolute path to the written file.
    """
    output_dir = BASE_DIR / f"{tool}_output"
    output_dir.mkdir(parents=True, exist_ok=True)

    digest = hashlib.sha1(
        f"{datetime.now().isoformat()}{len(content)}".encode("utf-8")
    ).hexdigest()[:8]
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    # Sanitize the suffix: it can originate in model-supplied tool names,
    # and path separators or traversal segments must not reach the path.
    safe_suffix = re.sub(r"[^\w.-]", "_", suffix)[:80] or "output"
    path = output_dir / f"{ts}_{safe_suffix}_{digest}.txt"
    path.write_text(content, encoding="utf-8")

    cleanup_old_files(output_dir)
    return str(path)


def cleanup_old_files(directory: Path, days: int = _RETENTION_DAYS) -> None:
    """Delete files in *directory* older than *days*.

    Runs inline after each write — cheap because the directory only
    contains files from a single tool and the stat call is fast.
    """
    cutoff = datetime.now() - timedelta(days=days)
    for file in directory.iterdir():
        if file.is_file():
            mtime = datetime.fromtimestamp(file.stat().st_mtime)
            if mtime < cutoff:
                file.unlink(missing_ok=True)


def _jsonl(items: Sequence[Any]) -> str:
    return "\n".join(json.dumps(item, ensure_ascii=False) for item in items)


def preview_items(
    items: Sequence[Any],
    *,
    max_chars: int | None = None,
    max_items: int | None = None,
) -> tuple[list[Any], bool]:
    """Return a bounded preview of *items* and whether it was shortened.

    Budgets default to the context-scaled ``PREVIEW_CHARS``/``PREVIEW_ITEMS``.
    The preview never exceeds *max_chars*: an item that alone is larger
    than the budget is not included (the preview may stay empty and the
    caller points at the persisted file instead).
    """
    if max_chars is None:
        max_chars = scaled_chars(PREVIEW_CHARS)
    if max_items is None:
        max_items = scaled_items(PREVIEW_ITEMS)
    preview: list[Any] = []
    used_chars = 0
    for item in items:
        size = len(json.dumps(item, ensure_ascii=False))
        if len(preview) >= max_items or used_chars + size > max_chars:
            break
        preview.append(item)
        used_chars += size
    return preview, len(preview) < len(items)


def persist_items(
    tool: str,
    suffix: str,
    items: Sequence[Any],
    *,
    preview_chars: int | None = None,
    preview_max_items: int | None = None,
    wide_preview: bool = False,
) -> tuple[list[Any], str | None, bool]:
    """Persist large item lists and return ``(preview, path, shortened)``.

    The full list is written as JSON Lines (one item per line), so the
    agent can navigate it with ``read_file(offset=..., length=...)``.
    Lists at or below the context-scaled ``PERSIST_THRESHOLD`` are returned
    unchanged. ``wide_preview`` raises the preview budget (still
    context-scaled) for callers whose items are individually meaningful,
    e.g. knowledge chunks.
    """
    content = _jsonl(items)
    if len(content) <= scaled_chars(PERSIST_THRESHOLD):
        return list(items), None, False
    path = write_tool_output(tool, suffix, content)
    base_preview = WIDE_PREVIEW_CHARS if wide_preview else PREVIEW_CHARS
    preview, shortened = preview_items(
        items,
        max_chars=preview_chars
        if preview_chars is not None
        else scaled_chars(base_preview),
        max_items=preview_max_items,
    )
    return preview, path, shortened


def persist_payload(tool: str, suffix: str, payload: Any) -> tuple[str | None, bool]:
    """Persist a large JSON payload and report whether it was written."""
    content = json.dumps(payload, ensure_ascii=False, indent=2)
    if len(content) <= scaled_chars(PERSIST_THRESHOLD):
        return None, False
    return write_tool_output(tool, suffix, content), True

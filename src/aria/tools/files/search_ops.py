"""Filename and content search, plus directory-tree views."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

from loguru import logger

from aria.tools import Reason
from aria.tools._output import persist_items, persist_payload
from aria.tools.decorators import tool_function
from aria.tools.files._internals import (
    _default_dir,
    _is_foreign_report,
    _secure_resolve_dir,
)
from aria.tools.files._responses import _err, _ok
from aria.tools.files.decorators import with_file_operation_error_handling
from aria.tools.files.exceptions import FileOperationError, FileSecurityError
from aria.tools.files.listing import (
    _build_directory_tree,
    _count_tree_items,
    _preview_tree,
)

MAX_CONTENT_FILE_SIZE = 1024 * 1024  # 1MB per content-search candidate
DEFAULT_MAX_RESULTS = 500


def _validate_file_pattern(file_pattern: str) -> None:
    """Reject glob patterns that could escape the search root.

    ``Path.glob``/``rglob`` happily match ``..`` components, so a pattern
    like ``../*.txt`` walks out of the requested directory.
    """
    if not file_pattern:
        return
    if file_pattern.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", file_pattern):
        raise FileSecurityError("file_pattern must be relative to the search path")
    if any(part == ".." for part in re.split(r"[\\/]+", file_pattern)):
        raise FileSecurityError("file_pattern must not contain '..' components")


def _iter_paths(
    resolved_path: Path, file_pattern: str, recursive: bool
) -> "Iterator[Path]":
    """Yield paths under ``resolved_path`` matching ``file_pattern``.

    With ``recursive=False`` the pattern is matched against direct
    children only: a pattern like ``**/*`` embeds recursion, so its
    ``**/`` prefix is stripped to honor the non-recursive request.

    Every candidate is checked against the research-report privacy rule:
    a search rooted above ``reports/`` must not return another user's
    files, even though the root itself passed validation.
    """
    _validate_file_pattern(file_pattern)
    if not recursive:
        pattern = file_pattern
        while pattern.startswith("**/"):
            pattern = pattern[len("**/") :]
        candidates: Iterator[Path] = resolved_path.glob(pattern)
    else:
        candidates = resolved_path.rglob(file_pattern)
    for candidate in candidates:
        if _is_foreign_report(candidate):
            continue
        yield candidate


def _search_names(
    resolved_path: Path,
    regex: re.Pattern[str],
    recursive: bool,
    max_results: int,
    file_pattern: str = "**/*",
) -> tuple[list[str], bool]:
    """Search file names matching ``regex`` under ``resolved_path``."""
    matches: list[str] = []
    for file_path in _iter_paths(resolved_path, file_pattern, recursive):
        if not (file_path.is_file() and regex.search(file_path.name)):
            continue
        try:
            matches.append(str(file_path.relative_to(resolved_path)))
        except ValueError:
            continue
        if len(matches) > max_results:
            break
    # One extra result decides between "exactly N, complete" and
    # "N and more exist".
    truncated = len(matches) > max_results
    return matches[:max_results], truncated


# A single match snippet is a window around the hit, not the whole line:
# one minified/generated line can be hundreds of kilobytes.
_MATCH_WINDOW_CHARS = 300
_CONTEXT_SNIPPET_CHARS = 200


def _window_snippet(line: str, match: re.Match[str]) -> str:
    """Return a bounded window of *line* around *match* with ellipses."""
    start = max(0, match.start() - _MATCH_WINDOW_CHARS)
    end = min(len(line), match.end() + _MATCH_WINDOW_CHARS)
    snippet = line[start:end]
    if start > 0:
        snippet = "…" + snippet
    if end < len(line):
        snippet = snippet + "…"
    return snippet


def _context_snippet(line: str) -> str:
    """Return a bounded context line."""
    text = line.rstrip("\n\r")
    if len(text) > _CONTEXT_SNIPPET_CHARS:
        return text[:_CONTEXT_SNIPPET_CHARS] + "…[truncated]"
    return text


def _match_line(
    lines: list[str],
    regex: re.Pattern[str],
    line_num: int,
    context_lines: int,
) -> dict[str, Any] | None:
    """Return a match dict for ``line_num`` if ``regex`` hits, else None."""
    line = lines[line_num]
    match = regex.search(line)
    if match is None:
        return None
    start = max(0, line_num - context_lines)
    end = min(len(lines), line_num + context_lines + 1)
    return {
        # 1-indexed like grep output for reading; edit_file is 0-indexed.
        "line_number": line_num + 1,
        "edit_offset": line_num,
        "line_content": _window_snippet(line.rstrip("\n\r"), match),
        "context_before": [_context_snippet(lines[i]) for i in range(start, line_num)],
        "context_after": [_context_snippet(lines[i]) for i in range(line_num + 1, end)],
    }


def _iter_candidate_files(
    resolved_path: Path,
    file_pattern: str,
    recursive: bool,
    skipped: list[int] | None = None,
) -> "Iterator[Path]":
    """Yield files under size limit matching ``file_pattern``.

    ``skipped`` (optional) receives the count of files too large to scan so
    the caller can report the omission instead of silently hiding it.
    """
    for file_path in _iter_paths(resolved_path, file_pattern, recursive):
        if not file_path.is_file():
            continue
        try:
            size = file_path.stat().st_size
        except OSError:
            continue
        if size > MAX_CONTENT_FILE_SIZE:
            logger.debug(
                f"Skipping {file_path}: size {size} exceeds "
                f"limit {MAX_CONTENT_FILE_SIZE}"
            )
            if skipped is not None:
                skipped[0] += 1
            continue
        yield file_path


def _read_lines(file_path: Path) -> list[str] | None:
    """Read every line; None on read error.

    Candidate files are capped at 1 MB, so buffering all lines is bounded.
    """
    try:
        with open(file_path, encoding="utf-8", errors="ignore") as f:
            return f.readlines()
    except (OSError, UnicodeDecodeError):
        return None


def _search_content(
    resolved_path: Path,
    file_pattern: str,
    regex: re.Pattern[str],
    recursive: bool,
    max_results: int,
    context_lines: int,
) -> tuple[list[dict[str, Any]], int, int, bool]:
    """Search file contents matching ``regex`` under ``resolved_path``."""
    matches: list[dict[str, Any]] = []
    files_searched = 0
    skipped_large = [0]
    for file_path in _iter_candidate_files(
        resolved_path, file_pattern, recursive, skipped_large
    ):
        files_searched += 1
        lines = _read_lines(file_path)
        if lines is None:
            continue
        rel_path = str(file_path.relative_to(resolved_path))
        for line_num in range(len(lines)):
            # Read one past the requested limit so we can report that more
            # exist; the extra match is dropped from the returned list.
            if len(matches) > max_results:
                break
            hit = _match_line(lines, regex, line_num, context_lines)
            if hit is not None:
                matches.append({"file": rel_path, **hit})
        if len(matches) > max_results:
            break

    truncated = len(matches) > max_results
    return matches[:max_results], files_searched, skipped_large[0], truncated


def _search_params(
    mode: str | None,
    file_pattern: str | None,
    recursive: bool | None,
    max_results: int | None,
    max_depth: int | None,
    context_lines: int | None,
    path: str | None,
) -> tuple[str, str, bool, int, int, int, str]:
    """Apply defaults to the search_files parameters."""
    return (
        mode or "name",
        file_pattern or "**/*",
        True if recursive is None else recursive,
        max(1, DEFAULT_MAX_RESULTS if max_results is None else max_results),
        max(0, 3 if max_depth is None else max_depth),
        max(0, 2 if context_lines is None else context_lines),
        _default_dir(path),
    )


@tool_function(
    "search_files",
    error_handler=with_file_operation_error_handling,
)
def search_files(
    reason: Reason,
    pattern: str = "",
    mode: Literal["name", "content", "tree"] | None = "name",
    file_pattern: str | None = "**/*",
    recursive: bool | None = True,
    max_results: int | None = 500,
    max_depth: int | None = 3,
    context_lines: int | None = 2,
    path: str | None = ".",
) -> str:
    """Find files by name, search contents, or show a folder tree.

    Large result sets are persisted as JSON Lines and returned as a
    bounded preview plus a ``results_file`` path the agent can navigate
    with ``read_file``.

    Args:
        reason: Required. Brief explanation of why you are searching.
        pattern: Regex on file names (``name``) or file contents
            (``content``). Empty in ``name`` mode lists every file.
            Ignored in ``tree`` mode.
        mode: ``"name"``, ``"content"``, or ``"tree"`` (default ``"name"``).
        file_pattern: Glob filter for files to consider in ``name`` and
            ``content`` modes (default ``**/*``).
        recursive: Search subdirectories (default true).
        max_results: Maximum matches returned (default 500).
        max_depth: Folder depth for ``tree`` mode (default 3).
        context_lines: Context lines around content matches (default 2).
        path: Absolute directory to search; ``"."`` means the workspace root.

    Returns:
        JSON with matches[] (name/content) or tree (tree mode), plus
        counts. When the full result set is large, ``*_file`` points to a
        JSONL/JSON artifact holding all of it.
    """
    (
        mode_value,
        file_pattern_value,
        recursive_value,
        max_results_value,
        max_depth_value,
        context_lines_value,
        path_value,
    ) = _search_params(
        mode, file_pattern, recursive, max_results, max_depth, context_lines, path
    )

    logger.info(
        f"Searching files: path={path_value}, pattern={pattern}, "
        f"mode={mode_value}, file_pattern={file_pattern_value}"
    )

    try:
        resolved_path = _secure_resolve_dir(path_value, check_exists=False)
        if not resolved_path.is_dir():
            return _err(
                tool="search_files",
                reason=reason,
                message=f"Search path is not a directory: {path_value}",
                path=path_value,
            )

        if mode_value == "tree":
            tree = _build_directory_tree(resolved_path, 0, max_depth_value)
            total_files, total_directories = _count_tree_items(tree)
            tree_file, persisted = persist_payload("search_files", "tree", tree)
            result: dict[str, Any] = {
                "path": path_value,
                "tree": _preview_tree(tree) if persisted else tree,
                "total_files": total_files,
                "total_directories": total_directories,
                "mode": "tree",
                "max_depth": max_depth_value,
            }
            if tree_file:
                result["tree_file"] = tree_file
                result["preview_truncated"] = True
                result["hint"] = (
                    "The full tree is in tree_file; read it with read_file "
                    "(offset/length)."
                )
            return _ok(
                tool="search_files",
                reason=reason,
                result=result,
                path=path_value,
            )

        try:
            regex = re.compile(pattern)
        except re.error as exc:
            return _err(
                tool="search_files",
                reason=reason,
                message=f"Invalid regex pattern: {exc}",
                pattern=pattern,
            )

        if mode_value == "name":
            matches, more = _search_names(
                resolved_path,
                regex,
                recursive_value,
                max_results_value,
                file_pattern_value,
            )
            preview, results_file, preview_shortened = persist_items(
                "search_files", "name_matches", matches
            )
            result = {
                "pattern": pattern,
                "mode": "name",
                "matches": preview,
                "count": len(matches),
                "preview_count": len(preview),
                "truncated": more,
                "preview_truncated": preview_shortened,
            }
            if results_file:
                result["results_file"] = results_file
            if more:
                result["hint"] = (
                    "More matches exist than max_results. Raise max_results "
                    "or narrow the path/pattern."
                )
            elif results_file:
                result["hint"] = (
                    "Full results are in results_file (JSONL); read them "
                    "with read_file (offset/length)."
                )
            return _ok(
                tool="search_files",
                reason=reason,
                result=result,
                path=path_value,
                pattern=pattern,
            )

        if mode_value == "content":
            if not pattern:
                return _err(
                    tool="search_files",
                    reason=reason,
                    message="Content search needs a non-empty pattern.",
                    pattern=pattern,
                )
            matches, files_searched, skipped_large, more = _search_content(
                resolved_path,
                file_pattern_value,
                regex,
                recursive_value,
                max_results_value,
                context_lines_value,
            )
            preview, results_file, preview_shortened = persist_items(
                "search_files", "content_matches", matches
            )
            result = {
                "pattern": pattern,
                "mode": "content",
                "matches": preview,
                "total_matches": len(matches),
                "preview_count": len(preview),
                "files_searched": files_searched,
                "skipped_large_files": skipped_large,
                "truncated": more,
                "preview_truncated": preview_shortened,
            }
            if results_file:
                result["results_file"] = results_file
            if more:
                result["hint"] = (
                    "More matches exist than max_results. Raise max_results "
                    "or narrow the path/file_pattern/regex."
                )
            elif results_file:
                result["hint"] = (
                    "Full matches are in results_file (JSONL); read them "
                    "with read_file (offset/length)."
                )
            return _ok(
                tool="search_files",
                reason=reason,
                result=result,
                path=path_value,
                pattern=pattern,
            )

        return _err(
            tool="search_files",
            reason=reason,
            message=(f"Invalid mode '{mode_value}'. Use 'name', 'content', or 'tree'."),
            pattern=pattern,
        )

    except (FileOperationError, FileSecurityError):
        # Typed errors carry stable codes/how_to_fix; the decorator below
        # translates them without flattening.
        raise
    except Exception as exc:
        logger.exception(f"Unexpected error searching {path_value}")
        return _err(
            tool="search_files",
            reason=reason,
            message=str(exc),
            pattern=pattern,
        )

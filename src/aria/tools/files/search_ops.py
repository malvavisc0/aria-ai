"""Filename and content search, plus directory-tree views."""

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from loguru import logger

from aria.tools import Reason
from aria.tools.decorators import tool_function
from aria.tools.files._internals import (
    _default_dir,
    _secure_resolve_dir,
)
from aria.tools.files._responses import _err, _ok
from aria.tools.files.decorators import with_file_operation_error_handling
from aria.tools.files.exceptions import FileOperationError, FileSecurityError
from aria.tools.files.listing import (
    _build_directory_tree,
    _count_tree_items,
)

MAX_CONTENT_FILE_SIZE = 1024 * 1024  # 1MB
MAX_FILES_SEARCH = 100
MAX_LINES_PER_FILE = 10000


def _iter_paths(
    resolved_path: Path, file_pattern: str, recursive: bool
) -> "Iterator[Path]":
    """Yield paths under ``resolved_path`` matching ``file_pattern``.

    With ``recursive=False`` the pattern is matched against direct
    children only: a pattern like ``**/*`` embeds recursion, so its
    ``**/`` prefix is stripped to honor the non-recursive request.
    """
    if not recursive:
        pattern = file_pattern
        while pattern.startswith("**/"):
            pattern = pattern[len("**/") :]
        yield from resolved_path.glob(pattern)
    else:
        yield from resolved_path.rglob(file_pattern)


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


def _match_line(
    lines: list[str],
    regex: re.Pattern[str],
    line_num: int,
    context_lines: int,
) -> dict[str, Any] | None:
    """Return a match dict for ``line_num`` if ``regex`` hits, else None."""
    if not regex.search(lines[line_num]):
        return None
    start = max(0, line_num - context_lines)
    end = min(len(lines), line_num + context_lines + 1)
    return {
        # 1-indexed like grep output for reading; edit_file is 0-indexed.
        "line_number": line_num + 1,
        "edit_offset": line_num,
        "line_content": lines[line_num].rstrip("\n\r"),
        "context_before": [lines[i].rstrip("\n\r") for i in range(start, line_num)],
        "context_after": [lines[i].rstrip("\n\r") for i in range(line_num + 1, end)],
    }


def _iter_candidate_files(
    resolved_path: Path, file_pattern: str, recursive: bool
) -> "Iterator[Path]":
    """Yield candidate files under size limit matching ``file_pattern``."""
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
            continue
        yield file_path


def _read_lines(file_path: Path) -> list[str] | None:
    """Read up to ``MAX_LINES_PER_FILE`` lines; None on read error."""
    try:
        lines: list[str] = []
        with open(file_path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                lines.append(line)
                if len(lines) > MAX_LINES_PER_FILE:
                    break
        return lines
    except (OSError, UnicodeDecodeError):
        return None


def _search_content(
    resolved_path: Path,
    file_pattern: str,
    regex: re.Pattern[str],
    recursive: bool,
    max_results: int,
    context_lines: int,
) -> tuple[list[dict[str, Any]], int, bool]:
    """Search file contents matching ``regex`` under ``resolved_path``."""
    matches: list[dict[str, Any]] = []
    files_searched = 0
    files_capped = False
    for file_path in _iter_candidate_files(resolved_path, file_pattern, recursive):
        if files_searched >= MAX_FILES_SEARCH:
            files_capped = True
            break
        files_searched += 1
        lines = _read_lines(file_path)
        if lines is None:
            continue
        rel_path = str(file_path.relative_to(resolved_path))
        for line_num in range(len(lines)):
            if len(matches) > max_results:
                break
            hit = _match_line(lines, regex, line_num, context_lines)
            if hit is not None:
                matches.append({"file": rel_path, **hit})
        if len(matches) > max_results:
            break

    truncated = len(matches) > max_results or files_capped
    return matches[:max_results], files_searched, truncated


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
        500 if max_results is None else max_results,
        3 if max_depth is None else max_depth,
        2 if context_lines is None else context_lines,
        _default_dir(path),
    )


@tool_function(
    "search_files",
    error_handler=with_file_operation_error_handling,
)
def search_files(
    reason: Reason,
    pattern: str = "",
    mode: str | None = "name",
    file_pattern: str | None = "**/*",
    recursive: bool | None = True,
    max_results: int | None = 500,
    max_depth: int | None = 3,
    context_lines: int | None = 2,
    path: str | None = ".",
) -> str:
    """Find files by name, search contents, or show a folder tree.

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
        JSON with matches[] (name/content) or tree (tree mode), plus count.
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
            return _ok(
                tool="search_files",
                reason=reason,
                result={
                    "path": path_value,
                    "tree": tree,
                    "total_files": total_files,
                    "total_directories": total_directories,
                    "mode": "tree",
                    "max_depth": max_depth_value,
                },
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
            matches, truncated = _search_names(
                resolved_path,
                regex,
                recursive_value,
                max_results_value,
                file_pattern_value,
            )
            return _ok(
                tool="search_files",
                reason=reason,
                result={
                    "pattern": pattern,
                    "mode": "name",
                    "matches": matches,
                    "count": len(matches),
                    "truncated": truncated,
                },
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
            matches, files_searched, truncated = _search_content(
                resolved_path,
                file_pattern_value,
                regex,
                recursive_value,
                max_results_value,
                context_lines_value,
            )
            return _ok(
                tool="search_files",
                reason=reason,
                result={
                    "pattern": pattern,
                    "mode": "content",
                    "matches": matches,
                    "total_matches": len(matches),
                    "files_searched": files_searched,
                    "truncated": truncated,
                },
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

"""Directory listing, tree building, and file metadata helpers."""

from pathlib import Path
from typing import Any, cast

from loguru import logger

from aria.tools import Reason
from aria.tools.decorators import tool_function
from aria.tools.files._internals import (
    _default_dir,
    _secure_resolve_dir,
    _secure_resolve_path,
)
from aria.tools.files._responses import _err, _ok
from aria.tools.files.decorators import with_file_operation_error_handling
from aria.tools.files.exceptions import FileOperationError, FileSecurityError


def _build_directory_tree(
    path: Path, current_depth: int, max_depth: int
) -> dict[str, Any]:
    """Build directory tree structure recursively.

    Args:
        path: Path to build tree from
        current_depth: Current recursion depth
        max_depth: Maximum depth to recurse

    Returns:
        Dict representing directory tree
    """
    try:
        result = {"name": path.name, "type": "directory", "children": []}

        if current_depth >= max_depth:
            result["truncated"] = True
            return result

        for child in sorted(path.iterdir()):
            if child.is_dir():
                result["children"].append(
                    _build_directory_tree(child, current_depth + 1, max_depth)
                )
            else:
                result["children"].append({"name": child.name, "type": "file"})

        return result
    except PermissionError:
        return {
            "name": path.name,
            "type": "directory",
            "error": "Permission denied",
        }


def _count_tree_items(tree: dict[str, Any]) -> tuple[int, int]:
    """Count files and directories in a tree.

    Args:
        tree: Tree structure from _build_directory_tree

    Returns:
        Tuple of (total_files, total_directories)
    """
    files = 0
    directories = 0

    if tree.get("type") == "file":
        return 1, 0

    directories = 1  # Count the directory itself
    for child in tree.get("children", []):
        if child.get("type") == "file":
            files += 1
        else:
            child_files, child_dirs = _count_tree_items(child)
            files += child_files
            directories += child_dirs

    return files, directories


def _resolve_listing_path(path_value: str) -> tuple[Path | None, str | None]:
    """Return (path, None) on success or (None, error_response) on failure."""
    try:
        # Resolve as a file first: _secure_resolve_dir rejects plain files,
        # which used to turn every list_files(path=<file>) into an error
        # before the single-file branch below could run.
        resolved = _secure_resolve_path(path_value)
        if not resolved.exists():
            return None, "Path does not exist"
        return resolved, None
    except (FileOperationError, FileSecurityError, OSError) as exc:
        try:
            resolved_dir = _secure_resolve_dir(path_value)
        except (FileOperationError, FileSecurityError, OSError):
            return None, str(exc)
        if not resolved_dir.exists():
            return None, "Path does not exist"
        return resolved_dir, None


def _single_file_response(path_value: str) -> dict[str, Any]:
    return {
        "path": path_value,
        "is_file": True,
        "files": [path_value],
        "count": 1,
        "truncated": False,
    }


def _tree_response(
    path_value: str, resolved_path: Path, max_depth_value: int
) -> dict[str, Any]:
    tree = _build_directory_tree(resolved_path, 0, max_depth_value)
    total_files, total_directories = _count_tree_items(tree)
    return {
        "path": path_value,
        "tree": tree,
        "total_files": total_files,
        "total_directories": total_directories,
        "mode": "tree",
        "max_depth": max_depth_value,
    }


def _relative_or_absolute(match: Path, resolved_path: Path) -> str:
    try:
        return str(match.relative_to(resolved_path))
    except ValueError:
        return str(match)


def _flat_listing(
    resolved_path: Path,
    pattern_value: str,
    recursive_value: bool,
    max_results_value: int,
) -> tuple[list[str], bool]:
    matches = (
        list(resolved_path.rglob(pattern_value))
        if recursive_value
        else list(resolved_path.glob(pattern_value))
    )
    files = []
    file_matches = 0
    for match in matches:
        if not match.is_file():
            continue
        file_matches += 1
        # Count one file beyond the cap before stopping: the cut is only
        # real when more files matched than were returned, and breaking
        # exactly at the cap would report truncated=False.
        if file_matches > max_results_value:
            break
        files.append(_relative_or_absolute(match, resolved_path))
    # The cap applies to files; directories never count toward it, so a
    # cut can only happen when more files matched than were returned.
    return files, file_matches > len(files)


def _normalize_list_params(
    pattern: str | None,
    recursive: bool | None,
    max_depth: int | None,
    max_results: int | None,
    path: str | None,
) -> tuple[str, bool, int, int, str]:
    return (
        pattern or "*",
        False if recursive is None else recursive,
        3 if max_depth is None else max_depth,
        100 if max_results is None else max_results,
        _default_dir(path),
    )


def _flat_response(
    path_value: str,
    pattern_value: str,
    files: list[str],
    truncated: bool,
) -> dict[str, Any]:
    return {
        "path": path_value,
        "pattern": pattern_value,
        "files": files,
        "count": len(files),
        "truncated": truncated,
        "mode": "flat",
    }


@tool_function(
    "list_files",
    error_handler=with_file_operation_error_handling,
)
def list_files(
    reason: Reason,
    pattern: str | None = "*",
    recursive: bool | None = False,
    max_depth: int | None = 3,
    max_results: int | None = 100,
    path: str | None = ".",
) -> str:
    """List files/dirs with optional recursive tree view.

    Args:
        reason: Required. Brief explanation of why you are listing files.
        pattern: Glob filter for names (default ``*``).
        recursive: Return a directory tree instead of a flat list.
        max_depth: Tree recursion depth (default 3).
        max_results: Maximum entries in flat mode (default 100).
        path: Absolute directory to list; ``"."`` means the workspace root.

    Returns:
        JSON with files (flat) or tree (recursive), plus count.
    """
    pattern_value, recursive_value, max_depth_value, max_results_value, path_value = (
        _normalize_list_params(pattern, recursive, max_depth, max_results, path)
    )
    logger.info(
        f"Listing files: path={path_value}, pattern={pattern_value}, "
        f"recursive={recursive_value}"
    )

    resolved_path, error = _resolve_listing_path(path_value)
    if error is not None:
        message = (
            f"Path does not exist: {path_value}"
            if error == "Path does not exist"
            else error
        )
        return _err(
            tool="list_files",
            reason=reason,
            message=message,
            path=path_value,
        )
    resolved_path = cast(Path, resolved_path)

    if resolved_path.is_file():
        return _ok(
            tool="list_files",
            reason=reason,
            result=_single_file_response(path_value),
            path=path_value,
        )
    if recursive_value and pattern_value == "*":
        return _ok(
            tool="list_files",
            reason=reason,
            result=_tree_response(path_value, resolved_path, max_depth_value),
            path=path_value,
        )

    files, truncated = _flat_listing(
        resolved_path, pattern_value, recursive_value, max_results_value
    )
    return _ok(
        tool="list_files",
        reason=reason,
        result=_flat_response(path_value, pattern_value, files, truncated),
        path=path_value,
    )

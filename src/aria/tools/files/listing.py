"""Directory tree building helpers shared by file tools."""

from pathlib import Path
from typing import Any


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

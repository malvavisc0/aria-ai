"""Directory tree building helpers shared by file tools."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from aria.core.budget import scaled_chars, scaled_items
from aria.tools.files._internals import _is_foreign_report


def _build_directory_tree(
    path: Path, current_depth: int, max_depth: int
) -> dict[str, Any]:
    """Build directory tree structure recursively.

    The full tree is built; callers persist large trees to a file and
    return a bounded preview instead of truncating the data. Another
    user's research-report subtree is never listed, even when the tree
    is rooted above ``reports/``.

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
            if _is_foreign_report(child):
                continue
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


# Upper bounds for a 64K-token served window (scaled by aria.core.budget).
_MAX_PREVIEW_CHILDREN = 20
_MAX_PREVIEW_CHARS = 2_500


def _preview_tree(
    tree: dict[str, Any],
    max_depth: int = 2,
    max_children: int | None = None,
    max_chars: int | None = None,
) -> dict[str, Any]:
    """Return a bounded preview of a tree for the model's context.

    Both the node shape (depth/children per directory) and the serialized
    size are bounded: many long file names can blow the size budget even
    after depth/children pruning. The char and child budgets scale with
    the served context window. The full tree remains available in the
    persisted output file.
    """
    if max_children is None:
        max_children = scaled_items(_MAX_PREVIEW_CHILDREN)
    if max_chars is None:
        max_chars = scaled_chars(_MAX_PREVIEW_CHARS)

    def prune(node: dict[str, Any], depth: int) -> dict[str, Any]:
        preview = {key: value for key, value in node.items() if key != "children"}
        if node.get("type") != "directory" or "children" not in node:
            return preview
        children = node["children"]
        if depth >= max_depth:
            if children:
                preview["children_omitted"] = len(children)
            return preview
        shown = children[:max_children]
        preview["children"] = [prune(child, depth + 1) for child in shown]
        if len(children) > max_children:
            preview["children_omitted"] = len(children) - max_children
        return preview

    preview = prune(tree, 0)

    def deepest_with_children(
        node: dict[str, Any], depth: int
    ) -> tuple[int, dict[str, Any]] | None:
        """Return ``(depth, node)`` for the deepest directory with children."""
        best: tuple[int, dict[str, Any]] | None = None
        children = node.get("children")
        if isinstance(children, list) and children:
            best = (depth, node)
        for child in children if isinstance(children, list) else []:
            if isinstance(child, dict):
                candidate = deepest_with_children(child, depth + 1)
                if candidate is not None and (best is None or candidate[0] > best[0]):
                    best = candidate
        return best

    # Trim the deepest children first until the preview fits the char budget.
    while len(json.dumps(preview, ensure_ascii=False)) > max_chars:
        target = deepest_with_children(preview, 0)
        if target is None:
            break
        _, node = target
        node["children"].pop()
        node["children_omitted"] = node.get("children_omitted", 0) + 1
    return preview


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

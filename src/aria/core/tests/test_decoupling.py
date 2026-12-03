"""Static guard: ``aria.core`` stays UI-agnostic (coding standards §5)."""

from __future__ import annotations

import ast
from pathlib import Path

CORE = Path(__file__).resolve().parents[1]

#: Modules that ``aria.core`` must never import.
_FORBIDDEN_ROOTS = (
    "chainlit",
    "textual",
    "rich",
    "typer",
    "fastapi",
)
_FORBIDDEN_ARIA = (
    "aria.cli",
    "aria.tui",
    "aria.api",
)


def _imports(path: Path) -> list[str]:
    """Return every module name imported anywhere in *path*."""
    hits: list[str] = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            hits.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            hits.append(node.module)
    return hits


def _forbidden(module: str) -> bool:
    return any(
        module == root or module.startswith(root + ".")
        for root in (*_FORBIDDEN_ROOTS, *_FORBIDDEN_ARIA)
    )


def test_no_ui_imports_in_aria_core() -> None:
    failures = [
        f"{path.relative_to(CORE)}: {module}"
        for path in sorted(CORE.rglob("*.py"))
        if "tests" not in path.parts
        for module in _imports(path)
        if _forbidden(module)
    ]
    assert not failures, failures

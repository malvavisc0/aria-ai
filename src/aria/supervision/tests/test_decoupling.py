"""Static guards: core and supervision packages stay UI-agnostic."""

from __future__ import annotations

import ast
from pathlib import Path

CORE = Path(__file__).resolve().parents[1]

#: Modules that must never be imported by ``aria.core`` (standards §5).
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
    """Return all top-level module names imported anywhere in *path*."""
    tree = ast.parse(path.read_text())
    hits: list[str] = []
    for node in ast.walk(tree):
        mods: list[str] = []
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods = [node.module]
        hits.extend(m for m in mods if "." in m or m)
    return hits


def _forbidden_core_imports(path: Path) -> list[str]:
    """Return the forbidden modules imported by an ``aria.core`` file."""
    failures: list[str] = []
    for mod in _imports(path):
        if any(mod == root or mod.startswith(root + ".") for root in _FORBIDDEN_ROOTS):
            failures.append(f"{path.name}: {mod}")
        if any(mod == pkg or mod.startswith(pkg + ".") for pkg in _FORBIDDEN_ARIA):
            failures.append(f"{path.name}: {mod}")
    return failures


def test_no_chainlit_import_in_supervision_core():
    failures = [
        f"{p.name}: {m}"
        for p in CORE.glob("*.py")
        for m in _imports(p)
        if m == "chainlit" or m.startswith("chainlit.")
    ]
    assert not failures, failures


def test_no_ui_imports_in_aria_core():
    """Standards §5: ``aria.core`` must not import UI or adapter packages."""
    core_root = CORE.parent / "core"
    failures = [
        failure
        for p in sorted(core_root.rglob("*.py"))
        if "tests" not in p.parts
        for failure in _forbidden_core_imports(p)
    ]
    assert not failures, failures

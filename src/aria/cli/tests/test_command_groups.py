"""Drift lock: every aria command has one help group, in display order."""

from __future__ import annotations

from aria.cli.main import app

EXPECTED = [
    ("Chat", "ask"),
    ("Chat", "chat"),
    ("Setup & diagnostics", "config"),
    ("Setup & diagnostics", "init"),
    ("Setup & diagnostics", "storage"),
    ("Setup & diagnostics", "system"),
    ("Models & services", "browser"),
    ("Models & services", "documents"),
    ("Models & services", "llm"),
    ("Models & services", "models"),
    ("Models & services", "server"),
    ("Workspace & data", "knowledge"),
    ("Workspace & data", "mcp"),
    ("Workspace & data", "threads"),
    ("Workspace & data", "users"),
]


def _registered() -> list[tuple[str | None, str]]:
    """Mirror Typer's build order: direct commands, then sub-apps."""
    rows = [(info.rich_help_panel, info.name or "") for info in app.registered_commands]
    rows.extend(
        (info.rich_help_panel, info.name or "") for info in app.registered_groups
    )
    return rows


def test_commands_have_expected_groups_and_order():
    assert _registered() == EXPECTED


def test_every_command_has_a_group():
    missing = [name for panel, name in _registered() if panel is None]
    assert not missing, f"commands without a help group: {missing}"

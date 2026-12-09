"""Drift lock: every ax command has one help group, in display order."""

from __future__ import annotations

from aria.ax_cli.app import app

EXPECTED = [
    ("Diagnostics", "doctor"),
    ("Data & memory", "knowledge"),
    ("Data & memory", "memory"),
    ("Tools & jobs", "browser"),
    ("Tools & jobs", "processes"),
    ("Tools & jobs", "python"),
    ("Tools & jobs", "web"),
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

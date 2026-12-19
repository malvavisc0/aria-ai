"""Tests for the extras CLI module."""

from pathlib import Path

from aria.cli.extras import (
    _EXCLUDED_BINARIES,
    _aria_managed_section,
    get_venv_extras,
    get_venv_extras_json,
)


class TestGetVenvExtras:
    """Tests for get_venv_extras()."""

    def test_excludes_python_internals(self):
        """Should not list python, python3, activate, etc."""
        result = get_venv_extras()
        for excluded in ["python", "python3", "activate", "deactivate"]:
            # These should not appear as code-formatted entries
            assert f"`{excluded}`" not in result

    def test_excludes_aria_internals(self):
        """Should not list aria or ax."""
        result = get_venv_extras()
        for excluded in ["`aria`", "`ax`"]:
            assert excluded not in result


class TestAriaManagedSection:
    """Tests for the Aria-managed binaries section."""

    def test_lists_managed_binaries(self, tmp_path: Path) -> None:
        """Should include the names of executables in ~/.aria/bin."""
        binary = tmp_path / "whisper-server"
        binary.write_text("#!/bin/sh\n")
        binary.chmod(0o755)

        section = "\n".join(_aria_managed_section(tmp_path))

        assert "`whisper-server`" in section


class TestGetVenvExtrasJson:
    """Tests for get_venv_extras_json()."""

    def test_returns_dict(self):
        """Should return a dict with expected keys."""
        result = get_venv_extras_json()
        assert isinstance(result, dict)
        assert "categories" in result
        assert "uncategorized" in result
        assert "total" in result

    def test_total_matches(self):
        """Total should equal sum of all categorized + uncategorized."""
        result = get_venv_extras_json()
        cat_count = sum(len(v) for v in result["categories"].values())
        assert result["total"] == cat_count + len(result["uncategorized"])

    def test_no_excluded_items(self):
        """Should not contain excluded binaries."""
        result = get_venv_extras_json()
        all_items = set(result["uncategorized"])
        for items in result["categories"].values():
            all_items.update(items)
        for item in all_items:
            assert item not in _EXCLUDED_BINARIES

    def test_filter(self):
        """Should keep only matching entries and actually drop the total."""
        full = get_venv_extras_json()
        filtered = get_venv_extras_json(filter_term="black")
        items = list(filtered["uncategorized"])
        for members in filtered["categories"].values():
            items.extend(members)
        assert all("black" in item.lower() for item in items)
        assert filtered["total"] < full["total"]

"""Tests for the AX CLI entry point and command registration."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from aria.ax_cli.app import app

runner = CliRunner()


class TestAxCliRegistration:
    """Verify the AX CLI registers only agent-facing commands."""

    def test_help_shows_banner(self):
        """Running ax with no args should display the AX banner."""
        result = runner.invoke(app, [])
        assert result.exit_code == 0
        assert "AX CLI" in result.output

    def test_help_lists_agent_commands(self):
        """Help output should list all agent-facing commands."""
        result = runner.invoke(app, [])
        assert result.exit_code == 0
        for cmd in (
            "browser",
            "doctor",
            "knowledge",
            "memory",
            "processes",
            "python",
            "web",
        ):
            assert cmd in result.output

    def test_help_excludes_human_commands(self):
        """Help output should NOT list human management commands."""
        result = runner.invoke(app, [])
        assert result.exit_code == 0
        for cmd in (
            "users",
            "server",
            "config",
            "models",
            "llm",
            "documents",
            "system",
        ):
            # These commands should not appear as registered subcommands
            assert f"  {cmd} " not in result.output

    def test_web_subcommand_registered(self):
        """The web subcommand should be registered and respond to --help."""
        result = runner.invoke(app, ["web", "--help"])
        assert result.exit_code == 0
        assert "search" in result.output.lower()

    def test_browser_subcommand_registered(self):
        """The browser subcommand should expose page operations."""
        result = runner.invoke(app, ["browser", "--help"])
        assert result.exit_code == 0
        for cmd in ("visit", "click", "screenshot", "close"):
            assert cmd in result.output.lower()

    def test_memory_subcommand_registered(self):
        """The memory subcommand should be registered."""
        result = runner.invoke(app, ["memory", "--help"])
        assert result.exit_code == 0

    def test_knowledge_subcommand_registered(self):
        """The knowledge subcommand should be registered."""
        result = runner.invoke(app, ["knowledge", "--help"])
        assert result.exit_code == 0

    def test_knowledge_reindex_registered(self):
        """The knowledge reindex command should be registered."""
        result = runner.invoke(app, ["knowledge", "reindex", "--help"])
        assert result.exit_code == 0
        assert "force" in result.output.lower()

    def test_python_subcommand_registered(self):
        """The python subcommand should be registered."""
        result = runner.invoke(app, ["python", "--help"])
        assert result.exit_code == 0
        assert "run" in result.output.lower()

    def test_worker_subcommand_removed(self):
        """Workers were removed; background jobs use processes."""
        result = runner.invoke(app, ["worker", "--help"])
        assert result.exit_code != 0

    def test_processes_subcommand_registered(self):
        """The processes subcommand should be registered."""
        result = runner.invoke(app, ["processes", "--help"])
        assert result.exit_code == 0

    def test_processes_start_defaults_working_dir_to_cwd(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        """A human starting a process means "run here", not the workspace."""
        from aria.cli import processes as processes_cli

        calls: dict = {}
        monkeypatch.setattr(
            "aria.tools.process.functions.process",
            lambda **kw: calls.update(kw) or '{"tool": "process", "data": {}}',
        )
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(
            processes_cli.app,
            ["start", "--name", "job", "--command", "sleep 1"],
        )
        assert result.exit_code == 0
        assert calls["working_dir"] == str(tmp_path)

    def test_doctor_subcommand_registered(self):
        """The doctor subcommand should be registered."""
        result = runner.invoke(app, ["doctor", "--help"])
        assert result.exit_code == 0

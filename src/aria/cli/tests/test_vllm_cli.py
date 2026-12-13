"""Tests for aria llm CLI commands (install/update/uninstall/restart/etc)."""

from unittest.mock import AsyncMock, patch

from typer.testing import CliRunner

from aria.cli.llm import app
from aria.llm.health import EndpointStatus

runner = CliRunner()


def _patch_remote(value: bool):
    return patch("aria.config.api.Vllm.remote", value)


class TestRestart:
    """aria llm restart — stop then start, with remote guard."""

    def test_restart_calls_stop_then_start(self):
        with (
            _patch_remote(False),
            patch("aria.server.vllm.VllmServerManager") as MockMgr,
        ):
            mgr = MockMgr.return_value
            result = runner.invoke(app, ["restart"])

        assert result.exit_code == 0
        mgr.stop_all.assert_called_once()
        mgr.start_all.assert_called_once()

    def test_restart_in_remote_mode_refuses(self):
        with (
            _patch_remote(True),
            patch("aria.server.vllm.VllmServerManager") as MockMgr,
        ):
            result = runner.invoke(app, ["restart"])

        assert result.exit_code == 0
        assert "externally managed" in result.output
        MockMgr.assert_not_called()

    def test_restart_reports_failure(self):
        with (
            _patch_remote(False),
            patch("aria.server.vllm.VllmServerManager") as MockMgr,
        ):
            mgr = MockMgr.return_value
            mgr.stop_all.side_effect = RuntimeError("boom")
            result = runner.invoke(app, ["restart"])

        assert result.exit_code == 1
        assert "Restart failed" in result.output


class TestStart:
    """aria llm start — remote guard."""

    def test_start_in_remote_mode_refuses(self):
        with (
            _patch_remote(True),
            patch("aria.server.vllm.VllmServerManager") as MockMgr,
        ):
            result = runner.invoke(app, ["start"])

        assert result.exit_code == 0
        assert "externally managed" in result.output
        MockMgr.assert_not_called()


class TestStop:
    """aria llm stop — remote guard."""

    def test_stop_in_remote_mode_refuses(self):
        with (
            _patch_remote(True),
            patch("aria.server.vllm.VllmServerManager") as MockMgr,
        ):
            result = runner.invoke(app, ["stop"])

        assert result.exit_code == 0
        assert "externally managed" in result.output
        MockMgr.assert_not_called()


class TestUpdate:
    """aria llm update."""

    def test_already_up_to_date_skips_reinstall(self):
        with (
            _patch_remote(False),
            patch("aria.scripts.vllm.get_vllm_version", return_value="0.24.0"),
            patch("aria.scripts.vllm.get_latest_vllm_version", return_value="0.24.0"),
            patch("aria.scripts.vllm.update_vllm") as mock_update,
            patch("aria.server.vllm.VllmServerManager") as MockMgr,
        ):
            MockMgr.return_value._pids = {}
            MockMgr._find_orphan_pids.return_value = []
            result = runner.invoke(app, ["update"])

        assert result.exit_code == 0
        assert "already up to date" in result.output
        mock_update.assert_not_called()

    def test_update_new_version_stops_recreates_restarts(self):
        """Newer version + running server → stop, recreate, restart."""
        with (
            _patch_remote(False),
            patch("aria.scripts.vllm.get_vllm_version", return_value="0.24.0"),
            patch("aria.scripts.vllm.get_latest_vllm_version", return_value="0.25.0"),
            patch("aria.scripts.vllm.update_vllm") as mock_update,
            patch("aria.server.vllm.VllmServerManager") as MockMgr,
        ):
            mgr_instance = MockMgr.return_value
            mgr_instance._pids = {"chat": 1234}  # was running
            MockMgr._find_orphan_pids.return_value = []
            result = runner.invoke(app, ["update"])

        assert result.exit_code == 0
        mock_update.assert_called_once_with(version="0.25.0")
        mgr_instance.stop_all.assert_called_once()
        assert "restarted" in result.output

    def test_update_new_version_not_running_no_restart(self):
        with (
            _patch_remote(False),
            patch("aria.scripts.vllm.get_vllm_version", return_value="0.24.0"),
            patch("aria.scripts.vllm.get_latest_vllm_version", return_value="0.25.0"),
            patch("aria.scripts.vllm.update_vllm") as mock_update,
            patch("aria.server.vllm.VllmServerManager") as MockMgr,
        ):
            mgr_instance = MockMgr.return_value
            mgr_instance._pids = {}  # not running
            MockMgr._find_orphan_pids.return_value = []
            result = runner.invoke(app, ["update"])

        assert result.exit_code == 0
        mock_update.assert_called_once_with(version="0.25.0")
        mgr_instance.stop_all.assert_not_called()
        assert "Run: aria llm start" in result.output

    def test_update_offline_falls_back_to_pinned_version(self):
        with (
            _patch_remote(False),
            patch("aria.scripts.vllm.get_vllm_version", return_value="0.24.0"),
            patch("aria.scripts.vllm.get_latest_vllm_version", return_value=None),
            patch("aria.config.api.Vllm.version", "0.25.0"),
            patch("aria.scripts.vllm.update_vllm") as mock_update,
            patch("aria.server.vllm.VllmServerManager") as MockMgr,
        ):
            MockMgr.return_value._pids = {}
            MockMgr._find_orphan_pids.return_value = []
            result = runner.invoke(app, ["update"])

        # PyPI lookup failed, so the pinned Vllm.version is the target.
        assert result.exit_code == 0
        mock_update.assert_called_once_with(version="0.25.0")
        assert "updated to 0.25.0" in result.output

    def test_update_remote_refuses(self):
        with (
            _patch_remote(True),
            patch("aria.scripts.vllm.update_vllm") as mock_update,
        ):
            result = runner.invoke(app, ["update"])

        assert result.exit_code == 0
        assert "externally managed" in result.output
        mock_update.assert_not_called()

    def test_update_explicit_version_not_equal_reinstalls(self):
        with (
            _patch_remote(False),
            patch("aria.scripts.vllm.get_vllm_version", return_value="0.24.0"),
            patch("aria.scripts.vllm.update_vllm") as mock_update,
            patch("aria.server.vllm.VllmServerManager") as MockMgr,
        ):
            MockMgr.return_value._pids = {}
            MockMgr._find_orphan_pids.return_value = []
            result = runner.invoke(
                app, ["update", "--version", "0.25.0", "--no-latest"]
            )

        assert result.exit_code == 0
        mock_update.assert_called_once_with(version="0.25.0")


class TestUninstall:
    """aria llm uninstall."""

    def test_uninstall_calls_uninstall_vllm(self):
        with (
            _patch_remote(False),
            patch("aria.scripts.vllm.uninstall_vllm") as mock_uninstall,
        ):
            result = runner.invoke(app, ["uninstall"])

        assert result.exit_code == 0
        mock_uninstall.assert_called_once()

    def test_uninstall_remote_refuses(self):
        with (
            _patch_remote(True),
            patch("aria.scripts.vllm.uninstall_vllm") as mock_uninstall,
        ):
            result = runner.invoke(app, ["uninstall"])

        assert result.exit_code == 0
        assert "externally managed" in result.output
        mock_uninstall.assert_not_called()


class TestStatus:
    """aria llm status — venv and endpoint reachability rows."""

    def test_status_shows_venv_row_when_installed(self):
        with (
            patch("aria.cli.llm.is_vllm_installed", return_value=True),
            patch("aria.cli.llm.get_vllm_version", return_value="0.24.0"),
            patch(
                "aria.config.api.Vllm.get_venv_path",
                return_value="/home/u/.aria/venvs/vllm",
            ),
            patch(
                "aria.llm.health.check_endpoint",
                new=AsyncMock(
                    return_value=EndpointStatus(
                        url="http://test/v1", reachable=True, detail="HTTP 200"
                    )
                ),
            ),
        ):
            result = runner.invoke(app, ["status"])

        assert result.exit_code == 0
        assert "Installed" in result.output
        assert "0.24.0" in result.output
        assert "/home/u/.aria/venvs/vllm" in result.output
        assert "reachable" in result.output

    def test_status_shows_install_hint_when_not_installed(self):
        with (
            patch("aria.cli.llm.is_vllm_installed", return_value=False),
            patch(
                "aria.llm.health.check_endpoint",
                new=AsyncMock(
                    return_value=EndpointStatus(
                        url="http://test/v1", reachable=True, detail="HTTP 200"
                    )
                ),
            ),
        ):
            result = runner.invoke(app, ["status"])

        assert result.exit_code == 0
        assert "Not installed" in result.output
        assert "aria llm install" in result.output

    def test_status_reports_unreachable_endpoint(self):
        with (
            patch("aria.cli.llm.is_vllm_installed", return_value=True),
            patch("aria.cli.llm.get_vllm_version", return_value="0.24.0"),
            patch(
                "aria.llm.health.check_endpoint",
                new=AsyncMock(
                    return_value=EndpointStatus(
                        url="http://test/v1",
                        reachable=False,
                        detail="connection refused",
                    )
                ),
            ),
        ):
            result = runner.invoke(app, ["status"])

        assert result.exit_code == 0
        assert "unreachable" in result.output
        assert "connection refused" in result.output

    def test_status_reports_rejected_credentials(self):
        with (
            patch("aria.cli.llm.is_vllm_installed", return_value=True),
            patch("aria.cli.llm.get_vllm_version", return_value="0.24.0"),
            patch(
                "aria.llm.health.check_endpoint",
                new=AsyncMock(
                    return_value=EndpointStatus(
                        url="http://test/v1",
                        reachable=True,
                        detail="HTTP 401 (unauthorized)",
                        authorized=False,
                    )
                ),
            ),
        ):
            result = runner.invoke(app, ["status"])

        assert result.exit_code == 0
        assert "unauthorized" in result.output
        assert "HTTP 401" in result.output

    def test_status_survives_unconfigured_endpoint(self):
        with (
            patch("aria.cli.llm.is_vllm_installed", return_value=False),
            patch(
                "aria.llm.health.check_endpoint",
                new=AsyncMock(
                    return_value=EndpointStatus(
                        url="",
                        reachable=None,
                        detail="CHAT_OPENAI_API is not set",
                    )
                ),
            ),
        ):
            result = runner.invoke(app, ["status"])

        assert result.exit_code == 0
        assert "Not installed" in result.output
        assert "not configured" in result.output

    def test_status_sanitizes_credentials_in_url(self):
        with (
            patch("aria.cli.llm.is_vllm_installed", return_value=True),
            patch("aria.cli.llm.get_vllm_version", return_value="0.24.0"),
            patch(
                "aria.llm.health.check_endpoint",
                new=AsyncMock(
                    return_value=EndpointStatus(
                        url="https://user:secret@test/v1",
                        reachable=True,
                        detail="HTTP 200",
                    )
                ),
            ),
        ):
            result = runner.invoke(app, ["status"])

        assert result.exit_code == 0
        assert "secret" not in result.output
        assert "https://test/v1" in result.output


class TestInstall:
    """aria llm install — routes to isolated installer."""

    def test_install_passes_version_flag(self):
        with (
            patch("aria.scripts.vllm.install_vllm") as mock_install,
        ):
            result = runner.invoke(app, ["install", "--version", "0.30.0"])

        assert result.exit_code == 0
        mock_install.assert_called_once_with(version="0.30.0")

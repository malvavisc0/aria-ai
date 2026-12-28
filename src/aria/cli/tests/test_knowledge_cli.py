"""Tests for the human-facing knowledge hub commands."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from aria.cli.knowledge import app
from aria.helpers.dotenv import parse_dotenv

runner = CliRunner()


def test_reindex_reports_result(monkeypatch) -> None:
    calls: list[bool] = []

    def fake_reindex(force: bool) -> dict:
        calls.append(force)
        return {
            "indexed": 3,
            "skipped": [{"path": "scan.pdf", "reason": "docling_not_installed"}],
            "forced": True,
        }

    monkeypatch.setattr("aria.cli.knowledge._reindex_sync", fake_reindex)

    result = runner.invoke(app, ["reindex", "--force"])

    assert result.exit_code == 0
    assert calls == [True]
    assert "Indexed chunks" in result.output
    assert "scan.pdf" in result.output


def test_reindex_reports_disabled_hub(monkeypatch) -> None:
    monkeypatch.setattr(
        "aria.cli.knowledge._reindex_sync",
        lambda force: {"error": "Knowledge hub is disabled"},
    )

    result = runner.invoke(app, ["reindex"])

    assert result.exit_code == 1
    assert "Knowledge hub is disabled" in result.output


def test_enable_updates_env_preserving_comment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("ARIA_HOME", str(tmp_path))
    env_file = tmp_path / ".env"
    env_file.write_text(
        "CHAT_MODEL = demo\nARIA_KNOWLEDGE_ENABLED = false  # keep me\n"
    )

    result = runner.invoke(app, ["enable"])

    assert result.exit_code == 0
    assert "Knowledge hub enabled" in result.output
    values, raw = parse_dotenv(env_file)
    assert values["ARIA_KNOWLEDGE_ENABLED"] == "true"
    assert "ARIA_KNOWLEDGE_ENABLED = true  # keep me" in raw


def test_disable_updates_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ARIA_HOME", str(tmp_path))
    env_file = tmp_path / ".env"
    env_file.write_text("ARIA_KNOWLEDGE_ENABLED = true\n")

    result = runner.invoke(app, ["disable"])

    assert result.exit_code == 0
    assert "Knowledge hub disabled" in result.output
    values, _ = parse_dotenv(env_file)
    assert values["ARIA_KNOWLEDGE_ENABLED"] == "false"


def test_enable_without_env_tells_user_to_init(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("ARIA_HOME", str(tmp_path))

    result = runner.invoke(app, ["enable"])

    assert result.exit_code == 1
    assert "aria init" in result.output

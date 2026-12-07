"""Tests for the human-facing knowledge reindex command."""

from typer.testing import CliRunner

from aria.cli.knowledge import app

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

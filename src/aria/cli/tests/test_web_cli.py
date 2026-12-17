"""Tests for aria.cli.web commands."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from aria.cli.web import app

runner = CliRunner()


def test_fetch_reports_ssrf_refusal_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    import aria.tools.search._url_classifier as classifier
    from aria.tools._network_guard import URLNotPublicError

    def _deny(_url: str) -> None:
        raise URLNotPublicError("blocked")

    monkeypatch.setattr(classifier, "classify_url", _deny)
    result = runner.invoke(app, ["fetch", "http://127.0.0.1/private"])

    assert result.exit_code == 1
    assert "blocked" in result.output

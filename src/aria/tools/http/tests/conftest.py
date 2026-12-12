"""Shared offline fixtures for HTTP tool tests."""

import pytest


@pytest.fixture(autouse=True)
def _allow_mocked_http_urls(monkeypatch):
    """Bypass the DNS SSRF check; the HTTP client in these tests is a mock."""
    monkeypatch.setattr(
        "aria.tools.http.functions.validate_public_url",
        lambda url: url,
    )

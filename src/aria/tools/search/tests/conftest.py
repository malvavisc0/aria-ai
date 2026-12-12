"""Shared offline fixtures for search tool tests."""

import pytest


@pytest.fixture(autouse=True)
def _allow_mocked_download_urls(monkeypatch):
    """Bypass the DNS SSRF check; the HTTP clients in these tests are mocks."""
    monkeypatch.setattr(
        "aria.tools.search._download_internals.validate_public_url",
        lambda url: url,
    )

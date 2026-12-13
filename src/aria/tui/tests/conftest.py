"""Shared fixtures for the TUI behavior tests."""

from __future__ import annotations

import pytest

from aria.llm.health import EndpointStatus


@pytest.fixture(autouse=True)
def _reachable_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep mount-time endpoint probes off the network in TUI tests."""

    async def fake_probe(*_args: object, **_kwargs: object) -> EndpointStatus:
        return EndpointStatus(url="http://test/v1", reachable=True, detail="HTTP 200")

    monkeypatch.setattr("aria.tui.app.check_endpoint", fake_probe)

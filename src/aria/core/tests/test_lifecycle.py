"""Tests for aria.core.lifecycle — state reset between startup cycles."""

from __future__ import annotations

import pytest

from aria.core.lifecycle import _reset_app_state
from aria.core.state import get_state


async def test_reset_app_state_clears_context_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = get_state()
    monkeypatch.setattr(state, "store", None)
    monkeypatch.setattr(state, "db_engine", None)
    monkeypatch.setattr(state, "context_window", 32768)
    await _reset_app_state()
    assert state.context_window is None

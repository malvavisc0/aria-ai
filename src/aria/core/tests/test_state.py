"""Tests for aria.core.state — served context window resolution."""

from __future__ import annotations

import pytest

from aria.config.api import Llm as LlmConfig
from aria.core.state import get_state


def test_served_context_window_prefers_served_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(get_state(), "context_window", 32768)
    assert get_state().served_context_window() == 32768


def test_served_context_window_falls_back_to_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(get_state(), "context_window", None)
    monkeypatch.setattr(LlmConfig, "chat_context_size", 65536)
    assert get_state().served_context_window() == 65536

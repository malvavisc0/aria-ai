"""Tests for context-scaled tool-output budgets."""

from __future__ import annotations

import pytest

from aria.core import budget


def _set_window(monkeypatch: pytest.MonkeyPatch, window: int | None) -> None:
    class _State:
        def served_context_window(self) -> int | None:
            return window

    monkeypatch.setattr("aria.core.state.get_state", lambda: _State())


@pytest.mark.parametrize(
    ("window", "expected"),
    [
        (None, 1.0),
        (131_072, 1.0),
        (65_536, 1.0),
        (32_768, 0.5),
        (16_384, 0.25),
        (4_096, 0.25),  # floor
    ],
)
def test_output_scale_tracks_served_context_window(
    monkeypatch: pytest.MonkeyPatch, window: int | None, expected: float
) -> None:
    _set_window(monkeypatch, window)
    assert budget.output_scale() == expected


def test_scaled_chars_scales_down_and_keeps_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_window(monkeypatch, 65_536)
    assert budget.scaled_chars(8_000) == 8_000
    _set_window(monkeypatch, 16_384)
    assert budget.scaled_chars(8_000) == 2_000
    assert budget.scaled_chars(2_000) == 500
    # Small budgets keep a readable floor but never exceed the upper bound.
    assert budget.scaled_chars(600) == 200
    assert budget.scaled_chars(100) == 100
    assert budget.scaled_chars(0) == 0


def test_scaled_items_scales_down_with_a_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_window(monkeypatch, 65_536)
    assert budget.scaled_items(10) == 10
    _set_window(monkeypatch, 16_384)
    assert budget.scaled_items(10) == 2
    assert budget.scaled_items(1) == 1
    assert budget.scaled_items(0) == 0

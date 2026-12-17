"""Tests for typed environment helpers in aria.config."""

from __future__ import annotations

import pytest

from aria.config import get_float_env, get_int_env, get_required_env


def test_get_int_env_returns_default_when_blank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ARIA_TEST_INT", "   ")
    assert get_int_env("ARIA_TEST_INT", 7) == 7


def test_get_int_env_parses_trimmed_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARIA_TEST_INT", " 42 ")
    assert get_int_env("ARIA_TEST_INT", 7) == 42


def test_get_int_env_error_names_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARIA_TEST_INT", "abc")
    with pytest.raises(ValueError, match="ARIA_TEST_INT"):
        get_int_env("ARIA_TEST_INT", 7)


def test_get_float_env_returns_default_when_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ARIA_TEST_FLOAT", raising=False)
    assert get_float_env("ARIA_TEST_FLOAT", 0.5) == 0.5


def test_get_float_env_error_names_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARIA_TEST_FLOAT", "not-a-number")
    with pytest.raises(ValueError, match="ARIA_TEST_FLOAT"):
        get_float_env("ARIA_TEST_FLOAT", 0.5)


def test_get_required_env_rejects_whitespace_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ARIA_TEST_REQUIRED", "   ")
    with pytest.raises(ValueError, match="ARIA_TEST_REQUIRED"):
        get_required_env("ARIA_TEST_REQUIRED")

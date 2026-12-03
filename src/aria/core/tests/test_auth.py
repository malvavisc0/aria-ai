"""Tests for password hashing retained by the native store."""

from __future__ import annotations

from aria.core.store.auth import hash_password, verify_password


def test_password_hash_round_trip() -> None:
    hashed = hash_password("correct horse battery staple")

    assert hashed != "correct horse battery staple"
    assert verify_password("correct horse battery staple", hashed) is True
    assert verify_password("wrong password", hashed) is False


def test_invalid_hash_is_rejected() -> None:
    assert verify_password("anything", "not-a-valid-hash") is False

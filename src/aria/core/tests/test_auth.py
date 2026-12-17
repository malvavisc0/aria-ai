"""Tests for password hashing retained by the native store."""

from __future__ import annotations

import hashlib
import secrets

from aria.core.store.auth import hash_password, verify_password


def test_password_hash_round_trip() -> None:
    hashed = hash_password("correct horse battery staple")

    assert hashed != "correct horse battery staple"
    assert verify_password("correct horse battery staple", hashed) is True
    assert verify_password("wrong password", hashed) is False


def test_hashed_format_records_iteration_count() -> None:
    hashed = hash_password("secret")

    iterations, salt, _ = hashed.split("$")
    assert int(iterations) >= 600_000
    assert len(salt) == 32  # 16 bytes hex-encoded salt
    assert verify_password("secret", hashed) is True


def test_legacy_two_part_hash_still_verifies() -> None:
    """Pre-upgrade ``salt$hash`` rows keep working after the format change."""
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", b"secret", salt.encode("utf-8"), 100_000
    ).hex()
    legacy = f"{salt}${digest}"

    assert verify_password("secret", legacy) is True
    assert verify_password("wrong", legacy) is False


def test_invalid_hash_is_rejected() -> None:
    assert verify_password("anything", "not-a-valid-hash") is False
    assert verify_password("anything", "a$b$c$d") is False

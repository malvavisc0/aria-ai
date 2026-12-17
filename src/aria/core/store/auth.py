"""Authentication utilities for user management."""

from __future__ import annotations

import hashlib
import secrets

# OWASP (2023 password-storage cheat sheet) recommends 600,000 iterations
# of PBKDF2-HMAC-SHA256; hashes written before the bump stay verifiable
# via the legacy fallback below and upgrade on the next password set.
_ITERATIONS = 600_000
_LEGACY_ITERATIONS = 100_000


def hash_password(password: str) -> str:
    """Hash a password using PBKDF2-HMAC-SHA256.

    Uses a random salt and OWASP-recommended iteration count for
    PBKDF2-HMAC-SHA256. Verification also accepts hashes written with
    the previous 100,000-iteration format.

    Args:
        password: Plain text password to hash

    Returns:
        Hashed password in format: ``iterations$salt$hash``

    Example:
        >>> hashed = hash_password("mypassword")
        >>> verify_password("mypassword", hashed)
        True
        >>> verify_password("wrongpassword", hashed)
        False
    """
    salt = secrets.token_hex(16)

    pwd_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        _ITERATIONS,
    )

    return f"{_ITERATIONS}${salt}${pwd_hash.hex()}"


def _parse_hash(hashed: str) -> tuple[int, str, str] | None:
    """Return ``(iterations, salt, expected_hex)`` or None for a bad format.

    Accepts the current ``iterations$salt$hash`` format and the legacy
    ``salt$hash`` format (fixed at the old iteration count).
    """
    parts = hashed.split("$")
    if len(parts) == 3:
        try:
            iterations = int(parts[0])
        except ValueError:
            return None
        if iterations <= 0:
            return None
        return iterations, parts[1], parts[2]
    if len(parts) == 2:
        return _LEGACY_ITERATIONS, parts[0], parts[1]
    return None


def verify_password(password: str, hashed: str) -> bool:
    """Verify a password against a hash.

    Args:
        password: Plain text password to verify
        hashed: Hashed password from :func:`hash_password`

    Returns:
        True if password matches, False otherwise

    Example:
        >>> hashed = hash_password("mypassword")
        >>> verify_password("mypassword", hashed)
        True
        >>> verify_password("wrongpassword", hashed)
        False
    """
    try:
        parsed = _parse_hash(hashed)
        if parsed is None:
            return False
        iterations, salt, expected_hash = parsed

        pwd_hash = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt.encode("utf-8"), iterations
        )

        # Compare hashes (constant-time comparison)
        return secrets.compare_digest(pwd_hash.hex(), expected_hash)

    except (ValueError, AttributeError):
        # Invalid hash format or other error
        return False

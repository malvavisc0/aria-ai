"""Tests for first-run initialization, focusing on ARIA_AUTH_SECRET
persistence across container restarts (the Docker mounted-.env scenario).
"""

import os
from pathlib import Path

from aria.initializer import (
    _has_valid_secret,
    generate_secret,
    is_initialized,
    setup_env_file,
)


def test_has_valid_secret_rejects_placeholders() -> None:
    assert not _has_valid_secret("")
    assert not _has_valid_secret("your-secret-here")
    assert not _has_valid_secret("changeme")
    assert _has_valid_secret("a-real-secret-value")


def test_is_initialized_false_when_no_secret(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ARIA_HOME", str(tmp_path))
    monkeypatch.delenv("ARIA_AUTH_SECRET", raising=False)
    assert not is_initialized()


def test_is_initialized_true_when_secret_in_env(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ARIA_HOME", str(tmp_path))
    monkeypatch.setenv("ARIA_AUTH_SECRET", "env-secret-123")
    assert is_initialized()


def test_is_initialized_loads_secret_from_file_into_env(
    monkeypatch, tmp_path: Path
) -> None:
    """When the secret lives only in the ARIA_HOME .env (a persisted Docker
    restart), is_initialized() must populate os.environ so the API sees it."""
    monkeypatch.setenv("ARIA_HOME", str(tmp_path))
    monkeypatch.delenv("ARIA_AUTH_SECRET", raising=False)

    secret = generate_secret()
    (tmp_path / ".env").write_text(f"ARIA_AUTH_SECRET = {secret}\n")

    assert is_initialized()
    assert os.environ["ARIA_AUTH_SECRET"] == secret


def test_setup_env_file_backfills_blank_secret_in_existing_env(
    monkeypatch, tmp_path: Path
) -> None:
    """An .env copied from the template (blank secret) must get one persisted."""
    monkeypatch.setenv("ARIA_HOME", str(tmp_path))
    monkeypatch.delenv("ARIA_AUTH_SECRET", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("CHAT_MODEL = test-model\nARIA_AUTH_SECRET =\n")
    assert not is_initialized()

    assert setup_env_file() is True

    secret = os.environ.get("ARIA_AUTH_SECRET", "")
    assert _has_valid_secret(secret)
    assert secret in env_file.read_text()
    assert is_initialized()


def test_setup_env_file_keeps_existing_valid_secret_and_exports_it(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("ARIA_HOME", str(tmp_path))
    monkeypatch.delenv("ARIA_AUTH_SECRET", raising=False)
    secret = generate_secret()
    env_file = tmp_path / ".env"
    env_file.write_text(f"ARIA_AUTH_SECRET = {secret}\n")

    assert setup_env_file() is False
    assert os.environ["ARIA_AUTH_SECRET"] == secret
    assert secret in env_file.read_text()


def test_setup_env_file_persists_secret_in_docker_path(
    monkeypatch, tmp_path: Path
) -> None:
    """Docker path: mounted .env has CHAT_MODEL but no secret. setup_env_file()
    must generate AND persist the secret to the ARIA_HOME .env file."""
    monkeypatch.setenv("ARIA_HOME", str(tmp_path))
    monkeypatch.delenv("ARIA_AUTH_SECRET", raising=False)
    monkeypatch.setenv("CHAT_MODEL", "test-model")

    env_file = tmp_path / ".env"
    assert not env_file.exists()

    assert setup_env_file() is True

    # Secret was set in the environment
    secret = os.environ.get("ARIA_AUTH_SECRET", "")
    assert _has_valid_secret(secret)

    # Secret was persisted to the ARIA_HOME .env file
    assert env_file.exists()
    content = env_file.read_text()
    assert "ARIA_AUTH_SECRET" in content
    assert secret in content


def test_secret_survives_restart(monkeypatch, tmp_path: Path) -> None:
    """Simulate a container restart: first boot persists the secret, second
    boot (env cleared) reloads it via is_initialized()."""
    monkeypatch.setenv("ARIA_HOME", str(tmp_path))
    monkeypatch.delenv("ARIA_AUTH_SECRET", raising=False)
    monkeypatch.setenv("CHAT_MODEL", "test-model")

    # Boot 1: generate + persist
    setup_env_file()
    persisted_secret = os.environ["ARIA_AUTH_SECRET"]

    # Boot 2: env cleared (fresh process), secret only in the persisted file
    monkeypatch.delenv("ARIA_AUTH_SECRET", raising=False)
    assert is_initialized()
    assert os.environ["ARIA_AUTH_SECRET"] == persisted_secret

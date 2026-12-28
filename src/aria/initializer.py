"""First-run initialization for the Aria CLI and API.

Creates required files and directories on first launch:
- .env file with generated ARIA_AUTH_SECRET
- Data, storage, and chromadb directories
- SQLite database with tables
- Log file
"""

import secrets
from importlib.resources import as_file, files
from pathlib import Path
from shutil import copyfile

from rich.console import Console

from aria.helpers.dotenv import parse_dotenv

console = Console()


def _get_aria_home() -> Path:
    """Return the ARIA_HOME directory (defaults to ~/.aria)."""
    import os

    return Path(os.environ.get("ARIA_HOME", Path.home() / ".aria"))


def _has_valid_secret(value: str) -> bool:
    """Return True if the secret is non-empty and not a placeholder."""
    return bool(value) and value not in ("your-secret-here", "changeme")


def is_initialized() -> bool:
    """Check if the environment is already initialized.

    Returns True when a valid ARIA_AUTH_SECRET is available — either
    already loaded into ``os.environ`` (e.g. Docker with a mounted .env)
    or present inside the ARIA_HOME ``.env`` file.

    When the secret is found only in the ARIA_HOME ``.env`` file (e.g. a
    Docker restart where the mounted ``.env`` left it blank but a previous
    boot persisted it), it is also populated into ``os.environ`` so that
    downstream consumers see it without a separate ``load_dotenv`` pass.
    """
    import os

    # Fast path: secret already in the environment (Docker / pre-loaded).
    env_secret = os.environ.get("ARIA_AUTH_SECRET", "").strip()
    if _has_valid_secret(env_secret):
        return True

    # Fallback: check the ARIA_HOME .env file directly.
    env_file = _get_aria_home() / ".env"
    if not env_file.exists():
        return False

    # Shared parser: exact-key matching (a prefix check would let
    # ARIA_AUTH_SECRET_API_KEY hijack the real secret), `export` handling,
    # and quote/comment semantics identical to the runtime loader.
    values, _ = parse_dotenv(env_file)
    secret = values.get("ARIA_AUTH_SECRET", "")
    if _has_valid_secret(secret):
        # Populate env so the API and other consumers see the persisted
        # secret on every boot, not just the first.
        os.environ["ARIA_AUTH_SECRET"] = secret
        return True
    return False


def generate_secret() -> str:
    """Generate a secure random secret for ARIA_AUTH_SECRET."""
    return secrets.token_urlsafe(32)


def setup_env_file() -> bool:
    """Ensure ``$ARIA_HOME/.env`` exists and carries a valid auth secret.

    Creates the file from the packaged template when absent. When the file
    already exists (e.g. copied from ``.env.example``) but its
    ``ARIA_AUTH_SECRET`` is blank/placeholder, the secret is generated and
    persisted in place so ``is_initialized()`` and API auth stop failing.
    A process-env secret takes precedence; the stored secret is reused
    otherwise and also exported to ``os.environ``.

    Returns:
        True when the file was created or its secret was persisted.
    """
    import os

    from aria.helpers.dotenv import parse_dotenv, write_dotenv

    aria_home = Path(os.environ.get("ARIA_HOME", Path.home() / ".aria"))
    aria_home.mkdir(parents=True, exist_ok=True)
    env_file = aria_home / ".env"

    created = not env_file.exists()
    if created:
        env_example_ref = files("aria").joinpath(".env.example")
        with as_file(env_example_ref) as env_example:
            copyfile(env_example, env_file)

    # Process env wins (Docker mount / operator shell); otherwise reuse a
    # valid persisted secret, otherwise generate one.
    env_secret = os.environ.get("ARIA_AUTH_SECRET", "").strip()
    values, raw_lines = parse_dotenv(env_file)
    file_secret = values.get("ARIA_AUTH_SECRET", "")
    if _has_valid_secret(env_secret):
        secret = env_secret
    elif _has_valid_secret(file_secret):
        secret = file_secret
    else:
        secret = generate_secret()

    if not created:
        if _has_valid_secret(file_secret) and not _has_valid_secret(env_secret):
            os.environ["ARIA_AUTH_SECRET"] = file_secret
            return False
        if file_secret == secret and _has_valid_secret(secret):
            os.environ["ARIA_AUTH_SECRET"] = secret
            return False
        values["ARIA_AUTH_SECRET"] = secret
        try:
            write_dotenv(env_file, values, raw_lines)
            env_file.chmod(0o600)
        except OSError:
            os.environ["ARIA_AUTH_SECRET"] = secret
            console.print(
                "   [yellow]⚠[/yellow] .env is read-only — "
                "generated ARIA_AUTH_SECRET for this run only"
            )
            return False
        os.environ["ARIA_AUTH_SECRET"] = secret
        console.print("   [green]✓[/green] Persisted ARIA_AUTH_SECRET")
        return True

    preloaded = bool(os.environ.get("CHAT_MODEL") or os.environ.get("CHAT_OPENAI_API"))
    content = env_file.read_text()
    content = content.replace("ARIA_AUTH_SECRET =", f"ARIA_AUTH_SECRET = {secret}")
    env_file.write_text(content)
    env_file.chmod(0o600)
    os.environ["ARIA_AUTH_SECRET"] = secret

    if preloaded:
        console.print("   [green]✓[/green] Created .env from template")
        console.print("   [green]✓[/green] Generated ARIA_AUTH_SECRET")
        console.print("   [green]✓[/green] Using pre-loaded configuration")
    else:
        console.print("   [green]✓[/green] Created .env configuration")
        console.print("   [green]✓[/green] Generated ARIA_AUTH_SECRET")
    return True


def setup_directories() -> None:
    """Create required directories."""
    from dotenv import load_dotenv

    # Match the runtime's precedence: ARIA_HOME/.env first, cwd only as a
    # fallback — a bare load_dotenv() would let a project-local .env win.
    from aria.config import _ensure_env

    _ensure_env()
    load_dotenv()

    from aria.config.database import ChromaDB
    from aria.config.folders import (
        DB,
        Bin,
        Data,
        Debug,
        Models,
        Storage,
        Workspace,
    )

    Data.path.mkdir(parents=True, exist_ok=True)
    Workspace.path.mkdir(parents=True, exist_ok=True)
    Bin.path.mkdir(parents=True, exist_ok=True)
    Debug.path.mkdir(parents=True, exist_ok=True)
    Storage.path.mkdir(parents=True, exist_ok=True)
    DB.path.mkdir(parents=True, exist_ok=True)
    Models.path.mkdir(parents=True, exist_ok=True)
    ChromaDB.db_path.mkdir(parents=True, exist_ok=True)
    console.print("   [green]✓[/green] Created data directories")
    console.print("   [green]✓[/green] Created chromadb directory")


def setup_database() -> None:
    """Create the native SQLite conversation store."""
    from aria.core.store.store import ConversationStore

    store = ConversationStore()
    store.initialize()
    store.dispose()
    console.print("   [green]✓[/green] Initialized database")


def setup_logs() -> None:
    """Create log file if it doesn't exist."""
    from aria.config.folders import Debug

    if not Debug.logs_path.exists():
        Debug.logs_path.parent.mkdir(parents=True, exist_ok=True)
        Debug.logs_path.touch()
    console.print("   [green]✓[/green] Created log file")


def run_initialization() -> None:
    """Run all initialization steps for first-time setup."""
    console.print("🔧 [bold]First-time setup...[/bold]")
    setup_env_file()
    setup_directories()
    setup_database()
    setup_logs()
    console.print()

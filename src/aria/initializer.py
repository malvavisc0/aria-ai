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
    """Create .env from .env.example with generated secret and network IP.

    Creates the .env file in ARIA_HOME (defaults to ~/.aria).
    If a .env was already loaded into the environment (Docker mount),
    generates a missing ARIA_AUTH_SECRET and persists it to the
    ARIA_HOME .env file (the mounted config is typically read-only) so
    the secret survives container restarts.
    """
    import os

    aria_home = Path(os.environ.get("ARIA_HOME", Path.home() / ".aria"))
    aria_home.mkdir(parents=True, exist_ok=True)
    env_file = aria_home / ".env"

    if env_file.exists():
        return False

    # Both paths seed from the packaged template so every key keeps a
    # documented default; the secret is then generated into the file.
    env_example_ref = files("aria").joinpath(".env.example")
    with as_file(env_example_ref) as env_example:
        copyfile(env_example, env_file)

    # Pre-loaded configuration (container with a mounted .env, or an
    # operator's shell): process env values keep winning at load time,
    # but the file must still hold the full template — otherwise only
    # the secret is persisted and every other default is lost on the
    # next boot.
    preloaded = bool(os.environ.get("CHAT_MODEL") or os.environ.get("CHAT_OPENAI_API"))

    env_secret = os.environ.get("ARIA_AUTH_SECRET", "").strip()
    secret = env_secret if _has_valid_secret(env_secret) else generate_secret()
    if preloaded and not _has_valid_secret(env_secret):
        # The mounted config may leave the secret blank; persist one so
        # it survives container restarts.
        os.environ["ARIA_AUTH_SECRET"] = secret
    content = env_file.read_text()
    content = content.replace("ARIA_AUTH_SECRET =", f"ARIA_AUTH_SECRET = {secret}")

    env_file.write_text(content)
    env_file.chmod(0o600)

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

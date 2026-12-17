"""Configuration utilities for the Aria application.

The .env file is loaded once, on first access: importing this module
evaluates ``DEBUG`` through ``get_bool_env()``, which triggers
``_ensure_env()``. Later ``get_required_env()``, ``get_optional_env()``,
and ``get_bool_env()`` calls reuse the loaded environment.  This avoids
re-reading .env on every lookup and avoids overriding monkeypatched env
vars in tests after the first load.
"""

import os
from os import getenv


class _EnvLoader:
    loaded = False


_loader = _EnvLoader()


def _ensure_env() -> None:
    """Load the .env file from ARIA_HOME on first use."""
    if _loader.loaded:
        return
    from pathlib import Path

    from dotenv import load_dotenv

    aria_home = Path(os.environ.get("ARIA_HOME", Path.home() / ".aria"))
    env_path = aria_home / ".env"

    # Load from ARIA_HOME/.env if it exists
    if env_path.exists():
        load_dotenv(env_path)
    else:
        # Fallback: try CWD .env (backward compat)
        load_dotenv()

    _loader.loaded = True


def reload_env() -> None:
    """Force-reload the .env file from ARIA_HOME and refresh config classes.

    Call this after ``aria init`` rewrites .env so that subsequent
    ``get_*_env()`` calls and config attribute reads pick up the changes.
    Re-executes the class bodies in ``config.api`` (whose attributes are
    evaluated once at import) and clears memoized ``_Lazy`` values in
    ``config.models``/``config.pdf``.
    """
    from pathlib import Path

    from dotenv import load_dotenv

    aria_home = Path(os.environ.get("ARIA_HOME", Path.home() / ".aria"))
    env_path = aria_home / ".env"

    # override=False keeps the process environment authoritative: a value
    # already in os.environ (Docker env vars, the shell, init's own writes)
    # must win over the file, exactly like _ensure_env — an override=True
    # reload would let a stale mounted .env clobber runtime configuration.
    if env_path.exists():
        load_dotenv(env_path, override=False)
    else:
        load_dotenv(override=False)

    _loader.loaded = True

    from aria.config import api, models, pdf
    from aria.config.api import _ENV_CLASS_BODIES
    from aria.config.folders import Bin, Knowledge, Models, Venvs

    exec_globals = {
        "get_optional_env": get_optional_env,
        "get_int_env": get_int_env,
        "get_float_env": get_float_env,
        "os": os,
        "Path": Path,
        "Bin": Bin,
        "Knowledge": Knowledge,
        "Models": Models,
        "Venvs": Venvs,
    }
    for cls in (
        api.Vllm,
        api.KnowledgeHub,
        api.Research,
        api.Memory,
        api.Search,
        api.Browser,
    ):
        namespace: dict = {}
        exec(  # noqa: S102 - re-evaluate env-derived attrs in a fresh namespace
            _ENV_CLASS_BODIES[cls.__name__],
            exec_globals,
            namespace,
        )
        for name, value in namespace.items():
            if not name.startswith("__"):
                setattr(cls, name, value)

    models.reset_lazy_config(models.Chat, models.Embeddings)
    models.reset_lazy_config(pdf.Pdf)


def get_bool_env(key: str, default: bool = False) -> bool:
    """Parse a boolean environment variable.

    Accepts common truthy strings: true, 1, yes, y, on (case-insensitive).
    """
    _ensure_env()
    value = getenv(key, None)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


DEBUG = get_bool_env("DEBUG", False)


def get_required_env(key: str) -> str:
    """Return the value of a required environment variable.

    Raises:
        ValueError: If the variable is not set (or present but empty).
    """
    _ensure_env()
    value = getenv(key, None)
    if value is None or not value.strip():
        raise ValueError(f"Required environment variable '{key}' is not set")
    return value


def get_optional_env(key: str, default: str = "") -> str:
    """Return the value of an optional environment variable."""
    _ensure_env()
    return getenv(key, default)


def get_int_env(key: str, default: int) -> int:
    """Return an int-typed env variable, treating blank/absent as *default*.

    Raises:
        ValueError: Naming *key* when the value is not a valid integer —
            a bare ``int(os.environ[...])`` would surface as an
            import-time crash with no pointer to the offending variable.
    """
    _ensure_env()
    raw = getenv(key)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{key} must be an integer, got: {raw!r}") from exc


def get_float_env(key: str, default: float) -> float:
    """Return a float-typed env variable, treating blank/absent as *default*.

    Raises:
        ValueError: Naming *key* when the value is not a valid float.
    """
    _ensure_env()
    raw = getenv(key)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{key} must be a number, got: {raw!r}") from exc

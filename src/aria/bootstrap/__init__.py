"""``aria.bootstrap`` — hardware detection and init feature application.

Public API:

- :func:`detect_hardware` — pure hardware detection (NVIDIA-only).
- :func:`apply_features_to_env` — write init choices to ``.env``.
- :func:`run_init` — full orchestration used by ``aria init``
  (returns an :class:`InitReport`).
- :func:`write_init_completed_marker` / :func:`is_init_completed` — the
  ``$ARIA_HOME/.init-completed.json`` gate the entry points check.

The CLI ``aria init`` command drives ``run_init``.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Callable

from aria.bootstrap.detect import HardwareProfile, detect_hardware
from aria.bootstrap.features import (
    FeatureChoices,
    apply_features_to_env,
    plan_features_to_env,
    small_gpu_warning,
)

ProgressFn = Callable[[str], None]

_MARKER_FILENAME = ".init-completed.json"
# Bumped when init semantics/env keys change enough that an older marker
# must not pass the entry-point gate (old markers lacked ``schema``).
_INIT_MARKER_SCHEMA = 2


def _aria_home() -> Path:
    return Path(os.environ.get("ARIA_HOME", Path.home() / ".aria"))


def env_path() -> Path:
    """Return the path to the active ``$ARIA_HOME/.env`` file."""
    return _aria_home() / ".env"


def marker_path() -> Path:
    """Return the path to the ``.init-completed.json`` gate marker."""
    return _aria_home() / _MARKER_FILENAME


def is_init_completed() -> bool:
    """True when the ``aria init`` completion marker is present and current.

    The existing ``initializer.is_initialized()`` secret check only proves
    the ``.env`` bootstrap ran — not that binaries/models were set up.
    Entry points gate on this marker instead. Markers from an older schema
    (pre-0.7.0) fail the check so a breaking config change forces re-init.
    """
    path = marker_path()
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and data.get("schema") == _INIT_MARKER_SCHEMA


# Commands allowed before init completes (introspection / the init path
# itself). ``config paths`` is allowed so users can find ARIA_HOME when the
# marker is missing. Help-style invocation (no subcommand, or --help) is
# detected separately by the caller.
_INIT_EXEMPT_COMMANDS = frozenset({"init"})


def _is_help_invocation(argv: list[str]) -> bool:
    """True when the invocation asks for help at any level."""
    return "--help" in argv or "-h" in argv


def _is_config_paths(argv: list[str]) -> bool:
    """True for ``config paths`` — the "where is my ARIA_HOME?" escape hatch."""
    tokens = [t for t in argv if not t.startswith("-")]
    return len(tokens) >= 2 and tokens[0] == "config" and tokens[1] == "paths"


def _allowed_before_init(first_arg: str | None) -> bool:
    """True when *first_arg* is an init-exempt command path.

    Any ``--help``/``-h`` in the invocation is exempt (Typer renders
    group/subcommand help without needing setup). Also recognises compound
    paths like ``config paths`` (the second token is inspected) so users
    can locate ARIA_HOME without the marker.
    """
    import sys

    argv = sys.argv[1:]
    return (
        _is_help_invocation(argv)
        or first_arg is None  # bare invocation → help banner, never refuses
        or first_arg.startswith("-")  # global flag → Typer handles it
        or first_arg in _INIT_EXEMPT_COMMANDS
        or _is_config_paths(argv)
    )


def write_init_completed_marker() -> None:
    """Write the ``.init-completed.json`` marker at the end of a successful init.

    Records version and timestamp so the entry-point gate passes for the CLI.
    """
    from aria import __version__

    payload = {
        "schema": _INIT_MARKER_SCHEMA,
        "version": __version__,
        "timestamp": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
    }
    path = marker_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


@dataclass
class InitReport:
    """Outcome of a successful (or dry-run) ``aria init``.

    Attributes:
        hardware: The detected hardware profile.
        changed_env_keys: ``.env`` keys that were written/changed.
        warning: Small-GPU VRAM-contention advisory, or ``None``.
        dry_run: True when no changes were actually written to disk.
    """

    hardware: HardwareProfile
    changed_env_keys: list[str] = field(default_factory=list)
    warning: str | None = None
    dry_run: bool = False


def _env_writable(env_path: Path) -> bool:
    """True when the ``.env`` file can be written (Docker ``:ro`` mount check)."""
    if not env_path.exists():
        return os.access(str(env_path.parent), os.W_OK)
    return os.access(str(env_path), os.W_OK)


def run_init(
    hardware: HardwareProfile,
    choices: FeatureChoices,
    *,
    dry_run: bool = False,
    progress: ProgressFn | None = None,
    write_marker: bool = True,
) -> InitReport:
    """Apply init choices to ``.env`` and return a report.

    This is the orchestrator used by ``aria init``. It **only** handles
    feature application and the small-GPU advisory; binary installs, model
    downloads, and preflight stay in the CLI flow because they need progress
    UI and are not idempotent no-ops the way env/config writes are. The
    completion marker is written by the caller on success — the CLI writes
    it after preflight passes.

    A read-only ``.env`` (Docker ``:ro`` mount) is tolerated: the env
    write is skipped with a notice and process env vars are adopted as-is.

    Args:
        hardware: Detected hardware profile.
        choices: User choices (vision and endpoint fields).
        dry_run: When True, compute the plan but write nothing.
        progress: Optional callback for human-facing progress lines.
        write_marker: Write the ``.init-completed.json`` marker at the end.
            The CLI passes ``False`` and writes the marker itself only
            after preflight succeeds, so a failed init never passes the
            entry-point gate.

    Returns:
        An :class:`InitReport` describing what was (or would be) applied.
    """

    def _say(msg: str) -> None:
        if progress is not None:
            progress(msg)

    env_file = env_path()

    changed: list[str] = []
    if dry_run:
        _say("[dry-run] would apply init choices to .env")
    else:
        values, raw_lines, pending = plan_features_to_env(env_file, hardware, choices)
        writable = _env_writable(env_file)
        if writable:
            if pending:
                from aria.helpers.dotenv import write_dotenv

                write_dotenv(env_file, values, raw_lines)
                changed = pending
                _say(f"Updated .env: {', '.join(changed)}")
        elif pending:
            _say(
                ".env is read-only — applying changes in memory only: "
                f"{', '.join(pending)}"
            )
        else:
            _say(".env is read-only (Docker mount) — adopting process env as-is")
        # Make the chosen values effective for this process too: init's
        # preflight and reload_env() must see what was just written (or,
        # for a read-only mount, at least for this run).
        for key in pending:
            os.environ[key] = values[key]

    warning = small_gpu_warning(hardware)
    if warning:
        _say(f"⚠ {warning}")

    if not dry_run and write_marker:
        write_init_completed_marker()

    return InitReport(
        hardware=hardware,
        changed_env_keys=changed,
        warning=warning,
        dry_run=dry_run,
    )


__all__ = [
    "FeatureChoices",
    "HardwareProfile",
    "InitReport",
    "ProgressFn",
    "apply_features_to_env",
    "detect_hardware",
    "env_path",
    "is_init_completed",
    "marker_path",
    "plan_features_to_env",
    "run_init",
    "small_gpu_warning",
    "write_init_completed_marker",
]

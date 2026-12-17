"""Process launch plumbing for the process manager tool.

Command validation, working-directory resolution, environment building,
process launch/registration, and log reading. Timeout scheduling lives
in :mod:`aria.tools.process.state` next to the state it guards.
"""

from __future__ import annotations

import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from aria.core.budget import scaled_chars
from aria.server.process_utils import is_process_running
from aria.tools import err, tool_response
from aria.tools.process.state import _mutate_processes
from aria.tools.shell.constants import BLOCKED_COMMANDS
from aria.tools.shell.validation import _candidate_command_names

# Maximum bytes to return from log files (last N bytes to keep response small)
_MAX_LOG_BYTES = 2_000

# Configurable concurrency limit (default: 10)
_MAX_PROCESSES = int(os.environ.get("ARIA_MAX_PROCESSES", "10"))

# Process names become log filenames, so only safe filename characters are
# allowed; path separators would let a model-supplied name escape the log
# directory (and _cleanup_logs would unlink the traversed path).
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

# Blocked command names — sourced from the shell tool so both tools stay in sync.
# The process tool does NOT maintain its own copy of the list.
_BLOCKED_COMMANDS = BLOCKED_COMMANDS


def _is_command_blocked(command: str, args: list[str] | None = None) -> bool:
    """Check if a command or any of its args reference blocked command names.

    Validates the executable *and* the argument list: ``args`` can carry
    the real payload (``bash -c "sudo ..."``), so both are scanned with
    the same token-level check the shell tool uses.
    """
    candidates = _candidate_command_names(command)
    for arg in args or []:
        candidates |= _candidate_command_names(arg)
    return bool(candidates & set(_BLOCKED_COMMANDS))


def _resolve_working_dir(working_dir: str | None) -> Path:
    """Resolve and validate working directory (default: the Aria workspace).

    Matches the shell and file tools, so a job started without
    ``working_dir`` writes where the agent will look for its output.
    """
    if working_dir is None:
        from aria.tools.constants import BASE_DIR

        return BASE_DIR
    path = Path(working_dir).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Working directory does not exist: {working_dir}")
    if not path.is_dir():
        raise NotADirectoryError(f"Not a directory: {working_dir}")
    return path


def _missing_param_response(reason: str, param: str) -> str:
    return err(
        tool="process",
        reason=reason,
        code="missing_parameter",
        message=f"Missing required '{param}' parameter.",
        how_to_fix=f"Pass args.{param} with a value.",
    )


def _count_running(entries: dict[str, dict]) -> int:
    return sum(
        1 for e in entries.values() if e.get("pid") and is_process_running(e["pid"])
    )


def _build_process_env(env: dict[str, str] | None) -> dict[str, str]:
    from aria.config.folders import get_augmented_env

    proc_env = get_augmented_env()
    if env:
        proc_env.update(env)
    return proc_env


def _start_response(
    name: str,
    pid: int,
    full_command: str,
    working_dir: Path,
    timeout: int | None,
    reason: str,
) -> str:
    return tool_response(
        tool="process",
        reason=reason,
        data={
            "action": "start",
            "name": name,
            "pid": pid,
            "command": full_command,
            "working_dir": str(working_dir),
            "timeout": timeout,
            "message": f"Process '{name}' started (PID: {pid})",
        },
    )


def _launch_process(
    cmd_list: list[str],
    resolved_dir: Path,
    proc_env: dict[str, str],
    stdout_log: Path,
    stderr_log: Path,
) -> subprocess.Popen:
    """Launch the command as an argument list — never through a shell (§9)."""
    stdout_fh = open(stdout_log, "w")
    stderr_fh = open(stderr_log, "w")
    try:
        proc = subprocess.Popen(
            cmd_list,
            stdout=stdout_fh,
            stderr=stderr_fh,
            text=True,
            cwd=resolved_dir,
            env=proc_env,
            shell=False,
            close_fds=False,
            start_new_session=True,
        )
    finally:
        # The child holds its own dups; a Popen failure (e.g. command not
        # found) must not leak the parent's handles.
        stdout_fh.close()
        stderr_fh.close()
    return proc


def _validate_start_preconditions(
    reason: str,
    name: str | None,
    command: str | None,
    args: list[str] | None,
    timeout: int | None,
    entries: dict[str, dict],
) -> str | None:
    """Return an error response string, or None when the start may proceed."""
    if not name:
        return _missing_param_response(reason, "name")
    if not _NAME_RE.match(name):
        return err(
            tool="process",
            reason=reason,
            code="invalid_name",
            message=(f"Invalid process name '{name}'."),
            how_to_fix=(
                "Use 1-64 characters: letters, digits, dot, underscore, "
                "dash; it must start with a letter or digit."
            ),
        )
    if not command:
        return _missing_param_response(reason, "command")
    if timeout is not None and timeout <= 0:
        return err(
            tool="process",
            reason=reason,
            code="invalid_timeout",
            message="timeout must be a positive number of seconds.",
            how_to_fix="Pass a timeout > 0, or omit it for no auto-kill.",
        )
    if _is_command_blocked(command, args):
        return err(
            tool="process",
            reason=reason,
            code="blocked_command",
            message="Command contains blocked patterns.",
            how_to_fix="Remove the blocked command; blocked names are never run.",
        )
    if name in entries:
        pid = entries[name].get("pid")
        if pid and is_process_running(pid):
            return err(
                tool="process",
                reason=reason,
                code="already_running",
                message=f"Process '{name}' is already running (PID: {pid}).",
                how_to_fix="Stop it first, or use a different name.",
            )
    if _count_running(entries) >= _MAX_PROCESSES:
        return err(
            tool="process",
            reason=reason,
            code="too_many_processes",
            message=(
                f"Maximum of {_MAX_PROCESSES} concurrent processes "
                f"reached. Stop one first."
            ),
            how_to_fix="Stop an unused process with 'stop', then retry.",
        )
    return None


def _register_process(
    *,
    name: str,
    proc: subprocess.Popen,
    command: str,
    args: list[str] | None,
    resolved_dir: Path,
    env: dict[str, str] | None,
    timeout: int | None,
    stdout_log: Path,
    stderr_log: Path,
) -> bool:
    """Register the launched process; False when the name raced to a live pid.

    Registration re-reads state under the lock and refuses to overwrite
    an entry whose pid is still alive, so a concurrent start under the
    same name cannot silently orphan the first process.
    """
    entry = {
        "pid": proc.pid,
        "command": " ".join([command] + (args or [])),
        "raw_command": command,
        "raw_args": args,
        "working_dir": str(resolved_dir),
        "env": env,
        "timeout": timeout,
        "stdout_log": str(stdout_log),
        "stderr_log": str(stderr_log),
        "started_at": datetime.now(timezone.utc).isoformat(),
    }

    def _upsert(fresh: dict[str, dict]) -> bool:
        existing = fresh.get(name)
        if (
            existing is not None
            and isinstance(existing.get("pid"), int)
            and is_process_running(existing["pid"])
        ):
            return False
        fresh[name] = entry
        return True

    return _mutate_processes(_upsert)


def _read_log_tail(path: str) -> str:
    """Read the last N bytes of a log file.

    Read in binary and decoded with replacement: the tail offset can
    land mid multibyte character, and a child writing non-UTF-8 bytes
    must not crash the whole ``logs`` action.
    """
    if not path:
        return ""
    log_file = Path(path)
    if not log_file.exists():
        return ""
    try:
        size = log_file.stat().st_size
        max_bytes = scaled_chars(_MAX_LOG_BYTES)
        with open(log_file, "rb") as f:
            if size <= max_bytes:
                return f.read().decode("utf-8", errors="replace")
            f.seek(size - max_bytes)
            retained = f.read()
        # Drop the (possibly partial) first line unless it is the only
        # one — a single-line log must not be discarded wholesale.
        newline = retained.find(b"\n")
        if newline >= 0:
            retained = retained[newline + 1 :]
        return retained.decode("utf-8", errors="replace")
    except OSError:
        return ""

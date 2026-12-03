"""Process launch plumbing for the process manager tool.

Command validation, working-directory resolution, environment building,
timeout scheduling, process launch/registration, and log reading.
"""

import os
import signal
import subprocess
import threading
from datetime import datetime, timezone
from pathlib import Path

from loguru import logger

from aria.server.process_utils import is_process_running
from aria.tools import tool_response
from aria.tools.process.state import (
    _cleanup_logs,
    _load_processes,
    _save_processes,
)
from aria.tools.shell.constants import BLOCKED_COMMANDS
from aria.tools.shell.validation import _extract_all_command_names

# Maximum bytes to return from log files (last N bytes to keep response small)
_MAX_LOG_BYTES = 10_000

# Configurable concurrency limit (default: 10)
_MAX_PROCESSES = int(os.environ.get("ARIA_MAX_PROCESSES", "10"))

# Blocked command names — sourced from the shell tool so both tools stay in sync.
# The process tool does NOT maintain its own copy of the list.
_BLOCKED_COMMANDS = BLOCKED_COMMANDS


def _is_command_blocked(command: str) -> bool:
    """Check if a command contains blocked command names.

    Uses proper command-name extraction (handles pipes, chains, env prefixes)
    instead of fragile substring matching.
    """
    cmd_names = _extract_all_command_names(command)
    return any(name in _BLOCKED_COMMANDS for name in cmd_names)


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


def _auto_kill(pid: int, name: str) -> None:
    """Callback fired when a process exceeds its timeout.

    Uses SIGKILL directly since the timeout has already expired —
    no need for a graceful shutdown grace period.
    """
    if is_process_running(pid):
        logger.warning(f"Process '{name}' exceeded timeout — killing")
        try:
            os.kill(pid, signal.SIGKILL)
        except (OSError, ProcessLookupError):
            pass
    # Remove from state after kill
    entries = _load_processes()
    entries.pop(name, None)
    _save_processes(entries)
    _cleanup_logs(name)


def _missing_param_response(reason: str, param: str) -> str:
    return tool_response(
        tool="process",
        reason=reason,
        data={"error": f"Missing required '{param}' parameter."},
    )


def _resolve_run_target(
    command: str, args: list[str] | None, use_shell: bool
) -> tuple[str | list[str], str]:
    if use_shell:
        return command, command
    cmd_list = [command] + (args or [])
    return cmd_list, " ".join(cmd_list)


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


def _schedule_timeout(name: str, pid: int, timeout: int | None) -> None:
    if timeout is None or timeout <= 0:
        return
    timer = threading.Timer(timeout, _auto_kill, args=(pid, name))
    timer.daemon = True
    timer.start()


def _start_response(
    name: str,
    pid: int,
    full_command: str,
    working_dir: Path,
    use_shell: bool,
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
            "use_shell": use_shell,
            "timeout": timeout,
            "message": f"Process '{name}' started (PID: {pid})",
        },
    )


def _launch_process(
    run_target: str | list[str],
    use_shell: bool,
    resolved_dir: Path,
    proc_env: dict[str, str],
    stdout_log: Path,
    stderr_log: Path,
) -> subprocess.Popen:
    stdout_fh = open(stdout_log, "w")
    stderr_fh = open(stderr_log, "w")
    proc = subprocess.Popen(
        run_target,
        stdout=stdout_fh,
        stderr=stderr_fh,
        text=True,
        cwd=resolved_dir,
        env=proc_env,
        shell=use_shell,
        close_fds=False,
        start_new_session=True,
    )
    stdout_fh.close()
    stderr_fh.close()
    return proc


def _validate_start_preconditions(
    reason: str, name: str | None, command: str | None, entries: dict[str, dict]
) -> dict[str, dict] | str:
    """Return the entries dict on success; an error response string on failure."""
    if not name:
        return _missing_param_response(reason, "name")
    if not command:
        return _missing_param_response(reason, "command")
    if _is_command_blocked(command):
        return tool_response(
            tool="process",
            reason=reason,
            data={"error": "Command contains blocked patterns."},
        )
    if name in entries:
        pid = entries[name].get("pid")
        if pid and is_process_running(pid):
            return tool_response(
                tool="process",
                reason=reason,
                data={"error": f"Process '{name}' is already running (PID: {pid})."},
            )
    if _count_running(entries) >= _MAX_PROCESSES:
        return tool_response(
            tool="process",
            reason=reason,
            data={
                "error": (
                    f"Maximum of {_MAX_PROCESSES} concurrent processes "
                    f"reached. Stop one first."
                ),
            },
        )
    return entries


def _register_process(
    entries: dict[str, dict],
    *,
    name: str,
    proc: subprocess.Popen,
    command: str,
    full_command: str,
    args: list[str] | None,
    resolved_dir: Path,
    use_shell: bool,
    env: dict[str, str] | None,
    stdout_log: Path,
    stderr_log: Path,
) -> None:
    entries[name] = {
        "pid": proc.pid,
        "command": full_command,
        "raw_command": command,
        "raw_args": args,
        "working_dir": str(resolved_dir),
        "use_shell": use_shell,
        "env": env,
        "stdout_log": str(stdout_log),
        "stderr_log": str(stderr_log),
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    _save_processes(entries)


def _read_log_tail(path: str) -> str:
    """Read the last N bytes of a log file."""
    if not path:
        return ""
    log_file = Path(path)
    if not log_file.exists():
        return ""
    try:
        size = log_file.stat().st_size
        with open(log_file) as f:
            if size > _MAX_LOG_BYTES:
                f.seek(size - _MAX_LOG_BYTES)
                # Skip partial line
                f.readline()
                return f.read()
            return f.read()
    except OSError:
        return ""

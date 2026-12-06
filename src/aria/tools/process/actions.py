"""Action handlers for the process manager tool.

Implements the lifecycle actions (start, stop, status, logs, list,
restart, signal).
"""

import os
import signal
from typing import cast

from loguru import logger

from aria.server.process_utils import is_process_running, stop_process_group
from aria.tools import tool_response
from aria.tools.process import state
from aria.tools.process.launch import (
    _build_process_env,
    _launch_process,
    _read_log_tail,
    _register_process,
    _resolve_run_target,
    _resolve_working_dir,
    _start_response,
    _validate_start_preconditions,
)
from aria.tools.process.state import (
    _cancel_timeout,
    _cleanup_logs,
    _load_processes,
    _mutate_processes,
    _schedule_timeout,
)


def _action_start(
    reason: str,
    name: str | None,
    command: str | None,
    args: list[str] | None,
    timeout: int | None,
    working_dir: str | None,
    env: dict[str, str] | None,
    use_shell: bool | None,
) -> str:
    """Start a new background process."""
    use_shell = bool(use_shell)
    entries = _load_processes()
    error = _validate_start_preconditions(reason, name, command, args, entries)
    if error is not None:
        return error
    name = cast(str, name)
    command = cast(str, command)

    try:
        resolved_dir = _resolve_working_dir(working_dir)
    except (FileNotFoundError, NotADirectoryError) as exc:
        return tool_response(
            tool="process",
            reason=reason,
            data={"error": str(exc)},
        )

    proc_env = _build_process_env(env)
    run_target, full_command = _resolve_run_target(command, args, use_shell)

    state._LOG_DIR.mkdir(parents=True, exist_ok=True)
    stdout_log = state._LOG_DIR / f"{name}.log"
    stderr_log = state._LOG_DIR / f"{name}.err"

    try:
        proc = _launch_process(
            run_target, use_shell, resolved_dir, proc_env, stdout_log, stderr_log
        )
        _register_process(
            name=name,
            proc=proc,
            command=command,
            full_command=full_command,
            args=args,
            resolved_dir=resolved_dir,
            use_shell=use_shell,
            env=env,
            timeout=timeout,
            stdout_log=stdout_log,
            stderr_log=stderr_log,
        )
        _schedule_timeout(name, proc.pid, timeout)
        logger.info(f"Started process '{name}': {full_command} (PID: {proc.pid})")
        return _start_response(
            name, proc.pid, full_command, resolved_dir, use_shell, timeout, reason
        )
    except FileNotFoundError:
        return tool_response(
            tool="process",
            reason=reason,
            data={"error": f"Command not found: {command}"},
        )
    except Exception as exc:
        return tool_response(
            tool="process",
            reason=reason,
            data={"error": f"Failed to start process: {exc}"},
        )


def _action_stop(reason: str, name: str | None) -> str:
    """Stop a running process (and its whole process group)."""
    if not name:
        return tool_response(
            tool="process",
            reason=reason,
            data={"error": "Missing required 'name' parameter."},
        )

    entries = _load_processes()
    entry = entries.get(name)
    if entry is None:
        return tool_response(
            tool="process",
            reason=reason,
            data={"error": f"Process '{name}' not found."},
        )

    pid = entry.get("pid")
    if pid is None or not is_process_running(pid):
        # Already dead — clean up state
        _drop_entry(name, pid)
        return tool_response(
            tool="process",
            reason=reason,
            data={"error": f"Process '{name}' is not running."},
        )

    _cancel_timeout(name)
    if not stop_process_group(pid, timeout=5):
        if is_process_running(pid):
            return tool_response(
                tool="process",
                reason=reason,
                data={
                    "error": (
                        f"Process '{name}' (PID: {pid}) did not stop; "
                        "it is still tracked — retry or signal it manually."
                    ),
                },
            )

    _drop_entry(name, pid)

    logger.info(f"Stopped process '{name}' (PID: {pid})")
    return tool_response(
        tool="process",
        reason=reason,
        data={
            "action": "stop",
            "name": name,
            "pid": pid,
            "message": f"Process '{name}' stopped",
        },
    )


def _drop_entry(name: str, pid: object) -> None:
    """Remove a process entry (pid-guarded) and its log files.

    Any pending auto-kill timer for the name is cancelled first, so a
    stopped entry is never reaped afterwards by a stale timer.
    """
    _cancel_timeout(name)

    def _drop_matching(entries: dict[str, dict]) -> None:
        entry = entries.get(name)
        if entry is not None and entry.get("pid") == pid:
            entries.pop(name, None)

    _mutate_processes(_drop_matching)
    _cleanup_logs(name)


def _action_status(reason: str, name: str | None) -> str:
    """Get process status."""
    if not name:
        return tool_response(
            tool="process",
            reason=reason,
            data={"error": "Missing required 'name' parameter."},
        )

    entries = _load_processes()
    entry = entries.get(name)
    if entry is None:
        return tool_response(
            tool="process",
            reason=reason,
            data={"error": f"Process '{name}' not found."},
        )

    pid = entry.get("pid")
    running = pid is not None and is_process_running(pid)

    return tool_response(
        tool="process",
        reason=reason,
        data={
            "action": "status",
            "name": name,
            "pid": pid,
            "status": "running" if running else "exited",
            "command": entry.get("command", ""),
            "working_dir": entry.get("working_dir", ""),
            "started_at": entry.get("started_at", ""),
        },
    )


def _action_logs(reason: str, name: str | None) -> str:
    """Get recent output from a process by reading log files.

    Returns the tail of stdout/stderr log files. Works across CLI
    invocations since output is written to disk.
    """
    if not name:
        return tool_response(
            tool="process",
            reason=reason,
            data={"error": "Missing required 'name' parameter."},
        )

    entries = _load_processes()
    entry = entries.get(name)
    if entry is None:
        return tool_response(
            tool="process",
            reason=reason,
            data={"error": f"Process '{name}' not found."},
        )

    stdout = _read_log_tail(entry.get("stdout_log", ""))
    stderr = _read_log_tail(entry.get("stderr_log", ""))

    return tool_response(
        tool="process",
        reason=reason,
        data={
            "action": "logs",
            "name": name,
            "stdout": stdout,
            "stderr": stderr,
        },
    )


def _action_list(reason: str) -> str:
    """List all managed processes."""
    entries = _load_processes()
    result_entries = []
    for name, entry in entries.items():
        pid = entry.get("pid")
        running = pid is not None and is_process_running(pid)
        result_entries.append(
            {
                "name": name,
                "pid": pid,
                "status": "running" if running else "exited",
                "command": entry.get("command", ""),
                "working_dir": entry.get("working_dir", ""),
                "started_at": entry.get("started_at", ""),
            }
        )

    return tool_response(
        tool="process",
        reason=reason,
        data={
            "action": "list",
            "count": len(result_entries),
            "processes": result_entries,
        },
    )


def _action_restart(
    reason: str,
    name: str | None,
    timeout: int | None,
    working_dir: str | None,
    env: dict[str, str] | None,
    use_shell: bool | None,
) -> str:
    """Restart a process (stop then start with same or new config)."""
    if not name:
        return tool_response(
            tool="process",
            reason=reason,
            data={"error": "Missing required 'name' parameter."},
        )

    entries = _load_processes()
    entry = entries.get(name)
    if entry is None:
        return tool_response(
            tool="process",
            reason=reason,
            data={"error": f"Process '{name}' not found. Use 'start' instead."},
        )

    original_raw_command = entry.get("raw_command", entry.get("command", ""))
    original_raw_args = entry.get("raw_args")
    original_working_dir = entry.get("working_dir", "")
    original_use_shell = entry.get("use_shell", False)
    original_env = entry.get("env")
    original_timeout = entry.get("timeout")

    pid = entry.get("pid")
    if pid and is_process_running(pid):
        _cancel_timeout(name)
        if not stop_process_group(pid, timeout=5) and is_process_running(pid):
            return tool_response(
                tool="process",
                reason=reason,
                data={
                    "error": (
                        f"Process '{name}' (PID: {pid}) did not stop; "
                        "not restarting on top of a live process."
                    ),
                },
            )

    _drop_entry(name, pid)

    restart_working_dir = working_dir or original_working_dir
    restart_env = env if env is not None else original_env
    # An explicit use_shell (True or False) overrides the stored value;
    # None keeps it.
    restart_shell = original_use_shell if use_shell is None else use_shell
    # An explicit timeout overrides the stored value; None keeps it so a
    # restart does not silently drop (or add) an auto-kill deadline.
    restart_timeout = timeout if timeout is not None else original_timeout

    return _action_start(
        reason=reason,
        name=name,
        command=original_raw_command,
        args=original_raw_args,
        timeout=restart_timeout,
        working_dir=restart_working_dir,
        env=restart_env,
        use_shell=restart_shell,
    )


_SIGNAL_MAP = {
    "SIGTERM": signal.SIGTERM,
    "SIGINT": signal.SIGINT,
    "SIGHUP": signal.SIGHUP,
    "SIGUSR1": signal.SIGUSR1,
    "SIGUSR2": signal.SIGUSR2,
    "SIGKILL": signal.SIGKILL,
}


def _action_signal(reason: str, name: str | None, signal_name: str | None) -> str:
    """Send a signal to a running process."""
    if not name:
        return tool_response(
            tool="process",
            reason=reason,
            data={"error": "Missing required 'name' parameter."},
        )
    if not signal_name:
        return tool_response(
            tool="process",
            reason=reason,
            data={
                "error": "Missing required 'signal_name' parameter. "
                f"Valid: {', '.join(_SIGNAL_MAP.keys())}",
            },
        )

    sig_upper = signal_name.upper()
    if not sig_upper.startswith("SIG"):
        sig_upper = f"SIG{sig_upper}"

    sig = _SIGNAL_MAP.get(sig_upper)
    if sig is None:
        return tool_response(
            tool="process",
            reason=reason,
            data={
                "error": f"Unknown signal '{signal_name}'. "
                f"Valid: {', '.join(_SIGNAL_MAP.keys())}",
            },
        )

    entries = _load_processes()
    entry = entries.get(name)
    if entry is None:
        return tool_response(
            tool="process",
            reason=reason,
            data={"error": f"Process '{name}' not found."},
        )

    pid = entry.get("pid")
    if pid is None or not is_process_running(pid):
        return tool_response(
            tool="process",
            reason=reason,
            data={"error": f"Process '{name}' is not running."},
        )

    try:
        os.kill(pid, sig)
        logger.info(f"Sent {sig_upper} to process '{name}' (PID: {pid})")
        return tool_response(
            tool="process",
            reason=reason,
            data={
                "action": "signal",
                "name": name,
                "signal": sig_upper,
                "pid": pid,
                "message": f"Sent {sig_upper} to '{name}'",
            },
        )
    except OSError as exc:
        return tool_response(
            tool="process",
            reason=reason,
            data={"error": f"Failed to send signal: {exc}"},
        )

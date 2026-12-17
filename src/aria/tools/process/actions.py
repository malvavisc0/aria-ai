"""Action handlers for the process manager tool.

Implements the lifecycle actions (start, stop, status, logs, list,
restart, signal).
"""

from __future__ import annotations

import os
import signal
import threading
from typing import cast

from loguru import logger

from aria.server.process_utils import is_process_running, stop_process_group
from aria.tools import err, tool_response
from aria.tools.process import state
from aria.tools.process.launch import (
    _build_process_env,
    _launch_process,
    _read_log_tail,
    _register_process,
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

# Serializes validate → launch → register (and restart's stop+start) so
# concurrent tool calls cannot launch two processes under one name or
# past the concurrency cap before either registers.
_start_lock = threading.RLock()


def _action_start(
    reason: str,
    name: str | None,
    command: str | None,
    args: list[str] | None,
    timeout: int | None,
    working_dir: str | None,
    env: dict[str, str] | None,
) -> str:
    """Start a new background process."""
    with _start_lock:
        entries = _load_processes()
        error = _validate_start_preconditions(
            reason, name, command, args, timeout, entries
        )
        if error is not None:
            return error
        name = cast(str, name)
        command = cast(str, command)

        try:
            resolved_dir = _resolve_working_dir(working_dir)
        except (FileNotFoundError, NotADirectoryError) as exc:
            return err(
                tool="process",
                reason=reason,
                code="invalid_working_dir",
                message=str(exc),
                how_to_fix="Pass an existing absolute directory as working_dir.",
            )

        proc_env = _build_process_env(env)
        cmd_list = [command] + (args or [])
        full_command = " ".join(cmd_list)

        state._LOG_DIR.mkdir(parents=True, exist_ok=True)
        stdout_log = state._LOG_DIR / f"{name}.log"
        stderr_log = state._LOG_DIR / f"{name}.err"

        try:
            proc = _launch_process(
                cmd_list, resolved_dir, proc_env, stdout_log, stderr_log
            )
            if not _register_process(
                name=name,
                proc=proc,
                command=command,
                args=args,
                resolved_dir=resolved_dir,
                env=env,
                timeout=timeout,
                stdout_log=stdout_log,
                stderr_log=stderr_log,
            ):
                # Another invocation won the name race after validation:
                # kill the just-launched group instead of orphaning it.
                stop_process_group(proc.pid, timeout=2.0)
                return err(
                    tool="process",
                    reason=reason,
                    code="already_running",
                    message=f"Process '{name}' is already running.",
                    how_to_fix="Stop it first, or use a different name.",
                )
            _schedule_timeout(name, proc.pid, timeout)
            # The command line can embed tokens; only the name and pid are
            # generally safe at INFO.
            logger.info(f"Started process '{name}' (PID: {proc.pid})")
            logger.debug(f"Started process '{name}': {full_command}")
            return _start_response(
                name, proc.pid, full_command, resolved_dir, timeout, reason
            )
        except FileNotFoundError:
            return err(
                tool="process",
                reason=reason,
                code="command_not_found",
                message=f"Command not found: {command}",
                how_to_fix="Check the command name or pass its full path.",
            )
        except Exception as exc:
            logger.opt(exception=True).error(f"Failed to start process '{name}'")
            return err(
                tool="process",
                reason=reason,
                code="start_failed",
                message=f"Failed to start process: {exc}",
                how_to_fix="Check the command, working_dir, and env, then retry.",
            )


def _action_stop(reason: str, name: str | None) -> str:
    """Stop a running process (and its whole process group)."""
    if not name:
        return err(
            tool="process",
            reason=reason,
            code="missing_name",
            message="Missing required 'name' parameter.",
            how_to_fix="Pass args.name with the process name.",
        )

    entries = _load_processes()
    entry = entries.get(name)
    if entry is None:
        return err(
            tool="process",
            reason=reason,
            code="process_not_found",
            message=f"Process '{name}' not found.",
            how_to_fix="Use 'list' to see known processes, or 'start' it.",
        )

    pid = entry.get("pid")
    if pid is None or not is_process_running(pid):
        # Already dead — clean up state
        _drop_entry(name, pid)
        return err(
            tool="process",
            reason=reason,
            code="not_running",
            message=f"Process '{name}' is not running.",
            how_to_fix="Start the process first, or use 'status' to check it.",
        )

    _cancel_timeout(name)
    if not stop_process_group(pid, timeout=5):
        if is_process_running(pid):
            return err(
                tool="process",
                reason=reason,
                code="stop_failed",
                message=(
                    f"Process '{name}' (PID: {pid}) did not stop; it is still tracked."
                ),
                how_to_fix="Retry the stop, or send a signal manually.",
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
        return err(
            tool="process",
            reason=reason,
            code="missing_name",
            message="Missing required 'name' parameter.",
            how_to_fix="Pass args.name with the process name.",
        )

    entries = _load_processes()
    entry = entries.get(name)
    if entry is None:
        return err(
            tool="process",
            reason=reason,
            code="process_not_found",
            message=f"Process '{name}' not found.",
            how_to_fix="Use 'list' to see known processes, or 'start' it.",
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
        return err(
            tool="process",
            reason=reason,
            code="missing_name",
            message="Missing required 'name' parameter.",
            how_to_fix="Pass args.name with the process name.",
        )

    entries = _load_processes()
    entry = entries.get(name)
    if entry is None:
        return err(
            tool="process",
            reason=reason,
            code="process_not_found",
            message=f"Process '{name}' not found.",
            how_to_fix="Use 'list' to see known processes, or 'start' it.",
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
            "stdout_file": entry.get("stdout_log", ""),
            "stderr_file": entry.get("stderr_log", ""),
            "hint": (
                "stdout/stderr are tails; read the full logs from "
                "stdout_file/stderr_file with read_file (offset/length)."
            ),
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
) -> str:
    """Restart a process (stop then start with same or new config)."""
    if not name:
        return err(
            tool="process",
            reason=reason,
            code="missing_name",
            message="Missing required 'name' parameter.",
            how_to_fix="Pass args.name with the process name.",
        )

    with _start_lock:
        entries = _load_processes()
        entry = entries.get(name)
        if entry is None:
            return err(
                tool="process",
                reason=reason,
                code="process_not_found",
                message=f"Process '{name}' not found.",
                how_to_fix="Use 'start' to create a new process.",
            )

        original_raw_command = entry.get("raw_command", entry.get("command", ""))
        original_raw_args = entry.get("raw_args")
        original_working_dir = entry.get("working_dir", "")
        original_env = entry.get("env")
        original_timeout = entry.get("timeout")

        pid = entry.get("pid")
        if pid and is_process_running(pid):
            _cancel_timeout(name)
            if not stop_process_group(pid, timeout=5) and is_process_running(pid):
                return err(
                    tool="process",
                    reason=reason,
                    code="stop_failed",
                    message=(
                        f"Process '{name}' (PID: {pid}) did not stop; "
                        "not restarting on top of a live process."
                    ),
                    how_to_fix="Retry the stop, or send a signal manually.",
                )

        _drop_entry(name, pid)

        restart_working_dir = working_dir or original_working_dir
        restart_env = env if env is not None else original_env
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
        return err(
            tool="process",
            reason=reason,
            code="missing_name",
            message="Missing required 'name' parameter.",
            how_to_fix="Pass args.name with the process name.",
        )
    if not signal_name:
        return err(
            tool="process",
            reason=reason,
            code="missing_parameter",
            message="Missing required 'signal_name' parameter.",
            how_to_fix=f"Valid signals: {', '.join(_SIGNAL_MAP.keys())}.",
        )

    sig_upper = signal_name.upper()
    if not sig_upper.startswith("SIG"):
        sig_upper = f"SIG{sig_upper}"

    sig = _SIGNAL_MAP.get(sig_upper)
    if sig is None:
        return err(
            tool="process",
            reason=reason,
            code="invalid_signal",
            message=f"Unknown signal '{signal_name}'.",
            how_to_fix=f"Valid signals: {', '.join(_SIGNAL_MAP.keys())}.",
        )

    entries = _load_processes()
    entry = entries.get(name)
    if entry is None:
        return err(
            tool="process",
            reason=reason,
            code="process_not_found",
            message=f"Process '{name}' not found.",
            how_to_fix="Use 'list' to see known processes, or 'start' it.",
        )

    pid = entry.get("pid")
    if pid is None or not is_process_running(pid):
        return err(
            tool="process",
            reason=reason,
            code="not_running",
            message=f"Process '{name}' is not running.",
            how_to_fix="Start the process first, or use 'status' to check it.",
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
        return err(
            tool="process",
            reason=reason,
            code="signal_failed",
            message=f"Failed to send signal: {exc}",
            how_to_fix="Check the signal name and that the process is still running.",
        )

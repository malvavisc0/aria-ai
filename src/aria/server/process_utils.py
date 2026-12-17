"""Shared utilities for process management.

This module provides common functions for managing external processes,
including state persistence, process checking, and graceful shutdown.
"""

import json
import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

from loguru import logger


def _is_zombie(pid: int) -> bool:
    """True when /proc shows the process as a zombie (state ``Z``).

    ``comm`` can contain spaces and parentheses, so the state is read after
    the last ``)``. Without /proc (non-Linux) a live-looking pid is trusted.
    """
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return False
    fields = stat.rpartition(")")[2].split()
    return bool(fields) and fields[0] == "Z"


def process_start_time(pid: int) -> int | None:
    """Return the kernel start time (jiffies) of *pid*, or None.

    Linux only (reads ``/proc/<pid>/stat``); the start time is the cheap
    identity check that survives PID reuse — after a reboot, or when the
    original process exits, an unrelated process can hold the same PID,
    and signalling it would kill an innocent process.
    """
    try:
        with open(f"/proc/{pid}/stat") as f:
            # comm can contain spaces/parens: everything after the last ')'
            # is the fields we need; start time is field 22 overall, i.e.
            # index 19 after the split.
            fields = f.read().rsplit(")", 1)[-1].split()
        return int(fields[19])
    except (OSError, ValueError, IndexError):
        return None


def same_process_identity(pid: int, start_time: int | None) -> bool:
    """True when *pid* still refers to the process started at *start_time*.

    When *start_time* is None (unknown origin), the check falls back to
    "is running" — legacy state files without identity keep working.
    """
    if not is_process_running(pid):
        return False
    if start_time is None:
        return True
    actual = process_start_time(pid)
    return actual is not None and actual == start_time


def is_process_running(pid: int) -> bool:
    """Check if a process with the given PID is running.

    Zombies count as not running: ``os.kill(pid, 0)`` succeeds on an
    exited-but-unreaped process, so a finished job would otherwise report
    "running" forever (nothing reaps jobs started in-process). No waitpid
    happens here — reaping a child that a live ``Popen`` owns would mask
    its exit code from the owner (vLLM, docling).

    Args:
        pid: Process ID to check.

    Returns:
        True if the process is running, False otherwise.
    """
    try:
        os.kill(pid, 0)  # Signal 0 doesn't kill, just checks existence
    except (OSError, ProcessLookupError):
        return False
    return not _is_zombie(pid)


def load_state(pid_file: Path) -> dict[str, Any]:
    """Load process state from a JSON file.

    Args:
        pid_file: Path to the JSON state file.

    Returns:
        Dictionary with the loaded state, or empty dict if file doesn't
        exist, can't be read, or doesn't hold a JSON object.
    """
    if not pid_file.exists():
        return {}
    try:
        with open(pid_file) as f:
            data = json.load(f)
    except (json.JSONDecodeError, KeyError, ValueError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def save_state(pid_file: Path, data: dict[str, Any]) -> None:
    """Save process state to a JSON file.

    Creates parent directories if needed. The write is atomic
    (unique temp file + rename) so a concurrent reader never sees a
    torn file and two writers (API + CLI) never clobber each other's
    temp file.

    Args:
        pid_file: Path to the JSON state file.
        data: State dictionary to persist.
    """
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=pid_file.parent,
        prefix=f".{pid_file.name}.",
        suffix=".tmp",
    )
    tmp_file = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp_file, pid_file)
    finally:
        tmp_file.unlink(missing_ok=True)


def clear_state(pid_file: Path) -> None:
    """Clear the state file if it exists.

    Args:
        pid_file: Path to the JSON state file.
    """
    try:
        pid_file.unlink(missing_ok=True)
    except OSError as exc:
        logger.debug(f"Could not clear state file {pid_file}: {exc}")


def stop_process(pid: int, timeout: float = 10.0) -> bool:
    """Stop a process by PID with graceful shutdown.

    Sends SIGTERM first, then SIGKILL if the process doesn't stop
    within the timeout period.

    Args:
        pid: Process ID to stop.
        timeout: Maximum seconds to wait for graceful shutdown.

    Returns:
        True if the process was stopped, False if it wasn't running.
    """
    if not is_process_running(pid):
        return False

    try:
        os.kill(pid, signal.SIGTERM)
        start_time = time.time()
        while time.time() - start_time < timeout:
            if not is_process_running(pid):
                return True
            time.sleep(0.1)
        # Force kill if still running
        os.kill(pid, signal.SIGKILL)
        # Wait for process to actually terminate (max 2 seconds)
        kill_start = time.time()
        while time.time() - kill_start < 2.0:
            if not is_process_running(pid):
                return True
            time.sleep(0.1)
        # Process still running after SIGKILL (zombie?)
        return False
    except ProcessLookupError:
        return True  # Process already gone


def pids_on_port(port: int) -> list[int]:
    """Return PIDs of processes listening on *port* (via ``lsof``).

    Returns an empty list when ``lsof`` is unavailable or finds nothing.
    Only works on POSIX systems where ``lsof`` is installed.
    """
    try:
        result = subprocess.run(
            ["lsof", "-ti", f":{port}", "-sTCP:LISTEN"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return []
    if result.returncode != 0:
        return []
    return [int(p) for p in result.stdout.strip().split() if p.strip()]


def stop_port_listeners(
    port: int,
    name: str,
    progress: Callable[[str], None] | None = None,
    timeout: float = 5.0,
) -> None:
    """Stop any process group listening on *port* (SIGTERM → SIGKILL).

    External safety net for detached child servers that can outlive the
    parent web UI when its own teardown is cut short. No-op when nothing
    is listening on the port.

    Args:
        port: TCP port to inspect.
        name: Human-readable service name for the progress message.
        progress: Optional callback for human-readable progress messages.
        timeout: Maximum seconds to wait for graceful shutdown per process.
    """
    pids = pids_on_port(port)
    if not pids:
        return
    if progress:
        progress(f"Stopping {name} servers…")
    for pid in pids:
        # The listener's PID is not necessarily its PGID (only processes
        # started with start_new_session lead their group). killpg(pid)
        # on a non-leader would either miss the process entirely or, far
        # worse, signal an unrelated group whose PGID matches this PID —
        # so resolve the group and fall back to a plain stop.
        try:
            pgid = os.getpgid(pid)
        except (ProcessLookupError, PermissionError, OSError):
            continue
        if pgid == pid:
            stop_process_group(pgid, timeout=timeout)
        else:
            stop_process(pid, timeout=timeout)


def stop_process_group(pid: int, timeout: float = 10.0) -> bool:
    """Stop an entire process group by sending signals to the group leader.

    Use this for processes started with ``start_new_session=True`` where
    the PID equals the PGID. Sends SIGTERM to the entire group first,
    then SIGKILL if processes don't stop within the timeout.

    Args:
        pid: Process (group leader) ID — also used as the PGID.
        timeout: Maximum seconds to wait for graceful shutdown.

    Returns:
        True if the group was stopped, False if no process was found.
    """
    # Signal the group even when the leader itself is dead: surviving
    # members keep the PGID alive, and killpg still reaches them — a
    # dead leader must not orphan live children.
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return True  # the whole group is gone
    except PermissionError:
        return stop_process(pid, timeout)

    start_time = time.time()
    while time.time() - start_time < timeout:
        if not _group_alive(pid):
            return True
        time.sleep(0.1)

    # Force kill entire group
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass

    kill_start = time.time()
    while time.time() - kill_start < 2.0:
        if not _group_alive(pid):
            return True
        time.sleep(0.1)

    return False


def _group_alive(pgid: int) -> bool:
    """True when any process still runs under process group *pgid*.

    ``killpg(pgid, 0)`` fails with ESRCH exactly when the group has no
    members left. (procps ``ps -g`` selects by session id or group NAME,
    not PGID, so it cannot answer this question on Linux.)
    """
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        # PermissionError (another user's group) or an unprobeable
        # system: conservatively treat the group as alive.
        return True
    return True

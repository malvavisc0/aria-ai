"""Process-state persistence and log cleanup for the process manager tool.

Process state is persisted to ``data/processes.json`` so the manager
can track processes started by other invocations (e.g. CLI to agent).
stdout/stderr are redirected to log files so child processes survive
parent exit.

A finished process stays in state as a tombstone for a grace period —
its status and logs stay readable and frontends can show it as done —
and is pruned with its logs the next time state is loaded after the
grace period passes, so the file and the Background list do not fill
up with old "done" rows.
"""

from __future__ import annotations

import math
import os
import signal
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

from loguru import logger

from aria.config.folders import Data, Debug
from aria.server.process_utils import (
    is_process_running,
    load_state,
    save_state,
    stop_process_group,
)

try:
    import fcntl
except ImportError:  # pragma: no cover — POSIX-only
    fcntl = None  # type: ignore[assignment] — non-POSIX platforms have no fcntl

# State file for cross-invocation persistence
_STATE_FILE = Data.path / "processes.json"

# Directory for stdout/stderr log files — under ~/.aria/logs/processes/
_LOG_DIR = Debug.path / "processes"

# How long a finished process stays listed (and keeps its log files).
_TOMBSTONE_SECONDS = 600


@contextmanager
def _state_lock() -> Iterator[None]:
    """Serialize read-modify-write cycles on the process state file."""
    lock_path = _STATE_FILE.with_suffix(".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "w") as lock_fh:
        if fcntl is not None:
            fcntl.flock(lock_fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(lock_fh, fcntl.LOCK_UN)


_T = TypeVar("_T")


def _mutate_processes(mutate: Callable[[dict[str, dict]], _T]) -> _T:
    """Apply *mutate* to a fresh state snapshot under the state lock.

    Every mutation re-reads the file instead of writing back a stale
    snapshot, so a process registered by a concurrent invocation (CLI vs.
    agent — the module's core use case) survives the write.
    """
    with _state_lock():
        entries = dict(load_state(_STATE_FILE).get("processes", {}))
        result = mutate(entries)
        save_state(_STATE_FILE, {"processes": entries})
        return result


# Pending auto-kill timers by process name. Both arming paths (fresh
# start, resumed window) share one registry so cancelling by name always
# reaches the timer that is actually armed.
_kill_timers: dict[str, threading.Timer] = {}


def _cancel_timeout(name: str) -> None:
    """Cancel a pending auto-kill timer for *name*, if any."""
    timer = _kill_timers.pop(name, None)
    if timer is not None:
        timer.cancel()


def _reap_if_owned(name: str, pid: int) -> bool:
    """Kill the group and drop the entry only while its pid still matches.

    Timer callbacks re-read state under the lock first: a process
    restarted under the same name is never orphaned — its entry and its
    log files survive a timer armed for its predecessor.

    Returns:
        Whether the entry was still *pid*'s and was reaped.
    """
    with _state_lock():
        fresh = dict(load_state(_STATE_FILE).get("processes", {}))
        entry = fresh.get(name)
        if entry is None or entry.get("pid") != pid:
            return False
        fresh.pop(name, None)
        save_state(_STATE_FILE, {"processes": fresh})
    logger.warning(f"Process '{name}' (PID: {pid}) exceeded its timeout — reaping")
    if is_process_running(pid):
        _kill_group(pid)
    _cleanup_logs(name)
    return True


def _schedule_timeout(name: str, pid: int, timeout: int | None) -> None:
    """Arm — or, for a non-positive *timeout*, cancel — the auto-kill timer."""
    _cancel_timeout(name)
    if timeout is None or timeout <= 0:
        return
    timer = threading.Timer(timeout, _reap_if_owned, args=(name, pid))
    timer.daemon = True
    _kill_timers[name] = timer
    timer.start()


def _load_processes() -> dict[str, dict]:
    """Load persisted process entries, expiring finished ones.

    A dead entry is stamped with ``exited_at`` the first time it is seen
    and pruned once that stamp is older than ``_TOMBSTONE_SECONDS``.
    Changes are persisted against a fresh read so a process started
    concurrently (by the agent or another invocation) survives the write.

    A persisted ``timeout`` is honored across invocations: an entry past
    its deadline is reaped (killed if still alive), and one still inside
    its window gets its auto-kill timer rescheduled here.
    """
    entries = dict(load_state(_STATE_FILE).get("processes", {}))
    now = time.time()
    stamped: dict[str, tuple[int | None, float]] = {}
    expired: dict[str, object] = {}
    reschedule: dict[str, tuple[int, int]] = {}
    for name, entry in entries.items():
        pid = entry.get("pid")
        timeout = entry.get("timeout")
        if isinstance(pid, int) and isinstance(timeout, (int, float)) and timeout > 0:
            started_at = _entry_started_at(entry)
            deadline = (started_at or now) + timeout
            if now >= deadline:
                if _reap_if_owned(name, pid):
                    entries.pop(name, None)
                continue
            if is_process_running(pid):
                # ceil + floor-of-1: a process inside its last second must
                # still get reaped, and a 0.4s remainder must not become
                # a "no timeout" reschedule.
                reschedule[name] = (pid, max(1, math.ceil(deadline - now)))
                continue
        if isinstance(pid, int) and is_process_running(pid):
            continue
        exited_at = entry.get("exited_at")
        if not isinstance(exited_at, (int, float)):
            stamped[name] = (pid, now)
        elif now - exited_at > _TOMBSTONE_SECONDS:
            expired[name] = pid
    if stamped or expired:
        _persist_reap(stamped, expired)
    for name in expired:
        entries.pop(name, None)
    for name in stamped:
        if name in entries:
            entries[name]["exited_at"] = now
    for name, (pid, remaining) in reschedule.items():
        _schedule_timeout(name, pid, remaining)
    return entries


def _entry_started_at(entry: dict[str, Any]) -> float | None:
    """Parse the entry's ``started_at`` ISO timestamp as a unix time."""
    raw = entry.get("started_at")
    if not isinstance(raw, str):
        return None
    try:
        started = datetime.fromisoformat(raw)
        if started.tzinfo is None:
            started = started.replace(tzinfo=timezone.utc)
        return started.timestamp()
    except ValueError:
        return None


def _kill_group(pid: int) -> None:
    """SIGKILL the whole process group, falling back to a graceful stop."""
    try:
        os.killpg(pid, signal.SIGKILL)
    except OSError:
        stop_process_group(pid, timeout=2.0)


def _persist_reap(
    stamped: dict[str, tuple[int | None, float]], expired: dict[str, object]
) -> None:
    """Apply observed deaths and expiries to a fresh read and save it.

    Only entries whose pid still matches are touched, so a concurrent
    restart under the same name is left alone.
    """
    with _state_lock():
        fresh = dict(load_state(_STATE_FILE).get("processes", {}))
        changed = False
        for name, (pid, when) in stamped.items():
            entry = fresh.get(name)
            if (
                entry is not None
                and entry.get("pid") == pid
                and "exited_at" not in entry
            ):
                entry["exited_at"] = when
                changed = True
        for name, pid in expired.items():
            entry = fresh.get(name)
            if entry is not None and entry.get("pid") == pid:
                fresh.pop(name, None)
                _cleanup_logs(name)
                changed = True
        if changed:
            save_state(_STATE_FILE, {"processes": fresh})


def _save_processes(entries: dict[str, dict]) -> None:
    """Overwrite persisted process state (seeding/clearing; tests)."""
    save_state(_STATE_FILE, {"processes": entries})


def _cleanup_logs(name: str) -> None:
    """Remove log files for a process.

    A name containing path separators can never have been registered, but
    the guard keeps cleanup from unlinking anything outside the log dir.
    """
    if Path(name).name != name:
        return
    for suffix in (".log", ".err"):
        log_file = _LOG_DIR / f"{name}{suffix}"
        try:
            log_file.unlink(missing_ok=True)
        except OSError:
            logger.opt(exception=True).debug(f"Could not remove log file {log_file}")

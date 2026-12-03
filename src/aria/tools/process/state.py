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

import time

from aria.config.folders import Data, Debug
from aria.server.process_utils import is_process_running, load_state, save_state

# State file for cross-invocation persistence
_STATE_FILE = Data.path / "processes.json"

# Directory for stdout/stderr log files — under ~/.aria/logs/processes/
_LOG_DIR = Debug.path / "processes"

# How long a finished process stays listed (and keeps its log files).
_TOMBSTONE_SECONDS = 600


def _load_processes() -> dict[str, dict]:
    """Load persisted process entries, expiring finished ones.

    A dead entry is stamped with ``exited_at`` the first time it is seen
    and pruned once that stamp is older than ``_TOMBSTONE_SECONDS``.
    Changes are persisted against a fresh read so a process started
    concurrently (by the agent or another invocation) survives the write.
    """
    entries = dict(load_state(_STATE_FILE).get("processes", {}))
    now = time.time()
    stamped: dict[str, tuple[int | None, float]] = {}
    expired: set[str] = set()
    for name, entry in entries.items():
        pid = entry.get("pid")
        if isinstance(pid, int) and is_process_running(pid):
            continue
        exited_at = entry.get("exited_at")
        if not isinstance(exited_at, (int, float)):
            stamped[name] = (pid, now)
        elif now - exited_at > _TOMBSTONE_SECONDS:
            expired.add(name)
    if stamped or expired:
        _persist_reap(stamped, expired)
    for name in expired:
        entries.pop(name, None)
    for name in stamped:
        if name in entries:
            entries[name]["exited_at"] = now
    return entries


def _persist_reap(
    stamped: dict[str, tuple[int | None, float]], expired: set[str]
) -> None:
    """Apply observed deaths and expiries to a fresh read and save it.

    Only entries whose pid still matches are touched, so a concurrent
    restart under the same name is left alone.
    """
    fresh = dict(load_state(_STATE_FILE).get("processes", {}))
    changed = False
    for name, (pid, when) in stamped.items():
        entry = fresh.get(name)
        if entry is not None and entry.get("pid") == pid and "exited_at" not in entry:
            entry["exited_at"] = when
            changed = True
    for name in expired:
        if fresh.pop(name, None) is not None:
            _cleanup_logs(name)
            changed = True
    if changed:
        save_state(_STATE_FILE, {"processes": fresh})


def _save_processes(entries: dict[str, dict]) -> None:
    """Persist process entries to disk."""
    save_state(_STATE_FILE, {"processes": entries})


def _cleanup_logs(name: str) -> None:
    """Remove log files for a process."""
    for suffix in (".log", ".err"):
        log_file = _LOG_DIR / f"{name}{suffix}"
        try:
            if log_file.exists():
                log_file.unlink()
        except OSError:
            pass

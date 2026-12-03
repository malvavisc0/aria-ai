"""Read-only view of the background jobs started with ``ax processes``.

Frontends (TUI, REPL) show these so the user can see what Aria left
running. Nothing here starts, stops, or signals a process; the only side
effect is reaping the zombie a finished in-process job leaves behind
(no ``Popen`` owns those, so nobody else can).
"""

from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass
from datetime import UTC, datetime

from aria.server.process_utils import is_process_running
from aria.tools.process.state import _load_processes


@dataclass(frozen=True, slots=True)
class Job:
    """One managed background process."""

    name: str
    command: str
    running: bool
    started_at: datetime | None
    stdout_log: str


def _reap(pid: object) -> bool:
    """Return whether *pid* is alive, reaping its zombie if we are the parent.

    ``os.kill(pid, 0)`` succeeds on zombies, so liveness goes through
    ``is_process_running`` first; a dead child of this process is then
    collected with a non-blocking waitpid (foreign pids raise and pass).
    """
    if not isinstance(pid, int):
        return False
    if is_process_running(pid):
        return True
    # Not our child, or already collected.
    with contextlib.suppress(OSError):
        os.waitpid(pid, os.WNOHANG)
    return False


def _started(value: object) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        started = datetime.fromisoformat(value)
    except ValueError:
        return None
    return started if started.tzinfo else started.replace(tzinfo=UTC)


def list_jobs() -> list[Job]:
    """Return managed jobs, running ones first, newest first within each group."""
    jobs = [
        Job(
            name=name,
            command=str(entry.get("command", "")),
            running=_reap(entry.get("pid")),
            started_at=_started(entry.get("started_at")),
            stdout_log=str(entry.get("stdout_log", "")),
        )
        for name, entry in _load_processes().items()
    ]
    oldest = datetime.min.replace(tzinfo=UTC)
    jobs.sort(key=lambda job: job.started_at or oldest, reverse=True)
    jobs.sort(key=lambda job: not job.running)
    return jobs


def elapsed(job: Job, now: datetime | None = None) -> str:
    """Compact age since start: ``42s``, ``7m``, ``3h``, ``2d``."""
    if job.started_at is None:
        return ""
    seconds = max(0, int(((now or datetime.now(UTC)) - job.started_at).total_seconds()))
    for unit, size in (("d", 86_400), ("h", 3_600), ("m", 60)):
        if seconds >= size:
            return f"{seconds // size}{unit}"
    return f"{seconds}s"

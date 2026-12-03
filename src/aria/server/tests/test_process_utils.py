"""Liveness semantics of ``is_process_running``.

These tests spawn real children of the test runner on purpose: zombie
detection cannot be faked without a real unreaped child.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

from aria.server.process_utils import _is_zombie, is_process_running


def _proc_state(pid: int) -> str:
    """State field of /proc/<pid>/stat, empty when the entry is gone."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return ""
    fields = stat.rpartition(")")[2].split()
    return fields[0] if fields else ""


def _wait_for_state(pid: int, state: str, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _proc_state(pid) == state:
            return
        time.sleep(0.02)
    raise AssertionError(f"pid {pid} never reached state {state!r}")


def test_zombie_counts_as_not_running_and_is_detected() -> None:
    """A child that exited but was not reaped must not report as running."""
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    pid = proc.pid
    del proc  # Drop the reference: nobody reaps the child for us.
    try:
        _wait_for_state(pid, "Z")
        assert _is_zombie(pid)
        assert is_process_running(pid) is False
    finally:
        os.waitpid(pid, 0)  # Collect the zombie so the runner stays clean.


def test_live_child_reports_running() -> None:
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"])
    try:
        _wait_for_state(proc.pid, "S")  # Sleeping, i.e. alive.
        assert is_process_running(proc.pid) is True
        assert not _is_zombie(proc.pid)
    finally:
        proc.kill()
        proc.wait()


def test_missing_pid_is_not_running() -> None:
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    dead_pid = child.pid
    child.wait()  # Reaped: the pid is gone for good.
    assert is_process_running(dead_pid) is False

"""The read-only background-job view over ``ax processes`` state."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from datetime import UTC, datetime, timedelta

from aria.core.jobs import Job, elapsed, list_jobs
from aria.tools.process.functions import process


def test_jobs_report_running_and_exited_processes_running_first() -> None:
    process(
        "test", action="start", name="done", command=sys.executable, args=["-c", "pass"]
    )
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        process(
            "test",
            action="start",
            name="sleeper",
            command=sys.executable,
            args=["-c", "import time; time.sleep(30)"],
        )
        for _ in range(50):
            jobs = {job.name: job for job in list_jobs()}
            if not jobs["done"].running:
                break
            subprocess.run([sys.executable, "-c", "import time; time.sleep(0.05)"])
        jobs = list_jobs()
        assert [job.name for job in jobs] == ["sleeper", "done"]
        assert jobs[0].running and not jobs[1].running
        assert jobs[0].stdout_log.endswith("sleeper.log")
    finally:
        process("test", action="stop", name="sleeper")
        sleeper.send_signal(signal.SIGTERM)
        sleeper.wait()


def test_no_state_means_no_jobs() -> None:
    assert list_jobs() == []


def test_elapsed_is_compact() -> None:
    now = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)

    def job(seconds: int) -> Job:
        return Job("j", "c", True, now - timedelta(seconds=seconds), "")

    assert [elapsed(job(s), now) for s in (5, 75, 7200, 200_000)] == [
        "5s",
        "1m",
        "2h",
        "2d",
    ]
    assert elapsed(Job("j", "c", True, None, ""), now) == ""
    assert os.environ["ARIA_HOME"]  # The suite runs against a sandboxed home.

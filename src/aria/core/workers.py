"""Worker supervision helpers shared by CLI and TUI frontends."""

from __future__ import annotations

from collections.abc import AsyncIterator

from aria.supervision.snapshot import WorkerView, find_supervised_workers
from aria.supervision.watch import watch_worker


def worker_ids(thread_id: str) -> list[str]:
    """Return the supervised worker ids for *thread_id*."""
    return find_supervised_workers(thread_id)


async def watch_worker_events(worker_id: str) -> AsyncIterator[WorkerView]:
    """Yield ``WorkerView`` snapshots until the worker reaches a terminal state."""
    async for view in watch_worker(worker_id):
        yield view

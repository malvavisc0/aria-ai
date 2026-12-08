"""Periodic knowledge-hub reindex.

A polling watcher rather than an inotify dependency: ``reindex()`` already
skips unchanged files by mtime/size, so a periodic pass is cheap and works
on every platform and deployment (Docker bind mounts included).
"""

from __future__ import annotations

import asyncio
import os

from loguru import logger

from aria.core.state import _state


async def watch_loop(interval: float) -> None:
    """Reindex the knowledge hub every *interval* seconds until cancelled."""
    from aria.server.knowledge_hub import KnowledgeHubIndexer

    delay = max(30.0, float(interval))
    logger.info(f"Knowledge watcher started (every {delay:.0f}s)")
    while True:
        await asyncio.sleep(delay)
        current = _state.digest_task
        if current is not None and not current.done():
            logger.debug("Knowledge watcher skipped: a reindex is already running")
            continue
        from aria.server.digest_lease import active_digest

        lease = active_digest()
        if lease is not None and lease.get("pid") != os.getpid():
            logger.debug(
                "Knowledge watcher skipped: another process holds the digest lease"
            )
            continue
        try:
            result = await KnowledgeHubIndexer().reindex()
            indexed = result.get("indexed", 0)
            if indexed:
                logger.info(f"Knowledge watcher indexed {indexed} chunk(s)")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(f"Knowledge watcher reindex failed: {exc}")

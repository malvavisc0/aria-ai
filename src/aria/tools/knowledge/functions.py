"""Knowledge hub management functions (ax family 'knowledge')."""

from __future__ import annotations

import asyncio
from typing import Any

from sqlalchemy import func, select

from aria.config.api import KnowledgeHub
from aria.tools import Reason, err, ok
from aria.tools._output import persist_items
from aria.tools.decorators import log_tool_call
from aria.tools.knowledge.models import KnowledgeIndexStateModel

_TOOL = "knowledge"


def _index_status() -> dict[str, Any]:
    """Read indexed-file count, skipped files, and last index time from state."""
    from aria.tools.database import get_tools_database

    db = get_tools_database()
    db.create_tables()
    with db.get_session() as session:
        indexed_count = session.execute(
            select(func.count())
            .select_from(KnowledgeIndexStateModel)
            .where(KnowledgeIndexStateModel.state == "indexed")
        ).scalar_one()
        skipped_rows = (
            session.execute(
                select(KnowledgeIndexStateModel).where(
                    KnowledgeIndexStateModel.state == "skipped"
                )
            )
            .scalars()
            .all()
        )
        last_at = session.execute(
            select(func.max(KnowledgeIndexStateModel.indexed_at))
        ).scalar_one()
    skipped = [
        {"path": r.path, "reason": r.skip_reason, "size": r.size} for r in skipped_rows
    ]
    return {
        "indexed_files": indexed_count,
        "skipped": skipped,
        "last_index_at": last_at.isoformat() if last_at is not None else None,
    }


@log_tool_call
async def knowledge_status(reason: Reason) -> str:
    """Show knowledge hub index status.

    Args:
        reason: Required. Brief explanation of why you need the status.

    Returns:
        JSON with ``enabled``, ``dir``, ``collection``,
        ``docling_installed``, ``digesting``, ``indexed_files``,
        ``skipped`` (per-file skip reasons), and ``last_index_at``.
    """
    # Lazy: only status calls need the docling install probe and the
    # digest lease; is_installed() stats the filesystem and active_digest()
    # reads a lease file, so both run in the worker thread below.
    from aria.scripts.docling import is_installed
    from aria.server.digest_lease import active_digest

    def _sync_status() -> dict[str, Any]:
        return {
            "docling_installed": is_installed(),
            "digesting": active_digest() is not None,
        }

    data: dict[str, Any] = {
        "enabled": KnowledgeHub.enabled,
        "dir": KnowledgeHub.dir,
        "collection": "aria_knowledge",
    }
    # Both probes are blocking (SQL session, filesystem stats): keep them
    # off the event loop.
    data.update(await asyncio.to_thread(_sync_status))
    data.update(await asyncio.to_thread(_index_status))
    return ok(tool=_TOOL, reason=reason, data=data)


@log_tool_call
async def knowledge_search(
    reason: Reason,
    query: str,
    top_k: int | None = None,
) -> str:
    """Search the knowledge hub for chunks relevant to *query*.

    This is the agent-autonomous counterpart to explicit grounding: the
    model decides when the user's documents are worth consulting.

    Args:
        reason: Required. Brief explanation of why you are searching.
        query: Natural-language query; matched against indexed documents.
        top_k: Maximum chunks to return (default from config, capped at 20).

    Returns:
        JSON with ``results`` (``content``, ``source``, ``score``), the
        resolved ``query``/``top_k``, and a ``hint``. Errors use stable
        codes (``hub_disabled``, ``missing_query``, ``retrieval_timeout``).
    """
    if not KnowledgeHub.enabled:
        return err(
            tool=_TOOL,
            reason=reason,
            code="hub_disabled",
            message="Knowledge hub is disabled",
            how_to_fix="Set ARIA_KNOWLEDGE_ENABLED=true and add documents.",
        )
    if not query.strip():
        return err(
            tool=_TOOL,
            reason=reason,
            code="missing_query",
            message="query cannot be empty",
            how_to_fix="Pass a non-empty natural-language query.",
        )
    from aria.server.knowledge_hub import KnowledgeHubIndexer

    limit = top_k if top_k is not None else KnowledgeHub.top_k
    limit = max(1, min(int(limit), 20))
    try:
        hits = await asyncio.wait_for(
            KnowledgeHubIndexer().query(query, limit), timeout=30.0
        )
    except TimeoutError:
        return err(
            tool=_TOOL,
            reason=reason,
            code="retrieval_timeout",
            message="Knowledge retrieval timed out after 30s",
            how_to_fix="Retry, or run knowledge status to check the indexer.",
        )
    preview, results_file, shortened = persist_items(
        _TOOL, "search", hits, wide_preview=True
    )
    data: dict[str, object] = {
        "query": query,
        "count": len(hits),
        "top_k": limit,
        "results": preview,
        "preview_count": len(preview),
        "preview_truncated": shortened,
        "hint": (
            "Cite the source field when using these excerpts."
            if hits
            else "No matching chunks. The hub may be empty or still indexing."
        ),
    }
    if results_file:
        data["results_file"] = results_file
        data["hint"] = (
            "The full chunks are in results_file (JSONL); read them with "
            "read_file (offset/length)."
        )
    return ok(tool=_TOOL, reason=reason, data=data)


@log_tool_call
async def knowledge_reindex(reason: Reason, force: bool = False) -> str:
    """Trigger a re-index of the knowledge hub documents directory.

    Args:
        reason: Required. Brief explanation of why you are re-indexing.
        force: Re-index files even when unchanged since the last run.

    Returns:
        JSON with ``indexed`` (file count) and ``skipped`` (per-file skip
        reasons). Errors use stable codes (``hub_disabled``,
        ``reindex_failed``).
    """
    from aria.server.knowledge_hub import KnowledgeHubIndexer

    if not KnowledgeHub.enabled:
        return err(
            tool=_TOOL,
            reason=reason,
            code="hub_disabled",
            message="Knowledge hub is disabled",
        )
    result = await KnowledgeHubIndexer().reindex(force=force)
    failure = result.get("error")
    if failure:
        return err(
            tool=_TOOL,
            reason=reason,
            code="reindex_failed",
            message=str(failure),
            how_to_fix=(
                "Check the knowledge hub settings and that the embedding "
                "service is running, then retry."
            ),
        )
    return ok(tool=_TOOL, reason=reason, data=result)

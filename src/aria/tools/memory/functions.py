"""Memory store tool for persistent key-value storage."""

from __future__ import annotations

import uuid

from aria.tools import Reason, err, ok
from aria.tools._output import persist_items
from aria.tools.decorators import log_tool_call
from aria.tools.identity import effective_agent_id

from .database import MemoryDatabase, get_database

_TOOL = "memory"
_DEFAULT_AGENT_ID = "aria"


@log_tool_call
def memory(
    reason: Reason,
    action: str,
    key: str | None = None,
    value: str | None = None,
    tags: list[str] | None = None,
    entry_id: str | None = None,
    query: str | None = None,
    max_results: int = 10,
    agent_id: str | None = None,
) -> str:
    """Persistent key-value memory store across conversations.

    When to use:
        - Use this to remember facts, preferences, or context that must
          persist across conversations (e.g., user's preferred language,
          project naming conventions).
        - Use this to store learned information for future recall.
        - Do NOT use this for notes that only matter within the current
          task; keep those in the conversation or a workspace file.

    Why:
        Memory entries survive server restarts and conversation
        boundaries. This is the tool for long-term memory.

    Actions:
        - "store": Save a new entry (requires key and value).
        - "recall": Retrieve an entry by key (requires key).
        - "search": Search entries by query string (requires query).
        - "list": List all entries (optional tag filter).
        - "update": Update an existing entry (requires entry_id and value).
        - "delete": Remove an entry (requires entry_id).

    Args:
        reason: Required. Brief explanation of why you are calling this tool (e.g. "Store user's preferred language").
        action: One of: store, recall, search, list, update, delete.
        key: Unique key for the entry (required for store/recall).
        value: Value to store (required for store/update).
        tags: Optional list of tags for categorization.
        entry_id: UUID of entry to update/delete.
        query: Search query for text search.
        max_results: Maximum results for search/list (default: 10).
        agent_id: Agent namespace (resolved per user; do not provide).

    Returns:
        JSON response with action-specific data.

    Important:
        - Data is persisted to SQLite and survives restarts.
        - Use tags to organize entries by category for easier search.
    """
    action = action.lower().strip()
    agent_id = effective_agent_id(_DEFAULT_AGENT_ID) if agent_id is None else agent_id
    db = get_database()

    if action == "store":
        return _action_store(db, reason, agent_id, key, value, tags)
    elif action == "recall":
        return _action_recall(db, reason, agent_id, key)
    elif action == "search":
        return _action_search(db, reason, agent_id, query, max_results)
    elif action == "list":
        return _action_list(db, reason, agent_id, tags, max_results)
    elif action == "update":
        return _action_update(db, reason, agent_id, entry_id, value)
    elif action == "delete":
        return _action_delete(db, reason, agent_id, entry_id)
    else:
        return err(
            tool=_TOOL,
            reason=reason,
            code="INVALID_ACTION",
            message=(
                f"Unknown action '{action}'. "
                "Valid: store, recall, search, list, update, delete"
            ),
            how_to_fix="Use one of: store, recall, search, list, update, delete",
        )


def _action_store(
    db: MemoryDatabase,
    reason: str,
    agent_id: str,
    key: str | None,
    value: str | None,
    tags: list[str] | None,
) -> str:
    """Store a new memory entry."""
    if not key:
        return err(
            tool=_TOOL,
            reason=reason,
            code="MISSING_KEY",
            message="Missing required 'key' parameter.",
            how_to_fix="Provide the 'key' parameter.",
        )
    if value is None:
        return err(
            tool=_TOOL,
            reason=reason,
            code="MISSING_VALUE",
            message="Missing required 'value' parameter.",
            how_to_fix="Provide the 'value' parameter.",
        )

    entry_id = uuid.uuid4().hex
    db.store(entry_id, agent_id, key, value, tags)

    return ok(
        tool=_TOOL,
        reason=reason,
        data={
            "action": "store",
            "entry_id": entry_id,
            "key": key,
            "message": "Memory entry stored successfully",
        },
    )


def _action_recall(
    db: MemoryDatabase,
    reason: str,
    agent_id: str,
    key: str | None,
) -> str:
    """Recall a memory entry by key."""
    if not key:
        return err(
            tool=_TOOL,
            reason=reason,
            code="MISSING_KEY",
            message="Missing required 'key' parameter.",
            how_to_fix="Provide the 'key' parameter.",
        )

    entry = db.recall(agent_id, key)
    if entry is None:
        return ok(
            tool=_TOOL,
            reason=reason,
            data={"action": "recall", "found": False, "key": key},
        )

    return ok(
        tool=_TOOL,
        reason=reason,
        data={"action": "recall", "found": True, **entry},
    )


def _action_search(
    db: MemoryDatabase,
    reason: str,
    agent_id: str,
    query: str | None,
    max_results: int,
) -> str:
    """Search memory entries."""
    if not query:
        return err(
            tool=_TOOL,
            reason=reason,
            code="MISSING_QUERY",
            message="Missing required 'query' parameter.",
            how_to_fix="Provide the 'query' parameter.",
        )

    results = db.search(agent_id, query, max(1, min(int(max_results), 100)))
    preview, results_file, shortened = persist_items(
        _TOOL, "search", results, wide_preview=True
    )
    data: dict[str, object] = {
        "action": "search",
        "query": query,
        "results_count": len(results),
        "results": preview,
        "preview_count": len(preview),
        "preview_truncated": shortened,
    }
    if results_file:
        data["results_file"] = results_file
        data["hint"] = (
            "The full result set is in results_file (JSONL); read it with "
            "read_file (offset/length)."
        )
    return ok(tool=_TOOL, reason=reason, data=data)


def _action_list(
    db: MemoryDatabase,
    reason: str,
    agent_id: str,
    tags: list[str] | None,
    max_results: int,
) -> str:
    """List memory entries, optionally filtered by tags.

    When multiple tags are provided, returns entries matching ALL tags.
    """
    entries = db.list_entries(
        agent_id, tags=tags, max_results=max(1, min(int(max_results), 100))
    )
    preview, results_file, shortened = persist_items(_TOOL, "list", entries)

    data: dict[str, object] = {
        "action": "list",
        "count": len(entries),
        "entries": preview,
        "preview_count": len(preview),
        "preview_truncated": shortened,
    }
    if results_file:
        data["results_file"] = results_file
        data["hint"] = (
            "The full entry list is in results_file (JSONL); read it with "
            "read_file (offset/length)."
        )
    return ok(tool=_TOOL, reason=reason, data=data)


def _action_update(
    db: MemoryDatabase,
    reason: str,
    agent_id: str,
    entry_id: str | None,
    value: str | None,
) -> str:
    """Update an existing memory entry."""
    if not entry_id:
        return err(
            tool=_TOOL,
            reason=reason,
            code="MISSING_ENTRY_ID",
            message="Missing required 'entry_id' parameter.",
            how_to_fix="Provide the 'entry_id' from a previous store/search.",
        )
    if value is None:
        return err(
            tool=_TOOL,
            reason=reason,
            code="MISSING_VALUE",
            message="Missing required 'value' parameter.",
            how_to_fix="Provide the 'value' parameter.",
        )

    success = db.update(entry_id, agent_id, value)
    if not success:
        return err(
            tool=_TOOL,
            reason=reason,
            code="ENTRY_NOT_FOUND",
            message=f"Entry '{entry_id}' not found.",
        )

    return ok(
        tool=_TOOL,
        reason=reason,
        data={
            "action": "update",
            "entry_id": entry_id,
            "message": "Memory entry updated successfully",
        },
    )


def _action_delete(
    db: MemoryDatabase,
    reason: str,
    agent_id: str,
    entry_id: str | None,
) -> str:
    """Delete a memory entry."""
    if not entry_id:
        return err(
            tool=_TOOL,
            reason=reason,
            code="MISSING_ENTRY_ID",
            message="Missing required 'entry_id' parameter.",
            how_to_fix="Provide the 'entry_id' from a previous store/search.",
        )

    success = db.delete(entry_id, agent_id)
    if not success:
        return err(
            tool=_TOOL,
            reason=reason,
            code="ENTRY_NOT_FOUND",
            message=f"Entry '{entry_id}' not found.",
        )

    return ok(
        tool=_TOOL,
        reason=reason,
        data={
            "action": "delete",
            "entry_id": entry_id,
            "message": "Memory entry deleted successfully",
        },
    )

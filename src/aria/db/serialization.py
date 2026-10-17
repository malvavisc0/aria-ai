"""Serialization helpers for the SQLite data layer."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Any

logger = logging.getLogger(__name__)


def _json_dumps_or_none(value: Any) -> str | None:
    """Serialize value to JSON string, returning None for None input."""
    if value is None:
        return None
    return json.dumps(value)


def _json_loads_or(value: Any, default: Any) -> Any:
    """Deserialize JSON string or return default.

    Args:
        value: Value to deserialize (JSON string, already-parsed object, or None)
        default: Default value to return if deserialization fails

    Returns:
        Deserialized object or default value
    """
    if value is None:
        return default
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError as e:
            logger.warning(
                f"Failed to parse JSON value (returning default): "
                f"{value[:100] if len(value) > 100 else value}... Error: {e}"
            )
            return default
    return value


def _parse_iso_timestamp(value: Any) -> datetime | None:
    """Parse an ISO 8601 timestamp string into a timezone-aware datetime."""
    if not isinstance(value, str) or not value.strip():
        return None

    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"

    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        logger.warning(f"Failed to parse timestamp value: {value}")
        return None

    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)

    return parsed


def _to_local_timestamp_string(value: Any) -> Any:
    """Convert ISO timestamps to local-time ISO strings for Chainlit sidebar bucketing.

    Chainlit's frontend groups threads by constructing `new Date(createdAt)` and then
    zeroing local hours before computing day buckets. When timestamps end with `Z`, the
    bucket is based on the user's local timezone. Some SQLite-returned timestamps near
    midnight UTC are therefore grouped into an unexpected day from the user's point of
    view. Returning an explicit local offset keeps the represented wall-clock day aligned
    with the local grouping logic without mutating persisted database values.
    """
    parsed = _parse_iso_timestamp(value)
    if parsed is None:
        return value

    return parsed.astimezone().isoformat(timespec="microseconds")

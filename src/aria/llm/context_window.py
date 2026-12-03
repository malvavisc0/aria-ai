"""Resolve the served context window from an OpenAI-compatible endpoint.

``CHAT_CONTEXT_SIZE`` is only the launch knob for local vLLM; the window the
model actually serves can differ (model cap, GPU KV-cache clamping, or a
remote endpoint's own limits), so the ``GET {base}/models`` payload is the
authoritative source.
"""

from __future__ import annotations

from typing import Any

import httpx
from loguru import logger

_WINDOW_FIELDS = ("max_model_len", "context_length", "max_context_length")


def _entry_window(entry: dict[str, Any]) -> int | None:
    for field in _WINDOW_FIELDS:
        value = entry.get(field)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    return None


def resolve_window(payload: Any, model: str) -> int | None:
    """Return the window a parsed ``/models`` payload advertises for ``model``.

    Prefers vLLM's ``max_model_len``, falling back to OpenRouter-style
    ``context_length`` and ``max_context_length``. The model is matched by
    ``id`` or ``root``; a single-model endpoint is accepted even when the
    name differs.

    Args:
        payload: Parsed JSON body of a ``GET {api_base}/models`` response.
        model: Model id as requested in chat completions.

    Returns:
        The advertised window in tokens, or ``None`` when the payload
        names no window for the model.
    """
    entries = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        return None
    models = [entry for entry in entries if isinstance(entry, dict)]
    wanted = model.lower()
    entry = next(
        (
            item
            for item in models
            if str(item.get("id", "")).lower() == wanted
            or str(item.get("root", "")).lower() == wanted
        ),
        None,
    )
    if entry is None and len(models) == 1:
        entry = models[0]
    window = _entry_window(entry) if entry is not None else None
    if window is None:
        logger.debug(f"models payload advertises no context window for {model!r}")
    return window


async def fetch_context_window(
    api_base: str,
    model: str,
    *,
    api_key: str = "",
    timeout: float = 5.0,
    client: httpx.AsyncClient | None = None,
) -> int | None:
    """Return the context window the endpoint serves for ``model``.

    Fetches ``GET {api_base}/models`` and delegates the payload parsing to
    :func:`resolve_window` (which see for the matching rules). Use
    ``resolve_window`` directly when a ``/models`` payload is already in
    hand.

    Args:
        api_base: OpenAI-compatible base URL, e.g. ``http://host:8000/v1``.
        model: Model id as requested in chat completions.
        api_key: Bearer token, when the endpoint requires one.
        timeout: Request timeout in seconds (used only when *client* is
            ``None``).
        client: Pre-created ``httpx`` client for connection reuse.

    Returns:
        The advertised window in tokens, or ``None`` when the endpoint is
        unreachable or names no window for the model.
    """
    url = f"{api_base.rstrip('/')}/models"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        if client is not None:
            response = await client.get(url, headers=headers)
        else:
            async with httpx.AsyncClient(timeout=timeout) as owned:
                response = await owned.get(url, headers=headers)
        response.raise_for_status()
        payload = response.json()
    except Exception as exc:
        logger.debug(f"context window probe failed for {url}: {exc}")
        return None
    return resolve_window(payload, model)

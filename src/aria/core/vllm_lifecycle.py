"""vLLM server helpers for the Aria runtime lifecycle."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from typing import Any
from urllib.parse import urlsplit

from loguru import logger

from aria.config.api import Vllm as VllmConfig
from aria.config.folders import Data as DataConfig
from aria.config.models import Chat as ChatConfig
from aria.core.state import _state
from aria.llm import fetch_context_window, get_chat_llm, resolve_window


async def _probe_remote_vllm(
    api_url: str, timeout: float = 10.0
) -> tuple[bool, dict[str, Any] | None]:
    """Best-effort health probe of a remote OpenAI-compatible endpoint.

    vLLM exposes ``/health`` at the server root, while OpenAI-compatible
    providers only expose ``{base}/models``. Accept either a 200 from the
    root health endpoint or an authenticated 200 from the models endpoint.
    Returns the parsed ``/models`` payload when the probe answered there,
    so the context-window resolver can reuse it instead of refetching.
    """
    # Lazy: httpx is only needed when remote mode is actually probed.
    import httpx

    parts = urlsplit(api_url)
    origin = f"{parts.scheme}://{parts.netloc}"
    base = api_url.rstrip("/")
    candidates = [
        (f"{origin}/health", {}, False),
        (
            f"{base}/models",
            {"Authorization": f"Bearer {VllmConfig.api_key}"},
            True,
        ),
    ]
    last_error: str | None = None
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            for url, headers, is_models in candidates:
                try:
                    resp = await client.get(url, headers=headers)
                except Exception as exc:
                    last_error = f"{url}: {exc}"
                    continue
                if resp.status_code == 200:
                    logger.info(f"Remote vLLM endpoint reachable at {url}")
                    payload = None
                    if is_models:
                        try:
                            payload = resp.json()
                        except ValueError:
                            logger.debug(f"models endpoint returned non-JSON: {url}")
                    return True, payload
                last_error = f"{url} answered HTTP {resp.status_code}"
    except Exception as exc:
        last_error = str(exc)
    logger.warning(f"Remote vLLM health probe failed: {last_error}")
    return False, None


def _init_chat_llm() -> None:
    """Initialize the chat LLM client (requires vLLM to be healthy)."""
    _state.llm = get_chat_llm(
        api_base=ChatConfig.api_url,
        model=ChatConfig.model,
        api_key=VllmConfig.api_key,
    )


async def _resolve_context_window(preloaded: dict[str, Any] | None = None) -> None:
    """Record the context window the chat endpoint actually serves.

    ``CHAT_CONTEXT_SIZE`` only describes how local vLLM was launched; the
    ``/models`` payload is what the served model allows (after model caps
    and GPU KV clamping) and what a remote endpoint actually permits.
    The chat LLM instance is synced too, so llama-index internals see the
    served window instead of the launch-time config guess. *preloaded* is
    a ``/models`` payload the remote health probe already fetched.
    """
    if preloaded is not None:
        window = resolve_window(preloaded, ChatConfig.model)
    else:
        window = await fetch_context_window(
            ChatConfig.api_url, ChatConfig.model, api_key=VllmConfig.api_key
        )
    _state.context_window = window
    if window:
        if _state.llm is not None:
            _state.llm.context_window = window
        logger.info(f"Chat model serves a {window:,}-token context window")
    else:
        logger.debug(
            "Chat endpoint advertised no context window; "
            "consumers fall back to CHAT_CONTEXT_SIZE"
        )


async def _cancel_embed_task(embed_task: asyncio.Task[None]) -> None:
    """Cancel the concurrent embeddings load and swallow its fallout.

    The caller is already aborting startup; the embed result is worthless.
    ``CancelledError`` from this specific task must not propagate (it would
    look like an outer cancellation), so it is absorbed here deliberately.
    """
    embed_task.cancel()
    with suppress(asyncio.CancelledError):
        await embed_task
    if not embed_task.cancelled():
        logger.debug(
            f"Embeddings load ended with {embed_task.exception()!r}; "
            "discarded during startup abort"
        )


def _consume_skip_vllm_sentinel() -> bool:
    sentinel = DataConfig.path / "skip_vllm_shutdown"
    if not sentinel.is_file():
        return False
    try:
        sentinel.unlink()
    except OSError as exc:
        logger.warning(f"Failed to remove vLLM shutdown sentinel '{sentinel}': {exc}")
    return True


def _stop_vllm_servers(skip_vllm: bool) -> None:
    if not _state.vllm_manager:
        return
    try:
        _state.vllm_manager.stop_all(skip_vllm=skip_vllm)
        if skip_vllm:
            logger.info("vLLM servers left running (--skip-vllm)")
        else:
            logger.info("All vLLM servers stopped")
    except Exception as exc:
        logger.error(f"Error stopping vLLM servers: {exc}")

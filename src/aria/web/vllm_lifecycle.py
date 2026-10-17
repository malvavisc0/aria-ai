"""vLLM server helpers for the Aria web UI lifecycle."""

from __future__ import annotations

import asyncio

from loguru import logger

from aria.config.api import Vllm as VllmConfig
from aria.config.folders import Data as DataConfig
from aria.config.models import Chat as ChatConfig
from aria.llm import get_chat_llm
from aria.web.state import _state


async def _probe_remote_vllm(api_url: str, timeout: float = 10.0) -> bool:
    """Best-effort health probe of a remote vLLM endpoint.

    Returns True if the endpoint responded (any HTTP status), False if the
    connection could not be established.  A non-200 is still considered
    "reachable" — the server is up even if still loading models.
    """
    import httpx

    health_url = api_url.rstrip("/") + "/health"
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            await client.get(health_url)
        logger.info(f"Remote vLLM endpoint reachable at {health_url}")
        return True
    except Exception as e:
        logger.warning(f"Remote vLLM health probe failed for {health_url}: {e}")
        return False


def _init_chat_llm() -> None:
    """Initialize the chat LLM client (requires vLLM to be healthy)."""
    _state.llm = get_chat_llm(
        api_base=ChatConfig.api_url,
        model=ChatConfig.model,
        api_key=VllmConfig.api_key,
    )


async def _cancel_embed_task(embed_task) -> None:
    embed_task.cancel()
    try:
        await embed_task
    except (asyncio.CancelledError, Exception):
        pass


def _consume_skip_vllm_sentinel() -> bool:
    sentinel = DataConfig.path / "skip_vllm_shutdown"
    if not sentinel.is_file():
        return False
    try:
        sentinel.unlink()
    except OSError:
        pass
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
    except Exception as e:
        logger.error(f"Error stopping vLLM servers: {e}")

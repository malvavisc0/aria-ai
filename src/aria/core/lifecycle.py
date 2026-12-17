"""Runtime startup and shutdown for CLI, TUI, and API frontends.

This module owns logging/tracing, the native store, embeddings, vLLM, the
agent workflow, and the optional browser server.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any, Protocol

from loguru import logger

from aria.config.api import KnowledgeHub
from aria.config.api import Vllm as VllmConfig
from aria.config.folders import Debug as DebugConfig
from aria.config.models import Chat as ChatConfig
from aria.core.logging_setup import _init_logging, _remove_log_sinks
from aria.core.startup import (
    cleanup_orphaned_collections,
    init_agent_workflows,
    init_database,
    init_vector_db,
    load_embeddings_sync,
    warn_low_history_ratio,
)
from aria.core.state import _state
from aria.core.tracing import init_tracing
from aria.core.vllm_lifecycle import (
    _cancel_embed_task,
    _consume_skip_vllm_sentinel,
    _init_chat_llm,
    _probe_remote_vllm,
    _resolve_context_window,
    _stop_vllm_servers,
)
from aria.server.vllm import VllmServerManager

_startup_lock = asyncio.Lock()


class StartupError(RuntimeError):
    """Raised when the runtime cannot reach a usable state."""


ProgressFn = Callable[[str], None]


@asynccontextmanager
async def _startup_step(progress: ProgressFn | None, label: str) -> AsyncIterator[None]:
    """Report one startup phase, aborting the runtime when it fails.

    A failed phase must not leak the store, log sinks, vLLM, or the
    browser, and it must leave a ``startup_error`` debug file — so every
    step routes its exceptions through :func:`_abort_startup`.
    """
    if progress is not None:
        progress(f"{label}...")
    started = time.monotonic()
    try:
        yield
    except Exception as exc:
        if progress is not None:
            progress(f"{label}: failed after {time.monotonic() - started:.1f}s")
        await _abort_startup(exc, label)
    else:
        if progress is not None:
            progress(f"{label}: done in {time.monotonic() - started:.1f}s")


def _is_chat_vllm_healthy(timeout: float = 2.0) -> bool:
    """Return True if the local vLLM chat server responds 200 on /health."""
    # Lazy: stdlib probe used only on the local-adopt path.
    from urllib.request import urlopen

    port = ChatConfig.get_port()
    try:
        with urlopen(f"http://localhost:{port}/health", timeout=timeout) as resp:
            return resp.status == 200
    except OSError:
        return False


_ADOPT_PROBE_RETRIES = 5
_ADOPT_PROBE_INTERVAL = 2.0


def _wait_for_chat_vllm_healthy() -> bool:
    for attempt in range(_ADOPT_PROBE_RETRIES):
        if _is_chat_vllm_healthy():
            return True
        # No sleep after the final probe: a failed adopt path should not
        # burn an extra interval before the real start_all() begins.
        if attempt < _ADOPT_PROBE_RETRIES - 1:
            time.sleep(_ADOPT_PROBE_INTERVAL)
    return False


def _init_vllm_servers() -> None:
    """Start configured vLLM servers, adopting a healthy pre-started one."""
    _state.vllm_manager = VllmServerManager()
    if _wait_for_chat_vllm_healthy():
        _state.vllm_adopted = True
        logger.info(
            "vLLM chat server already healthy on port "
            f"{ChatConfig.get_port()} — adopting existing process, "
            "skipping redundant start_all()"
        )
        logger.info("All vLLM servers ready")
        return
    _state.vllm_adopted = False
    _state.vllm_manager.start_all()
    logger.info("All vLLM servers ready")


async def _start_local_vllm_with_embeddings(embed_task: asyncio.Task[None]) -> None:
    try:
        logger.info("Starting vLLM inference servers...")
        await asyncio.to_thread(_init_vllm_servers)
    except Exception as exc:
        await _cancel_embed_task(embed_task)
        await _abort_startup(exc, "vLLM")


async def _start_remote_vllm_with_embeddings(
    embed_task: asyncio.Task[None],
) -> dict[str, Any] | None:
    logger.info(
        "Remote vLLM mode — skipping local server startup "
        f"(endpoint: {ChatConfig.api_url})"
    )
    ready, models_payload = await _probe_remote_vllm(ChatConfig.api_url)
    if ready:
        return models_payload
    await _cancel_embed_task(embed_task)
    await _abort_startup(
        RuntimeError(f"Remote vLLM endpoint not reachable at {ChatConfig.api_url}"),
        "vLLM",
    )


def _init_critical_infra_sync(*, console_logs: bool) -> None:
    """Synchronous body of :func:`_init_critical_infra` (runs in a thread)."""
    DebugConfig.path.mkdir(parents=True, exist_ok=True)
    DebugConfig.startup_error_path.unlink(missing_ok=True)

    init_tracing()
    _init_logging(console=console_logs)
    logger.info("Starting Aria runtime...")

    init_database()
    logger.info("Native conversation store ready")


async def _init_critical_infra(*, console_logs: bool) -> None:
    await asyncio.to_thread(_init_critical_infra_sync, console_logs=console_logs)


async def _finalize_subsystems(embed_task: asyncio.Task[None]) -> None:
    try:
        await embed_task
        logger.info("Embeddings model loaded")
    except Exception as exc:
        logger.error(f"Embeddings model failed to load: {exc}")
        await _abort_startup(exc, "embeddings")


def _log_reindex_result(task: asyncio.Task[dict[str, object]]) -> None:
    if task.cancelled():
        return
    exc = task.exception()
    if exc:
        logger.error(f"Knowledge hub startup reindex failed: {exc}")
        return
    result = task.result()
    indexed = result.get("indexed", 0)
    skipped = result.get("skipped", [])
    skipped_count = len(skipped) if isinstance(skipped, list) else 0
    if indexed or skipped_count:
        logger.info(
            f"Knowledge hub ready — indexed {indexed} chunk(s)"
            + (f", skipped {skipped_count} file(s)" if skipped_count else "")
        )
    else:
        logger.info("Knowledge hub ready — no new files to index")


async def _safe_init_chat_llm() -> bool:
    try:
        logger.info("Initializing chat LLM client...")
        _init_chat_llm()
        return True
    except Exception as exc:
        logger.warning(f"Chat LLM client failed to initialize: {exc}.")
        return False


async def _safe_init_vector_db() -> None:
    try:
        logger.info("Initializing vector database...")
        await asyncio.to_thread(init_vector_db)
    except Exception as exc:
        logger.warning(f"Vector database failed to initialize: {exc}.")


async def _safe_init_agent_workflows() -> None:
    try:
        logger.info("Initializing agent workflows...")
        await asyncio.to_thread(init_agent_workflows)
    except Exception as exc:
        logger.warning(f"Agent workflows failed to initialize: {exc}.")


async def _safe_init_browser() -> None:
    try:
        await _init_browser()
    except Exception as exc:
        logger.warning(f"Browser failed to start: {exc}.")


async def _init_browser() -> None:
    """Start the browser if available."""
    # Lazy: config classes re-evaluate env on import; defer to call time.
    from aria.config.api import Browser

    if Browser.is_available():
        from aria.tools.browser.manager import BrowserManager, set_browser_manager

        binary = Browser.get_binary_path()
        if binary:
            browser_mgr = BrowserManager(
                binary, port=Browser.port, stealth=Browser.stealth
            )
            if await browser_mgr.start():
                _state.browser_manager = browser_mgr
                set_browser_manager(browser_mgr)
                logger.info("Browser started successfully")
            else:
                logger.warning("Browser failed to start — browser tools disabled")
    else:
        logger.info("Browser not installed — browser tools disabled")


class _Stoppable(Protocol):
    async def stop(self) -> None: ...


async def _stop_safely(manager: _Stoppable) -> None:
    """Stop *manager*, logging instead of raising during teardown paths."""
    try:
        await manager.stop()
    except Exception as exc:
        logger.warning(f"Failed to stop {type(manager).__name__}: {exc}")


async def _cleanup_on_failure() -> None:
    if _state.browser_manager:
        await _stop_safely(_state.browser_manager)
        # The tools-layer contextvar must not keep pointing at the
        # stopped browser, exactly like the normal stop path.
        from aria.tools.browser.manager import set_browser_manager

        set_browser_manager(None)
        _state.browser_manager = None
    if _state.vllm_manager:
        try:
            await asyncio.to_thread(_state.vllm_manager.stop_all)
        except Exception as exc:
            logger.warning(f"Failed to stop vLLM servers: {exc}")
        _state.vllm_manager = None
    if _state.store is not None:
        try:
            await asyncio.to_thread(_state.store.dispose)
        except Exception as exc:
            logger.warning(f"Failed to dispose conversation store: {exc}")
        _state.store = None
    if _state.db_engine:
        try:
            await asyncio.to_thread(_state.db_engine.dispose)
        except Exception as exc:
            logger.warning(f"Failed to dispose database engine: {exc}")
        _state.db_engine = None
    _remove_log_sinks()


async def _abort_startup(exc: Exception, phase: str) -> None:
    """Record the failure, tear everything down, and raise StartupError."""
    await asyncio.to_thread(_write_startup_error, phase, exc)
    # opt(exception=...) works inside and outside except blocks alike.
    logger.opt(exception=exc).error(f"Failed to start Aria runtime ({phase}): {exc}")
    await _cleanup_on_failure()
    raise StartupError(f"{phase}: {exc}") from exc


def _write_startup_error(phase: str, exc: Exception) -> None:
    """Persist the failing phase and error for post-mortem inspection."""
    DebugConfig.path.mkdir(parents=True, exist_ok=True)
    DebugConfig.startup_error_path.write_text(
        f"phase={phase}\nerror={exc}\n",
        encoding="utf-8",
    )


async def _stop_browser() -> None:
    if not _state.browser_manager:
        return
    try:
        await _state.browser_manager.stop()
        logger.info("Browser stopped")
    except Exception as exc:
        logger.error(f"Error stopping browser: {exc}")
    finally:
        from aria.tools.browser.manager import set_browser_manager

        set_browser_manager(None)
        _state.browser_manager = None


async def _reset_app_state() -> None:
    """Reset state fields and dispose the store/engine off the loop."""
    _state.vllm_manager = None
    _state.llm = None
    _state.context_window = None
    _state.embeddings = None
    _state.vector_db = None
    _state.agents_workflow = None
    _state.prompt_enhancer = None
    _state.vllm_adopted = False
    _state.digest_task = None
    _state.knowledge_watch_task = None
    _state.schedule_task = None
    _state.startup_complete = False
    if _state.store is not None:
        await asyncio.to_thread(_state.store.dispose)
        _state.store = None
    if _state.db_engine:
        await asyncio.to_thread(_state.db_engine.dispose)
        _state.db_engine = None


async def _cancel_task(task: asyncio.Task | None, name: str) -> None:
    """Cancel one background task and wait briefly for it to stop."""
    if task is None or task.done():
        return
    task.cancel()
    done, _ = await asyncio.wait([task], timeout=20)
    if not done:
        logger.warning(f"{name} did not stop within 20s")


async def _cancel_digest_task() -> None:
    task = _state.digest_task
    if task is None or task.done():
        return
    task.cancel()
    done, _ = await asyncio.wait([task], timeout=30)
    if not done:
        logger.warning(
            "Knowledge hub digest did not stop within 30s — "
            "proceeding with shutdown (docling child may be orphaned)"
        )


async def startup(
    *,
    console_logs: bool = False,
    progress: ProgressFn | None = None,
    start_background: bool = False,
) -> None:
    """Initialize the runtime once. Safe to call from any frontend.

    ``progress`` receives short human-readable phase messages so interactive
    frontends can show what is happening during a slow startup.
    """
    async with _startup_lock:
        if _state.startup_complete:
            return

        startup_started = time.monotonic()
        embed_task: asyncio.Task[None] | None = None
        try:
            async with _startup_step(progress, "Opening conversation database"):
                await _init_critical_infra(console_logs=console_logs)

            warn_low_history_ratio()

            async with _startup_step(progress, "Checking local models"):
                from aria.server.knowledge_hub import preload_reranker_sync
                from aria.server.lifecycle import ensure_models_downloaded

                loop = asyncio.get_running_loop()

                def _model_progress(message: str) -> None:
                    if progress is not None:
                        loop.call_soon_threadsafe(progress, message)

                await asyncio.to_thread(
                    ensure_models_downloaded,
                    _model_progress if progress is not None else None,
                )
                await asyncio.to_thread(preload_reranker_sync)

            logger.info("Loading embeddings model (concurrent with vLLM)...")
            embed_started = time.monotonic()
            if progress is not None:
                progress(
                    "Loading embeddings model on CPU "
                    "(first load can take a few seconds)..."
                )
            embed_task = asyncio.create_task(asyncio.to_thread(load_embeddings_sync))

            models_payload: dict[str, Any] | None = None
            if VllmConfig.remote:
                async with _startup_step(progress, "Checking remote LLM endpoint"):
                    models_payload = await _start_remote_vllm_with_embeddings(
                        embed_task
                    )
            else:
                async with _startup_step(progress, "Starting local vLLM"):
                    await _start_local_vllm_with_embeddings(embed_task)

            if not embed_task.done() and progress is not None:
                progress("Waiting for embeddings model...")
            await _finalize_subsystems(embed_task)
            if progress is not None:
                progress(
                    f"Embeddings model ready ({time.monotonic() - embed_started:.1f}s)"
                )

            llm_ready = False
            async with _startup_step(progress, "Initializing chat client"):
                llm_ready = await _safe_init_chat_llm()
            if llm_ready:
                async with _startup_step(progress, "Resolving context window"):
                    await _resolve_context_window(models_payload)

            async with _startup_step(progress, "Opening vector database"):
                await _safe_init_vector_db()
            async with _startup_step(progress, "Cleaning orphaned vector collections"):
                await asyncio.to_thread(cleanup_orphaned_collections)

            if llm_ready and _state.llm is not None:
                async with _startup_step(progress, "Loading agent tools"):
                    await _safe_init_agent_workflows()

            async with _startup_step(progress, "Starting browser"):
                await _safe_init_browser()

            if KnowledgeHub.enabled:
                # Lazy: chromadb-backed indexer only loads when the hub is on.
                from aria.server.knowledge_hub import KnowledgeHubIndexer
                from aria.tools.database import get_tools_database

                await asyncio.to_thread(lambda: get_tools_database().create_tables())
                logger.info(
                    f"Knowledge hub enabled — indexing '{KnowledgeHub.dir}' "
                    "in the background"
                )
                if progress is not None:
                    progress("Knowledge hub: indexing in background")
                task = asyncio.create_task(KnowledgeHubIndexer().reindex())
                task.add_done_callback(_log_reindex_result)
                _state.digest_task = task
                if KnowledgeHub.watch:
                    from aria.server.knowledge_watch import watch_loop

                    _state.knowledge_watch_task = asyncio.create_task(
                        watch_loop(KnowledgeHub.watch_interval)
                    )
            else:
                logger.info(
                    "Knowledge hub disabled — set ARIA_KNOWLEDGE_ENABLED=true to "
                    "index your documents for grounded answers"
                )
                if progress is not None:
                    progress("Knowledge hub disabled")

            if start_background:
                from aria.tools.research.scheduler import schedule_loop

                _state.schedule_task = asyncio.create_task(schedule_loop())
        except StartupError:
            # An abort inside a step already cleaned everything up.
            raise
        except Exception as exc:
            # Phases outside a _startup_step (embed load, knowledge hub,
            # scheduler) must tear the runtime down exactly like step
            # failures, and the embed loader must not keep running.
            if embed_task is not None:
                await _cancel_embed_task(embed_task)
            await _abort_startup(exc, "startup")

        _state.startup_complete = True
        DebugConfig.startup_error_path.unlink(missing_ok=True)
        logger.info("Aria runtime startup complete")
        if progress is not None:
            progress(f"Startup complete in {time.monotonic() - startup_started:.1f}s")


def _stop_vllm_servers_with_skip() -> None:
    """Stop vLLM off the loop; the sentinel stat/unlink belongs in the thread."""
    _stop_vllm_servers(_resolve_vllm_shutdown_skip())


async def shutdown() -> None:
    """Stop runtime resources. Safe to call more than once."""
    if _state.store is None and not _state.startup_complete:
        return
    logger.info("Shutting down Aria runtime...")
    await _cancel_task(_state.schedule_task, "Research scheduler")
    await _cancel_task(_state.knowledge_watch_task, "Knowledge watcher")
    await _cancel_digest_task()
    await _stop_browser()
    await asyncio.to_thread(_stop_vllm_servers_with_skip)
    await _reset_app_state()
    logger.info("Aria runtime shutdown complete")
    _remove_log_sinks()


def _resolve_vllm_shutdown_skip() -> bool:
    """Decide whether the runtime shutdown should leave vLLM running.

    The ``--skip-vllm`` sentinel is one-shot: it is consumed by the first
    shutdown that actually manages a vLLM server (otherwise a stale file
    would silence an unrelated later session). ``vllm_adopted`` marks a
    server this runtime did not start, so it is left for its owner to stop.
    """
    if not _state.vllm_manager:
        return False
    return _consume_skip_vllm_sentinel() or _state.vllm_adopted

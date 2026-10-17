"""Application lifecycle handlers for the Aria web UI.

This module provides startup and shutdown handlers that are invoked
by Chainlit when the application starts and stops. It manages:
- Database initialization (SQLite, ChromaDB)
- LLM and embeddings model setup
- vLLM server management
- Browser automation (Lightpanda)
- Logging configuration
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Protocol

from loguru import logger

from aria.config.api import KnowledgeHub
from aria.config.api import Vllm as VllmConfig
from aria.config.folders import Debug as DebugConfig
from aria.config.models import Chat as ChatConfig
from aria.server.vllm import VllmServerManager
from aria.web.logging_setup import _init_logging, _remove_log_sinks, _sinks
from aria.web.startup_infra import (
    _cleanup_orphaned_collections,
    _init_agent_workflows,
    _init_database,
    _init_storage_mount,
    _init_vector_db,
    _load_embeddings_sync,
    _sweep_orphaned_storage,
    _warn_low_history_ratio,
)
from aria.web.state import _state
from aria.web.tracing import init_tracing
from aria.web.vllm_lifecycle import (
    _cancel_embed_task,
    _consume_skip_vllm_sentinel,
    _init_chat_llm,
    _probe_remote_vllm,
    _stop_vllm_servers,
)


def _is_chat_vllm_healthy(timeout: float = 2.0) -> bool:
    """Return True if the local vLLM chat server responds 200 on /health.

    Mirrors the local-mode branch of ``aria.cli.server._is_vllm_healthy``
    without pulling in Typer/CLI dependencies. Used by the web lifecycle
    to skip a redundant ``start_all()`` when the CLI already launched
    vLLM (otherwise ``start_all()``'s preflight port check would SIGTERM
    the healthy instance and reload the model from scratch).
    """
    from urllib.request import urlopen

    port = ChatConfig.get_port()
    try:
        with urlopen(f"http://localhost:{port}/health", timeout=timeout) as resp:
            return resp.status == 200
    except OSError:
        return False


# A healthy vLLM can briefly miss a 2s /health probe under GPU load (e.g.
# while the web UI's concurrent embeddings load hammers the device).  Tear-down
# on a single transient miss would SIGTERM a working server — and if it is
# mid-GPU-op (uninterruptible D state) the kill fails, orphaning it.  Probe a
# few times before deciding the pre-started vLLM is actually gone.
_ADOPT_PROBE_RETRIES = 5
_ADOPT_PROBE_INTERVAL = 2.0


def _wait_for_chat_vllm_healthy() -> bool:
    """Retry the chat vLLM health probe before falling back to start_all."""
    for _ in range(_ADOPT_PROBE_RETRIES):
        if _is_chat_vllm_healthy():
            return True
        time.sleep(_ADOPT_PROBE_INTERVAL)
    return False


def _init_vllm_servers() -> None:
    """Start all configured vLLM inference servers.

    If the chat vLLM server is already healthy on the configured port
    (e.g. started by the CLI or GUI before launching the web UI), adopt its
    tracked PIDs and skip ``start_all()``. This prevents the preflight
    port check from killing the healthy instance and reloading the
    model a second time (~12s of wasted work + log-file overwrite).

    The adopt decision retries the health probe a few times: a single
    transient timeout (common under GPU load during startup) must not
    trigger a destructive restart of a working server.
    """
    _state.vllm_manager = VllmServerManager()
    if _wait_for_chat_vllm_healthy():
        logger.info(
            "vLLM chat server already healthy on port "
            f"{ChatConfig.get_port()} — adopting existing process, "
            "skipping redundant start_all()"
        )
        logger.info("All vLLM servers ready")
        return
    _state.vllm_manager.start_all()
    logger.info("All vLLM servers ready")


async def _start_local_vllm_with_embeddings(embed_task) -> bool:
    try:
        logger.info("Starting vLLM inference servers...")
        await asyncio.to_thread(_init_vllm_servers)
        return True
    except Exception as e:
        await _cancel_embed_task(embed_task)
        await _abort_startup(e, "vLLM")
        return False


async def _start_remote_vllm_with_embeddings(embed_task) -> bool:
    logger.info(
        "Remote vLLM mode — skipping local server startup "
        f"(endpoint: {ChatConfig.api_url})"
    )
    if await _probe_remote_vllm(ChatConfig.api_url):
        return True
    await _cancel_embed_task(embed_task)
    await _abort_startup(
        RuntimeError(f"Remote vLLM endpoint not reachable at {ChatConfig.api_url}"),
        "vLLM",
    )
    return False


async def _init_critical_infra() -> None:
    from chainlit.config import FILES_DIRECTORY

    FILES_DIRECTORY.mkdir(parents=True, exist_ok=True)
    DebugConfig.path.mkdir(parents=True, exist_ok=True)
    DebugConfig.startup_error_path.unlink(missing_ok=True)

    init_tracing()
    _init_logging()
    logger.info("Starting Aria web UI...")

    _init_storage_mount()
    logger.info("Initializing database...")
    _init_database()
    await _sweep_orphaned_storage()


async def _finalize_subsystems(embed_task) -> bool:
    """Await the embeddings load, returning True on success.

    Embeddings are required — without them ``AppState.is_initialized()``
    never returns True and every message fails with a confusing
    "not fully initialized" error.  Fail fast instead of limping along.
    """
    try:
        await embed_task
        logger.info("Embeddings model loaded")
        return True
    except Exception as e:
        logger.error(f"Embeddings model failed to load: {e}")
        await _abort_startup(e, "embeddings")
        return False


def _log_reindex_result(task: asyncio.Task[dict[str, object]]) -> None:
    """Report the fire-and-forget startup reindex outcome."""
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
    """Initialize chat LLM client, returning True on success."""
    try:
        logger.info("Initializing chat LLM client...")
        _init_chat_llm()
        return True
    except Exception as e:
        logger.warning(f"Chat LLM client failed to initialize: {e}.")
        return False


async def _safe_init_vector_db() -> None:
    try:
        logger.info("Initializing vector database...")
        _init_vector_db()
    except Exception as e:
        logger.warning(f"Vector database failed to initialize: {e}.")


async def _safe_init_agent_workflows() -> None:
    try:
        logger.info("Initializing agent workflows...")
        _init_agent_workflows()
    except Exception as e:
        logger.warning(f"Agent workflows failed to initialize: {e}.")


async def _safe_init_browser() -> None:
    try:
        await _init_browser()
    except Exception as e:
        logger.warning(f"Browser failed to start: {e}.")


async def _safe_init_voice() -> None:
    try:
        await _init_voice()
    except Exception as e:
        logger.warning(f"Voice failed to start: {e}.")


async def on_app_startup_handler() -> None:
    """Initialize the application on startup.

    Called by Chainlit when the application starts. Orchestrates a
    sequence of initialization steps. Critical infrastructure
    (logging, storage, database, vLLM startup) failures are fatal and
    trigger a full rollback. Non-critical subsystems (vector database,
    browser) are best-effort.
    """
    # Phase 1 – Critical infrastructure
    try:
        await _init_critical_infra()
    except Exception as e:
        await _abort_startup(e, "critical")

    _warn_low_history_ratio()

    # Phase 2 – vLLM startup
    logger.info("Loading embeddings model (concurrent with vLLM)...")
    embed_task = asyncio.create_task(asyncio.to_thread(_load_embeddings_sync))

    if VllmConfig.remote:
        _vllm_ready = await _start_remote_vllm_with_embeddings(embed_task)
    else:
        _vllm_ready = await _start_local_vllm_with_embeddings(embed_task)

    # Phase 3 – Remaining subsystems
    _embeddings_ready = await _finalize_subsystems(embed_task)
    if not _embeddings_ready:
        return

    _llm_ready = False
    if _vllm_ready:
        _llm_ready = await _safe_init_chat_llm()

    await _safe_init_vector_db()

    _cleanup_orphaned_collections()

    if _llm_ready and _state.llm is not None:
        await _safe_init_agent_workflows()

    await _safe_init_browser()
    await _safe_init_voice()

    if KnowledgeHub.enabled:
        from aria.server.knowledge_hub import KnowledgeHubIndexer
        from aria.tools.database import get_tools_database

        get_tools_database().create_tables()
        logger.info(
            f"Knowledge hub enabled — indexing '{KnowledgeHub.dir}' "
            f"in the background (use the 'Knowledge' slash-action to ground "
            f"answers in your documents)"
        )
        task = asyncio.create_task(KnowledgeHubIndexer().reindex())
        task.add_done_callback(_log_reindex_result)
    else:
        logger.info(
            "Knowledge hub disabled — set ARIA_KNOWLEDGE_ENABLED=true to "
            "index your documents for grounded answers"
        )

    _state.startup_complete = True
    _state.startup_event.set()
    DebugConfig.startup_error_path.unlink(missing_ok=True)
    logger.info("Aria web UI startup complete")


async def _init_browser() -> None:
    """Start the Lightpanda browser if available."""
    from aria.config.api import Lightpanda

    if Lightpanda.is_available():
        from aria.tools.browser.manager import (
            LightpandaManager,
            set_browser_manager,
        )

        binary = Lightpanda.get_binary_path()
        if binary:
            browser_mgr = LightpandaManager(binary, port=Lightpanda.port)
            if await browser_mgr.start():
                _state.browser_manager = browser_mgr
                set_browser_manager(browser_mgr)
                logger.info("Lightpanda browser started successfully")
            else:
                logger.warning(
                    "Lightpanda browser failed to start — browser tools disabled"
                )
    else:
        logger.info("Lightpanda not installed — browser tools disabled")


async def _init_voice() -> None:
    """Start whisper.cpp (STT) and the kokoro TTS server if available."""
    from aria.config.api import Voice

    if not Voice.is_available():
        logger.info("Voice STT not installed — voice features disabled")
        return

    from aria.server.voice import (
        KokoroManager,
        WhisperCppManager,
        set_kokoro_manager,
        set_whisper_manager,
    )

    binary = Voice.get_whisper_binary_path()
    if binary is None:
        return
    whisper = WhisperCppManager(
        binary, Voice.get_whisper_model_path(), Voice.whisper_port
    )
    if await whisper.start():
        _state.voice_manager = whisper
        set_whisper_manager(whisper)
        logger.info("whisper.cpp STT started")
    else:
        logger.warning("whisper.cpp failed to start — voice disabled")
        return

    python_exe = Voice.get_kokoro_python()
    if python_exe is None or not Voice.is_kokoro_available():
        logger.info("kokoro-tts not installed — TTS disabled (STT-only mode)")
        return

    from aria import scripts as scripts_pkg

    server_script = Path(scripts_pkg.__file__).parent / "kokoro_server.py"
    kokoro = KokoroManager(
        server_script=server_script,
        model_path=Voice.get_kokoro_model_path(),
        voices_path=Voice.get_kokoro_voices_path(),
        python_exe=python_exe,
        port=Voice.kokoro_port,
        voice=Voice.kokoro_voice,
        lang=Voice.kokoro_lang,
    )
    if await kokoro.start():
        set_kokoro_manager(kokoro)
        logger.info("kokoro TTS ready")
    else:
        logger.warning("kokoro TTS failed to start — TTS disabled (STT-only mode)")


async def _stop_voice() -> None:
    """Stop the kokoro TTS server and whisper.cpp (both are persistent)."""
    from aria.server.voice import get_kokoro_manager, set_kokoro_manager

    kokoro = get_kokoro_manager()
    if kokoro is not None:
        try:
            await kokoro.stop()
        except Exception as e:
            logger.error(f"Error stopping kokoro server: {e}")
        finally:
            set_kokoro_manager(None)

    if _state.voice_manager:
        try:
            await _state.voice_manager.stop()
            logger.info("whisper.cpp stopped")
        except Exception as e:
            logger.error(f"Error stopping whisper.cpp: {e}")
        finally:
            from aria.server.voice import set_whisper_manager

            set_whisper_manager(None)
            _state.voice_manager = None


class _Stoppable(Protocol):
    """Minimal interface for managers with an async stop()."""

    async def stop(self) -> None: ...


async def _stop_safely(manager: _Stoppable) -> None:
    """Stop a manager, swallowing errors (used by cleanup paths)."""
    try:
        await manager.stop()
    except Exception:
        pass


async def _stop_voice_safely() -> None:
    """Stop both kokoro and whisper managers, swallowing errors."""
    from aria.server.voice import get_kokoro_manager, set_kokoro_manager

    kokoro = get_kokoro_manager()
    if kokoro is not None:
        await _stop_safely(kokoro)
        set_kokoro_manager(None)
    if _state.voice_manager:
        await _stop_safely(_state.voice_manager)


async def _cleanup_on_failure() -> None:
    """Clean up partially initialized resources after startup failure.

    Mirrors the shutdown order in reverse so that resources are freed
    in the correct dependency order.
    """
    if _state.browser_manager:
        await _stop_safely(_state.browser_manager)
        _state.browser_manager = None

    if _state.voice_manager:
        await _stop_voice_safely()
        _state.voice_manager = None

    if _state.vllm_manager:
        try:
            _state.vllm_manager.stop_all()
        except Exception:
            pass
        _state.vllm_manager = None

    if _state.db_engine:
        try:
            _state.db_engine.dispose()
        except Exception:
            pass
        _state.db_engine = None

    # Remove log sinks last so that cleanup logging above is captured.
    if _sinks.log_sink_id is not None:
        logger.remove(_sinks.log_sink_id)
        _sinks.log_sink_id = None
    if _sinks.tool_call_sink_id is not None:
        logger.remove(_sinks.tool_call_sink_id)
        _sinks.tool_call_sink_id = None


async def _abort_startup(exc: Exception, phase: str) -> None:
    """Clean up and terminate startup with a process-fatal exit."""
    DebugConfig.path.mkdir(parents=True, exist_ok=True)
    DebugConfig.startup_error_path.write_text(
        f"phase={phase}\nerror={exc}\n",
        encoding="utf-8",
    )
    logger.exception(f"Failed to start Aria web UI ({phase}): {exc}")
    await _cleanup_on_failure()
    raise SystemExit(1) from exc


async def _stop_browser() -> None:
    if not _state.browser_manager:
        return
    try:
        await _state.browser_manager.stop()
        logger.info("Lightpanda browser stopped")
    except Exception as e:
        logger.error(f"Error stopping Lightpanda browser: {e}")
    finally:
        from aria.tools.browser.manager import set_browser_manager

        set_browser_manager(None)
        _state.browser_manager = None


def _reset_app_state() -> None:
    _state.vllm_manager = None
    _state.llm = None
    _state.embeddings = None
    _state.vector_db = None
    _state.agents_workflow = None
    _state.prompt_enhancer = None
    _state.voice_manager = None
    _state.digest_task = None
    _state.startup_complete = False
    _state.startup_event.clear()
    if _state.db_engine:
        _state.db_engine.dispose()
        _state.db_engine = None


async def _cancel_digest_task() -> None:
    """Cancel the in-flight knowledge-hub digest task, if any.

    The task registers itself on ``_state.digest_task`` (startup reindex
    and ``knowledge_reindex`` tool runs alike). Cancellation lands between
    files: a mid-file cancel waits out the current docling conversion,
    which runs in a worker thread (``asyncio.to_thread``) that
    ``task.cancel()`` cannot interrupt. The 30s bound covers the common
    case; on timeout teardown proceeds anyway and the docling child is
    reparented (accepted residual risk — the external ``aria server stop``
    SIGKILLs after 10s regardless). The lease's ``__aexit__`` releases
    the digest lease on cancellation.
    """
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


async def on_app_shutdown_handler() -> None:
    """Clean up resources on application shutdown.

    Called by Chainlit when the application is shutting down.
    Performs cleanup of:
    - Lightpanda browser
    - Voice servers (whisper.cpp, kokoro TTS)
    - vLLM inference servers
    - Database connections
    - Data layer cache
    - Logging sinks

    Shutdown order matters: the fast child servers (browser, voice) are
    stopped *before* vLLM. vLLM teardown is slow (large model unload) and
    can exhaust the external ``stop`` timeout, getting this process
    SIGKILLed mid-shutdown — anything not yet stopped would leak as an
    orphan.
    """
    logger.info("Shutting down Aria web UI...")

    from aria.web.hooks import reset_data_layer_cache

    reset_data_layer_cache()
    await _cancel_digest_task()
    await _stop_browser()
    await _stop_voice()
    _stop_vllm_servers(_consume_skip_vllm_sentinel())
    _reset_app_state()
    logger.info("Aria web UI shutdown complete")
    _remove_log_sinks()

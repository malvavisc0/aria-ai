"""Runtime startup and shutdown for CLI, TUI, and API frontends.

This module owns logging/tracing, the native store, embeddings, vLLM, the
agent workflow, and the optional browser/voice servers.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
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


@contextmanager
def _startup_step(progress: ProgressFn | None, label: str) -> Iterator[None]:
    """Report one startup phase and how long it took."""
    if progress is not None:
        progress(f"{label}...")
    started = time.monotonic()
    try:
        yield
    except Exception:
        if progress is not None:
            progress(f"{label}: failed after {time.monotonic() - started:.1f}s")
        raise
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
    for _ in range(_ADOPT_PROBE_RETRIES):
        if _is_chat_vllm_healthy():
            return True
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


async def _start_local_vllm_with_embeddings(embed_task: asyncio.Task[None]) -> bool:
    try:
        logger.info("Starting vLLM inference servers...")
        await asyncio.to_thread(_init_vllm_servers)
        return True
    except Exception as exc:
        await _cancel_embed_task(embed_task)
        await _abort_startup(exc, "vLLM")
        return False


async def _start_remote_vllm_with_embeddings(
    embed_task: asyncio.Task[None],
) -> tuple[bool, dict[str, Any] | None]:
    logger.info(
        "Remote vLLM mode — skipping local server startup "
        f"(endpoint: {ChatConfig.api_url})"
    )
    ready, models_payload = await _probe_remote_vllm(ChatConfig.api_url)
    if ready:
        return True, models_payload
    await _cancel_embed_task(embed_task)
    await _abort_startup(
        RuntimeError(f"Remote vLLM endpoint not reachable at {ChatConfig.api_url}"),
        "vLLM",
    )
    return False, None


async def _init_critical_infra(*, console_logs: bool) -> None:
    DebugConfig.path.mkdir(parents=True, exist_ok=True)
    DebugConfig.startup_error_path.unlink(missing_ok=True)

    init_tracing()
    _init_logging(console=console_logs)
    logger.info("Starting Aria runtime...")

    init_database()
    logger.info("Native conversation store ready")


async def _finalize_subsystems(embed_task: asyncio.Task[None]) -> bool:
    try:
        await embed_task
        logger.info("Embeddings model loaded")
        return True
    except Exception as exc:
        logger.error(f"Embeddings model failed to load: {exc}")
        await _abort_startup(exc, "embeddings")
        return False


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
        init_vector_db()
    except Exception as exc:
        logger.warning(f"Vector database failed to initialize: {exc}.")


async def _safe_init_agent_workflows() -> None:
    try:
        logger.info("Initializing agent workflows...")
        init_agent_workflows()
    except Exception as exc:
        logger.warning(f"Agent workflows failed to initialize: {exc}.")


async def _safe_init_browser() -> None:
    try:
        await _init_browser()
    except Exception as exc:
        logger.warning(f"Browser failed to start: {exc}.")


async def _safe_init_voice() -> None:
    try:
        await _init_voice()
    except Exception as exc:
        logger.warning(f"Voice failed to start: {exc}.")


async def _init_browser() -> None:
    """Start the Lightpanda browser if available."""
    # Lazy: config classes re-evaluate env on import; defer to call time.
    from aria.config.api import Lightpanda

    if Lightpanda.is_available():
        from aria.tools.browser.manager import LightpandaManager, set_browser_manager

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
    """Start the configured STT backend and TTS profile if available."""
    # Lazy: config classes re-evaluate env on import; defer to call time.
    from aria.config.api import Voice

    if not Voice.is_available():
        logger.info("Voice STT not installed — voice features disabled")
        return

    from aria.server.voice import (
        KokoroManager,
        ParakeetManager,
        PiperManager,
        WhisperCppManager,
        set_stt_manager,
        set_tts_manager,
    )

    backend = Voice.resolve_stt_backend()
    stt = None
    if backend == "parakeet":
        binary = Voice.get_parakeet_binary_path()
        if binary is not None:
            stt = ParakeetManager(
                binary,
                Voice.get_parakeet_model_path(),
                Voice.whisper_threads,
            )
    elif backend == "whisper-server":
        binary = Voice.get_whisper_binary_path()
        if binary is not None:
            stt = WhisperCppManager(
                binary,
                Voice.get_whisper_model_path(),
                Voice.whisper_port,
                Voice.whisper_threads,
            )
    if stt is not None and await stt.start():
        _state.voice_manager = stt
        set_stt_manager(stt)
        logger.info(f"{backend} STT started")
    elif backend == "parakeet" and Voice.get_whisper_binary_path() is not None:
        # Keep voice usable if the Parakeet model/CLI is broken unexpectedly.
        logger.warning("Parakeet failed to start — falling back to whisper.cpp")
        fallback_binary = Voice.get_whisper_binary_path()
        if fallback_binary is None:
            logger.warning("whisper.cpp binary is missing — voice disabled")
            return
        fallback = WhisperCppManager(
            fallback_binary,
            Voice.get_whisper_model_path(),
            Voice.whisper_port,
            Voice.whisper_threads,
        )
        if await fallback.start():
            _state.voice_manager = fallback
            set_stt_manager(fallback)
            logger.info("whisper-server STT started (fallback)")
        else:
            logger.warning("whisper.cpp failed to start — voice disabled")
            return
    else:
        logger.warning(f"{backend or 'STT'} failed to start — voice disabled")
        return

    engine = Voice.resolve_tts_engine()
    if engine == "piper":
        python_exe = Voice.get_piper_python()
        if python_exe is None:
            logger.info("piper-tts interpreter missing — TTS disabled")
            return
        piper = PiperManager(
            python_exe,
            Voice.get_piper_model_path(),
            Voice.get_piper_config_path(),
        )
        if await piper.start():
            set_tts_manager(piper)
            logger.info("piper TTS ready")
        else:
            logger.warning("Piper TTS failed to start — TTS disabled")
        return

    python_exe = Voice.get_kokoro_python()
    if engine != "kokoro" or python_exe is None or not Voice.is_kokoro_available():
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
        set_tts_manager(kokoro)
        logger.info("kokoro TTS ready")
    else:
        logger.warning("kokoro TTS failed to start — TTS disabled (STT-only mode)")


async def _stop_voice() -> None:
    from aria.server.voice import get_tts_manager, set_stt_manager, set_tts_manager

    tts = get_tts_manager()
    if tts is not None:
        try:
            await tts.stop()
        except Exception as exc:
            logger.error(f"Error stopping TTS backend: {exc}")
        finally:
            set_tts_manager(None)

    if _state.voice_manager:
        try:
            await _state.voice_manager.stop()
            logger.info("STT backend stopped")
        except Exception as exc:
            logger.error(f"Error stopping STT backend: {exc}")
        finally:
            set_stt_manager(None)
            _state.voice_manager = None


class _Stoppable(Protocol):
    async def stop(self) -> None: ...


async def _stop_safely(manager: _Stoppable) -> None:
    """Stop *manager*, logging instead of raising during teardown paths."""
    try:
        await manager.stop()
    except Exception as exc:
        logger.warning(f"Failed to stop {type(manager).__name__}: {exc}")


async def _stop_voice_safely() -> None:
    from aria.server.voice import get_tts_manager, set_stt_manager, set_tts_manager

    tts = get_tts_manager()
    if tts is not None:
        await _stop_safely(tts)
        set_tts_manager(None)
    if _state.voice_manager:
        await _stop_safely(_state.voice_manager)
        set_stt_manager(None)
        _state.voice_manager = None


async def _cleanup_on_failure() -> None:
    if _state.browser_manager:
        await _stop_safely(_state.browser_manager)
        _state.browser_manager = None
    if _state.voice_manager:
        await _stop_voice_safely()
        _state.voice_manager = None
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
    DebugConfig.path.mkdir(parents=True, exist_ok=True)
    DebugConfig.startup_error_path.write_text(
        f"phase={phase}\nerror={exc}\n",
        encoding="utf-8",
    )
    logger.exception(f"Failed to start Aria runtime ({phase}): {exc}")
    await _cleanup_on_failure()
    raise StartupError(f"{phase}: {exc}") from exc


async def _stop_browser() -> None:
    if not _state.browser_manager:
        return
    try:
        await _state.browser_manager.stop()
        logger.info("Lightpanda browser stopped")
    except Exception as exc:
        logger.error(f"Error stopping Lightpanda browser: {exc}")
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
    _state.voice_manager = None
    _state.vllm_adopted = False
    _state.digest_task = None
    _state.startup_complete = False
    _state.startup_event.clear()
    if _state.store is not None:
        await asyncio.to_thread(_state.store.dispose)
        _state.store = None
    if _state.db_engine:
        await asyncio.to_thread(_state.db_engine.dispose)
        _state.db_engine = None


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
) -> None:
    """Initialize the runtime once. Safe to call from any frontend.

    ``progress`` receives short human-readable phase messages so interactive
    frontends can show what is happening during a slow startup.
    """
    async with _startup_lock:
        if _state.startup_complete:
            return

        startup_started = time.monotonic()
        with _startup_step(progress, "Opening conversation database"):
            try:
                await _init_critical_infra(console_logs=console_logs)
            except Exception as exc:
                await _abort_startup(exc, "critical")

        warn_low_history_ratio()

        logger.info("Loading embeddings model (concurrent with vLLM)...")
        embed_started = time.monotonic()
        if progress is not None:
            progress(
                "Loading embeddings model on CPU (first load can take a few seconds)..."
            )
        embed_task = asyncio.create_task(asyncio.to_thread(load_embeddings_sync))

        models_payload: dict[str, Any] | None = None
        if VllmConfig.remote:
            with _startup_step(progress, "Checking remote LLM endpoint"):
                vllm_ready, models_payload = await _start_remote_vllm_with_embeddings(
                    embed_task
                )
        else:
            with _startup_step(progress, "Starting local vLLM"):
                vllm_ready = await _start_local_vllm_with_embeddings(embed_task)

        if not embed_task.done() and progress is not None:
            progress("Waiting for embeddings model...")
        if not await _finalize_subsystems(embed_task):
            return
        if progress is not None:
            progress(
                f"Embeddings model ready ({time.monotonic() - embed_started:.1f}s)"
            )

        llm_ready = False
        if vllm_ready:
            with _startup_step(progress, "Initializing chat client"):
                llm_ready = await _safe_init_chat_llm()
            if llm_ready:
                with _startup_step(progress, "Resolving context window"):
                    await _resolve_context_window(models_payload)

        with _startup_step(progress, "Opening vector database"):
            await _safe_init_vector_db()
        with _startup_step(progress, "Cleaning orphaned vector collections"):
            await asyncio.to_thread(cleanup_orphaned_collections)

        if llm_ready and _state.llm is not None:
            with _startup_step(progress, "Loading agent tools"):
                await _safe_init_agent_workflows()

        with _startup_step(progress, "Starting browser"):
            await _safe_init_browser()
        with _startup_step(progress, "Starting voice"):
            await _safe_init_voice()

        if KnowledgeHub.enabled:
            # Lazy: chromadb-backed indexer only loads when the hub is enabled.
            from aria.server.knowledge_hub import KnowledgeHubIndexer
            from aria.tools.database import get_tools_database

            get_tools_database().create_tables()
            logger.info(
                f"Knowledge hub enabled — indexing '{KnowledgeHub.dir}' "
                "in the background"
            )
            if progress is not None:
                progress("Knowledge hub: indexing in background")
            task = asyncio.create_task(KnowledgeHubIndexer().reindex())
            task.add_done_callback(_log_reindex_result)
            _state.digest_task = task
        else:
            logger.info(
                "Knowledge hub disabled — set ARIA_KNOWLEDGE_ENABLED=true to "
                "index your documents for grounded answers"
            )
            if progress is not None:
                progress("Knowledge hub disabled")

        _state.startup_complete = True
        _state.startup_event.set()
        DebugConfig.startup_error_path.unlink(missing_ok=True)
        logger.info("Aria runtime startup complete")
        if progress is not None:
            progress(f"Startup complete in {time.monotonic() - startup_started:.1f}s")


async def shutdown() -> None:
    """Stop runtime resources. Safe to call more than once."""
    if _state.store is None and not _state.startup_complete:
        return
    logger.info("Shutting down Aria runtime...")
    await _cancel_digest_task()
    await _stop_browser()
    await _stop_voice()
    await asyncio.to_thread(_stop_vllm_servers, _resolve_vllm_shutdown_skip())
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

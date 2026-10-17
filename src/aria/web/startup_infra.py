"""Storage, database and model initialization for the Aria web UI."""

from __future__ import annotations

import asyncio

from chromadb import PersistentClient as ChromaDBPersistentClient
from loguru import logger
from sqlalchemy import create_engine

from aria.config.database import ChromaDB as ChromaDBConfig
from aria.config.database import SQLite as SQLiteConfig
from aria.config.models import Embeddings as EmbeddingsConfig
from aria.llm import get_agent_workflow, get_embeddings_model
from aria.web.state import AppStateNotInitializedError, _state


def _init_storage_mount() -> None:
    """Mount the local storage directory as a static file server.

    Inserts a route at the START of Chainlit's router so that
    ``/storage/`` requests are served before the catch-all SPA
    route intercepts them and returns HTML.
    """
    from pathlib import PurePosixPath

    from chainlit.server import app
    from starlette.requests import Request
    from starlette.responses import FileResponse, Response
    from starlette.routing import Route

    from aria.config.folders import Storage as StorageConfig

    storage_dir = StorageConfig.path
    storage_dir.mkdir(parents=True, exist_ok=True)

    async def storage_endpoint(request: Request) -> Response:
        """Serve files from the local storage directory."""
        rel = request.path_params.get("file_path", "")
        safe = PurePosixPath("/", rel)
        file_path = storage_dir / str(safe).lstrip("/")
        if file_path.is_file():
            return FileResponse(str(file_path))
        from starlette.responses import JSONResponse

        return JSONResponse({"detail": "Not found"}, status_code=404)

    # Insert the storage route at the BEGINNING of the router
    # so it matches before Chainlit's catch-all SPA route.
    storage_route = Route(
        "/storage/{file_path:path}",
        endpoint=storage_endpoint,
        name="local-storage",
    )
    app.router.routes.insert(0, storage_route)

    logger.info(f"Mounted /storage route → {storage_dir}")


def _init_database() -> None:
    """Create the SQLite engine and ensure all tables exist."""
    from aria.db.models import Base

    _state.db_engine = create_engine(SQLiteConfig.db_url)
    Base.metadata.create_all(_state.db_engine)


def _load_embeddings_sync() -> None:
    """Load the embeddings model in-process (CPU-only, no vLLM dependency).

    The embeddings model must be pre-downloaded to a local path (via
    ``aria models download --model embeddings``).  We fail fast when it is
    missing rather than silently falling back to a HuggingFace download,
    which on constrained devices can OOM or hang and stall startup
    indefinitely.
    """
    from pathlib import Path

    model_ref = EmbeddingsConfig.model_path or EmbeddingsConfig.model
    model_path = Path(model_ref) if model_ref else None

    if model_path and model_path.is_dir():
        resolved = str(model_path)
    else:
        raise RuntimeError(
            f"Embeddings model not found locally at '{model_ref}'. "
            "Pre-download it before starting the server: "
            "aria models download --model embeddings"
        )

    _state.embeddings = get_embeddings_model(model_name=resolved)


def _init_vector_db() -> None:
    """Initialize the ChromaDB persistent vector database.

    Validates the path is accessible before creating the client.
    If the database is corrupted (a ``ChromaError``), removes the
    directory and retries with a fresh instance.  Transient/non-corruption
    errors are **not** wiped — nuking the vector DB on any failure would
    destroy all threads' embeddings.
    """
    from chromadb.errors import ChromaError

    db_path = ChromaDBConfig.db_path
    db_path.mkdir(parents=True, exist_ok=True)

    # Verify the directory is writable
    test_file = db_path / ".aria_write_test"
    try:
        test_file.touch()
        test_file.unlink()
    except OSError as e:
        raise RuntimeError(f"ChromaDB path '{db_path}' is not writable: {e}") from e

    try:
        _state.vector_db = ChromaDBPersistentClient(path=str(db_path))
    except ChromaError as e:
        logger.warning(
            f"ChromaDB corrupted ({e}). Resetting database at '{db_path}'..."
        )
        import shutil

        shutil.rmtree(db_path, ignore_errors=True)
        db_path.mkdir(parents=True, exist_ok=True)
        _state.vector_db = ChromaDBPersistentClient(path=str(db_path))
        logger.info("ChromaDB reset successfully with fresh database")


def _cleanup_orphaned_collections() -> None:
    """Remove ChromaDB collections for threads that no longer exist in SQLite.

    This prevents unbounded disk growth from deleted/expired conversations.
    Should be called after both the database and vector_db are initialized.
    """
    if _state.vector_db is None or _state.db_engine is None:
        return

    from sqlalchemy import text

    try:
        collections = _state.vector_db.list_collections()
        if not collections:
            return

        # Get all existing thread IDs from SQLite
        with _state.db_engine.connect() as conn:
            result = conn.execute(text("SELECT id FROM threads"))
            active_thread_ids = {row[0] for row in result}

        # Remove collections whose name isn't a known thread
        orphaned = [c.name for c in collections if c.name not in active_thread_ids]

        for name in orphaned:
            _state.vector_db.delete_collection(name)

        if orphaned:
            logger.info(f"Cleaned up {len(orphaned)} orphaned ChromaDB collections")
    except Exception as e:
        logger.warning(f"ChromaDB collection cleanup failed: {e}")


def _init_agent_workflows() -> None:
    """Create the agent workflow and prompt enhancer."""
    from aria.agents import get_prompt_enhancer_agent

    llm = _state.llm
    if llm is None:
        raise AppStateNotInitializedError("LLM is not initialized")
    _state.agents_workflow = get_agent_workflow(llm=llm)
    _state.prompt_enhancer = get_prompt_enhancer_agent(llm=llm)


async def _sweep_orphaned_storage() -> None:
    """Reclaim element files on disk with no matching DB row.

    Stranded files accumulate when a thread/element is deleted while the
    ``objectKey`` column is NULL (the C1 bug). Runs off-thread (sync fs +
    SQLite I/O) so it never blocks startup. Failures are logged, never
    fatal — a partial sweep is better than aborting the server.
    """
    try:
        deleted, bytes_reclaimed = await asyncio.to_thread(_run_storage_sweep)
        if deleted:
            from aria.helpers.format import format_size

            logger.info(
                f"Storage sweep reclaimed {deleted} orphaned file(s) "
                f"({format_size(bytes_reclaimed)})"
            )
    except Exception as e:
        logger.warning(f"Storage sweep failed (non-fatal): {e}")


def _run_storage_sweep() -> tuple[int, int]:
    """Thin wrapper so the import stays local to the sweep path."""
    from aria.cli.storage import sweep_orphans

    return sweep_orphans()


def _warn_low_history_ratio() -> None:
    """Warn if CHAT_HISTORY_TOKEN_RATIO is set below 0.30.

    A low ratio drives the embedding waterfall to flush on every turn,
    costing ~18s/batch on the UI critical path.  Existing ``.env`` files
    that still set ``0.10`` (the old default) silently override the new
    ``0.50`` default and keep the freeze.
    """
    ratio = EmbeddingsConfig.chat_history_token_ratio
    if ratio < 0.30:
        logger.warning(
            f"CHAT_HISTORY_TOKEN_RATIO={ratio:.2f} is below 0.30 — "
            "this drives per-turn embedding flushes (~18s/batch) on the "
            "UI thread.  Set CHAT_HISTORY_TOKEN_RATIO=0.50 in ~/.aria/.env. "
            "See docs/fix-chat-resume-freeze.md."
        )

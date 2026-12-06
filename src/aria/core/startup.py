"""Database, vector store, and model initialization for the core runtime."""

from __future__ import annotations

from pathlib import Path

from chromadb import PersistentClient as ChromaDBPersistentClient
from loguru import logger
from sqlalchemy import text

from aria.config.database import ChromaDB as ChromaDBConfig
from aria.config.models import Embeddings as EmbeddingsConfig
from aria.core.state import AppStateNotInitializedError, _state
from aria.core.store.store import ConversationStore
from aria.llm import get_agent_workflow, get_embeddings_model


def init_database() -> ConversationStore:
    """Create the native conversation store and ensure its tables exist."""
    store = ConversationStore()
    store.initialize()
    _state.store = store
    _state.db_engine = store.engine
    return store


def load_embeddings_sync() -> None:
    """Load the configured embedding backend in-process (CPU-only)."""
    backend = (EmbeddingsConfig.backend or "torch").strip().lower()
    if backend == "onnx":
        source = EmbeddingsConfig.source
        if not source:
            raise RuntimeError(
                "EMBED_MODEL_PATH/EMBEDDINGS_MODEL is empty; configure a "
                "HuggingFace repo ID for ARIA_EMBEDDINGS_BACKEND=onnx."
            )
        embedder = get_embeddings_model(model_name=source, backend="onnx")
    else:
        model_ref = EmbeddingsConfig.model_path or EmbeddingsConfig.model
        model_path = Path(model_ref) if model_ref else None
        if not model_path or not model_path.is_dir():
            raise RuntimeError(
                f"Embeddings model not found locally at '{model_ref}'. "
                "Pre-download it before starting the server: "
                "aria models download --model embeddings"
            )
        embedder = get_embeddings_model(model_name=str(model_path))

    _state.embeddings = embedder
    # Warm the tokenizer/ONNX kernels before the first user turn.
    try:
        embedder.get_text_embedding("Aria embedding warmup")
    except Exception as exc:
        logger.warning(f"Embedding warmup failed: {exc}")


def init_vector_db() -> None:
    """Initialize the ChromaDB persistent vector database."""
    # Lazy: chromadb import cost is paid only when the vector DB initializes.
    from chromadb.errors import ChromaError

    db_path = ChromaDBConfig.db_path
    db_path.mkdir(parents=True, exist_ok=True)

    test_file = db_path / ".aria_write_test"
    try:
        test_file.touch()
        test_file.unlink()
    except OSError as exc:
        raise RuntimeError(f"ChromaDB path '{db_path}' is not writable: {exc}") from exc

    try:
        _state.vector_db = ChromaDBPersistentClient(path=str(db_path))
    except ChromaError as exc:
        logger.warning(
            f"ChromaDB corrupted ({exc}). Resetting database at '{db_path}'..."
        )
        import shutil

        shutil.rmtree(db_path, ignore_errors=True)
        db_path.mkdir(parents=True, exist_ok=True)
        _state.vector_db = ChromaDBPersistentClient(path=str(db_path))
        logger.info("ChromaDB reset successfully with fresh database")


def cleanup_orphaned_collections() -> None:
    """Remove Chroma collections for conversations that no longer exist."""
    if _state.vector_db is None or _state.db_engine is None:
        return

    try:
        # Lazy import: pulls the heavy chromadb/llama-index stack only when
        # a cleanup actually runs, and keeps the collection name single-sourced.
        from aria.server.knowledge_hub import KNOWLEDGE_COLLECTION

        collections = _state.vector_db.list_collections()
        if not collections:
            return

        with _state.db_engine.connect() as conn:
            result = conn.execute(text("SELECT id FROM conversations"))
            active_ids = {row[0] for row in result}

        # The knowledge hub shares the Chroma client under a fixed,
        # non-conversation name; it must survive conversation cleanup.
        active_ids.add(KNOWLEDGE_COLLECTION)
        orphaned = [c.name for c in collections if c.name not in active_ids]
        for name in orphaned:
            _state.vector_db.delete_collection(name)
        if orphaned:
            logger.info(f"Cleaned up {len(orphaned)} orphaned ChromaDB collections")
    except Exception as exc:
        logger.warning(f"ChromaDB collection cleanup failed: {exc}")


def init_agent_workflows() -> None:
    """Create the agent workflow and prompt enhancer."""
    # Lazy: agents pull the full LLM stack; startup order imports them last.
    from aria.agents import get_prompt_enhancer_agent

    llm = _state.llm
    if llm is None:
        raise AppStateNotInitializedError("LLM is not initialized")
    _state.agents_workflow = get_agent_workflow(llm=llm)
    _state.prompt_enhancer = get_prompt_enhancer_agent(llm=llm)


def warn_low_history_ratio() -> None:
    """Warn when ``CHAT_HISTORY_TOKEN_RATIO`` is below the useful floor."""
    ratio = EmbeddingsConfig.chat_history_token_ratio
    if ratio < 0.30:
        logger.warning(
            f"CHAT_HISTORY_TOKEN_RATIO={ratio:.2f} is below 0.30 — "
            "this drives per-turn CPU embedding flushes on the critical "
            "path. Set CHAT_HISTORY_TOKEN_RATIO=0.50 in ~/.aria/.env."
        )

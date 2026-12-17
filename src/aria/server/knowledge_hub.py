"""Knowledge hub indexer — walk a documents dir, convert, chunk, embed."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import shutil
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from chromadb.api.types import QueryResult
from llama_index.core.node_parser import SentenceSplitter
from loguru import logger
from sqlalchemy import delete as sa_delete
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from aria.config.api import KnowledgeHub
from aria.config.folders import Models
from aria.llm.memory import _hash_node_id  # cross-boundary private import
from aria.server.digest_lease import DigestLease, DigestLeaseBusy
from aria.tools.documents.functions import (
    _HTML_EXTENSIONS,
    _PDF_EXTENSIONS,
    OFFICE_EXTENSIONS,
    TEXT_EXTENSIONS,
)
from aria.tools.knowledge.models import KnowledgeIndexStateModel

KNOWLEDGE_COLLECTION = "aria_knowledge"
"""Stable Chroma collection name for the knowledge hub (not a thread id)."""

_COLLECTION = KNOWLEDGE_COLLECTION
_INDEX_LOCK = asyncio.Lock()  # sync primitive, not mutable data (AGENTS.md)

_STATE_INDEXED = "indexed"
_STATE_SKIPPED = "skipped"
# FTS5 statements are fixed constants: the table name is a literal and all
# values are bound parameters (coding-standards §9 — no f-string SQL).
_FTS_CREATE = (
    "CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_chunks_fts "
    "USING fts5(chunk_id UNINDEXED, source UNINDEXED, text, "
    "tokenize='unicode61 remove_diacritics 2')"
)
_FTS_DELETE_SOURCE = "DELETE FROM knowledge_chunks_fts WHERE source = :source"
_FTS_DELETE_ALL = "DELETE FROM knowledge_chunks_fts"
_FTS_INSERT = (
    "INSERT INTO knowledge_chunks_fts (chunk_id, source, text) "
    "VALUES (:chunk_id, :source, :text)"
)
_FTS_MATCH = (
    "SELECT chunk_id, source, text FROM knowledge_chunks_fts "
    "WHERE text MATCH :query ORDER BY rank LIMIT :limit"
)
_RRF_K = 60
_DENSE_CANDIDATES = 20
_FTS_CANDIDATES = 20
_RERANK_CANDIDATES = 20


class _SkipFile(Exception):
    """Raised to skip a file with a recorded reason (too large, unsupported)."""

    def __init__(self, reason: str) -> None:
        self.reason = reason


def _chunk_id(source: str, text: str) -> str:
    """Content-hash id scoped to *source* so identical text in different
    files cannot collide (and a per-source delete never no-ops on a row
    owned by another file)."""
    return _hash_node_id(f"{source}\x00{text}")


def _ensure_fts(session: Session) -> None:
    session.execute(text(_FTS_CREATE))


def _fts_delete_source(session: Session, source: str) -> None:
    _ensure_fts(session)
    session.execute(text(_FTS_DELETE_SOURCE), {"source": source})


def _fts_replace(
    session: Session, source: str, ids: list[str], chunks: list[str]
) -> None:
    _fts_delete_source(session, source)
    if ids:
        _ensure_fts(session)
        session.execute(
            text(_FTS_INSERT),
            [
                {"chunk_id": chunk_id, "source": source, "text": chunk}
                for chunk_id, chunk in zip(ids, chunks)
            ],
        )


def _fts_query_terms(query: str) -> str:
    words = re.findall(r"[^\W_]+(?:[.+#/-][^\W_]+)*", query, flags=re.UNICODE)
    return " OR ".join(f'"{word}"' for word in words[:24])


def _fts_search(query: str, limit: int) -> list[dict[str, str]]:
    terms = _fts_query_terms(query)
    if not terms:
        return []
    with _session() as session:
        _ensure_fts(session)
        rows = session.execute(
            text(_FTS_MATCH),
            {"query": terms, "limit": limit},
        ).all()
    return [{"id": row[0], "source": row[1], "text": row[2]} for row in rows]


async def list_documents() -> list[dict[str, Any]]:
    """Return knowledge files with their last index state."""
    root = Path(KnowledgeHub.dir)
    if not root.is_dir():
        return []
    files = await asyncio.to_thread(_walk_files, root)
    states = await asyncio.to_thread(_load_state_cache)
    docs: list[dict[str, Any]] = []
    for fp in files:
        rel = str(fp.relative_to(root))
        state = states.get(rel)
        try:
            size = fp.stat().st_size
        except OSError:
            # Deleted between _walk_files and the listing: keep it visible
            # but do not crash the whole documents list.
            size = 0
        docs.append(
            {
                "path": rel,
                "size": size,
                "state": state.state if state else "pending",
                "reason": state.skip_reason if state else None,
            }
        )
    return sorted(docs, key=lambda item: str(item["path"]).lower())


async def add_document(source: str | Path) -> dict[str, Any]:
    """Copy one file into the knowledge directory and reindex."""
    if not KnowledgeHub.enabled:
        return {"error": "Knowledge hub is disabled (ARIA_KNOWLEDGE_ENABLED != 'true')"}
    root = Path(KnowledgeHub.dir).expanduser().resolve()
    source_path = Path(source).expanduser().resolve()
    if not source_path.is_file():
        return {"error": f"Not a file: {source_path}"}
    if source_path.is_relative_to(root):
        return {"error": "File is already inside the knowledge directory"}
    target = root / source_path.name
    if target.exists():
        return {"error": f"A file named {source_path.name!r} already exists"}
    root.mkdir(parents=True, exist_ok=True)
    await asyncio.to_thread(shutil.copy2, source_path, target)
    result = await KnowledgeHubIndexer().reindex()
    return {"added": target.name, "reindex": result}


async def remove_document(relative_path: str) -> dict[str, Any]:
    """Delete one knowledge file and purge its indexed chunks."""
    if not KnowledgeHub.enabled:
        return {"error": "Knowledge hub is disabled (ARIA_KNOWLEDGE_ENABLED != 'true')"}
    root = Path(KnowledgeHub.dir).expanduser().resolve()
    target = (root / relative_path).resolve()
    if not target.is_relative_to(root):
        return {"error": "Path is outside the knowledge directory"}
    if not target.is_file():
        return {"error": f"Not a file: {relative_path}"}
    await asyncio.to_thread(target.unlink)
    result = await KnowledgeHubIndexer().reindex()
    return {"removed": relative_path, "reindex": result}


async def reindex_knowledge(force: bool = False) -> dict[str, Any]:
    """Run the knowledge indexer."""
    return await KnowledgeHubIndexer().reindex(force=force)


class KnowledgeHubIndexer:
    """Walk the documents dir, convert to text, chunk, embed into Chroma."""

    def __init__(
        self, settings: KnowledgeHub | type[KnowledgeHub] = KnowledgeHub
    ) -> None:
        self._settings = settings
        self._lease: DigestLease | None = None

    async def reindex(self, force: bool = False) -> dict[str, Any]:
        from aria.core.state import _state

        try:
            async with _INDEX_LOCK, DigestLease() as lease:
                self._lease = lease
                # Register every run (startup task and agent-tool runs alike)
                # so the web shutdown handler can cancel whichever is in flight.
                _state.digest_task = asyncio.current_task()
                try:
                    return await self._run(force=force)
                finally:
                    self._lease = None
                    _state.digest_task = None
        except DigestLeaseBusy as exc:
            # Another process (CLI vs API) is already digesting: report it
            # instead of racing it and deleting its lease.
            logger.warning(str(exc))
            return {"indexed": 0, "skipped": [], "error": str(exc)}

    async def _run(self, *, force: bool = False) -> dict[str, Any]:
        from aria.core.state import _state

        early = self._preflight_errors()
        if early is not None:
            return early
        collection = await self._open_collection(force)
        splitter = SentenceSplitter(
            chunk_size=self._settings.chunk_size,
            chunk_overlap=self._settings.chunk_overlap,
        )
        root = Path(self._settings.dir)
        root.mkdir(parents=True, exist_ok=True)

        # The state cache is SQLite-backed: keep its reads/writes off the
        # event loop so digest heartbeats and API requests are not starved.
        state_cache = await asyncio.to_thread(_load_state_cache)
        indexed = 0
        skipped: list[dict[str, Any]] = []
        walked: set[str] = set()
        dirty = False
        for fp in await asyncio.to_thread(_walk_files, root):
            rel = str(fp.relative_to(root))
            walked.add(rel)
            if self._lease is not None:
                # set_current_file rewrites the lease file on disk.
                await asyncio.to_thread(self._lease.set_current_file, rel)
            n, skip, did_write = await self._index_one(
                fp,
                rel,
                collection,
                _state.embeddings,
                splitter,
                state_cache,
                force=force,
            )
            indexed += n
            if skip is not None:
                skipped.append(skip)
            dirty = dirty or did_write
        if dirty:
            await asyncio.to_thread(_flush_state_cache, state_cache)
        await asyncio.to_thread(_purge_removed, collection, walked)
        return {"indexed": indexed, "skipped": skipped, "forced": force}

    def _preflight_errors(self) -> dict[str, Any] | None:
        """Return a fatal error dict, or None if the env is ready to index."""
        from aria.core.state import _state

        if _state.vector_db is None or _state.embeddings is None:
            return {"indexed": 0, "skipped": [], "error": "infra not ready"}
        if self._settings.chunk_overlap > self._settings.chunk_size:
            return {"indexed": 0, "skipped": [], "error": "overlap > chunk_size"}
        return None

    async def _open_collection(self, force: bool) -> Any:
        """Return the Chroma collection, rebuilding it when *force* is set."""

        def _open_or_rebuild() -> Any:
            def _open() -> Any:
                from aria.core.state import _state

                vdb = _state.vector_db
                if vdb is None:
                    # _preflight_errors guards this; keep a typed failure
                    # for the assert-free path.
                    raise RuntimeError("Vector database not initialized")
                if not force:
                    return vdb.get_or_create_collection(_COLLECTION)
                vdb.delete_collection(_COLLECTION)
                _clear_index_state()
                _clear_fts()
                return vdb.get_or_create_collection(_COLLECTION)

            # ChromaDB and the FTS/state clears are blocking I/O.
            return _open()

        return await asyncio.to_thread(_open_or_rebuild)

    async def _index_one(
        self,
        fp: Path,
        rel: str,
        collection: Any,
        embed_model: Any,
        splitter: Any,
        state_cache: dict[str, _FileState],
        *,
        force: bool,
    ) -> tuple[int, dict[str, Any] | None, bool]:
        """Process one file: extract, merge, embed, store.

        Returns ``(chunks_added, skip_entry, did_write)`` where
        *skip_entry* is ``None`` for a successful index or an
        already-processed no-op, and *did_write* is True when the
        state cache was mutated (caller flushes once at the end).

        Per-file isolation: any failure records a skip and returns
        ``0`` instead of propagating, so one bad file never aborts the
        run. The prior-source delete only runs after embedding succeeds,
        so a transient embed failure cannot drop already-stored chunks.

        Transient errors (conversion_error, embedding_error) are NOT
        persisted — they're retried on the next run. Only deterministic
        skips (too_large, unsupported_type) and successful indexes are
        cached.
        """
        try:
            st = fp.stat()
        except FileNotFoundError:
            # Deleted between _walk_files and processing: nothing to index.
            return 0, {"path": str(fp), "reason": "vanished", "size": 0}, False
        size = st.st_size
        if not force and _is_cached(state_cache, rel, st):
            return 0, None, False
        try:
            chunks = await self._extract_chunks(fp, size, splitter)
        except _SkipFile as exc:
            _set_cached(state_cache, rel, st, _STATE_SKIPPED, exc.reason)
            return 0, {"path": str(fp), "reason": exc.reason, "size": size}, True
        except Exception as exc:
            logger.warning(f"knowledge hub: convert failed {fp}: {exc}")
            return (
                0,
                {"path": str(fp), "reason": "conversion_error", "size": size},
                False,
            )
        merge_chars = (
            self._settings.pdf_merge_chars
            if fp.suffix.lower() in _PDF_EXTENSIONS
            else self._settings.chunk_size
        )
        chunks = _merge_small(chunks, merge_chars)
        chunks = list(dict.fromkeys(chunks))
        if not chunks:
            await asyncio.to_thread(collection.delete, where={"source": rel})
            await asyncio.to_thread(_delete_fts_source, rel)
            _set_cached(state_cache, rel, st, _STATE_INDEXED)
            return 0, None, True
        try:
            embeddings = await embed_model.aget_text_embedding_batch(chunks)
        except Exception as exc:
            logger.warning(f"knowledge hub: embed failed {fp}: {exc}")
            return (
                0,
                {"path": str(fp), "reason": "embedding_error", "size": size},
                False,
            )
        ids = [_chunk_id(rel, c) for c in chunks]
        metadatas = [{"source": rel} for _ in chunks]

        def _store() -> None:
            collection.delete(where={"source": rel})
            collection.add(
                ids=ids,
                embeddings=embeddings,
                metadatas=metadatas,
                documents=chunks,
            )
            with _session() as session:
                _fts_replace(session, rel, ids, chunks)
                session.commit()

        try:
            await asyncio.to_thread(_store)
        except Exception as exc:
            logger.warning(f"knowledge hub: lexical index failed {fp}: {exc}")
            return (
                0,
                {"path": str(fp), "reason": "lexical_error", "size": size},
                False,
            )
        _set_cached(state_cache, rel, st, _STATE_INDEXED)
        return len(chunks), None, True

    async def _extract_chunks(self, fp: Path, size: int, splitter: Any) -> list[str]:
        """Convert *fp* to text and chunk it, dispatching by extension.

        Raises :class:`_SkipFile` for deterministic skips (too large,
        unsupported type); any other exception propagates to the caller
        (recorded as ``conversion_error`` there).
        """
        if size > self._settings.max_file_mb * 1024 * 1024:
            raise _SkipFile("too_large")
        ext = fp.suffix.lower()
        if ext in TEXT_EXTENSIONS:
            return await asyncio.to_thread(_read_and_split, fp, splitter)
        if ext in OFFICE_EXTENSIONS or ext in _HTML_EXTENSIONS:
            text = await self._markitdown(fp)
            return await asyncio.to_thread(splitter.split_text, text)
        if ext in _PDF_EXTENSIONS:
            return await self._pdf_chunks(fp)
        raise _SkipFile("unsupported_type")

    async def _markitdown(self, fp: Path) -> str:
        """Raw markdown via MarkItDown directly (not the _convert_markitdown helper).

        Runs in a worker thread: a large office file can take minutes to
        parse, and doing it on the event loop would starve the digest
        heartbeat (whose staleness is the stop-guard's signal) and hang
        every concurrent API request.
        """
        from markitdown import MarkItDown

        def _convert() -> str:
            return MarkItDown().convert(str(fp)).text_content or ""

        return await asyncio.to_thread(_convert)

    async def _pdf_chunks(self, fp: Path) -> list[str]:
        """Structure-aware chunks via the docling worker's --chunks flag.

        Docling is required for PDFs: only it produces heading-bounded
        chunks with section provenance. Without the worker the file is
        skipped (reason ``docling_not_installed``) — silently falling
        back to MarkItDown + flat SentenceSplitter would lose the
        section headings that grounded answers rely on.
        """
        from aria.config.folders import Bin
        from aria.config.pdf import Pdf

        shim = Bin.path / "docling"
        if not shim.exists():
            raise _SkipFile("docling_not_installed")
        from aria.tools.documents._subprocess import convert as vlm_convert

        fd, tmp_name = tempfile.mkstemp(suffix=".json")
        out = Path(tmp_name)
        try:
            os.close(fd)
            from aria.scripts.docling import resolve_device

            # resolve_device shells out to nvidia-smi: keep it off the loop.
            device = await asyncio.to_thread(resolve_device)
            res = await asyncio.to_thread(
                vlm_convert,
                fp,
                output_path=out,
                model_id=Pdf.vlm_model_id,
                device=device,
                max_pages=Pdf.vlm_max_pages,
                timeout=Pdf.vlm_timeout_seconds,
                chunks=True,
            )
            if not res.get("ok"):
                raise RuntimeError(res.get("error", "docling --chunks failed"))
            items = json.loads(out.read_text(encoding="utf-8"))
            return [it["text"] for it in items]
        finally:
            out.unlink(missing_ok=True)

    async def query(self, q: str, top_k: int) -> list[dict[str, Any]]:
        """Retrieve the top-k chunks for *q* from the shared collection.

        Read-only — no index lock needed (a ``force`` reindex drops and
        recreates the collection, but a query racing it returns empty or
        stale results, never corrupts state).
        """
        from aria.core.state import _state

        if not self._settings.enabled:
            return []
        if _state.embeddings is None or _state.vector_db is None:
            return []
        emb = await _state.embeddings.aget_query_embedding(q)
        vector_db = _state.vector_db

        def _query_chroma() -> QueryResult:
            return vector_db.get_or_create_collection(_COLLECTION).query(
                query_embeddings=[emb],
                n_results=max(top_k, _DENSE_CANDIDATES),
            )

        results = await asyncio.to_thread(_query_chroma)
        ids: list[str] = (results.get("ids") or [[]])[0]
        docs: list[str] = (results.get("documents") or [[]])[0]
        metas: list[Mapping[str, Any]] = (results.get("metadatas") or [[]])[0]
        dists: list[float] = (results.get("distances") or [[]])[0]
        dense = [
            {"id": cid, "text": d, "source": m.get("source"), "distance": dist}
            for cid, d, m, dist in zip(ids, docs, metas, dists)
        ]
        if not self._settings.hybrid:
            return await _rerank(q, dense, top_k, self._settings)

        try:
            lexical = await asyncio.to_thread(_fts_search, q, _FTS_CANDIDATES)
        except Exception as exc:
            logger.warning(f"knowledge hub: lexical query failed: {exc}")
            return await _rerank(q, dense, top_k, self._settings)
        if not lexical:
            return await _rerank(q, dense, top_k, self._settings)

        scores: dict[str, float] = {}
        by_id: dict[str, dict[str, Any]] = {}
        for rank, item in enumerate(dense):
            key = item["id"]
            scores[key] = scores.get(key, 0.0) + 1.0 / (_RRF_K + rank + 1)
            by_id[key] = item
        for rank, item in enumerate(lexical):
            key = item["id"]
            scores[key] = scores.get(key, 0.0) + 1.0 / (_RRF_K + rank + 1)
            by_id.setdefault(key, item)
        candidate_limit = _RERANK_CANDIDATES if self._settings.rerank_enabled else top_k
        fused = sorted(scores, key=lambda key: scores[key], reverse=True)[
            :candidate_limit
        ]
        return await _rerank(q, [by_id[key] for key in fused], top_k, self._settings)


_FASTEMBED_LOCK = asyncio.Lock()
_FASTEMBED_MODEL: Any = None
_FASTEMBED_KEY: tuple[str, str] | None = None
_FASTEMBED_FAILED_AT: float | None = None
_FASTEMBED_FAILURE_COOLDOWN = 300.0


def _resolve_rerank_cache_dir(raw: str) -> str:
    """Config override or the default ``models/fastembed`` directory."""
    return str(Path(raw).expanduser()) if raw else str(Models.path / "fastembed")


def preload_reranker_sync() -> bool:
    """Download/load the FastEmbed reranker ahead of the first query.

    Best-effort: a missing model or offline host logs a warning and returns
    False, leaving retrieval to fall back to fused RRF order. Called from
    runtime startup so ``aria chat`` self-heals missing reranker artifacts.
    """
    global _FASTEMBED_MODEL, _FASTEMBED_KEY, _FASTEMBED_FAILED_AT

    if not KnowledgeHub.enabled or not KnowledgeHub.rerank_enabled:
        return False
    model_name = KnowledgeHub.rerank_model
    cache_dir = _resolve_rerank_cache_dir(KnowledgeHub.rerank_cache_dir)
    key = (model_name, cache_dir)
    if _FASTEMBED_MODEL is not None and _FASTEMBED_KEY == key:
        return True
    try:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        model = TextCrossEncoder(model_name=model_name, cache_dir=cache_dir)
    except Exception as exc:
        logger.warning(f"knowledge hub: reranker preload failed: {exc}")
        return False
    _FASTEMBED_MODEL, _FASTEMBED_KEY = model, key
    _FASTEMBED_FAILED_AT = None
    logger.info(f"Reranker ready ({model_name})")
    return True


async def _get_fastembed_model(settings: Any) -> Any:
    """Lazily load and cache the in-process FastEmbed cross-encoder."""
    global _FASTEMBED_MODEL, _FASTEMBED_KEY, _FASTEMBED_FAILED_AT
    model_name = settings.rerank_model
    cache_dir = _resolve_rerank_cache_dir(settings.rerank_cache_dir)
    key = (model_name, cache_dir)
    if _FASTEMBED_MODEL is not None and _FASTEMBED_KEY == key:
        return _FASTEMBED_MODEL
    if (
        _FASTEMBED_FAILED_AT is not None
        and time.monotonic() - _FASTEMBED_FAILED_AT < _FASTEMBED_FAILURE_COOLDOWN
    ):
        raise RuntimeError("FastEmbed reranker load failed recently; cooling down")
    async with _FASTEMBED_LOCK:
        if _FASTEMBED_MODEL is not None and _FASTEMBED_KEY == key:
            return _FASTEMBED_MODEL

        def _load() -> Any:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            return TextCrossEncoder(model_name=model_name, cache_dir=cache_dir)

        try:
            model = await asyncio.to_thread(_load)
        except Exception:
            _FASTEMBED_FAILED_AT = time.monotonic()
            raise
        _FASTEMBED_MODEL, _FASTEMBED_KEY = model, key
        _FASTEMBED_FAILED_AT = None
        return model


async def _fastembed_rerank(
    query: str,
    hits: list[dict[str, Any]],
    top_k: int,
    settings: Any,
) -> list[dict[str, Any]]:
    """Score candidates with an ONNX cross-encoder on CPU (no server/VRAM)."""
    if len(hits) < 2:
        return hits[:top_k]
    try:
        model = await _get_fastembed_model(settings)
        documents = [hit["text"] for hit in hits]
        scores = await asyncio.to_thread(lambda: list(model.rerank(query, documents)))
    except Exception as exc:
        logger.warning(f"knowledge hub: fastembed rerank failed: {exc}")
        return hits[:top_k]
    scored = sorted(
        (
            (float(score), index)
            for index, score in enumerate(scores)
            if index < len(hits)
        ),
        reverse=True,
    )
    ranked: list[dict[str, Any]] = []
    for raw_score, index in scored[:top_k]:
        hit = dict(hits[index])
        # Cross-encoders emit logits; expose a calibrated 0-1 relevance score
        # so auto-grounding thresholds behave the same across backends. The
        # numerically stable form avoids OverflowError on extreme logits.
        if raw_score >= 0:
            probability = 1.0 / (1.0 + math.exp(-raw_score))
        else:
            e = math.exp(raw_score)
            probability = e / (1.0 + e)
        hit["rerank_score"] = probability
        ranked.append(hit)
    return ranked


async def _rerank(
    query: str,
    hits: list[dict[str, Any]],
    top_k: int,
    settings: Any,
) -> list[dict[str, Any]]:
    """Re-score fused candidates with the in-process FastEmbed cross-encoder.

    Runs on CPU, needs no server or VRAM, and falls back to fused order on
    any load/inference error. Disable with ``ARIA_KNOWLEDGE_RERANK_ENABLED``.
    """
    if not hits or not settings.rerank_enabled:
        return hits[:top_k]
    return await _fastembed_rerank(query, hits, top_k, settings)


def _walk_files(root: Path) -> list[Path]:
    """List indexable files under *root*.

    Skips hidden *directories* too, not just dot-files: ``rglob`` would
    otherwise descend into ``.git/``/``.obsidian/`` and return their
    non-dotted contents as retrievable knowledge. Runs in a worker
    thread via its callers — large trees block on disk I/O.
    """
    files: list[Path] = []
    for fp in root.rglob("*"):
        if fp.is_dir() or fp.name.startswith("."):
            continue
        if any(part.startswith(".") for part in fp.relative_to(root).parts[:-1]):
            continue
        files.append(fp)
    return files


def _read_and_split(fp: Path, splitter: Any) -> list[str]:
    """Read a text file and split it into chunks (worker-thread body)."""
    text = fp.read_text(encoding="utf-8", errors="ignore")
    return splitter.split_text(text)


def _merge_small(chunks: list[str], target_chars: int) -> list[str]:
    """Greedily merge adjacent chunks up to ~*target_chars* characters.

    *target_chars* is a **character** budget, not a token count — the
    SentenceSplitter already applies the token-based ``chunk_size`` for
    text/office paths; this merge only combines the small structure
    chunks produced by docling's HierarchicalChunker (one paragraph or
    list item each) so each embedded unit carries enough context.
    Oversize chunks are kept as-is.
    """
    out: list[str] = []
    buf = ""
    for c in chunks:
        if buf and len(buf) + len(c) > target_chars:
            out.append(buf)
            buf = c
        else:
            buf = f"{buf}\n{c}" if buf else c
    if buf:
        out.append(buf)
    return out


# --- index-state persistence ----------------------------------------------
class _FileState:
    """In-memory snapshot of one file's index state."""

    __slots__ = ("mtime", "size", "state", "skip_reason")

    def __init__(
        self, mtime: float, size: int, state: str, skip_reason: str | None
    ) -> None:
        self.mtime = mtime
        self.size = size
        self.state = state
        self.skip_reason = skip_reason


def _session():
    """Shared tools-DB session (context manager)."""
    from aria.tools.database import get_tools_database

    return get_tools_database().get_session()


def _load_state_cache() -> dict[str, _FileState]:
    """Load all index-state rows into a {path: _FileState} dict in one query."""
    cache: dict[str, _FileState] = {}
    with _session() as session:
        rows = session.execute(
            select(
                KnowledgeIndexStateModel.path,
                KnowledgeIndexStateModel.mtime,
                KnowledgeIndexStateModel.size,
                KnowledgeIndexStateModel.state,
                KnowledgeIndexStateModel.skip_reason,
            )
        ).all()
    for path, mtime, size, state, skip_reason in rows:
        cache[path] = _FileState(mtime, size, state, skip_reason)
    return cache


def _is_cached(cache: dict[str, _FileState], rel: str, st: Any) -> bool:
    """True if *rel* was already processed and its mtime/size are unchanged."""
    row = cache.get(rel)
    return row is not None and row.mtime == st.st_mtime and row.size == st.st_size


def _set_cached(
    cache: dict[str, _FileState],
    rel: str,
    st: Any,
    state: str,
    skip_reason: str | None = None,
) -> None:
    """Update the in-memory cache for *rel* (flushed once at end of run)."""
    cache[rel] = _FileState(st.st_mtime, st.st_size, state, skip_reason)


def _flush_state_cache(cache: dict[str, _FileState]) -> None:
    """Persist the mutated state cache to the DB in one session."""
    from datetime import UTC, datetime

    now = datetime.now(UTC)
    with _session() as session:
        existing = {
            row.path: row
            for row in session.execute(select(KnowledgeIndexStateModel)).scalars().all()
        }
        for path, fs in cache.items():
            if path in existing:
                row = existing[path]
                row.mtime = fs.mtime
                row.size = fs.size
                row.state = fs.state
                row.skip_reason = fs.skip_reason
                row.indexed_at = now
            else:
                session.add(
                    KnowledgeIndexStateModel(
                        path=path,
                        mtime=fs.mtime,
                        size=fs.size,
                        state=fs.state,
                        skip_reason=fs.skip_reason,
                        indexed_at=now,
                    )
                )
        session.commit()


def _clear_index_state() -> None:
    with _session() as session:
        session.execute(sa_delete(KnowledgeIndexStateModel))
        session.commit()


def _delete_fts_source(source: str) -> None:
    with _session() as session:
        _fts_delete_source(session, source)
        session.commit()


def _clear_fts() -> None:
    with _session() as session:
        _ensure_fts(session)
        session.execute(text(_FTS_DELETE_ALL))
        session.commit()


def _purge_removed(collection: Any, walked: set[str]) -> None:
    """Delete collection chunks and state rows for files no longer on disk.

    Only ``indexed`` rows have chunks in Chroma; ``skipped`` rows just
    need their state row removed. Selects only path+state columns.
    """
    with _session() as session:
        rows = session.execute(
            select(KnowledgeIndexStateModel.path, KnowledgeIndexStateModel.state)
        ).all()
    removed = [(path, state) for path, state in rows if path not in walked]
    for path, state in removed:
        if state == _STATE_INDEXED:
            collection.delete(where={"source": path})
            _delete_fts_source(path)
    if removed:
        with _session() as session:
            session.execute(
                sa_delete(KnowledgeIndexStateModel).where(
                    KnowledgeIndexStateModel.path.in_([p for p, _ in removed])
                )
            )
            session.commit()

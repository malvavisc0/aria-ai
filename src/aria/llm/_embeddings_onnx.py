"""FastEmbed/ONNX embedding adapter (CPU int8, no torch import)."""

from __future__ import annotations

import asyncio
import platform
import threading
from pathlib import Path
from typing import Any

from fastembed import TextEmbedding
from fastembed.common.model_description import ModelSource, PoolingType
from llama_index.core.base.embeddings.base import BaseEmbedding
from loguru import logger
from pydantic import PrivateAttr

_GRANITE_MODEL = "ibm-granite/granite-embedding-small-english-r2"
_GRANITE_ONNX_SOURCE = "jrc2139/granite-embedding-small-english-r2-ONNX"
_GRANITE_REGISTERED = False


def _cpu_onnx_file() -> str:
    """Pick the portable Granite int8 artifact for the current CPU."""
    override = _optional_env("ARIA_EMBEDDINGS_ONNX_FILE", "")
    if override:
        return override
    machine = platform.machine().lower()
    if machine in {"aarch64", "arm64"}:
        return "onnx/model_qint8_arm64.onnx"
    if machine in {"x86_64", "amd64"}:
        try:
            flags = Path("/proc/cpuinfo").read_text(errors="ignore")
        except OSError:
            flags = ""
        if "avx512_vnni" in flags:
            return "onnx/model_qint8_avx512_vnni.onnx"
        if "avx2" in flags:
            return "onnx/model_quint8_avx2.onnx"
    return "onnx/model_qint4.onnx"


def _optional_env(name: str, default: str = "") -> str:
    from aria.config import get_optional_env

    return get_optional_env(name, default).strip()


def _ensure_granite_registered(onnx_file: str) -> None:
    global _GRANITE_REGISTERED
    if _GRANITE_REGISTERED:
        return
    try:
        TextEmbedding.add_custom_model(
            model=_GRANITE_MODEL,
            pooling=PoolingType.CLS,
            normalization=True,
            sources=ModelSource(hf=_GRANITE_ONNX_SOURCE),
            dim=384,
            model_file=onnx_file,
            description="Granite embedding small English r2 (int8 ONNX)",
            license="apache-2.0",
            size_in_gb=0.05,
        )
    except ValueError:
        # Another import in this process already registered it.
        logger.debug("Granite ONNX model already registered")
    _GRANITE_REGISTERED = True


class FastEmbedEmbedding(BaseEmbedding):
    """LlamaIndex adapter around FastEmbed's CPU ONNX text embeddings."""

    _model: Any = PrivateAttr()
    _query_instruction: str = PrivateAttr(default="")
    _batch_size: int = PrivateAttr(default=10)
    _query_cache: dict[str, list[float]] = PrivateAttr(default_factory=dict)
    # Query embeddings compute in worker threads (to_thread), so the cache
    # and its FIFO eviction must be guarded against concurrent mutation.
    _query_cache_lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)

    def __init__(
        self,
        model_name: str,
        *,
        cache_dir: str | Path | None = None,
        threads: int | None = None,
        batch_size: int = 10,
        query_instruction: str = "",
        onnx_file: str = "",
    ) -> None:
        if Path(model_name).is_absolute():
            raise ValueError(
                "The ONNX embedding backend expects a HuggingFace repo ID, "
                "not a local path. Set EMBED_MODEL_PATH to the repo ID "
                "(or use ARIA_EMBEDDINGS_BACKEND=torch for a local model)."
            )
        if model_name == _GRANITE_MODEL:
            _ensure_granite_registered(onnx_file or _cpu_onnx_file())
        super().__init__(model_name=model_name, embed_batch_size=batch_size)
        self._query_instruction = query_instruction if query_instruction.strip() else ""
        self._batch_size = max(1, batch_size)
        self._model = TextEmbedding(
            model_name=model_name,
            cache_dir=str(cache_dir) if cache_dir else None,
            threads=threads,
            providers=["CPUExecutionProvider"],
            enable_cpu_mem_arena=False,
        )

    @staticmethod
    def _as_list(vector: Any) -> list[float]:
        return [float(value) for value in vector]

    def _get_text_embedding(self, text: str) -> list[float]:
        vector = next(self._model.embed([text], batch_size=1))
        return self._as_list(vector)

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return [
            self._as_list(vector)
            for vector in self._model.embed(texts, batch_size=self._batch_size)
        ]

    async def _aget_text_embedding(self, text: str) -> list[float]:
        return await asyncio.to_thread(self._get_text_embedding, text)

    async def _aget_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._get_text_embeddings, texts)

    def _get_query_embedding(self, query: str) -> list[float]:
        with self._query_cache_lock:
            cached = self._query_cache.get(query)
        if cached is not None:
            return list(cached)
        text = f"{self._query_instruction}{query}" if self._query_instruction else query
        vector = self._get_text_embedding(text)
        with self._query_cache_lock:
            if len(self._query_cache) >= 256:
                self._query_cache.pop(next(iter(self._query_cache)))
            self._query_cache[query] = vector
        return list(vector)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return await asyncio.to_thread(self._get_query_embedding, query)


def prefetch_fastembed_model(
    model_name: str,
    *,
    cache_dir: str | Path | None = None,
    threads: int | None = None,
    onnx_file: str = "",
) -> None:
    """Download/load the configured FastEmbed model into its cache."""
    if model_name == _GRANITE_MODEL:
        _ensure_granite_registered(onnx_file or _cpu_onnx_file())
    TextEmbedding(
        model_name=model_name,
        cache_dir=str(cache_dir) if cache_dir else None,
        threads=threads,
        providers=["CPUExecutionProvider"],
        enable_cpu_mem_arena=False,
    )

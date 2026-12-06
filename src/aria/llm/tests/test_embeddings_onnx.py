"""Tests for the FastEmbed ONNX embedding adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from aria.llm import _embeddings_onnx as onnx_mod
from aria.llm._embeddings_onnx import FastEmbedEmbedding, _cpu_onnx_file


class _FakeTextEmbedding:
    instances: list["_FakeTextEmbedding"] = []
    registered: list[dict[str, Any]] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.texts: list[str] = []
        self.__class__.instances.append(self)

    @classmethod
    def add_custom_model(cls, **kwargs: Any) -> None:
        cls.registered.append(kwargs)

    def embed(self, texts: list[str], batch_size: int = 256, **_: Any):
        del batch_size
        self.texts.extend(texts)
        for text in texts:
            yield [float(len(text)), 1.0]


def test_text_and_query_embeddings_use_instruction_and_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(onnx_mod, "TextEmbedding", _FakeTextEmbedding)
    embedder = FastEmbedEmbedding(
        "BAAI/bge-small-en-v1.5",
        cache_dir="/tmp/cache",
        threads=4,
        batch_size=2,
        query_instruction="Q: ",
    )

    assert embedder._get_text_embedding("abc") == [3.0, 1.0]
    assert embedder._get_query_embedding("abc") == [6.0, 1.0]
    assert embedder._get_query_embedding("abc") == [6.0, 1.0]

    model = _FakeTextEmbedding.instances[-1]
    assert model.texts == ["abc", "Q: abc"]
    assert model.kwargs["cache_dir"] == "/tmp/cache"
    assert model.kwargs["threads"] == 4
    assert model.kwargs["providers"] == ["CPUExecutionProvider"]
    assert model.kwargs["enable_cpu_mem_arena"] is False


def test_cpu_onnx_file_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        onnx_mod,
        "_optional_env",
        lambda name, default="": "onnx/model_custom.onnx",
    )
    assert _cpu_onnx_file() == "onnx/model_custom.onnx"


def test_cpu_onnx_file_arm_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(onnx_mod, "_optional_env", lambda name, default="": "")
    monkeypatch.setattr(onnx_mod.platform, "machine", lambda: "aarch64")
    assert _cpu_onnx_file() == "onnx/model_qint8_arm64.onnx"


@pytest.mark.asyncio
async def test_async_embedding_wrappers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(onnx_mod, "TextEmbedding", _FakeTextEmbedding)
    embedder = FastEmbedEmbedding("BAAI/bge-small-en-v1.5", query_instruction="Q: ")

    assert await embedder._aget_text_embedding("abc") == [3.0, 1.0]
    assert await embedder._aget_text_embeddings(["a", "bb"]) == [
        [1.0, 1.0],
        [2.0, 1.0],
    ]
    assert await embedder._aget_query_embedding("abc") == [6.0, 1.0]


def test_prefetch_loads_fastembed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(onnx_mod, "TextEmbedding", _FakeTextEmbedding)
    _FakeTextEmbedding.instances.clear()

    onnx_mod.prefetch_fastembed_model(
        "BAAI/bge-small-en-v1.5", cache_dir="/cache", threads=2
    )

    assert _FakeTextEmbedding.instances[-1].kwargs["cache_dir"] == "/cache"
    assert _FakeTextEmbedding.instances[-1].kwargs["threads"] == 2


def test_local_path_is_rejected() -> None:
    with pytest.raises(ValueError, match="HuggingFace repo ID"):
        FastEmbedEmbedding(str(Path("/models/bge-small")))


def test_granite_registers_custom_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _FakeTextEmbedding.registered.clear()
    monkeypatch.setattr(onnx_mod, "TextEmbedding", _FakeTextEmbedding)
    monkeypatch.setattr(onnx_mod, "_GRANITE_REGISTERED", False)

    FastEmbedEmbedding(
        "ibm-granite/granite-embedding-small-english-r2",
        onnx_file="onnx/model_quint8_avx2.onnx",
    )

    calls = _FakeTextEmbedding.registered
    assert calls
    assert calls[0]["model_file"] == "onnx/model_quint8_avx2.onnx"
    assert calls[0]["dim"] == 384

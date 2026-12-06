"""Tests for embeddings dtype selection in the LLM factory."""

from __future__ import annotations

import pytest
import torch

from aria.llm._factory import get_embeddings_model


@pytest.fixture()
def captured(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Capture kwargs passed to HuggingFaceEmbedding without loading a model."""
    import llama_index.embeddings.huggingface as hf

    values: dict = {}

    def fake_embedding(**kwargs):
        values.update(kwargs)
        return object()

    monkeypatch.setattr(hf, "HuggingFaceEmbedding", fake_embedding)
    return values


def test_dtype_override_is_forwarded(captured: dict) -> None:
    get_embeddings_model("model", dtype="float32")

    assert captured["model_kwargs"] == {"dtype": torch.float32}


def test_dtype_reads_env(captured: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARIA_EMBEDDINGS_DTYPE", "float32")

    get_embeddings_model("model")

    assert captured["model_kwargs"] == {"dtype": torch.float32}


def test_auto_keeps_model_dtype(
    captured: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ARIA_EMBEDDINGS_DTYPE", "auto")

    get_embeddings_model("model")

    assert "model_kwargs" not in captured


def test_query_instruction_is_forwarded(
    captured: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ARIA_EMBEDDINGS_QUERY_INSTRUCTION", "query: ")

    get_embeddings_model("model")

    assert captured["query_instruction"] == "query: "


def test_granite_ignores_bge_query_instruction(
    captured: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(
        "ARIA_EMBEDDINGS_QUERY_INSTRUCTION",
        "Represent this sentence for searching relevant passages: ",
    )

    get_embeddings_model("ibm-granite/granite-embedding-small-english-r2")

    assert captured["query_instruction"] is None


def test_invalid_dtype_raises(captured: dict) -> None:
    with pytest.raises(ValueError, match="Unknown ARIA_EMBEDDINGS_DTYPE"):
        get_embeddings_model("model", dtype="float8")


def test_onnx_backend_uses_fastembed(monkeypatch: pytest.MonkeyPatch) -> None:
    import aria.llm._embeddings_onnx as onnx_mod

    captured: dict = {}

    class _FakeFastEmbed:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(onnx_mod, "FastEmbedEmbedding", _FakeFastEmbed)

    get_embeddings_model("BAAI/bge-small-en-v1.5", backend="onnx")

    assert captured["model_name"] == "BAAI/bge-small-en-v1.5"
    assert captured["threads"] >= 1
    assert captured["batch_size"] >= 1

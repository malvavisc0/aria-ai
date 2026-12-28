"""Model configuration for the Aria application.

Each model class exposes a ``model_path`` that can be either a HuggingFace
Hub repository ID (e.g. ``"TheBloke/Lucy-128k-GPTQ"``) or an absolute
local filesystem path to a downloaded snapshot directory.

Class attributes are evaluated lazily on first access so that importing
this module does NOT require environment variables to be set.  This makes
the module testable without env fixtures and avoids import-order landmines.

Environment Variables:
    CHAT_MODEL_PATH: Optional HuggingFace repo ID or local path for prefetching
        chat weights with ``aria models download``.
    EMBED_MODEL_PATH: HuggingFace repo ID or local path for the embeddings model.
"""

import os
from pathlib import Path
from typing import Any

from aria.config import get_optional_env, get_required_env
from aria.config.api import Llm as LlmConfig
from aria.config.folders import Models

_SENTINEL = object()


class _Lazy:
    """Descriptor that defers evaluation until first attribute access.

    This enables class-level attributes to be declared declaratively
    while avoiding import-time side effects (e.g. env-var lookups that
    raise ``ValueError`` when the variable is unset).
    """

    def __init__(self, factory: Any) -> None:
        self._factory = factory
        self._value: Any = _SENTINEL

    def __set_name__(self, _owner: type, name: str) -> None:
        self._attr = name

    def __get__(self, obj: Any, _objtype: type | None = None) -> Any:
        if self._value is _SENTINEL:
            self._value = self._factory()
        return self._value


def reset_lazy_config(*classes: type) -> None:
    """Clear memoized ``_Lazy`` values so they re-evaluate on next access.

    Call after reloading .env so env-derived config picks up new values.
    """
    for cls in classes:
        for attr in vars(cls).values():
            if isinstance(attr, _Lazy):
                attr._value = _SENTINEL


def _resolve_model_path(path: str) -> str:
    """Resolve a model path against ~/.aria/models/.

    All models must reside under ~/.aria/models/. For HuggingFace
    repo IDs (e.g. ``Stffens/bge-small-rrf-v4``), only the model name
    (last segment) is used as the local directory name.

    - Empty string → return as-is (not configured)
    - Absolute path → use as-is
    - Otherwise → resolve against ~/.aria/models/ using last segment
    """
    if not path:
        return path
    if Path(path).is_absolute():
        return path
    # For HF repo IDs like "org/model-name", use only "model-name"
    model_name = path.rsplit("/", maxsplit=1)[-1].lower()
    return str(Models.path / model_name)


class Chat:
    """Chat model configuration (lazy — evaluated on first access)."""

    api_url = _Lazy(lambda: get_required_env("CHAT_OPENAI_API").strip().rstrip("/"))
    model = _Lazy(lambda: get_required_env("CHAT_MODEL").strip())
    max_iteration = _Lazy(lambda: int(get_required_env("MAX_ITERATIONS")))
    model_path = _Lazy(
        lambda: _resolve_model_path(get_optional_env("CHAT_MODEL_PATH", ""))
    )
    # Wall-clock budget for one full agent turn (stream + tool calls).
    # 0 disables the deadline.
    turn_timeout = _Lazy(lambda: float(get_optional_env("ARIA_TURN_TIMEOUT", "1800")))


class Embeddings:
    """Embeddings model configuration (lazy — evaluated on first access)."""

    model = _Lazy(lambda: get_required_env("EMBEDDINGS_MODEL"))
    backend = _Lazy(
        lambda: get_optional_env("ARIA_EMBEDDINGS_BACKEND", "onnx").strip().lower()
    )
    source = _Lazy(
        lambda: (
            get_optional_env("EMBED_MODEL_PATH", "").strip()
            or get_required_env("EMBEDDINGS_MODEL")
        )
    )
    context_size = _Lazy(
        lambda: int(get_optional_env("EMBEDDINGS_CONTEXT_SIZE", "8192"))
    )
    fastembed_cache = _Lazy(lambda: str(Models.path / "fastembed"))
    threads = _Lazy(
        lambda: int(
            get_optional_env(
                "ARIA_EMBEDDINGS_THREADS", str(min(8, os.cpu_count() or 4))
            )
        )
    )
    batch_size = _Lazy(
        lambda: int(get_optional_env("ARIA_EMBEDDINGS_BATCH_SIZE", "10"))
    )
    onnx_file = _Lazy(lambda: get_optional_env("ARIA_EMBEDDINGS_ONNX_FILE", "").strip())
    token_limit_ratio = _Lazy(
        lambda: float(get_optional_env("TOKEN_LIMIT_RATIO", "0.25"))
    )
    token_limit = _Lazy(
        lambda: int(LlmConfig.chat_context_size * Embeddings.token_limit_ratio)
    )
    chat_history_token_ratio = _Lazy(
        lambda: float(get_optional_env("CHAT_HISTORY_TOKEN_RATIO", "0.50"))
    )
    model_path = _Lazy(
        lambda: _resolve_model_path(get_optional_env("EMBED_MODEL_PATH", ""))
    )

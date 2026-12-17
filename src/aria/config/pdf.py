"""PDF conversion backend configuration.

Reuses the lazy descriptor and model-path resolver from
:mod:`aria.config.models` so env vars are not read at import time.
"""

from pathlib import Path

from loguru import logger

from aria.config import get_optional_env
from aria.config.folders import Venvs
from aria.config.models import _Lazy, _resolve_model_path


class Pdf:
    """PDF conversion backend settings (lazy, env-driven)."""

    backend = _Lazy(
        lambda: get_optional_env("ARIA_PDF_BACKEND", "auto").lower()
    )  # "auto" | "granite-docling" | "markitdown"

    vlm_model_id = _Lazy(
        lambda: get_optional_env(
            "ARIA_DOCLING_MODEL", "ibm-granite/granite-docling-258M"
        )
    )

    vlm_device = _Lazy(
        lambda: get_optional_env("ARIA_DOCLING_DEVICE", "auto").lower()
    )  # "auto" | "cpu" | "cuda" | "mps"

    vlm_max_pages = _Lazy(
        lambda: int(get_optional_env("ARIA_DOCLING_MAX_PAGES", "200"))
    )

    vlm_timeout_seconds = _Lazy(
        lambda: int(get_optional_env("ARIA_DOCLING_TIMEOUT_SECONDS", "600"))
    )

    max_file_mb = _Lazy(lambda: int(get_optional_env("ARIA_PDF_MAX_FILE_MB", "100")))

    model_path = _Lazy(
        lambda: _resolve_model_path(get_optional_env("ARIA_DOCLING_MODEL_PATH", ""))
    )

    @classmethod
    def is_model_cached(cls) -> bool:
        """True when the selected model is available locally or in HF cache."""
        if cls.model_path and Path(cls.model_path).is_dir():
            return True
        try:
            from huggingface_hub import try_to_load_from_cache

            cached = try_to_load_from_cache(cls.vlm_model_id, "config.json")
        except Exception:
            logger.opt(exception=True).debug(
                f"HF cache lookup failed for {cls.vlm_model_id}"
            )
            return False
        # try_to_load_from_cache returns an opaque _CACHED_NO_EXIST sentinel
        # object when it knows the file is absent, None when it cannot say,
        # and a real snapshot path (str) only on an actual hit.
        return isinstance(cached, str)


class DoclingVenv:
    """Isolated docling worker venv resolution (mirrors :class:`Vllm`)."""

    @classmethod
    def get_venv_path(cls) -> Path:
        override = get_optional_env("ARIA_DOCLING_VENV", "")
        if override:
            return Path(override).expanduser().resolve()
        return Venvs.docling

    @classmethod
    def is_externally_managed_venv(cls) -> bool:
        return bool(get_optional_env("ARIA_DOCLING_VENV", ""))

    @classmethod
    def get_python_executable(cls) -> Path:
        return cls.get_venv_path() / "bin" / "python"

    @classmethod
    def get_site_packages(cls) -> Path | None:
        hits = sorted(cls.get_venv_path().glob("lib/python3.*/site-packages"))
        return hits[-1] if hits else None

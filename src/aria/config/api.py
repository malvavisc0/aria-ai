"""Environment-driven configuration classes.

Each class body is also stored as source text in ``_ENV_CLASS_BODIES``
so :func:`aria.config.reload_env` can re-execute it and pick up
values written to .env after import time.
"""

from pathlib import Path

from aria.config import get_optional_env
from aria.config.folders import Bin, Knowledge, Venvs


class Vllm:
    """Configuration for the vLLM inference engine.

    All settings are driven by environment variables with sensible defaults.
    Models are loaded directly from HuggingFace Hub (safetensors) — no GGUF
    files or llama.cpp binaries are required.

    ``gpu_memory_utilization`` defaults to ``None``, which triggers
    automatic calculation at server launch time based on detected VRAM,
    model weight size, and a 10 % headroom.  Set the
    ``ARIA_VLLM_GPU_MEMORY_UTILIZATION`` env var to a float (e.g.
    ``0.85``) to override the auto-calculation.
    """

    # --- Remote mode ---
    # When true, skip local vLLM process management and connect
    # directly to whatever CHAT_OPENAI_API points to.
    remote: bool = get_optional_env("ARIA_VLLM_REMOTE", "").lower() == "true"

    # --- Isolated venv pinning ---
    # Pinned vLLM release version (derived from the GitHub release tag,
    # e.g. ``v0.24.0`` → ``0.24.0``).  The prebuilt PyPI wheel is
    # installed into a separate venv at ``~/.aria/venvs/vllm`` so
    # Aria's own dependency tree stays clean.
    version: str = get_optional_env("ARIA_VLLM_VERSION", "0.35.0")

    @classmethod
    def get_venv_path(cls) -> Path:
        """Resolve the isolated vLLM venv directory.

        Honours the ``ARIA_VLLM_VENV`` override (e.g. pointing at a
        pre-existing system venv like ``/opt/vllm``) so a manually
        managed install can skip Aria's managed install path.
        """
        override = get_optional_env("ARIA_VLLM_VENV", "")
        if override:
            return Path(override).expanduser().resolve()
        return Venvs.vllm

    @classmethod
    def is_externally_managed_venv(cls) -> bool:
        """Whether the venv is user-provided via ``ARIA_VLLM_VENV``.

        When set, the venv belongs to the user (e.g. a pre-existing
        ``/opt/vllm``) and Aria must never create, recreate, or delete
        it.  Destructive managed operations (install/update/uninstall)
        refuse to touch an externally-managed venv to avoid data loss.
        """
        return bool(get_optional_env("ARIA_VLLM_VENV", ""))

    @classmethod
    def get_python_executable(cls) -> Path:
        """Return the interpreter inside the isolated vLLM venv.

        vLLM is Linux-only (macOS is guarded in the installer), so the
        interpreter always lives at ``<venv>/bin/python``.
        """
        return cls.get_venv_path() / "bin" / "python"

    @classmethod
    def get_site_packages(cls) -> Path | None:
        """Resolve the venv's ``site-packages`` directory, or None.

        The Python minor version under the venv is not known up-front,
        so this globs ``lib/python3.*/site-packages`` and returns the
        last match (highest installed minor version).
        """
        hits = sorted(cls.get_venv_path().glob("lib/python3.*/site-packages"))
        return hits[-1] if hits else None

    # --- vLLM engine settings ---
    # None = auto-calculate at launch; set a float to override.
    gpu_memory_utilization: float | None = (
        float(v)
        if (v := get_optional_env("ARIA_VLLM_GPU_MEMORY_UTILIZATION", ""))
        else None
    )
    quantization: str | None = get_optional_env("ARIA_VLLM_QUANT", "") or None
    tensor_parallel_size: int = int(get_optional_env("ARIA_VLLM_TP_SIZE", "1"))
    dtype: str = get_optional_env("ARIA_VLLM_DTYPE", "auto")
    # fp8 KV cache halves the cache footprint (≈1.5 GB saved at 32K on an
    # 8B model) at negligible quality cost — the default since 0.5.0.
    # Set ARIA_VLLM_KV_CACHE_DTYPE=auto to restore the old fp16 cache on
    # hardware where fp8 KV is unsupported.
    kv_cache_dtype: str = get_optional_env("ARIA_VLLM_KV_CACHE_DTYPE", "fp8")
    api_key: str = get_optional_env("ARIA_VLLM_API_KEY", "sk-aria")
    tool_call_parser: str = get_optional_env(
        "ARIA_VLLM_TOOL_CALL_PARSER", "qwen3_coder"
    )
    reasoning_parser: str = get_optional_env("ARIA_VLLM_REASONING_PARSER", "")
    chat_template_kwargs: str = get_optional_env("ARIA_VLLM_CHAT_TEMPLATE_KWARGS", "")
    attention_backend: str = get_optional_env("ARIA_VLLM_ATTENTION_BACKEND", "")
    vision_enabled: bool = (
        get_optional_env("ARIA_VLLM_VISION_ENABLED", "").lower() == "true"
    )
    data_parallel_size: int = int(get_optional_env("ARIA_VLLM_DATA_PARALLEL_SIZE", "1"))
    expert_parallel: bool = (
        get_optional_env("ARIA_VLLM_EXPERT_PARALLEL", "").lower() == "true"
    )
    mm_encoder_tp_mode: str = get_optional_env("ARIA_VLLM_MM_ENCODER_TP_MODE", "")
    mm_processor_cache_type: str = get_optional_env(
        "ARIA_VLLM_MM_PROCESSOR_CACHE_TYPE", ""
    )
    moe_backend: str = get_optional_env("ARIA_VLLM_MOE_BACKEND", "")
    linear_backend: str = get_optional_env("ARIA_VLLM_LINEAR_BACKEND", "")
    prefix_caching: bool = (
        get_optional_env("ARIA_VLLM_PREFIX_CACHING", "true").lower() == "true"
    )

    # --- KV cache RAM offloading ---
    kv_offload_mode: str = get_optional_env("ARIA_VLLM_KV_OFFLOAD_MODE", "off")
    """KV cache offload strategy: 'off' (GPU-only), 'auto' (enable when VRAM
    is tight), 'ram' (force RAM offload).  Default: 'off'."""

    _kv_offloading_size_raw = get_optional_env("ARIA_VLLM_KV_OFFLOADING_SIZE_GB", "")
    kv_offloading_size_gb: float | None = (
        float(_kv_offloading_size_raw) if _kv_offloading_size_raw else None
    )
    """Explicit KV cache offload buffer size in GiB.  When None and mode is
    'auto' or 'ram', the size is calculated from model architecture."""

    kv_offloading_backend: str = get_optional_env(
        "ARIA_VLLM_KV_OFFLOADING_BACKEND", "native"
    )
    """Backend for KV cache offloading: 'native' (vLLM built-in) or
    'lmcache'.  Default: 'native'."""

    # Validate enum fields at class-load time
    _VALID_OFFLOAD_MODES = ("off", "auto", "ram")
    _VALID_OFFLOAD_BACKENDS = ("native", "lmcache")
    if kv_offload_mode not in _VALID_OFFLOAD_MODES:
        raise ValueError(
            f"ARIA_VLLM_KV_OFFLOAD_MODE must be one of {_VALID_OFFLOAD_MODES}, "
            f"got '{kv_offload_mode}'"
        )
    if kv_offloading_backend not in _VALID_OFFLOAD_BACKENDS:
        raise ValueError(
            f"ARIA_VLLM_KV_OFFLOADING_BACKEND must be one of "
            f"{_VALID_OFFLOAD_BACKENDS}, got '{kv_offloading_backend}'"
        )
    if kv_offloading_size_gb is not None and kv_offloading_size_gb <= 0:
        raise ValueError(
            f"ARIA_VLLM_KV_OFFLOADING_SIZE_GB must be > 0, "
            f"got '{kv_offloading_size_gb}'"
        )

    max_tokens: int = int(get_optional_env("ARIA_MAX_TOKENS", "16384"))

    # --- LLM sampling parameters ---
    temperature: float = float(get_optional_env("ARIA_VLLM_TEMPERATURE", "0.1"))
    top_p: float = float(get_optional_env("ARIA_VLLM_TOP_P", "0.95"))
    top_k: int = int(get_optional_env("ARIA_VLLM_TOP_K", "20"))
    min_p: float = float(get_optional_env("ARIA_VLLM_MIN_P", "0.0"))
    presence_penalty: float = float(
        get_optional_env("ARIA_VLLM_PRESENCE_PENALTY", "0.0")
    )
    repetition_penalty: float = float(
        get_optional_env("ARIA_VLLM_REPETITION_PENALTY", "1.0")
    )
    seed: int = int(get_optional_env("ARIA_VLLM_SEED", "42"))
    # Reasoning effort for thinking models (vLLM request-level field).
    # vLLM accepts "none"/"minimal"/"low"/"medium"/"high"/"xhigh"/"max",
    # or "" to omit. The model's chat template must honor it: Qwen3.8's
    # template uses ``enable_thinking`` instead, so this is inert there
    # and thinking is controlled by ARIA_VLLM_CHAT_TEMPLATE_KWARGS.
    reasoning_effort: str = get_optional_env("ARIA_VLLM_REASONING_EFFORT", "low")

    # Context sizes for each model type
    # Use int(v) if v is non-empty, otherwise fall back to default
    chat_context_size = (
        int(v) if (v := get_optional_env("CHAT_CONTEXT_SIZE", "")) else 65536
    )

    # Chat template file (Jinja2) for tool-calling format.
    # Resolved relative to the project root (Path.cwd())
    # Empty string = use model's built-in template.
    _chat_template_raw = get_optional_env("CHAT_TEMPLATE_FILE", "")
    chat_template_file: Path | None = (
        Path.cwd() / Path(_chat_template_raw) if _chat_template_raw else None
    )

    enforce_eager: bool = (
        get_optional_env("ARIA_VLLM_ENFORCE_EAGER", "").lower() == "true"
    )

    # Max concurrent sequences. vLLM defaults to 256, which is too many
    # for hybrid Mamba+attention models at large context sizes (each
    # sequence needs a Mamba cache block). Lower this if you see
    # "max_num_seqs exceeds available Mamba cache blocks" errors.
    max_num_seqs: int | None = (
        int(v) if (v := get_optional_env("ARIA_VLLM_MAX_NUM_SEQS", "128")) else None
    )


class KnowledgeHub:
    """Configuration for the user documents knowledge hub (mini-RAG).

    Env-driven (see Browser). The directory defaults to
    ``~/.aria/knowledge`` (under ``ARIA_HOME``).
    """

    enabled: bool = get_optional_env("ARIA_KNOWLEDGE_ENABLED", "").lower() == "true"
    dir: str = get_optional_env("ARIA_KNOWLEDGE_DIR", str(Knowledge.path))
    chunk_size: int = int(get_optional_env("ARIA_KNOWLEDGE_CHUNK_SIZE", "512"))
    chunk_overlap: int = int(get_optional_env("ARIA_KNOWLEDGE_CHUNK_OVERLAP", "64"))
    pdf_merge_chars: int = int(
        get_optional_env("ARIA_KNOWLEDGE_PDF_MERGE_CHARS", "2000")
    )
    hybrid: bool = get_optional_env("ARIA_KNOWLEDGE_HYBRID", "true").lower() == "true"
    top_k: int = int(get_optional_env("ARIA_KNOWLEDGE_TOP_K", "4"))
    max_file_mb: int = int(get_optional_env("ARIA_KNOWLEDGE_MAX_FILE_MB", "50"))
    rerank_enabled: bool = (
        get_optional_env(
            "ARIA_KNOWLEDGE_RERANK_ENABLED",
            "true" if enabled else "false",
        ).lower()
        == "true"
    )
    rerank_model: str = get_optional_env(
        "ARIA_KNOWLEDGE_RERANK_MODEL",
        "jinaai/jina-reranker-v1-tiny-en",
    ).strip()
    rerank_cache_dir: str = get_optional_env("ARIA_KNOWLEDGE_RERANK_CACHE_DIR", "")
    auto_ground: bool = (
        get_optional_env("ARIA_KNOWLEDGE_AUTO_GROUND", "false").lower() == "true"
    )
    auto_ground_min_score: float = float(
        get_optional_env("ARIA_KNOWLEDGE_AUTO_GROUND_MIN_SCORE", "0.35")
    )
    watch: bool = get_optional_env("ARIA_KNOWLEDGE_WATCH", "false").lower() == "true"
    watch_interval: float = float(
        get_optional_env("ARIA_KNOWLEDGE_WATCH_INTERVAL", "300")
    )


class Research:
    """Configuration for the deterministic research pipeline."""

    timeout: float = float(get_optional_env("ARIA_RESEARCH_TIMEOUT", "600"))
    max_sources: int = int(get_optional_env("ARIA_RESEARCH_MAX_SOURCES", "6"))
    depth: int = int(get_optional_env("ARIA_RESEARCH_DEPTH", "1"))
    full_text: bool = (
        get_optional_env("ARIA_RESEARCH_FULL_TEXT", "true").lower() == "true"
    )
    schedule_interval_minutes: int = int(
        get_optional_env("ARIA_RESEARCH_SCHEDULE_INTERVAL", "1440")
    )
    semantic_scholar_api_key: str = get_optional_env("SEMANTIC_SCHOLAR_API_KEY", "")
    max_schedules: int = int(get_optional_env("ARIA_RESEARCH_MAX_SCHEDULES", "25"))
    report_retention_days: int = int(
        get_optional_env("ARIA_RESEARCH_REPORT_RETENTION_DAYS", "30")
    )


class Memory:
    """Configuration for automatic memory capture and injection."""

    auto_extract: bool = (
        get_optional_env("ARIA_MEMORY_AUTO_EXTRACT", "false").lower() == "true"
    )
    auto_inject: bool = (
        get_optional_env("ARIA_MEMORY_AUTO_INJECT", "false").lower() == "true"
    )
    extract_min_confidence: float = float(
        get_optional_env("ARIA_MEMORY_EXTRACT_MIN_CONFIDENCE", "0.6")
    )
    inject_top_k: int = int(get_optional_env("ARIA_MEMORY_INJECT_TOP_K", "3"))
    extraction_timeout: float = float(
        get_optional_env("ARIA_MEMORY_EXTRACTION_TIMEOUT", "60")
    )


class Search:
    """Configuration for web search providers.

    When a Tavily API key is set, ``web_search`` uses Tavily first and
    falls back to webserp. Without a key it uses webserp (metasearch CLI)
    only. Web search therefore does not depend on scraping when a key is
    configured.

    Stability controls: a provider that failed is skipped for
    ``cooldown_seconds`` so repeated agent retries fail fast instead of
    hanging on a blocked provider; identical successful queries are served
    from an in-memory cache for ``cache_ttl_seconds``.
    """

    tavily_api_key: str = get_optional_env("TAVILY_API_KEY", "").strip()
    cooldown_seconds: int = int(get_optional_env("ARIA_SEARCH_COOLDOWN_SECONDS", "60"))
    cache_ttl_seconds: int = int(
        get_optional_env("ARIA_SEARCH_CACHE_TTL_SECONDS", "300")
    )


class Browser:
    """Configuration for the headless browser binary (optional).

    Browser tools use Obscura, a self-contained headless browser with a
    CDP server, rendering, and screenshots. They are disabled if the
    binary is not installed. Run 'aria browser download' to install.

    The release binary is the ``-stealth`` build, so stealth mode is on by
    default. Set ``ARIA_BROWSER_STEALTH=false`` only when tracker blocking
    or TLS impersonation breaks a specific site.
    """

    version: str = get_optional_env("ARIA_BROWSER_VERSION", "0.2.9")
    port: int = int(get_optional_env("ARIA_BROWSER_PORT", "9222"))
    stealth: bool = get_optional_env("ARIA_BROWSER_STEALTH", "true").lower() == "true"

    @classmethod
    def get_bin_path(cls) -> Path:
        """Get the resolved binary directory path."""
        return Bin.path

    @classmethod
    def get_binary_path(cls) -> Path | None:
        """Get the binary path, or None if not installed.

        Returns:
            Path to the binary if it exists, None otherwise.
        """
        binary = cls.get_bin_path() / "obscura"
        return binary if binary.exists() else None

    @classmethod
    def is_available(cls) -> bool:
        """Check if the browser binary is installed and ready to use.

        Returns:
            True if the binary exists, False otherwise.
        """
        return cls.get_binary_path() is not None


def _extract_class_bodies() -> dict[str, str]:
    """Extract each config class body from this module's source.

    The bodies are stored so ``reload_env()`` can re-execute them
    against a fresh environment without re-importing the module.
    """
    import inspect
    import textwrap

    source = inspect.getsource(inspect.getmodule(Vllm) or __import__(__name__))
    bodies: dict[str, str] = {}
    for name in ("Vllm", "KnowledgeHub", "Research", "Memory", "Search", "Browser"):
        marker = f"class {name}:"
        start = source.index(marker) + len(marker)
        rest = source[start:]
        lines = rest.splitlines(keepends=True)
        end = len(rest)
        offset = 0
        for line in lines:
            # Body ends at the next top-level (column-0) statement.
            if line and not line[0].isspace() and line.strip():
                end = offset
                break
            offset += len(line)
        bodies[name] = textwrap.dedent(rest[:end])
    return bodies


_ENV_CLASS_BODIES: dict[str, str] = _extract_class_bodies()

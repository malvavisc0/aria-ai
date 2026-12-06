"""Environment-driven configuration classes.

Each class body is also stored as source text in ``_ENV_CLASS_BODIES``
so :func:`aria.config.reload_env` can re-execute it and pick up
values written to .env after import time.
"""

import os
from pathlib import Path

from aria.config import get_optional_env
from aria.config.folders import Bin, Knowledge, Models, Venvs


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
    version: str = get_optional_env("ARIA_VLLM_VERSION", "0.34.0")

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
        get_optional_env("ARIA_VLLM_PREFIX_CACHING", "").lower() == "true"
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

    max_tokens: int = int(get_optional_env("ARIA_MAX_TOKENS", "8192"))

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
    # One of "low"/"medium"/"high"/"none" (or "" to omit). Default "low".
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

    Env-driven (see Lightpanda). The directory defaults to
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


class Lightpanda:
    """Configuration for Lightpanda browser binary (optional).

    Lightpanda is a lightweight headless browser that provides CDP
    (Chrome DevTools Protocol) for full browser automation via Playwright.

    Browser tools are disabled if the binary is not installed.
    Run 'aria lightpanda download' to install.
    """

    version: str = get_optional_env("LIGHTPANDA_VERSION", "nightly")
    port: int = int(get_optional_env("LIGHTPANDA_PORT", "9222"))

    @classmethod
    def get_bin_path(cls) -> Path:
        """Get the resolved binary directory path."""
        return Bin.path

    @classmethod
    def get_binary_path(cls) -> Path | None:
        """Get the binary path, or None if not installed.

        Lightpanda uses a single binary name across platforms.

        Returns:
            Path to the binary if it exists, None otherwise.
        """
        binary = cls.get_bin_path() / "lightpanda"
        return binary if binary.exists() else None

    @classmethod
    def is_available(cls) -> bool:
        """Check if Lightpanda is installed and ready to use.

        Returns:
            True if the binary exists, False otherwise.
        """
        return cls.get_binary_path() is not None


class Voice:
    """Configuration for the local voice assistant (STT + TTS backends).

    Both components are optional and run on the host CPU. Voice features
    are disabled when no configured STT backend is installed — TTS-only is
    not useful. Run 'aria voice download' to install both.

    whisper-server and Parakeet run on the host CPU (persistent HTTP
    server and one-shot CLI respectively); kokoro-tts is a persistent
    HTTP server and piper a one-shot CLI. All fields are env-driven with
    sensible defaults.

    Voice is opt-in: set ``ARIA_VOICE_ENABLED=true`` to enable it
    (default is off). When disabled, no STT/TTS servers are started,
    the microphone stream is refused, and preflight skips voice checks.

    STT uses ``ARIA_STT_BACKEND=auto|parakeet|whisper-server``; ``auto``
    prefers Parakeet when its CLI and GGML model are installed and falls
    back to whisper.cpp. TTS uses ``ARIA_TTS_VOICE_ENGINE=kokoro|piper``.
    Parakeet weights are CC-BY-4.0; Piper is installed only in an isolated
    uv tool environment (GPL-3.0-or-later).
    """

    enabled: bool = get_optional_env("ARIA_VOICE_ENABLED", "false").lower() == "true"
    stt_backend: str = get_optional_env("ARIA_STT_BACKEND", "auto").strip().lower()
    stt_model: str = get_optional_env(
        "ARIA_STT_MODEL", "ggml-parakeet-tdt-0.6b-v3-q8_0.bin"
    ).strip()
    whisper_model: str = get_optional_env(
        "ARIA_VOICE_WHISPER_MODEL", "large-v3-turbo-q5_0"
    )
    whisper_port: int = int(get_optional_env("ARIA_VOICE_WHISPER_PORT", "9091"))
    whisper_threads: int = max(
        1,
        int(
            get_optional_env(
                "ARIA_VOICE_WHISPER_THREADS",
                str(min(32, os.cpu_count() or 4)),
            )
        ),
    )
    tts_engine: str = (
        get_optional_env("ARIA_TTS_VOICE_ENGINE", "kokoro").strip().lower()
    )
    piper_voice: str = get_optional_env(
        "ARIA_VOICE_PIPER_VOICE", "en_US-lessac-medium"
    ).strip()
    kokoro_voice: str = get_optional_env("ARIA_VOICE_KOKORO_VOICE", "af_heart")
    kokoro_lang: str = get_optional_env("ARIA_VOICE_KOKORO_LANG", "en-us")
    kokoro_port: int = int(get_optional_env("ARIA_VOICE_KOKORO_PORT", "9092"))
    audio_sample_rate: int = int(
        get_optional_env("ARIA_VOICE_AUDIO_SAMPLE_RATE", "16000")
    )
    silence_threshold_ms: float = float(
        get_optional_env("ARIA_VOICE_SILENCE_THRESHOLD_MS", "1300.0")
    )
    rms_threshold: int = int(get_optional_env("ARIA_VOICE_RMS_THRESHOLD", "800"))

    @classmethod
    def get_bin_path(cls) -> Path:
        """Get the resolved binary directory path."""
        return Bin.path

    @classmethod
    def get_whisper_binary_path(cls) -> Path | None:
        """Get the whisper.cpp server binary path, or None if not installed.

        The binary lives flat at ``~/.aria/bin/whisper-server``; the
        installer flattens the prebuilt's nested release dir so any
        ``libggml*.so`` companions sit next to the binary it loads them
        from. A nested leftover is a broken install — reported missing so
        preflight/init surface it instead of silently accepting it.
        """
        flat = Bin.path / "whisper-server"
        return flat if flat.is_file() else None

    @classmethod
    def get_whisper_model_path(cls) -> Path:
        """Get the GGUF model path for the configured whisper model."""
        return Models.path / f"ggml-{cls.whisper_model}.bin"

    @classmethod
    def get_parakeet_binary_path(cls) -> Path | None:
        """Get the parakeet-cli binary path, or None if not installed."""
        binary = Bin.path / "parakeet-cli"
        return binary if binary.is_file() else None

    @classmethod
    def get_parakeet_model_path(cls) -> Path:
        """Get the configured Parakeet GGML model path."""
        name = cls.stt_model
        if not name.endswith(".bin"):
            name = f"{name}.bin"
        return Models.path / name

    @classmethod
    def is_parakeet_available(cls) -> bool:
        """True when the Parakeet CLI and model are both installed."""
        return (
            cls.get_parakeet_binary_path() is not None
            and cls.get_parakeet_model_path().is_file()
        )

    @classmethod
    def resolve_stt_backend(cls) -> str | None:
        """Resolve the configured STT backend with a safe auto fallback."""
        requested = (cls.stt_backend or "auto").lower()
        parakeet = cls.is_parakeet_available()
        whisper = cls.get_whisper_binary_path() is not None
        if requested == "parakeet":
            return "parakeet" if parakeet else None
        if requested == "whisper-server":
            return "whisper-server" if whisper else None
        if parakeet:
            return "parakeet"
        return "whisper-server" if whisper else None

    @classmethod
    def get_kokoro_dir(cls) -> Path:
        """Get the kokoro model directory (~/.aria/models/kokoro)."""
        return Models.path / "kokoro"

    @classmethod
    def get_kokoro_model_path(cls) -> Path:
        """Get the kokoro ONNX model path."""
        return cls.get_kokoro_dir() / "kokoro-v1.0.onnx"

    @classmethod
    def get_kokoro_voices_path(cls) -> Path:
        """Get the kokoro voices file path."""
        return cls.get_kokoro_dir() / "voices-v1.0.bin"

    @classmethod
    def get_kokoro_python(cls) -> Path | None:
        """Get the kokoro tool's Python interpreter, or None if not installed.

        ``uv tool install kokoro-tts`` places the interpreter at the
        conventional uv tool path. The persistent kokoro server runs under
        this interpreter so the ONNX model loads once per session.
        """
        python = (
            Path.home()
            / ".local"
            / "share"
            / "uv"
            / "tools"
            / "kokoro-tts"
            / "bin"
            / "python"
        )
        return python if python.exists() else None

    @classmethod
    def is_kokoro_available(cls) -> bool:
        """True when the kokoro ONNX model is present."""
        return cls.get_kokoro_model_path().exists()

    @classmethod
    def get_piper_dir(cls) -> Path:
        """Get the Piper voice directory (~/.aria/models/piper)."""
        return Models.path / "piper"

    @classmethod
    def get_piper_model_path(cls) -> Path:
        """Get the configured Piper voice ONNX model."""
        return cls.get_piper_dir() / f"{cls.piper_voice}.onnx"

    @classmethod
    def get_piper_config_path(cls) -> Path:
        """Get the Piper voice config beside its ONNX model."""
        return cls.get_piper_model_path().with_suffix(".onnx.json")

    @classmethod
    def get_piper_python(cls) -> Path | None:
        """Get the isolated piper-tts interpreter, or None if not installed."""
        python = (
            Path.home()
            / ".local"
            / "share"
            / "uv"
            / "tools"
            / "piper-tts"
            / "bin"
            / "python"
        )
        return python if python.exists() else None

    @classmethod
    def is_piper_available(cls) -> bool:
        """True when the Piper voice model and config are installed."""
        return (
            cls.get_piper_model_path().is_file()
            and cls.get_piper_config_path().is_file()
        )

    @classmethod
    def resolve_tts_engine(cls) -> str | None:
        """Resolve the configured TTS profile, falling back if needed."""
        requested = (cls.tts_engine or "kokoro").lower()
        kokoro = cls.is_kokoro_available() and cls.get_kokoro_python() is not None
        piper = cls.is_piper_available() and cls.get_piper_python() is not None
        if requested == "piper":
            return "piper" if piper else ("kokoro" if kokoro else None)
        if requested == "kokoro":
            return "kokoro" if kokoro else ("piper" if piper else None)
        if kokoro:
            return "kokoro"
        return "piper" if piper else None

    @classmethod
    def is_available(cls) -> bool:
        """Check if voice STT is installed and enabled (TTS is best-effort).

        Returns:
            True if voice is enabled and the whisper.cpp binary exists,
            False otherwise.
        """
        return cls.enabled and cls.resolve_stt_backend() is not None


def _extract_class_bodies() -> dict[str, str]:
    """Extract each config class body from this module's source.

    The bodies are stored so ``reload_env()`` can re-execute them
    against a fresh environment without re-importing the module.
    """
    import inspect
    import textwrap

    source = inspect.getsource(inspect.getmodule(Vllm) or __import__(__name__))
    bodies: dict[str, str] = {}
    for name in ("Vllm", "KnowledgeHub", "Lightpanda", "Voice"):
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

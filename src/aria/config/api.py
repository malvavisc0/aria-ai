"""Environment-driven configuration classes.

Each class body is also stored as source text in ``_ENV_CLASS_BODIES``
so :func:`aria.config.reload_env` can re-execute it and pick up
values written to .env after import time.
"""

from pathlib import Path

from aria.config import get_float_env, get_int_env, get_optional_env
from aria.config.folders import Bin, Knowledge


class Llm:
    """Configuration for the OpenAI-compatible chat endpoint.

    Aria does not launch an inference engine; it connects to whichever
    OpenAI-compatible server you run (vLLM, llama.cpp, MLX, SGLang, ...).
    """

    api_key: str = get_optional_env("CHAT_API_KEY", "sk-aria")
    vision_enabled: bool = get_optional_env("CHAT_VISION_ENABLED", "").lower() == "true"
    max_tokens: int = get_int_env("ARIA_MAX_TOKENS", 16384)

    # --- LLM sampling parameters ---
    temperature: float = get_float_env("CHAT_TEMPERATURE", 0.1)
    top_p: float = get_float_env("CHAT_TOP_P", 0.95)
    top_k: int = get_int_env("CHAT_TOP_K", 20)
    min_p: float = get_float_env("CHAT_MIN_P", 0.0)
    presence_penalty: float = get_float_env("CHAT_PRESENCE_PENALTY", 0.0)
    repetition_penalty: float = get_float_env("CHAT_REPETITION_PENALTY", 1.0)
    seed: int = get_int_env("CHAT_SEED", 42)
    # Request-level reasoning effort for thinking models; "" omits the field
    # so the engine/template default applies.
    reasoning_effort: str = get_optional_env("CHAT_REASONING_EFFORT", "medium")

    # Fallback chat window when the endpoint's /models payload advertises none.
    chat_context_size: int = get_int_env("CHAT_CONTEXT_SIZE", 65536)


class KnowledgeHub:
    """Configuration for the user documents knowledge hub (mini-RAG).

    Env-driven (see Browser). The directory defaults to
    ``~/.aria/knowledge`` (under ``ARIA_HOME``).
    """

    enabled: bool = get_optional_env("ARIA_KNOWLEDGE_ENABLED", "").lower() == "true"
    dir: str = get_optional_env("ARIA_KNOWLEDGE_DIR", str(Knowledge.path))
    chunk_size: int = get_int_env("ARIA_KNOWLEDGE_CHUNK_SIZE", 512)
    chunk_overlap: int = get_int_env("ARIA_KNOWLEDGE_CHUNK_OVERLAP", 64)
    pdf_merge_chars: int = get_int_env("ARIA_KNOWLEDGE_PDF_MERGE_CHARS", 2000)
    hybrid: bool = get_optional_env("ARIA_KNOWLEDGE_HYBRID", "true").lower() == "true"
    top_k: int = get_int_env("ARIA_KNOWLEDGE_TOP_K", 4)
    max_file_mb: int = get_int_env("ARIA_KNOWLEDGE_MAX_FILE_MB", 50)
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
    auto_ground_min_score: float = get_float_env(
        "ARIA_KNOWLEDGE_AUTO_GROUND_MIN_SCORE", 0.35
    )
    watch: bool = get_optional_env("ARIA_KNOWLEDGE_WATCH", "false").lower() == "true"
    watch_interval: float = get_float_env("ARIA_KNOWLEDGE_WATCH_INTERVAL", 300.0)


class Research:
    """Configuration for the deterministic research pipeline."""

    timeout: float = get_float_env("ARIA_RESEARCH_TIMEOUT", 600.0)
    max_sources: int = get_int_env("ARIA_RESEARCH_MAX_SOURCES", 6)
    depth: int = get_int_env("ARIA_RESEARCH_DEPTH", 1)
    full_text: bool = (
        get_optional_env("ARIA_RESEARCH_FULL_TEXT", "true").lower() == "true"
    )
    schedule_interval_minutes: int = get_int_env(
        "ARIA_RESEARCH_SCHEDULE_INTERVAL", 1440
    )
    semantic_scholar_api_key: str = get_optional_env("SEMANTIC_SCHOLAR_API_KEY", "")
    max_schedules: int = get_int_env("ARIA_RESEARCH_MAX_SCHEDULES", 25)
    report_retention_days: int = get_int_env("ARIA_RESEARCH_REPORT_RETENTION_DAYS", 30)


class Memory:
    """Configuration for automatic memory capture and injection."""

    auto_extract: bool = (
        get_optional_env("ARIA_MEMORY_AUTO_EXTRACT", "false").lower() == "true"
    )
    auto_inject: bool = (
        get_optional_env("ARIA_MEMORY_AUTO_INJECT", "false").lower() == "true"
    )
    extract_min_confidence: float = get_float_env(
        "ARIA_MEMORY_EXTRACT_MIN_CONFIDENCE", 0.6
    )
    inject_top_k: int = get_int_env("ARIA_MEMORY_INJECT_TOP_K", 3)
    extraction_timeout: float = get_float_env("ARIA_MEMORY_EXTRACTION_TIMEOUT", 60.0)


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

    source = inspect.getsource(inspect.getmodule(Llm) or __import__(__name__))
    bodies: dict[str, str] = {}
    for name in ("Llm", "KnowledgeHub", "Research", "Memory", "Search", "Browser"):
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

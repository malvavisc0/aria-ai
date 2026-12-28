"""Shared server lifecycle orchestration for the CLI and API.

Keeps the API startup and shutdown control flow in one place so
``aria.cli.server`` and the API lifespan cannot drift apart. Presentation
(Rich console output) is left to callers via an optional ``progress``
callback; this module only orchestrates and reports structured results.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
from urllib.error import URLError
from urllib.request import Request, urlopen

ProgressFn = Callable[[str], None]

_HEALTH_POLL_INTERVAL = 0.5


@dataclass
class StepResult:
    """Outcome of a lifecycle step (endpoint check, model download, ...)."""

    ok: bool
    error: str | None = None


@dataclass
class StopResult:
    """Outcome of a full server stop."""

    web_stopped: bool
    blocked_by_digest: bool = False


def _authenticated_get(url: str, timeout: float = 5, api_key: str | None = None) -> Any:
    """Open *url* carrying a bearer key.

    Defaults to the configured LLM API key; an explicit *api_key* carries
    through instead (e.g. a value prompted at ``aria init`` before it is
    persisted to ``.env``).
    """
    from aria.config.api import Llm as LlmConfig

    if api_key is None:
        api_key = LlmConfig.api_key
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    return urlopen(Request(url, headers=headers), timeout=timeout)


def is_endpoint_healthy() -> bool:
    """Return True if the configured chat endpoint responds on ``/models``."""
    from aria.config.models import Chat

    try:
        with _authenticated_get(f"{Chat.api_url}/models", timeout=5) as resp:
            return resp.status == 200
    except (URLError, OSError):
        return False


def endpoint_reachable(
    timeout: float = 10.0, url: str | None = None, api_key: str | None = None
) -> StepResult:
    """Probe an OpenAI-compatible endpoint's ``/models``.

    Args:
        timeout: Request timeout in seconds.
        url: Candidate endpoint URL; defaults to the configured ``Chat.api_url``.
        api_key: Optional bearer token; defaults to the configured LLM API key.

    Returns:
        StepResult with ``ok=True`` on HTTP 200, otherwise ``ok=False`` and an
        error message.
    """
    from aria.config.models import Chat

    target = url if url is not None else f"{Chat.api_url}/models"
    try:
        with _authenticated_get(target, timeout=timeout, api_key=api_key) as resp:
            if resp.status == 200:
                return StepResult(ok=True)
            return StepResult(
                ok=False, error=f"LLM endpoint returned HTTP {resp.status}"
            )
    except (URLError, OSError) as e:
        return StepResult(ok=False, error=f"LLM endpoint unreachable: {target}\n  {e}")


def ensure_endpoint_reachable(progress: ProgressFn | None = None) -> StepResult:
    """Verify the configured OpenAI-compatible endpoint is reachable."""
    result = endpoint_reachable()
    if result.ok and progress:
        progress("LLM endpoint reachable")
    return result


def ensure_browser_installed(progress: ProgressFn | None = None) -> None:
    """Download the browser binary if it is missing (no-op when installed)."""
    from aria.config.api import Browser

    if Browser.is_available():
        return

    from aria.scripts.browser import download_obscura

    if progress:
        progress("Obscura not installed — downloading...")
    download_obscura(bin_dir=Browser.get_bin_path(), version=Browser.version)


def download_model_snapshot(
    alias: str,
    raw_value: str,
    path: Path,
    max_retries: int = 3,
    progress: ProgressFn | None = None,
) -> None:
    """Download a HuggingFace model snapshot into *path* with retries.

    Raises:
        RuntimeError: When all attempts fail.
    """
    from huggingface_hub import snapshot_download

    from aria.config.huggingface import HuggingFace

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        if progress:
            progress(
                f"Downloading {alias} model ({raw_value})"
                if attempt == 1
                else f"Retrying {alias} model download (attempt {attempt}/{max_retries})"
            )
        try:
            snapshot_download(
                repo_id=raw_value,
                local_dir=str(path),
                token=HuggingFace.token,
                ignore_patterns=["onnx/*", "openvino/*", "openvino_model.*"],
            )
            if progress:
                progress(f"{alias} model ready at {path}")
            return
        except Exception as e:
            last_error = e

    raise RuntimeError(
        f"Failed to download {alias} model after {max_retries} attempts: {last_error}"
    )


def ensure_models_downloaded(progress: ProgressFn | None = None) -> None:
    """Auto-download the embeddings model if its local snapshot is missing.

    Used by both ``aria init`` and runtime startup. Only HuggingFace repo IDs
    are downloaded (absolute local paths are skipped). The chat model is
    served by the external engine and is never downloaded at runtime.
    """
    from os import getenv

    from aria.config.models import Embeddings

    if Embeddings.backend == "onnx":
        # FastEmbed caches its ONNX artifact; load_embeddings_sync downloads
        # it on first use (and `aria models download` prefetches).
        return
    model_path = Embeddings.model_path
    if not model_path:
        return

    path = Path(model_path)
    if path.exists() and path.is_dir():
        return

    raw_value = getenv("EMBED_MODEL_PATH", "")
    if not raw_value or Path(raw_value).is_absolute():
        return

    download_model_snapshot("embeddings", raw_value, path, progress=progress)


def wait_for_web_health(
    host: str,
    port: int,
    timeout: float,
    *,
    process_alive: Callable[[], bool] | None = None,
) -> bool:
    """Poll ``/health`` until the API returns 200 or *timeout* elapses.

    Exits early if ``process_alive`` reports the subprocess has died.
    """
    url = f"http://{host}:{port}/health"
    deadline = time.time() + timeout
    while time.time() < deadline:
        if process_alive is not None and not process_alive():
            return False
        try:
            with urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except (URLError, OSError):
            pass
        time.sleep(_HEALTH_POLL_INTERVAL)
    return False


def stop_server(
    progress: ProgressFn | None = None,
    force: bool = False,
) -> StopResult:
    """Stop the API and its detached browser server.

    Refuses to stop while the knowledge hub is digesting documents (live
    digest lease) unless *force* is set — stopping mid-digest orphans the
    in-flight docling subprocess and loses the index-state flush.
    """
    from aria.server.digest_lease import block_if_digesting
    from aria.server.manager import ServerManager

    if not force and block_if_digesting(progress):
        return StopResult(web_stopped=False, blocked_by_digest=True)

    manager = ServerManager()
    web_stopped = manager.stop()

    # Detached child servers (browser) can outlive the API's own
    # teardown, so stop them here as an external safety net — but only when
    # this call actually stopped a running API: with the web already dead,
    # the ports may belong to unrelated processes (e.g. Chrome's CDP port).
    if web_stopped:
        from aria.config.api import Browser
        from aria.server.process_utils import stop_port_listeners

        stop_port_listeners(Browser.port, "Browser", progress=progress)

    from aria.tools.database import get_tools_database

    get_tools_database().close()

    return StopResult(web_stopped=web_stopped)

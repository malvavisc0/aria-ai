"""Shared server lifecycle orchestration for the CLI and API.

Keeps the API + vLLM startup and shutdown control flow in one place so
``aria.cli.server`` and the API lifespan cannot drift apart. Presentation
(Rich console output) is left to callers via an optional ``progress``
callback; this module only orchestrates and reports structured results.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.error import URLError
from urllib.request import Request, urlopen

ProgressFn = Callable[[str], None]

_HEALTH_POLL_INTERVAL = 0.5
_VLLM_HEALTH_TIMEOUT = 120


@dataclass
class StepResult:
    """Outcome of a lifecycle step (endpoint check, vLLM start, ...)."""

    ok: bool
    error: str | None = None


@dataclass
class StopResult:
    """Outcome of a full server stop (API + vLLM)."""

    web_stopped: bool
    vllm_skipped: bool
    blocked_by_digest: bool = False
    vllm_killed_any: bool = False


def has_cuda() -> bool:
    """Return True if a CUDA-capable GPU is available."""
    try:
        from aria.helpers.nvidia import get_total_vram_mb

        return get_total_vram_mb() > 0
    except Exception:
        return False


def _authenticated_get(url: str, timeout: float = 5, api_key: str | None = None):
    """Open *url* carrying a bearer key.

    Defaults to the configured vLLM API key (remote mode only); an
    explicit *api_key* carries through instead (e.g. a value prompted
    at ``aria init`` before it is persisted to ``.env``).
    """
    from aria.config.api import Vllm as VllmConfig

    if api_key is None:
        api_key = VllmConfig.api_key if VllmConfig.remote else None
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    return urlopen(Request(url, headers=headers), timeout=timeout)


def is_vllm_healthy() -> bool:
    """Return True if the vLLM chat endpoint is responding.

    Remote mode probes the configured ``Chat.api_url``; local mode probes
    ``localhost:<chat port>/health``.
    """
    from aria.config.api import Vllm as VllmConfig
    from aria.config.models import Chat

    if VllmConfig.remote:
        try:
            with _authenticated_get(f"{Chat.api_url}/models", timeout=5) as resp:
                return resp.status == 200
        except (URLError, OSError):
            return False

    port = Chat.get_port()
    try:
        with urlopen(f"http://localhost:{port}/health", timeout=2) as resp:
            return resp.status == 200
    except (URLError, OSError):
        return False


def remote_endpoint_reachable(
    timeout: float = 10.0, url: str | None = None, api_key: str | None = None
) -> StepResult:
    """Probe a remote endpoint's ``/models`` (public wrapper).

    Args:
        timeout: Request timeout in seconds.
        url: Candidate endpoint URL; defaults to the configured ``Chat.api_url``.
        api_key: Optional bearer token; defaults to the configured vLLM API key.

    Returns:
        StepResult with ``ok=True`` on HTTP 200, otherwise ``ok=False`` and an
        error message.
    """
    return _remote_endpoint_reachable(timeout=timeout, url=url, api_key=api_key)


def _remote_endpoint_reachable(
    timeout: float = 10.0, url: str | None = None, api_key: str | None = None
) -> StepResult:
    """Probe a remote endpoint's ``/models``.

    Defaults to the configured ``Chat.api_url`` / vLLM API key; explicit
    *url*/*api_key* probe a candidate endpoint instead (``aria init``
    validates the user's values before they are persisted to ``.env``).
    """
    from aria.config.models import Chat

    target = url if url is not None else f"{Chat.api_url}/models"
    try:
        with _authenticated_get(target, timeout=timeout, api_key=api_key) as resp:
            if resp.status == 200:
                return StepResult(ok=True)
            return StepResult(
                ok=False, error=f"Remote endpoint returned HTTP {resp.status}"
            )
    except (URLError, OSError) as e:
        return StepResult(
            ok=False, error=f"Remote endpoint unreachable: {target}\n  {e}"
        )


def _ensure_local_endpoint(progress: ProgressFn | None = None) -> StepResult:
    """Local-mode endpoint bring-up: require CUDA, start vLLM if unhealthy."""
    if not has_cuda():
        return StepResult(
            ok=False,
            error=(
                "No CUDA-capable GPU detected. Local vLLM requires NVIDIA CUDA "
                "drivers.\nSet ARIA_VLLM_REMOTE=true to connect to a remote "
                "OpenAI-compatible endpoint."
            ),
        )

    if is_vllm_healthy():
        if progress:
            progress("OpenAI endpoint already running")
        return StepResult(ok=True)

    if progress:
        progress("Starting vLLM server\u2026")
    try:
        from aria.server.vllm import VllmServerManager

        VllmServerManager().start_all()
    except Exception as e:
        from aria.server.manager import ServerManager

        captured = ServerManager.get_startup_error()
        return StepResult(ok=False, error=captured or f"Failed to start vLLM: {e}")

    if progress:
        progress("OpenAI endpoint healthy")
    return StepResult(ok=True)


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
    """Auto-download configured chat/embeddings models if they are missing.

    Used by both ``aria init`` and runtime startup, so ``aria chat`` self-
    heals missing models. Only HuggingFace repo IDs are downloaded (absolute
    local paths are skipped). In remote mode the chat model is excluded —
    the remote endpoint serves it.
    """
    from os import getenv

    from aria.config.api import Vllm as VllmConfig
    from aria.config.models import Chat, Embeddings

    models_to_check = [
        ("chat", "CHAT_MODEL_PATH", Chat),
        ("embeddings", "EMBED_MODEL_PATH", Embeddings),
    ]
    if VllmConfig.remote:
        models_to_check = [m for m in models_to_check if m[0] != "chat"]

    for alias, env_var, config_cls in models_to_check:
        if alias == "embeddings" and config_cls.backend == "onnx":
            # FastEmbed caches its ONNX artifact; load_embeddings_sync
            # downloads it on first use (and `aria models download` prefetches).
            continue
        model_path = config_cls.model_path
        if not model_path:
            continue

        path = Path(model_path)
        if path.exists() and path.is_dir():
            continue

        raw_value = getenv(env_var, "")
        if not raw_value or Path(raw_value).is_absolute():
            continue

        download_model_snapshot(alias, raw_value, path, progress=progress)


def ensure_endpoint_reachable(progress: ProgressFn | None = None) -> StepResult:
    """Ensure the OpenAI-compatible endpoint is reachable before serving.

    Remote mode: validate the configured endpoint (fail-fast).
    Local mode: require CUDA, start vLLM if unhealthy, wait for health.

    The API adopts an already-healthy vLLM instead of restarting it
    (see ``aria.core.lifecycle._init_vllm_servers``), so starting vLLM here
    is the supported pattern — the same one the CLI uses.
    """
    from aria.config.api import Vllm as VllmConfig

    if VllmConfig.remote:
        result = _remote_endpoint_reachable()
        if result.ok and progress:
            progress("Remote OpenAI endpoint reachable")
        return result

    return _ensure_local_endpoint(progress)


def ensure_vllm_running(progress: ProgressFn | None = None) -> StepResult:
    """Start vLLM if not already running (safety net after API startup).

    Remote mode: verify the remote endpoint is reachable.
    Local mode: if vLLM is already healthy, adopt it; otherwise start it.
    """
    from aria.config.api import Vllm as VllmConfig

    if VllmConfig.remote:
        if is_vllm_healthy():
            return StepResult(ok=True)
        from aria.config.models import Chat

        return StepResult(
            ok=False, error=f"Remote vLLM endpoint not reachable: {Chat.api_url}"
        )

    if is_vllm_healthy():
        return StepResult(ok=True)

    if progress:
        progress("vLLM not running — starting\u2026")
    try:
        from aria.server.vllm import VllmServerManager

        VllmServerManager().start_all()
        return StepResult(ok=True)
    except Exception as e:
        from aria.server.manager import ServerManager

        captured = ServerManager.get_startup_error()
        return StepResult(ok=False, error=captured or f"Failed to start vLLM: {e}")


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
    skip_vllm: bool = False,
    progress: ProgressFn | None = None,
    force: bool = False,
) -> StopResult:
    """Stop the API, then vLLM (with orphan cleanup).

    Refuses to stop while the knowledge hub is digesting documents (live
    digest lease) unless *force* is set — stopping mid-digest orphans the
    in-flight docling subprocess and loses the index-state flush.

    Snapshots vLLM PIDs before stopping the API because the API shutdown
    hook may clear the PID file during teardown. Always attempts to stop
    vLLM — even if the API was already dead, vLLM may survive as an orphan.
    """
    from aria.config.api import Vllm as VllmConfig
    from aria.config.folders import Data as DataConfig
    from aria.server.digest_lease import block_if_digesting
    from aria.server.manager import ServerManager
    from aria.server.vllm import VllmServerManager

    if not force and block_if_digesting(progress):
        return StopResult(
            web_stopped=False,
            vllm_skipped=skip_vllm,
            blocked_by_digest=True,
        )

    vllm_pids: dict[str, int] = {}
    if not skip_vllm:
        vllm_pids = VllmServerManager()._pids.copy()

    manager = ServerManager()
    # The sentinel is written only when a live local API will consume it
    # during its graceful shutdown: a sentinel left by a failed stop
    # would make a later, unrelated stop silently skip vLLM shutdown.
    will_stop_web = manager.is_running()
    if skip_vllm and will_stop_web:
        (DataConfig.path / "skip_vllm_shutdown").touch()

    web_stopped = manager.stop()
    if skip_vllm and will_stop_web and not web_stopped:
        # The API never shut down gracefully, so nothing will consume the
        # sentinel: drop it instead of poisoning a later stop.
        (DataConfig.path / "skip_vllm_shutdown").unlink(missing_ok=True)

    vllm_killed_any = False
    if not skip_vllm and not VllmConfig.remote:
        if progress:
            progress("Stopping vLLM servers…")
        vllm = VllmServerManager()
        live_pids = {**vllm_pids, **vllm._pids}
        if live_pids:
            vllm._pids = live_pids
        killed, survived = vllm.stop_all()
        vllm_killed_any = bool(killed)
        if survived and progress:
            progress(f"Warning: {len(survived)} vLLM process(es) survived shutdown")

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

    return StopResult(
        web_stopped=web_stopped,
        vllm_skipped=skip_vllm,
        vllm_killed_any=vllm_killed_any,
    )

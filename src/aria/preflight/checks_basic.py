"""Basic preflight checks: environment, storage, and binaries."""

import os

from aria.preflight.results import CheckResult

# Required environment variables for the application to start
REQUIRED_ENV_VARS = [
    "ARIA_DB_FILENAME",
    "CHROMADB_PERSISTENT_PATH",
    "CHAT_MODEL",
    "CHAT_MODEL_PATH",
    "EMBED_MODEL_PATH",
    "CHAT_OPENAI_API",
    "MAX_ITERATIONS",
    "TOKEN_LIMIT_RATIO",
    "EMBEDDINGS_MODEL",
    "ARIA_AUTH_SECRET",
]


def _check_env_vars(checks: list[CheckResult]) -> None:
    """Check that all required environment variables are set."""
    from aria.config.api import Vllm as VllmConfig

    required = list(REQUIRED_ENV_VARS)
    if VllmConfig.remote:
        # CHAT_MODEL_PATH is not required in remote mode —
        # the model is served by the remote endpoint.
        required = [v for v in required if v != "CHAT_MODEL_PATH"]

    passed = sum(1 for var in required if os.getenv(var))
    total = len(required)

    if passed == total:
        checks.append(
            CheckResult(
                name="Environment variables",
                passed=True,
                category="environment",
                details=f"All {total} variables configured",
            )
        )
    else:
        # Report only the mode-appropriate list: listing an exempt var
        # (e.g. CHAT_MODEL_PATH in remote mode) as failed would block a
        # valid remote configuration.
        for var in required:
            if os.getenv(var):
                continue
            checks.append(
                CheckResult(
                    name=f"env:{var}",
                    passed=False,
                    category="environment",
                    error=f"'{var}' is not set",
                    hint=f"Add '{var}' to your .env file",
                )
            )


def _check_data_folder(checks: list[CheckResult]) -> None:
    """Check that the data folder exists."""
    from aria.config.folders import Data

    data_path = Data.path
    if data_path.exists():
        checks.append(
            CheckResult(
                name="Data folder",
                passed=True,
                category="storage",
                details=f"exists at {data_path}",
            )
        )
    else:
        checks.append(
            CheckResult(
                name="Data folder",
                passed=False,
                category="storage",
                error=f"does not exist: {data_path}",
                hint=f"Create the directory: mkdir -p {data_path}",
            )
        )


def _check_binaries(checks: list[CheckResult]) -> None:
    """Check that vLLM is installed (skipped in remote mode)."""
    from aria.config.api import Vllm as VllmConfig

    if VllmConfig.remote:
        checks.append(
            CheckResult(
                name="vLLM",
                passed=True,
                category="binaries",
                details="Remote mode — local install not required",
            )
        )
        return

    from aria.scripts.vllm import get_vllm_version, is_vllm_installed

    if is_vllm_installed():
        version = get_vllm_version()
        checks.append(
            CheckResult(
                name="vLLM",
                passed=True,
                category="binaries",
                details=f"v{version}",
            )
        )
    else:
        checks.append(
            CheckResult(
                name="vLLM",
                passed=False,
                category="binaries",
                error="vLLM is not installed",
                hint="Run: aria init  (or aria vllm install)",
            )
        )


def _legacy_lightpanda_note() -> str:
    """Return a migration note when Lightpanda-era artifacts are present."""
    from aria.config.folders import Bin

    actions = []
    if (Bin.path / "lightpanda").exists():
        actions.append(f"remove {Bin.path / 'lightpanda'}")
    if os.getenv("LIGHTPANDA_VERSION") or os.getenv("LIGHTPANDA_PORT"):
        actions.append("rename LIGHTPANDA_* env vars to OBSCURA_*")
    if not actions:
        return ""
    return " Legacy Lightpanda install detected — " + " and ".join(actions) + "."


def _check_obscura(checks: list[CheckResult]) -> None:
    """Check that Obscura is installed."""
    from aria.config.api import Obscura

    if Obscura.is_available():
        binary = Obscura.get_binary_path()
        checks.append(
            CheckResult(
                name="obscura",
                passed=True,
                category="binaries",
                details=f"Found at {binary}",
            )
        )
    else:
        checks.append(
            CheckResult(
                name="obscura",
                passed=False,
                category="binaries",
                error="Obscura is not installed",
                hint="Run: aria init  (or aria obscura download)"
                + _legacy_lightpanda_note(),
            )
        )


def _check_docling(checks: list[CheckResult]) -> None:
    """Report the docling worker state.

    The Granite-Docling worker is required: the documents tool and the
    knowledge hub both need it for PDF conversion. The hub's
    ``_pdf_chunks`` raises a skip with reason ``docling_not_installed``
    when PDFs are present and the worker is missing, so silent fallback
    cannot happen.
    """

    from aria.config.pdf import Pdf
    from aria.scripts.docling import detect_device, is_installed

    if not is_installed():
        # Warning, not a failure: the app works without docling
        # (ARIA_PDF_BACKEND=auto degrades to "no PDF conversion").
        checks.append(
            CheckResult(
                name="docling worker",
                passed=True,
                category="binaries",
                details="not installed; run 'aria init' (or 'aria docling install') for PDF conversion",
                warning=True,
            )
        )
        return

    device = Pdf.vlm_device
    if device == "auto":
        device = detect_device()

    model_cached = Pdf.is_model_cached()
    state = f"installed (device={device}, model_cached={model_cached})"
    if not model_cached:
        state += " — model downloads on first PDF conversion"
    checks.append(
        CheckResult(
            name="docling worker",
            passed=True,
            category="binaries",
            details=state,
        )
    )


def _check_vision(checks: list[CheckResult]) -> None:
    """Report the vision (image upload) state as an informational row.

    Vision is opt-in (``ARIA_VLLM_VISION_ENABLED=true``) and gates
    ``image/*`` attachments in the CLI, TUI, and API. It has no installable
    artifact — it depends on the chat model supporting vision — so the
    row is purely informational and never blocks or offers a download.
    ``aria check preflight`` renders it.
    """
    from aria.config.api import Vllm as VllmConfig

    if VllmConfig.vision_enabled:
        checks.append(
            CheckResult(
                name="vision",
                passed=True,
                category="binaries",
                details="Enabled (image uploads accepted)",
                informational=True,
            )
        )
    else:
        checks.append(
            CheckResult(
                name="vision",
                passed=True,
                category="binaries",
                details="Disabled (enable with ARIA_VLLM_VISION_ENABLED=true)",
                informational=True,
            )
        )

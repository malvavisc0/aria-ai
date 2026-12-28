"""Basic preflight checks: environment, storage, and binaries."""

import os

from aria.preflight.results import CheckResult

# Required environment variables for the application to start
REQUIRED_ENV_VARS = [
    "ARIA_DB_FILENAME",
    "CHROMADB_PERSISTENT_PATH",
    "CHAT_MODEL",
    "EMBED_MODEL_PATH",
    "CHAT_OPENAI_API",
    "MAX_ITERATIONS",
    "TOKEN_LIMIT_RATIO",
    "EMBEDDINGS_MODEL",
    "ARIA_AUTH_SECRET",
]


def _check_env_vars(checks: list[CheckResult]) -> None:
    """Check that all required environment variables are set."""
    passed = sum(1 for var in REQUIRED_ENV_VARS if os.getenv(var))
    total = len(REQUIRED_ENV_VARS)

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
        for var in REQUIRED_ENV_VARS:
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


def _check_browser(checks: list[CheckResult]) -> None:
    """Check that the browser binary is installed."""
    from aria.config.api import Browser

    if Browser.is_available():
        binary = Browser.get_binary_path()
        checks.append(
            CheckResult(
                name="browser",
                passed=True,
                category="binaries",
                details=f"Found at {binary}",
            )
        )
    else:
        checks.append(
            CheckResult(
                name="browser",
                passed=False,
                category="binaries",
                error="Browser is not installed",
                hint="Run: aria init  (or aria browser download)",
            )
        )


def _check_docling(checks: list[CheckResult]) -> None:
    """Report the docling worker state.

    The Granite-Docling worker is recommended: the documents tool and the
    knowledge hub use it for PDF conversion. When it is missing, the PDF
    backend degrades (``ARIA_PDF_BACKEND=auto`` produces no PDF
    conversion) and the hub skips PDFs with reason
    ``docling_not_installed``, so this check warns and continues instead
    of failing startup.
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
                details="not installed; run 'aria init' (or 'aria documents install') for PDF conversion",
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

    Vision is opt-in (``CHAT_VISION_ENABLED=true``) and gates
    ``image/*`` attachments in the CLI, TUI, and API. It has no installable
    artifact — it depends on the chat model supporting vision — so the
    row is purely informational and never blocks or offers a download.
    ``ax doctor preflight`` renders it.
    """
    from aria.config.api import Llm as LlmConfig

    if LlmConfig.vision_enabled:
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
                details="Disabled (enable with CHAT_VISION_ENABLED=true)",
                informational=True,
            )
        )

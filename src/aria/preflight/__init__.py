"""Preflight checks for the Aria runtime.

Verifies that all required dependencies are in place before starting
the Aria runtime:
  - Required environment variables are set
  - Data folder exists
  - Browser and optional docling worker are installed
  - Vision state is reported
  - Embeddings model is configured and available
  - Token limit is within context bounds
  - LLM endpoint connectivity is reported
  - Knowledge database and agent tools are available

Example:
    ```python
    from aria.preflight import run_preflight_checks

    result = run_preflight_checks()
    if not result.passed:
        for failure in result.failures:
            print(f"Missing: {failure.error}")
            print(f"Fix: {failure.hint}")
    ```
"""

from aria.preflight.checks_basic import (
    REQUIRED_ENV_VARS,
    _check_browser,
    _check_data_folder,
    _check_docling,
    _check_env_vars,
    _check_vision,
)
from aria.preflight.checks_models import (
    _check_models,
    _check_token_limit,
)
from aria.preflight.checks_runtime import (
    _check_llm_server,
    _check_memory_db,
    _check_tool_loading,
)
from aria.preflight.results import CheckResult, PreflightResult

__all__ = [
    "REQUIRED_ENV_VARS",
    "CheckResult",
    "PreflightResult",
    "run_preflight_checks",
]


def run_preflight_checks() -> PreflightResult:
    """Run all preflight checks required before starting the runtime.

    Checks performed (all run before returning so every failure is reported):
        1. All required environment variables are set
        2. Data folder exists
        3. Browser is installed
        4. Docling worker is installed
        5. Vision (image upload) state — informational, never blocks
        6. Embeddings model is configured and downloaded
        7. Token limit is within context bounds
        8. LLM endpoint connectivity (informational)
        9. Knowledge database access
       10. Tool loading

    Returns:
        PreflightResult with pass/fail status and all check details.
    """
    checks: list[CheckResult] = []

    _check_env_vars(checks)
    _check_data_folder(checks)
    _check_browser(checks)
    _check_docling(checks)
    _check_vision(checks)
    _check_models(checks)
    _check_token_limit(checks)
    _check_llm_server(checks)
    _check_memory_db(checks)
    _check_tool_loading(checks)

    return PreflightResult(
        passed=all(c.passed for c in checks),
        checks=checks,
    )

"""Model and token-limit preflight checks."""

from aria.preflight.results import CheckResult


def _check_model_exists(model_path: str) -> bool:
    """Check if a model directory exists under ~/.aria/models/.

    All models must reside under ~/.aria/models/. Only local
    directory existence is checked — HF cache is not used.

    Args:
        model_path: Resolved absolute path to the model directory.

    Returns:
        True if the model directory exists locally.
    """
    from pathlib import Path

    if not model_path:
        return False
    path = Path(model_path)
    return path.is_absolute() and path.exists() and path.is_dir()


def _check_models(checks: list[CheckResult]) -> None:
    """Check that the embeddings model is configured and available.

    With the ONNX backend the embeddings model is a FastEmbed source (HF
    repo id) rather than a local directory, so its check is on configuration,
    mirroring :func:`ensure_models_downloaded` which skips it too. The chat
    model is served by the external engine and checked at runtime.
    """
    from aria.config.models import Embeddings

    alias = "embeddings"
    model_path = Embeddings.model_path
    display_name = f"{alias} model"

    if not model_path and Embeddings.backend == "onnx":
        try:
            # Embeddings.source raises when EMBEDDINGS_MODEL is unset;
            # that is exactly the "not configured" outcome here.
            source = Embeddings.source
        except ValueError:
            source = ""
        if source:
            checks.append(
                CheckResult(
                    name=display_name,
                    passed=True,
                    category="models",
                    details=f"FastEmbed ONNX source: {source}",
                )
            )
        else:
            checks.append(
                CheckResult(
                    name=display_name,
                    passed=False,
                    category="models",
                    error="not configured (EMBEDDINGS_MODEL env var not set)",
                    hint="Set EMBEDDINGS_MODEL in your .env file",
                )
            )
        return

    if not model_path:
        checks.append(
            CheckResult(
                name=display_name,
                passed=False,
                category="models",
                error="not configured (env var not set)",
                hint=(
                    "Set the corresponding env var in your .env file "
                    f"(e.g. {alias.upper()}_MODEL_PATH)"
                ),
            )
        )
        return

    if _check_model_exists(model_path):
        checks.append(
            CheckResult(
                name=display_name,
                passed=True,
                category="models",
                details=model_path,
            )
        )
    else:
        checks.append(
            CheckResult(
                name=display_name,
                passed=False,
                category="models",
                error=f"not downloaded ({model_path})",
                hint=f"Run: aria init  (or aria models download --model {alias})",
            )
        )


def _format_context_size(tokens: int) -> str:
    """Format a token count using binary K/M units (e.g. 1048576 -> "1M").

    Uses 1024-based (KiB/MiB-style) division so that common power-of-two
    context sizes like 1048576 render as "1M" instead of the misleading
    "1048K" produced by decimal (// 1000) division.
    """
    if tokens % (1024 * 1024) == 0:
        return f"{tokens // (1024 * 1024)}M"
    if tokens % 1024 == 0:
        return f"{tokens // 1024}K"
    return str(tokens)


def _check_token_limit(checks: list[CheckResult]) -> None:
    """Check that TOKEN_LIMIT_RATIO is within safe bounds.

    The memory token limit (TOKEN_LIMIT_RATIO × configured context) must
    leave room for system prompt, tool definitions, user input, and model
    response generation.
    """
    from aria.config.api import Llm as LlmConfig
    from aria.config.models import Embeddings as EmbeddingsConfig

    ratio = EmbeddingsConfig.token_limit_ratio
    configured_ctx = LlmConfig.chat_context_size
    token_limit = int(configured_ctx * ratio)

    # Reserve 10% of context for system prompt, tools, and response
    max_safe_ratio = 0.90

    if ratio > max_safe_ratio:
        checks.append(
            CheckResult(
                name="Token limit",
                passed=False,
                category="environment",
                error=(
                    f"TOKEN_LIMIT_RATIO ({ratio:.0%}) exceeds safe limit "
                    f"({max_safe_ratio:.0%}) of {configured_ctx:,} context. "
                    f"Max safe token limit: {int(configured_ctx * max_safe_ratio):,}"
                ),
                hint=(
                    "Reduce TOKEN_LIMIT_RATIO in your .env file to leave room "
                    "for system prompts and model responses"
                ),
            )
        )
    else:
        limit_k = _format_context_size(token_limit)
        ctx_k = _format_context_size(configured_ctx)
        checks.append(
            CheckResult(
                name="Token limit",
                passed=True,
                category="environment",
                details=f"{limit_k} for memory ({ratio:.0%} of {ctx_k} context)",
            )
        )

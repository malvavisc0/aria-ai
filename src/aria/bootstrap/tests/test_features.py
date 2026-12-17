"""Tests for the feature matrix and .env writer.

Covers the four quadrants of the (chat_mode, has_gpu) matrix plus re-run
idempotence: user-set .env values are never overwritten.
"""

from __future__ import annotations

from importlib.resources import as_file, files
from pathlib import Path

from aria.bootstrap.detect import HardwareProfile
from aria.bootstrap.features import (
    CHAT_MODE_LOCAL,
    CHAT_MODE_REMOTE,
    FeatureChoices,
    apply_mode_to_env,
    small_gpu_warning,
    vision_enabled_for_config,
)


def _hw(vram: int) -> HardwareProfile:
    return HardwareProfile(
        has_nvidia_gpu=vram > 0,
        has_rocm=False,
        cuda_version="12.8" if vram > 0 else "",
        vram_mb=vram,
        per_gpu_vram_mb=vram,
        platform="nvidia" if vram > 0 else "cpu",
    )


def _copy_template_env(tmp_path: Path) -> Path:
    """Copy the packaged .env.example into tmp_path/.env for a fresh write."""
    with as_file(files("aria").joinpath(".env.example")) as src:
        (tmp_path / ".env").write_text(src.read_text(), encoding="utf-8")
    return tmp_path / ".env"


def _read_env_value(env_path: Path, key: str) -> str:
    from aria.helpers.dotenv import parse_dotenv

    values, _ = parse_dotenv(env_path)
    return values.get(key, "")


# ---------------------------------------------------------------------------
# Quadrant: remote + no GPU
# ---------------------------------------------------------------------------


def test_remote_no_gpu_uses_cpu_docling(monkeypatch, tmp_path: Path) -> None:
    env = _copy_template_env(tmp_path)
    monkeypatch.setenv("ARIA_HOME", str(tmp_path))
    choices = FeatureChoices(
        vision=False,
        remote_url="https://api.openai.com/v1",
        remote_api_key="sk-test",
        remote_model="gpt-4o",
    )
    changed = apply_mode_to_env(env, CHAT_MODE_REMOTE, _hw(0), choices)
    assert _read_env_value(env, "ARIA_VLLM_REMOTE") == "true"
    assert _read_env_value(env, "ARIA_DOCLING_DEVICE") == "cpu"
    assert _read_env_value(env, "CHAT_OPENAI_API") == "https://api.openai.com/v1"
    assert _read_env_value(env, "ARIA_VLLM_API_KEY") == "sk-test"
    assert _read_env_value(env, "CHAT_MODEL") == "gpt-4o"
    # Remote never touches tier-derived chat keys.
    assert "CHAT_MODEL_PATH" not in changed


# ---------------------------------------------------------------------------
# Quadrant: remote + GPU (GPU still used locally for docling)
# ---------------------------------------------------------------------------


def test_remote_with_gpu_keeps_auto_docling(monkeypatch, tmp_path: Path) -> None:
    env = _copy_template_env(tmp_path)
    monkeypatch.setenv("ARIA_HOME", str(tmp_path))
    choices = FeatureChoices(
        vision=False,
        remote_url="https://api/v1",
        remote_api_key="sk",
        remote_model="gpt-4o",
    )
    apply_mode_to_env(env, CHAT_MODE_REMOTE, _hw(24576), choices)
    assert _read_env_value(env, "ARIA_VLLM_REMOTE") == "true"
    # GPU present → docling auto (resolves to cuda), independent of chat mode.
    assert _read_env_value(env, "ARIA_DOCLING_DEVICE") == "auto"


# ---------------------------------------------------------------------------
# Quadrant: local + GPU (tier values written)
# ---------------------------------------------------------------------------


def test_local_with_gpu_writes_tier_values(monkeypatch, tmp_path: Path) -> None:
    env = _copy_template_env(tmp_path)
    monkeypatch.setenv("ARIA_HOME", str(tmp_path))
    choices = FeatureChoices(vision=True)
    changed = apply_mode_to_env(env, CHAT_MODE_LOCAL, _hw(24576), choices)
    assert _read_env_value(env, "ARIA_VLLM_REMOTE") == "false"
    assert (
        _read_env_value(env, "CHAT_MODEL_PATH") == "cyankiwi/Qwen3.6-35B-A3B-AWQ-4bit"
    )
    assert _read_env_value(env, "CHAT_MODEL") == "Qwen3.6-35B-A3B"
    assert _read_env_value(env, "CHAT_CONTEXT_SIZE") == "131072"
    assert _read_env_value(env, "ARIA_VLLM_QUANT") == ""
    assert _read_env_value(env, "ARIA_DOCLING_DEVICE") == "auto"
    assert _read_env_value(env, "ARIA_VLLM_VISION_ENABLED") == "true"
    assert "CHAT_MODEL_PATH" in changed


# ---------------------------------------------------------------------------
# Quadrant: local + small GPU (4B W4A16 tier, 64K context, warning)
# ---------------------------------------------------------------------------


def test_local_small_gpu_uses_4b_tier_and_warns(monkeypatch, tmp_path: Path) -> None:
    env = _copy_template_env(tmp_path)
    monkeypatch.setenv("ARIA_HOME", str(tmp_path))
    hw = _hw(8192)
    choices = FeatureChoices(vision=False)
    apply_mode_to_env(env, CHAT_MODE_LOCAL, hw, choices)
    assert (
        _read_env_value(env, "CHAT_MODEL_PATH")
        == "OpenTensorLab/Qwen3.8-4B-Distill-W4A16-AutoRound"
    )
    assert _read_env_value(env, "CHAT_MODEL") == "Qwen3.8-4B-Distill"
    assert _read_env_value(env, "CHAT_CONTEXT_SIZE") == "65536"
    assert _read_env_value(env, "ARIA_VLLM_QUANT") == ""
    # Small-GPU advisory emitted when CUDA docling is enabled.
    assert small_gpu_warning(hw) is not None


def test_small_gpu_warning_suppressed_at_threshold() -> None:
    # 12288 MB is the boundary; warn only below it.
    assert small_gpu_warning(_hw(12288)) is None
    assert small_gpu_warning(_hw(12287)) is not None


def test_small_gpu_warning_none_without_gpu() -> None:
    assert small_gpu_warning(_hw(0)) is None


# ---------------------------------------------------------------------------
# Re-run: user values never overwritten
# ---------------------------------------------------------------------------


def test_rerun_preserves_user_chat_model_path(monkeypatch, tmp_path: Path) -> None:
    env = _copy_template_env(tmp_path)
    monkeypatch.setenv("ARIA_HOME", str(tmp_path))
    # First run writes the tier default.
    apply_mode_to_env(env, CHAT_MODE_LOCAL, _hw(24576), FeatureChoices(vision=True))
    # User customizes CHAT_MODEL_PATH by hand.
    from aria.helpers.dotenv import parse_dotenv, write_dotenv

    values, raw = parse_dotenv(env)
    values["CHAT_MODEL_PATH"] = "my-org/my-custom-model"
    write_dotenv(env, values, raw)
    # Second run must NOT overwrite the user's value.
    changed = apply_mode_to_env(
        env, CHAT_MODE_LOCAL, _hw(24576), FeatureChoices(vision=True)
    )
    assert _read_env_value(env, "CHAT_MODEL_PATH") == "my-org/my-custom-model"
    assert "CHAT_MODEL_PATH" not in changed


def test_rerun_explicit_choice_overrides_previous_value(
    monkeypatch, tmp_path: Path
) -> None:
    """An explicit --with-vision/--no-vision on this run is the latest decision."""
    env = _copy_template_env(tmp_path)
    monkeypatch.setenv("ARIA_HOME", str(tmp_path))
    # A previous init (or hand edit) set vision off.
    from aria.helpers.dotenv import parse_dotenv, write_dotenv

    values, raw = parse_dotenv(env)
    values["ARIA_VLLM_VISION_ENABLED"] = "false"
    write_dotenv(env, values, raw)
    # Re-running with an explicit choice must apply it.
    changed = apply_mode_to_env(
        env, CHAT_MODE_LOCAL, _hw(24576), FeatureChoices(vision=True)
    )
    assert _read_env_value(env, "ARIA_VLLM_VISION_ENABLED") == "true"
    assert "ARIA_VLLM_VISION_ENABLED" in changed


def test_rerun_without_choice_leaves_vision_value(monkeypatch, tmp_path: Path) -> None:
    """No explicit flag: a previously chosen value is left untouched."""
    env = _copy_template_env(tmp_path)
    monkeypatch.setenv("ARIA_HOME", str(tmp_path))
    from aria.helpers.dotenv import parse_dotenv, write_dotenv

    values, raw = parse_dotenv(env)
    values["ARIA_VLLM_VISION_ENABLED"] = "false"
    write_dotenv(env, values, raw)
    changed = apply_mode_to_env(
        env, CHAT_MODE_LOCAL, _hw(24576), FeatureChoices(vision=None)
    )
    assert _read_env_value(env, "ARIA_VLLM_VISION_ENABLED") == "false"
    assert "ARIA_VLLM_VISION_ENABLED" not in changed


# ---------------------------------------------------------------------------
# vision_enabled_for_config
# ---------------------------------------------------------------------------


def test_vision_enabled_for_config_local_requires_gpu() -> None:
    # Local mode: vision needs a local GPU even when the user opted in.
    assert (
        vision_enabled_for_config(
            _hw(24576), CHAT_MODE_LOCAL, FeatureChoices(vision=True)
        )
        is True
    )
    assert (
        vision_enabled_for_config(_hw(0), CHAT_MODE_LOCAL, FeatureChoices(vision=True))
        is False
    )


def test_vision_enabled_for_config_remote_is_user_choice() -> None:
    assert (
        vision_enabled_for_config(_hw(0), CHAT_MODE_REMOTE, FeatureChoices(vision=True))
        is True
    )
    assert (
        vision_enabled_for_config(
            _hw(0), CHAT_MODE_REMOTE, FeatureChoices(vision=False)
        )
        is False
    )

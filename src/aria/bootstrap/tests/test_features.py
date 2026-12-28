"""Tests for the init .env writer and small-GPU advisory."""

from __future__ import annotations

from importlib.resources import as_file, files
from pathlib import Path

from aria.bootstrap.detect import HardwareProfile
from aria.bootstrap.features import (
    FeatureChoices,
    apply_features_to_env,
    small_gpu_warning,
)
from aria.helpers.dotenv import parse_dotenv, write_dotenv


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
    values, _ = parse_dotenv(env_path)
    return values.get(key, "")


def test_endpoint_fields_written_when_explicit(tmp_path: Path) -> None:
    env = _copy_template_env(tmp_path)
    choices = FeatureChoices(
        endpoint_url="https://api.openai.com/v1",
        api_key="sk-test",
        model="gpt-4o",
    )

    changed = apply_features_to_env(env, _hw(0), choices)

    assert _read_env_value(env, "CHAT_OPENAI_API") == "https://api.openai.com/v1"
    assert _read_env_value(env, "CHAT_API_KEY") == "sk-test"
    assert _read_env_value(env, "CHAT_MODEL") == "gpt-4o"
    assert {"CHAT_OPENAI_API", "CHAT_API_KEY", "CHAT_MODEL"} <= set(changed)


def test_endpoint_fields_preserved_without_choices(tmp_path: Path) -> None:
    env = _copy_template_env(tmp_path)
    values, raw = parse_dotenv(env)
    values["CHAT_OPENAI_API"] = "https://custom.example/v1"
    values["CHAT_API_KEY"] = "sk-custom"
    values["CHAT_MODEL"] = "custom-model"
    write_dotenv(env, values, raw)

    changed = apply_features_to_env(env, _hw(0), FeatureChoices())

    assert _read_env_value(env, "CHAT_OPENAI_API") == "https://custom.example/v1"
    assert _read_env_value(env, "CHAT_API_KEY") == "sk-custom"
    assert _read_env_value(env, "CHAT_MODEL") == "custom-model"
    assert not {"CHAT_OPENAI_API", "CHAT_API_KEY", "CHAT_MODEL"} & set(changed)


def test_docling_device_follows_detected_hardware(tmp_path: Path) -> None:
    env = _copy_template_env(tmp_path)
    apply_features_to_env(env, _hw(0), FeatureChoices())
    assert _read_env_value(env, "ARIA_DOCLING_DEVICE") == "cpu"

    env_gpu = tmp_path / "gpu.env"
    with as_file(files("aria").joinpath(".env.example")) as src:
        env_gpu.write_text(src.read_text(), encoding="utf-8")
    apply_features_to_env(env_gpu, _hw(24576), FeatureChoices())
    assert _read_env_value(env_gpu, "ARIA_DOCLING_DEVICE") == "auto"


def test_vision_explicit_choice_overrides_stored_value(tmp_path: Path) -> None:
    env = _copy_template_env(tmp_path)

    apply_features_to_env(env, _hw(0), FeatureChoices(vision=True))
    assert _read_env_value(env, "CHAT_VISION_ENABLED") == "true"

    apply_features_to_env(env, _hw(0), FeatureChoices(vision=False))
    assert _read_env_value(env, "CHAT_VISION_ENABLED") == "false"


def test_rerun_without_vision_choice_keeps_stored_value(tmp_path: Path) -> None:
    env = _copy_template_env(tmp_path)
    apply_features_to_env(env, _hw(0), FeatureChoices(vision=True))

    changed = apply_features_to_env(env, _hw(0), FeatureChoices(vision=None))

    assert _read_env_value(env, "CHAT_VISION_ENABLED") == "true"
    assert "CHAT_VISION_ENABLED" not in changed


def test_small_gpu_warning_suppressed_at_threshold() -> None:
    assert small_gpu_warning(_hw(12288)) is None
    assert small_gpu_warning(_hw(12287)) is not None


def test_small_gpu_warning_none_without_gpu() -> None:
    assert small_gpu_warning(_hw(0)) is None

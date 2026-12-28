"""Feature application for ``aria init``.

``FeatureChoices`` carries the user's opt-ins (endpoint settings, vision);
the ``.env`` writer applies them and never overwrites a user-set value when
no explicit choice was given — init is re-runnable.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from aria.bootstrap.detect import HardwareProfile
from aria.helpers.dotenv import parse_dotenv, write_dotenv


@dataclass
class FeatureChoices:
    """User choices collected by the ``aria init`` flow (or env-derived).

    Attributes:
        vision: User choice for ``CHAT_VISION_ENABLED``. ``None`` means
            "not asked / keep stored value".
        endpoint_url / api_key / model: OpenAI-compatible endpoint fields.
            Empty strings leave the stored ``.env`` value untouched.
    """

    vision: bool | None = None
    endpoint_url: str = ""
    api_key: str = ""
    model: str = ""


def _resolve_vision_value(choices: FeatureChoices) -> str | None:
    """Resolve the ``CHAT_VISION_ENABLED`` value, or None to skip.

    An explicit ``--with-vision`` / ``--no-vision`` choice on THIS run is
    the user's most recent decision and always wins. No explicit choice
    leaves the value as-is.
    """
    if choices.vision is None:
        return None
    return "true" if choices.vision else "false"


def _apply_endpoint_env(
    choices: FeatureChoices, set_fn: Callable[[str, str], None]
) -> None:
    """Write the explicitly supplied OpenAI-compatible endpoint fields."""
    if choices.endpoint_url:
        set_fn("CHAT_OPENAI_API", choices.endpoint_url)
    if choices.api_key:
        set_fn("CHAT_API_KEY", choices.api_key)
    if choices.model:
        set_fn("CHAT_MODEL", choices.model)


def plan_features_to_env(
    env_path: Path,
    hardware: HardwareProfile,
    choices: FeatureChoices,
) -> tuple[dict[str, str], list[str], list[str]]:
    """Compute the updated ``.env`` values without writing.

    Returns ``(values, raw_lines, changed_keys)``. Endpoint fields are
    changed only when explicitly supplied; docling device is derived from
    hardware only when unset or still ``auto``.
    """
    values, raw_lines = parse_dotenv(env_path)
    changed: list[str] = []

    def _set(key: str, new_value: str) -> None:
        old = values.get(key, "")
        if old.strip() == new_value.strip():
            return
        values[key] = new_value
        changed.append(key)

    _apply_endpoint_env(choices, _set)

    # --- Docling device: only when unset/auto ---
    # An explicit user ARIA_DOCLING_DEVICE (cpu/cuda) must survive a re-run
    # of init; only derive it when nothing usable is set yet.
    docling_device = "auto" if hardware.has_nvidia_gpu else "cpu"
    if not values.get("ARIA_DOCLING_DEVICE", "").strip() or (
        values.get("ARIA_DOCLING_DEVICE", "").strip().lower() == "auto"
    ):
        _set("ARIA_DOCLING_DEVICE", docling_device)

    # --- Vision: explicit choice wins; no flag keeps the stored value ---
    vision_value = _resolve_vision_value(choices)
    if vision_value is not None:
        _set("CHAT_VISION_ENABLED", vision_value)

    return values, raw_lines, changed


def apply_features_to_env(
    env_path: Path,
    hardware: HardwareProfile,
    choices: FeatureChoices,
) -> list[str]:
    """Apply init choices to ``.env`` and return the changed keys.

    Args:
        env_path: Path to the ``.env`` file (must exist).
        hardware: Detected hardware profile.
        choices: User choices (vision and endpoint fields).
    """
    values, raw_lines, changed = plan_features_to_env(env_path, hardware, choices)
    if changed:
        write_dotenv(env_path, values, raw_lines)
    return changed


def small_gpu_warning(hardware: HardwareProfile) -> str | None:
    """Return the VRAM-contention advisory for small GPUs, or None.

    Uses per-GPU VRAM (with the total as a fallback): the external chat
    engine + CUDA docling share ONE card's budget.
    """
    effective_vram = hardware.per_gpu_vram_mb or hardware.vram_mb
    if not hardware.has_nvidia_gpu or effective_vram >= 12288:
        return None
    gb = effective_vram / 1024
    return (
        f"Small GPU detected ({gb:.0f} GB VRAM). Your chat engine + CUDA docling "
        "share the VRAM budget and may OOM when used concurrently."
    )

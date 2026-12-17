"""VRAM-tiered model defaults for ``aria init``.

Loads the packaged ``models.json`` and resolves the first matching tier
(``min_vram_mb`` inclusive, checked top-down) for a detected
``HardwareProfile``. Tier values are decided constants (not derived from
``calculate_max_safe_context``); init writes them explicitly to ``.env``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib.resources import as_file, files
from typing import Any

from aria.bootstrap.detect import HardwareProfile

_TIER_SCHEMA_KEYS = (
    "min_vram_mb",
    "chat_model",
    "quant",
    "context_size",
)


@dataclass(frozen=True)
class TierDefaults:
    """Resolved tier defaults for the given hardware.

    Attributes:
        chat_model: HuggingFace repo id for the chat model, or ``None``
            when no GPU is present (remote required).
        quant: vLLM quantization flag (``"gptq"`` / ``"awq"``) or ``None``.
        context_size: Decided ``CHAT_CONTEXT_SIZE`` value, or ``None``.
        served_model: Optional explicit ``CHAT_MODEL`` name. When unset it is
            derived from the repo id's last segment.
    """

    chat_model: str | None
    quant: str | None
    context_size: int | None
    served_model: str | None = None

    @property
    def served_model_name(self) -> str | None:
        """The ``CHAT_MODEL`` value derived from the tier repo id.

        ``CHAT_MODEL`` is the served-model name (``server/vllm.py`` passes
        it as ``served_model_name=Chat.model``) and is required by
        ``config/models.py``. Derived from the tier repo id's last segment
        (e.g. ``Qwen3.8-4B-Distill``) unless the tier sets an explicit name.
        """
        if not self.chat_model:
            return None
        return self.served_model or self.chat_model.rsplit("/", 1)[-1]


def _validate_tier(entry: Any) -> None:
    """Fail fast on a malformed tier entry."""
    if not isinstance(entry, dict):
        raise ValueError("bootstrap/models.json: tier entries must be objects")
    missing = [k for k in _TIER_SCHEMA_KEYS if k not in entry]
    if missing:
        raise ValueError(f"bootstrap/models.json: tier missing keys {missing}")


def _validate_floors(tiers: list[dict[str, Any]]) -> None:
    """Tiers must sort descending by ``min_vram_mb`` and end with the
    no-GPU catch-all so resolution always matches."""
    floors = [t["min_vram_mb"] for t in tiers]
    if floors != sorted(floors, reverse=True) or floors[-1] != 0:
        raise ValueError(
            "bootstrap/models.json: tiers must be sorted descending by "
            "min_vram_mb and end with the min_vram_mb=0 catch-all"
        )


def _load_tiers() -> list[dict[str, Any]]:
    """Load and validate the packaged tier definitions from ``models.json``.

    Tiers are returned in the file's declared order (top-down, first
    matching ``min_vram_mb`` wins). Validates the schema and the
    non-overlapping descending order so a corrupted file fails fast.
    """
    ref = files("aria.bootstrap").joinpath("models.json")
    with as_file(ref) as path:
        data = json.loads(path.read_text(encoding="utf-8"))

    raw_tiers = data.get("tiers")
    if not isinstance(raw_tiers, list) or not raw_tiers:
        raise ValueError("bootstrap/models.json: missing or empty 'tiers'")

    tiers: list[dict[str, Any]] = []
    for entry in raw_tiers:
        _validate_tier(entry)
        tiers.append(entry)
    _validate_floors(tiers)
    return tiers


def _as_tier(tier: dict[str, Any]) -> TierDefaults:
    return TierDefaults(
        chat_model=tier["chat_model"],
        quant=tier["quant"],
        context_size=tier["context_size"],
        served_model=tier.get("served_model"),
    )


def resolve_defaults(hardware: HardwareProfile) -> TierDefaults:
    """Pick the first matching tier (``min_vram_mb`` inclusive, top-down).

    Matched against PER-GPU VRAM: vLLM's budget applies per GPU, and with
    the default ``tensor_parallel_size=1`` only one card serves the
    model. A 2×8 GiB box must land on the 8 GiB tier, not the 16 GiB one
    (falls back to total VRAM only when the per-GPU probe is unavailable).

    ``_load_tiers`` guarantees a ``min_vram_mb=0`` catch-all, so the walk
    always resolves a tier — no-GPU hardware lands on the catch-all.
    """
    tiers = _load_tiers()
    effective_vram = hardware.per_gpu_vram_mb or hardware.vram_mb
    for tier in tiers[:-1]:
        if effective_vram >= tier["min_vram_mb"]:
            return _as_tier(tier)
    return _as_tier(tiers[-1])

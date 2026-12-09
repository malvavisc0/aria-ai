"""Flag-building helpers for the vLLM server command line."""

import json
from pathlib import Path
from typing import NamedTuple

from loguru import logger


def _read_model_config(model_path: str) -> dict | None:
    """Load the model's config.json, or None when unavailable."""
    if not model_path:
        return None
    config_path = Path(model_path) / "config.json"
    if not config_path.is_file():
        return None
    try:
        with open(config_path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def _model_is_mla(model_path: str) -> bool:
    """True when the model config uses latent (MLA) KV, e.g. Kimi/Ling."""
    cfg = _read_model_config(model_path)
    if cfg is None:
        return False
    text_cfg = cfg.get("text_config") or {}
    return bool(cfg.get("kv_lora_rank") or text_cfg.get("kv_lora_rank"))


def _model_uses_kda(model_path: str) -> bool:
    """True when the model has Kimi-Delta/linear-attention layers."""
    cfg = _read_model_config(model_path)
    if cfg is None:
        return False
    text_cfg = cfg.get("text_config") or {}
    return any(
        key in cfg or key in text_cfg
        for key in ("use_kda_lora", "num_kv_heads_for_linear_attn")
    )


def _apply_flags(cmd: list[str], flags: list[tuple[str, object, bool]]) -> None:
    """Extend ``cmd`` from a ``(flag, value, condition)`` table.

    - ``value is None`` → boolean flag (append ``flag`` only).
    - ``value`` is a list/tuple → ``flag`` followed by each element.
    - otherwise → ``[flag, str(value)]``.
    """
    for flag, value, cond in flags:
        if not cond:
            continue
        if value is None:
            cmd.append(flag)
        elif isinstance(value, (list, tuple)):
            cmd.append(flag)
            cmd.extend(str(x) for x in value)
        else:
            cmd.append(flag)
            cmd.append(str(value))


def _resolve_quant_and_dtype(
    quantization: str | None, dtype: str
) -> tuple[str | None, str]:
    """Resolve effective quantization (gptq→gptq_marlin) and dtype."""
    effective_quant: str | None = None
    if quantization:
        # vLLM v0.20+: gptq kernel is buggy for 4-bit; use gptq_marlin
        effective_quant = "gptq_marlin" if quantization == "gptq" else quantization
    effective_dtype = dtype
    # GPTQ only supports float16
    if (
        effective_quant is not None
        and effective_quant.startswith("gptq")
        and dtype == "auto"
    ):
        effective_dtype = "float16"
    return effective_quant, effective_dtype


class _KvBreakdown(NamedTuple):
    """Per-GPU memory breakdown used for KV-cache context clamping."""

    tp: int
    total_vram_mb: int
    managed_vram_mb: int
    per_gpu_model_mb: float
    overhead_mb: int
    available_kv_mb: float


def _kv_offloading_active(
    kv_offload_mode: str, kv_offloading_size_gb: float | None
) -> bool:
    """True when KV RAM offloading is actually in effect (mode + positive size)."""
    return (
        kv_offload_mode in ("auto", "ram")
        and kv_offloading_size_gb is not None
        and kv_offloading_size_gb > 0
    )


def _resolve_kv_cache_flags(
    kv_cache_dtype: str,
    offloading_active: bool,
    kv_offloading_backend: str,
    vision_enabled: bool,
    model_path: str = "",
    attention_backend: str = "",
) -> list[str]:
    """Build kv-cache-dtype/attention-backend flags.

    When KV offloading is active with the native backend, force
    kv_cache_dtype to fp16 ("auto"): the OffloadingConnector doesn't support
    HMA, so we disable it, but HMA-disabled mode requires all KV cache specs
    to be one unified type (fp8 on GPU + fp16 offload = two types → crash).

    ``attention_backend`` (ARIA_VLLM_ATTENTION_BACKEND) overrides automatic
    backend selection when set.
    """
    flags: list[str] = []
    if offloading_active and kv_offloading_backend == "native":
        if kv_cache_dtype and kv_cache_dtype != "auto":
            logger.info(
                "KV offloading with native backend: forcing "
                "kv_cache_dtype from {orig} to auto (fp16) — "
                "native OffloadingConnector is incompatible with "
                "fp8 KV cache and HMA-disabled mode.",
                orig=kv_cache_dtype,
            )
            kv_cache_dtype = "auto"

    if kv_cache_dtype and kv_cache_dtype != "auto":
        flags.extend(["--kv-cache-dtype", kv_cache_dtype])
    if attention_backend:
        flags.extend(["--attention-backend", attention_backend])
    elif (
        kv_cache_dtype
        and kv_cache_dtype.startswith("fp8")
        and not vision_enabled
        and not _model_is_mla(model_path)
    ):
        # FlashAttention v2 doesn't support fp8 KV cache — switch to FlashInfer.
        # Skip for vision/multimodal models where FlashInfer doesn't support
        # partial multimodal token full attention; vLLM auto-selects a backend.
        # MLA models are skipped too: FlashInfer has no MLA support
        # ("head_size not supported, MLA not supported"), and vLLM
        # auto-selects an MLA-capable backend for them.
        flags.extend(["--attention-backend", "flashinfer"])
    if _model_uses_kda(model_path):
        # KDA hybrid recipe (Ling-family cards): align mamba state caching
        # with the attention page size.
        flags.extend(["--mamba-cache-mode", "align"])
    return flags


def _kv_offload_flags(
    kv_offload_mode: str,
    kv_offloading_size_gb: float | None,
    kv_offloading_backend: str,
    offloading_active: bool,
) -> list[str]:
    """Build the kv-offloading-size/backend/disable-hybrid flags when active."""
    if not offloading_active or kv_offloading_size_gb is None:
        return []
    logger.info(
        "KV cache offload enabled: {size} GiB via {backend} backend (mode={mode})",
        size=kv_offloading_size_gb,
        backend=kv_offloading_backend,
        mode=kv_offload_mode,
    )
    # OffloadingConnector is incompatible with HMA (Hybrid KV Cache Manager).
    return [
        "--kv-offloading-size",
        str(kv_offloading_size_gb),
        "--kv-offloading-backend",
        kv_offloading_backend,
        "--disable-hybrid-kv-cache-manager",
    ]

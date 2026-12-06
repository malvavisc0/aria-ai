"""VRAM and context-size estimation for vLLM model serving."""

import json
from pathlib import Path

from loguru import logger

_SAFETY_MARGIN = 0.10
_MIN_CONTEXT = 1024
_ABSOLUTE_MIN_GB = 1.5

_EMBEDDING_TIERS = [
    (2, 256),
    (3, 384),
    (4, 512),
    (6, 768),
    (8, 1024),
    (12, 1536),
    (16, 2048),
    (24, 3072),
    (32, 4096),
]

_LLM_TIERS = [
    (4, 2048),
    (6, 4096),
    (8, 8192),
    (10, 12288),
    (12, 16384),
    (14, 24576),
    (16, 32768),
    (20, 49152),
    (24, 65536),
    (28, 131072),
    (32, 262144),
    (40, 393216),
    (48, 524288),
    (64, 786432),
    (96, 1048576),
    (128, 1572864),
]


def _validate_context_inputs(free_vram_mb: int, model_size_mb: int) -> bool:
    if not isinstance(free_vram_mb, int) or not isinstance(model_size_mb, int):
        return False
    if free_vram_mb <= 0 or model_size_mb < 0:
        return False
    return not (model_size_mb > 0 and free_vram_mb < model_size_mb)


def _pick_tier(safe_memory_gb: float, tiers: list[tuple[int, int]]) -> int:
    for threshold_gb, tokens in tiers:
        if safe_memory_gb <= threshold_gb:
            return tokens
    return tiers[-1][1]


def calculate_max_safe_context(
    free_vram_mb: int, model_size_mb: int = 0, is_embedding_model: bool = False
) -> int:
    """Calculate the maximum safe context size (in tokens) for a model.

    See module docstring examples.  Pulled out of one function to keep
    complexity manageable.
    """
    if not _validate_context_inputs(free_vram_mb, model_size_mb):
        return 0

    tiers = _EMBEDDING_TIERS if is_embedding_model else _LLM_TIERS
    safe_memory_gb = (free_vram_mb - model_size_mb) * (1 - _SAFETY_MARGIN) / 1024
    if safe_memory_gb < _ABSOLUTE_MIN_GB:
        return 0

    return max(_MIN_CONTEXT, _pick_tier(safe_memory_gb, tiers))


# 4-bit KV cache types: 0.5 bytes per element
_KV_BYTES_4BIT = {
    "nvfp4",
    "int4_per_token_head",
    "turboquant_k8v4",
    "turboquant_4bit_nc",
    "turboquant_k3v4_nc",
    "turboquant_3bit_nc",
}


def _cfg_lookup(cfg: dict, text_cfg: dict, *keys: str) -> int | None:
    """Return the first truthy value for any of ``keys`` in cfg then text_cfg."""
    for source in (cfg, text_cfg):
        for key in keys:
            value = source.get(key)
            if value:
                return value
    return None


def _kv_arch_params(cfg: dict) -> tuple[int, int, int] | None:
    """Extract KV cache architecture parameters from config.

    Returns:
        Tuple of (num_layers, num_kv_heads, head_dim) or None if missing.
    """
    text_cfg = cfg.get("text_config") or {}

    num_layers = _cfg_lookup(cfg, text_cfg, "num_hidden_layers")
    num_kv_heads = _cfg_lookup(
        cfg, text_cfg, "num_key_value_heads", "num_attention_heads"
    )
    head_dim = _cfg_lookup(cfg, text_cfg, "head_dim")

    if not head_dim:
        hidden_size = _cfg_lookup(cfg, text_cfg, "hidden_size")
        num_heads = _cfg_lookup(cfg, text_cfg, "num_attention_heads")
        if hidden_size and num_heads:
            head_dim = hidden_size // num_heads

    if not (num_layers and num_kv_heads and head_dim):
        return None

    return int(num_layers), int(num_kv_heads), int(head_dim)


def _count_attn_layers(layer_types: list | None) -> int | None:
    """Count attention layers in hybrid Mamba+attention models.

    Returns:
        Number of full_attention layers, or None if layer_types is absent.
    """
    if not layer_types or not isinstance(layer_types, list):
        return None
    return sum(
        1 for lt in layer_types if isinstance(lt, str) and "full_attention" in lt
    )


def _kv_bytes_per_elem(kv_cache_dtype: str) -> float:
    """Bytes per KV cache element for the given dtype."""
    if kv_cache_dtype in _KV_BYTES_4BIT:
        return 0.5
    if kv_cache_dtype.startswith("fp8"):
        return 1.0
    return 2.0  # default: fp16/bf16


# Fraction of total per-GPU VRAM that vLLM v0.21+ reserves for CUDA-graph
# capture when graph memory profiling is enabled (the default). Calibrated
# against vLLM's profiling output: on a 16 GiB GPU at util 0.95 the engine
# reports the profiling makes util 0.95 equivalent to 0.8385 without it,
# i.e. ~0.111 × total; measured end-to-end (managed − weights − available
# KV) it's ~0.114 × total. Eager mode (--enforce-eager) skips graph
# capture, so this reserve is 0 there.
_CUDAGRAPH_RESERVE_FRACTION = 0.114


def cudagraph_reserve_mb(total_vram_mb: int, enforce_eager: bool) -> int:
    """VRAM vLLM reserves for CUDA-graph capture (0 in eager mode).

    vLLM v0.21+ profiles and pre-allocates CUDA-graph memory at startup,
    subtracting it from the KV-cache budget. Aria's fixed overhead never
    modeled this, so on mid-size GPUs the auto-calculated budget
    overestimated available KV memory and vLLM failed to start (KV cache
    smaller than one max_model_len request). Scales with total VRAM
    because the engine sizes its reserve against what it may manage.
    """
    if enforce_eager or total_vram_mb <= 0:
        return 0
    return int(total_vram_mb * _CUDAGRAPH_RESERVE_FRACTION)


def _fallback_kv_estimate(
    model_size_mb: int, context_size: int, kv_cache_dtype: str
) -> int:
    """Estimate KV cache from model weight size when config.json is unavailable.

    Heuristic: kv_cache ≈ model_weights × (ctx / 32k) × dtype_factor
    where dtype_factor is the KV dtype size relative to fp16.
    """
    dtype_factor = _kv_bytes_per_elem(kv_cache_dtype) / 2.0
    return int(model_size_mb * (context_size / 32768) * dtype_factor)


def _resolve_model_size_mb(model_path: str, default_size_mb: int) -> int:
    """Read model weight size from disk, falling back to ``default_size_mb``.

    Logs an info message when the path is missing or unreadable.
    Returns ``default_size_mb`` in that case.
    """
    from pathlib import Path

    from aria.helpers.memory import get_model_file_size

    model_size_mb = 0
    if model_path:
        model_size_mb = get_model_file_size(Path(model_path))

    if model_size_mb <= 0:
        logger.info(
            "Model path '{path}' not found on disk; using default "
            "weight estimate of {default} MiB.",
            path=model_path or "(empty)",
            default=default_size_mb,
        )
        return default_size_mb
    return model_size_mb


def _clamp_to_free_vram(
    utilization: float,
    total_vram_mb: int,
    free_vram_mb: int,
    min_util: float,
) -> float:
    """Clamp utilization so vLLM does not OOM when other CUDA processes use VRAM.

    ``--gpu-memory-utilization`` is applied to total VRAM, not free. If
    utilization × total > free, vLLM OOMs. Returns a clamped value (or the
    original if no other processes are detected).

    The floor is a lower bound only when it is itself safe: with little
    free VRAM, ``min_util × total`` can still exceed what is free, and
    returning it would guarantee the OOM the clamp exists to prevent —
    in that case the safe bound wins, however small.
    """
    if free_vram_mb <= 0:
        return utilization

    cuda_margin_mb = 256
    safe_util = (free_vram_mb - cuda_margin_mb) / total_vram_mb
    if utilization <= safe_util:
        return utilization

    # The floor only raises the result when it is itself safe; below the
    # safe bound the clamp wins, however small (never negative).
    clamped = max(0.0, round(safe_util, 2))
    if clamped < min_util:
        logger.warning(
            "Free VRAM ({free} MiB) is below the {min_util:.0%} floor; "
            "using the safe utilization {clamped:.2f} instead — other CUDA "
            "processes hold {used_mb} MiB of {total} MiB total.",
            free=free_vram_mb,
            min_util=min_util,
            clamped=clamped,
            used_mb=total_vram_mb - free_vram_mb,
            total=total_vram_mb,
        )
    else:
        logger.info(
            "Clamping gpu_memory_utilization from {orig:.2f} to "
            "{clamped:.2f} — other CUDA processes using "
            "{used_mb} MiB VRAM (free: {free} MiB, total: {total} MiB)",
            orig=utilization,
            clamped=clamped,
            used_mb=total_vram_mb - free_vram_mb,
            free=free_vram_mb,
            total=total_vram_mb,
        )
    return clamped


def _estimate_kv_cache_mb(
    model_path: str,
    context_size: int,
    kv_cache_dtype: str,
) -> int | None:
    """Estimate KV cache size from model architecture (config.json).

    Reads ``num_hidden_layers``, ``num_key_value_heads`` (or
    ``num_attention_heads`` for MHA), and ``head_dim`` (or derives it from
    ``hidden_size / num_attention_heads``) to compute the exact KV cache
    footprint.

    Formula::

        bytes_per_elem = 1 if fp8, else 2 (fp16)
        kv_per_token   = 2 × num_layers × num_kv_heads × head_dim × bytes
        total_bytes    = kv_per_token × context_size

    Returns:
        KV cache size in MiB, or None if config.json is unavailable.
    """
    config_path = Path(model_path) / "config.json" if model_path else None
    if not config_path or not config_path.is_file():
        return None

    try:
        with open(config_path) as f:
            cfg = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None

    # Extract architecture parameters
    params = _kv_arch_params(cfg)
    if params is None:
        return None
    num_layers, num_kv_heads, head_dim = params

    # Account for hybrid Mamba+attention models
    text_cfg = cfg.get("text_config") or {}
    attn_layers = _count_attn_layers(
        text_cfg.get("layer_types") or cfg.get("layer_types")
    )
    if attn_layers:
        num_layers = attn_layers

    # O(1) lookup for bytes per element
    bytes_per_elem = _kv_bytes_per_elem(kv_cache_dtype)

    # 2 tensors (K + V) per layer
    kv_per_token = 2 * num_layers * num_kv_heads * head_dim * bytes_per_elem
    total_bytes = kv_per_token * context_size
    kv_mb = int(total_bytes // (1024 * 1024))

    logger.debug(
        "KV cache from config.json: layers={} (attn-only), kv_heads={}, head_dim={}, "
        "dtype={}, ctx={} → {} MiB",
        num_layers,
        num_kv_heads,
        head_dim,
        kv_cache_dtype,
        context_size,
        kv_mb,
    )
    return kv_mb


def estimate_per_gpu_memory_mb(
    model_weights_mb: int | float,
    kv_cache_mb: int | float,
    tensor_parallel_size: int = 1,
    overhead_mb: int = 1536,
) -> tuple[float, float, float]:
    """Estimate per-GPU memory for sharded model weights and KV cache.

    When ``tensor_parallel_size > 1``, model weights and KV cache are
    sharded evenly across GPUs.  vLLM overhead (CUDA graphs, scratch
    buffers, headroom) is per-GPU and not sharded.

    Args:
        model_weights_mb: Total model weight size in MiB.
        kv_cache_mb: Total KV cache size in MiB.
        tensor_parallel_size: Number of GPUs for tensor parallelism.
        overhead_mb: Per-GPU fixed overhead (CUDA graphs + headroom).

    Returns:
        Tuple of ``(per_gpu_weights_mb, per_gpu_kv_mb, per_gpu_total_mb)``
        where ``per_gpu_total_mb`` includes the overhead.
    """
    tp = max(1, tensor_parallel_size)
    per_gpu_weights = model_weights_mb / tp
    per_gpu_kv = kv_cache_mb / tp
    per_gpu_total = per_gpu_weights + per_gpu_kv + overhead_mb
    return per_gpu_weights, per_gpu_kv, per_gpu_total


def calculate_gpu_memory_utilization(
    total_vram_mb: int,
    model_path: str = "",
    context_size: int = 65536,
    kv_cache_dtype: str = "auto",
    safety_factor: float = 1.20,
    headroom_mb: int = 1024,
    vllm_overhead_mb: int | None = None,
    free_vram_mb: int = 0,
    tensor_parallel_size: int = 1,
    enforce_eager: bool = False,
) -> float:
    """Calculate the optimal ``gpu_memory_utilization`` fraction for vLLM.

    Estimates **actual memory needs** from model weight size on disk and
    architecture-aware KV cache computation (read from the model's
    ``config.json``).  Falls back to a conservative heuristic when the
    config is unavailable.

    ``total_vram_mb`` should be the **per-GPU** VRAM (not the sum across
    all GPUs).  vLLM applies ``--gpu-memory-utilization`` to each GPU
    individually.  When ``tensor_parallel_size > 1``, model weights and
    KV cache are sharded across GPUs, so the per-GPU memory need is
    divided accordingly.

    The formula is::

        per_gpu_weights = model_weights / tp
        per_gpu_kv      = kv_cache / tp
        needed          = (per_gpu_weights + per_gpu_kv + overhead + headroom) × safety
        utilization     = needed / per_gpu_vram

    This means a small quantized model on a large GPU gets a low utilization
    (leaving headroom), instead of always reserving ~90%.

    Args:
        total_vram_mb: Per-GPU VRAM in MiB (from ``get_per_gpu_vram_mb()``).
        model_path: Local path to the model directory.  Used to read
            ``config.json`` for architecture info and measure weight size.
        context_size: Target maximum sequence length (from
            ``CHAT_CONTEXT_SIZE``).  Directly scales KV cache estimate.
        kv_cache_dtype: KV cache data type (``"auto"``, ``"fp8"``, etc.).
            ``"fp8"`` halves the KV cache memory footprint.
        safety_factor: Multiplier for the total memory estimate to account
            for activation memory, fragmentation, and batch processing.
            Default ``1.20`` (20% safety margin).
        headroom_mb: Fixed VRAM reserved for the OS, display, and thermal
            headroom.  Default 1024 MiB (1 GiB).
        vllm_overhead_mb: Fixed overhead for vLLM activation/scratch
            buffers and CUDA context (CUDA graph memory is profiled
            separately by vLLM v0.21+).  Defaults to 1536 MiB
            (non-eager) or 768 MiB (enforce_eager).
        free_vram_mb: Per-GPU free VRAM (not summed across GPUs).
        tensor_parallel_size: Number of GPUs for tensor parallelism.
            Model weights and KV cache are divided by this value to get
            per-GPU memory.  Default 1 (single GPU).

    Returns:
        Float in [0.50, 0.95] suitable for ``--gpu-memory-utilization``.
        Returns ``0.85`` as a safe fallback when inputs are insufficient.

    Example::

        >>> # 8 GB GPU, 9B INT4 model, 128k context, fp8 KV
        >>> calculate_gpu_memory_utilization(8192, "/models/9b-int4", 131072, "fp8")
        0.95

        >>> # 32 GB GPU, 9B INT4 model (~5 GiB weights), 128k ctx, fp8 KV
        >>> # KV = 2×40×8×128×131072×1 = 10 GiB, total ~17 GiB → util≈0.62
        >>> calculate_gpu_memory_utilization(33400, "/models/9b-int4", 131072, "fp8")
        0.62
    """
    MIN_UTILIZATION = 0.50
    MAX_UTILIZATION = 0.95
    FALLBACK = 0.85
    DEFAULT_MODEL_SIZE_MB = 4096  # Assume ~4 GiB if model path is unknown

    if vllm_overhead_mb is None:
        vllm_overhead_mb = 768 if enforce_eager else 1536

    if total_vram_mb <= 0:
        logger.warning(
            "Cannot auto-calculate gpu_memory_utilization: "
            "VRAM detection returned 0. Using fallback={}.",
            FALLBACK,
        )
        return FALLBACK

    # vLLM v0.21+ CUDA-graph profiling reserve (0 in eager mode) — without
    # it the budget overestimates available KV memory and vLLM OOMs/fails.
    cudagraph_mb = cudagraph_reserve_mb(total_vram_mb, enforce_eager)

    model_size_mb = _resolve_model_size_mb(model_path, DEFAULT_MODEL_SIZE_MB)
    kv_cache_mb = _estimate_kv_cache_mb(model_path, context_size, kv_cache_dtype)
    kv_source = "config.json"
    if kv_cache_mb is None:
        kv_cache_mb = _fallback_kv_estimate(model_size_mb, context_size, kv_cache_dtype)
        kv_source = "heuristic (no config.json)"

    per_gpu_weights_mb, per_gpu_kv_mb, raw_needed_mb = estimate_per_gpu_memory_mb(
        model_weights_mb=model_size_mb,
        kv_cache_mb=kv_cache_mb,
        tensor_parallel_size=tensor_parallel_size,
        overhead_mb=vllm_overhead_mb + cudagraph_mb + headroom_mb,
    )
    tp = max(1, tensor_parallel_size)
    needed_mb = int(raw_needed_mb * safety_factor)
    utilization = needed_mb / total_vram_mb
    utilization = max(
        MIN_UTILIZATION,
        min(MAX_UTILIZATION, round(utilization, 2)),
    )
    utilization = _clamp_to_free_vram(
        utilization, total_vram_mb, free_vram_mb, MIN_UTILIZATION
    )

    logger.info(
        "Auto-calculated gpu_memory_utilization={util:.2f}\n"
        "  VRAM per GPU:      {vram:>8,} MiB\n"
        "  Tensor parallel:   {tp:>8}\n"
        "  Model weights:     {model:>8,} MiB  ({per_gpu_model:>8,.0f} MiB/GPU)\n"
        "  KV cache estimate: {kv:>8,} MiB  ({per_gpu_kv:>8,.0f} MiB/GPU)  "
        "(ctx={ctx:,}, dtype={kv_dtype}, source={src})\n"
        "  vLLM overhead:     {over:>8,} MiB\n"
        "  CUDA-graph reserve:{cg:>8,} MiB\n"
        "  Headroom:          {head:>8,} MiB\n"
        "  Raw needed/GPU:    {raw:>8,.0f} MiB\n"
        "  With safety (×{sf}): {needed:>8,.0f} MiB\n"
        "  → vLLM will use    {used:>8,} MiB ({pct:.0f}% of VRAM/GPU)",
        util=utilization,
        vram=total_vram_mb,
        tp=tp,
        model=model_size_mb,
        per_gpu_model=per_gpu_weights_mb,
        kv=kv_cache_mb,
        per_gpu_kv=per_gpu_kv_mb,
        ctx=context_size,
        kv_dtype=kv_cache_dtype,
        src=kv_source,
        over=vllm_overhead_mb,
        cg=cudagraph_mb,
        head=headroom_mb,
        raw=raw_needed_mb,
        sf=safety_factor,
        needed=needed_mb,
        used=int(total_vram_mb * utilization),
        pct=utilization * 100,
    )

    return utilization

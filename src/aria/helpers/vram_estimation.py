"""VRAM and context-size estimation for vLLM model serving."""

import json
import math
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

    Tiered by free VRAM after reserving the model's footprint; used by
    the context-window defaults and preflight hints.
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

# Hybrid Mamba/GDN models store one recurrent-state page per attention KV
# block in addition to the attention page. For compressed (sub-fp8) KV
# dtypes the attention page shrinks but the state page does not, so the
# savings are far smaller than the attention-only formula suggests
# (measured on Qwen3.8-9B + turboquant_4bit_nc at 128K: vLLM needed
# 1.17 GiB while the 0.5 B/elem floor gave 1.14 GiB and refused to start).
# Floor hybrid models at 0.75 B/elem so floor/override stay safe.
_HYBRID_COMPRESSED_KV_MIN_BYTES = 0.75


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

# vLLM 0.34 extensible-KV runtime reserve, calibrated 2026-12-06 against
# the engine's own "Memory after warmup" line on a 16 GiB Ada GPU with the
# 9B hybrid-GDN AWQ default: beyond weights the finalizer withholds the
# activation peak (~1.8 GiB), torch reservation growth (~0.8 GiB), and
# committed blocks/misc (~0.7 GiB) before sizing KV blocks — ~3.3 GiB at
# a 13.9 GiB budget. Aria previously modeled only 768 MiB here and judged
# "one max_model_len request fits" when vLLM would refuse to start.
# Scales with the managed budget: 10% + 1920 MiB ≈ 3343 MiB at 14228 MiB.
_KV_RUNTIME_RESERVE_FRACTION = 0.10
_KV_RUNTIME_RESERVE_FIXED_MB = 1920

# Hybrid-GDN models allocate KV in blocks whose token size is the LCM of
# the per-group block sizes (1088 for the default Qwen3.5 stack), so a
# full-context request needs ceil(ctx / 1088) blocks, not exactly ctx
# tokens' worth. Slack covers the last partial block + mamba state
# blocks. Calibrated 2026-12-06 against vLLM's own verdicts (fail at
# 0.89 util, pass at 0.90 for the 131072-context default).
_KV_BLOCK_TOKENS = 1088
# Slack bridges the analytic estimate to vLLM's own "KV cache is needed"
# figure (2057 MiB analytic vs 2160 MiB stated for 131072 tokens = 1.05).
_KV_FLOOR_SLACK = 1.05

# vLLM budgets against ITS usable total: nvidia-smi total minus the CUDA
# context reserve (16380 MiB reported vs 15.62 GiB = 15995 MiB usable on
# the calibration box). Utilization is applied to the usable total, and
# its request_memory rule caps the budget at free VRAM. Comparing against
# the nvidia-smi total makes "0.89" mean different budgets to Aria and
# vLLM — the slippage that produced the 2026-12-06 startup crash.
_VLLM_CUDA_CONTEXT_MB = 385
# Weights plus non-torch allocations vLLM counts alongside them (CUDA
# handles, NCCL, scratch). Observed as 8.66–8.68 GiB "weights + non-torch"
# against 8603 MiB of weight files across the 2026-12-06 boots — a
# 265–285 MiB margin; 275 sits in the middle.
_NON_TORCH_MARGIN_MB = 275


def vllm_usable_total_mb(total_vram_mb: int) -> int:
    """Per-GPU VRAM vLLM actually budgets against (nvidia total − CUDA ctx)."""
    return max(total_vram_mb - _VLLM_CUDA_CONTEXT_MB, 0)


def effective_weights_mb(model_size_mb: int) -> int:
    """Model weight bytes plus vLLM's non-torch allocations."""
    return model_size_mb + _NON_TORCH_MARGIN_MB


def kv_runtime_reserve_mb(managed_vram_mb: int) -> int:
    """VRAM vLLM's extensible-KV finalizer withholds beyond model weights.

    Covers the activation peak, torch reservation growth, and committed
    blocks that the finalizer subtracts before fitting KV blocks. Shared
    by the utilization calculator and the context clamp so both judge
    "does one max_model_len request fit?" the way vLLM actually does.

    Args:
        managed_vram_mb: The GPU memory budget vLLM will manage
            (``gpu_memory_utilization`` × per-GPU VRAM).

    Returns:
        Reserve in MiB.
    """
    if managed_vram_mb <= 0:
        return _KV_RUNTIME_RESERVE_FIXED_MB
    return int(managed_vram_mb * _KV_RUNTIME_RESERVE_FRACTION) + (
        _KV_RUNTIME_RESERVE_FIXED_MB
    )


def kv_floor_mb(model_path: str, context_size: int, kv_cache_dtype: str) -> int | None:
    """KV memory one full-length request needs, block-rounded and slacked.

    vLLM refuses to start unless the GPU KV cache holds at least one
    request at ``max_model_len``. Hybrid-GDN models allocate that cache in
    whole blocks (``_KV_BLOCK_TOKENS`` tokens each), so the floor is the
    analytic estimate for the rounded-up token count, plus slack.

    Returns:
        Floor in MiB, or None when the model config cannot be read.
    """
    if context_size <= 0:
        return None
    blocked_tokens = (
        (context_size + _KV_BLOCK_TOKENS - 1) // _KV_BLOCK_TOKENS
    ) * _KV_BLOCK_TOKENS
    kv_mb = _estimate_kv_cache_mb(model_path, blocked_tokens, kv_cache_dtype)
    if kv_mb is None or kv_mb <= 0:
        return None
    return int(kv_mb * _KV_FLOOR_SLACK)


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


def _enforce_kv_floor(
    utilization: float,
    total_vram_mb: int,
    free_vram_mb: int,
    model_size_mb: int,
    model_path: str,
    context_size: int,
    kv_cache_dtype: str,
    max_util: float,
    enforce_eager: bool = False,
) -> float:
    """Raise utilization until one max-len request fits vLLM's finalizer.

    The free-VRAM clamp can pull utilization below the KV floor silently;
    vLLM then refuses to start ("KV cache smaller than one max_model_len
    request"). Walk the utilization up toward the free-VRAM ceiling until
    the floor is satisfied; when even the ceiling cannot fit it, keep the
    ceiling and warn so the context clamp can shrink ``max_model_len``
    with an accurate model instead of a startup crash.

    The availability math shares the launch budget with
    ``_available_kv_breakdown`` (vLLM's usable total, the free-VRAM cap,
    the runtime reserve, and the CUDA-graph reserve) so the two layers
    cannot settle on disagreeing utilizations.

    Args:
        total_vram_mb: vLLM's USABLE total per GPU (the caller passes
            ``vllm_usable_total_mb`` output).
        model_size_mb: Model weights in MiB ALREADY passed through
            :func:`effective_weights_mb` (the caller applies it).
        enforce_eager: True in eager mode, where no CUDA-graph reserve
            is withheld.
    """
    floor_mb = kv_floor_mb(model_path, context_size, kv_cache_dtype)
    if floor_mb is None or floor_mb <= 0 or total_vram_mb <= 0:
        return utilization

    # Highest utilization vLLM will accept: its request_memory rule caps
    # the budget at currently free VRAM.
    ceiling = max_util
    if free_vram_mb > 0:
        ceiling = min(ceiling, free_vram_mb / total_vram_mb)

    cudagraph_mb = cudagraph_reserve_mb(total_vram_mb, enforce_eager)
    # The free cap applies only when the probe reported free VRAM: an
    # unset probe (0) means "no other CUDA processes detected", not
    # "no memory free" (mirrors _available_kv_breakdown's fallback).
    free_budget_mb = max(free_vram_mb - 256, 0) if free_vram_mb > 0 else None

    def _available_at(util: float) -> int:
        # vLLM applies the utilization to its usable total and caps the
        # budget at (free − CUDA margin), exactly like the context clamp.
        managed = int(total_vram_mb * util)
        if free_budget_mb is not None:
            managed = min(managed, free_budget_mb)
        return managed - model_size_mb - cudagraph_mb - kv_runtime_reserve_mb(managed)

    candidate = min(round(utilization, 2), round(ceiling, 2))
    if candidate < utilization:
        logger.info(
            "gpu_memory_utilization {orig:.2f} exceeds the free-VRAM "
            "ceiling {ceil:.2f}; starting the KV-floor walk from the "
            "ceiling (vLLM would reject the larger budget).",
            orig=utilization,
            ceil=ceiling,
        )
    best = candidate
    while candidate <= ceiling + 1e-9:
        available = _available_at(candidate)
        best = candidate
        if available >= floor_mb:
            if candidate > utilization:
                logger.info(
                    "Raising gpu_memory_utilization {orig:.2f} → {new:.2f}: "
                    "one request at {ctx:,} tokens needs {floor:,} MiB KV "
                    "(block-rounded), only {avail:,} MiB fit at the lower "
                    "value once vLLM's runtime reserve is subtracted.",
                    orig=utilization,
                    new=candidate,
                    ctx=context_size,
                    floor=floor_mb,
                    avail=available,
                )
            return candidate
        candidate = round(candidate + 0.01, 2)

    available = _available_at(best)
    logger.warning(
        "KV floor for {ctx:,} tokens ({floor:,} MiB) does not fit even at "
        "gpu_memory_utilization={best:.2f} (best available {avail:,} MiB "
        "after vLLM's runtime reserve). max_model_len will be clamped "
        "instead — close other GPU applications to regain full context.",
        ctx=context_size,
        floor=floor_mb,
        best=best,
        avail=available,
    )
    return best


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
    # Convert to vLLM's side: it budgets against the usable total, and its
    # startup free VRAM runs under the nvidia-smi figure (another CUDA
    # process may take a few more MiB between sampling and launch; the
    # 256 MiB margin covers that gap).
    vllm_free_mb = max(free_vram_mb - cuda_margin_mb, 0)
    safe_util = (vllm_free_mb) / vllm_usable_total_mb(total_vram_mb)
    if utilization <= safe_util:
        return utilization

    # The floor only raises the result when it is itself safe; below the
    # safe bound the clamp wins, however small (never negative). Round
    # *down* to hundredths: round() could round 0.8879 up to 0.89 and vLLM
    # checks ``util x usable_total <= free`` strictly, so the rounded value
    # must never exceed the safe bound (vLLM 0.35 refused 0.89 by 2 MiB).
    clamped = max(0.0, math.floor(safe_util * 100) / 100)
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
    footprint. Loop-transformer configs (``num_loops``) re-use layers, so
    every layer contributes ``num_loops`` virtual copies of KV. MLA configs
    (``kv_lora_rank``) store one latent per token per MLA layer instead of
    per-head K/V.

    Formula (GQA/MHA)::

        bytes_per_elem = 1 if fp8, else 2 (fp16)
        kv_per_token   = 2 × num_layers × num_loops × num_kv_heads × head_dim × bytes
        total_bytes    = kv_per_token × context_size

    Formula (MLA)::

        kv_per_token   = mla_layers × (kv_lora_rank + qk_rope_head_dim) × bytes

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

    text_cfg = cfg.get("text_config") or {}

    # MLA latent-KV models (Kimi/Ling ``kv_lora_rank``): the cache stores one
    # latent of ``kv_lora_rank + qk_rope_head_dim`` per token per MLA layer —
    # the KDA/linear layers hold O(1) recurrent state and are ignored here.
    kv_lora_rank = _cfg_lookup(cfg, text_cfg, "kv_lora_rank")
    if kv_lora_rank:
        rope_dim = _cfg_lookup(cfg, text_cfg, "qk_rope_head_dim") or 0
        group = _cfg_lookup(cfg, text_cfg, "layer_group_size") or 1
        params = _kv_arch_params(cfg)
        num_layers = (
            params[0]
            if params
            else (_cfg_lookup(cfg, text_cfg, "num_hidden_layers") or 0)
        )
        # Mirror vLLM's BailingMoeV3 layer split: one MLA layer per
        # complete group plus one for a non-empty trailing remainder —
        # counting every layer in a trailing partial group overestimates
        # KV for configs where num_layers % group != 0 (and marked ALL of
        # them MLA when group > num_layers).
        mla_layers = num_layers // group + (1 if num_layers % group else 0)
        bytes_per_elem = _kv_bytes_per_elem(kv_cache_dtype)
        kv_per_token = mla_layers * (kv_lora_rank + rope_dim) * bytes_per_elem
        total_bytes = kv_per_token * context_size
        # vLLM's hybrid budget also holds one KDA recurrent state per
        # non-MLA layer and request: a conv state (3 x heads*dim x
        # (kernel-1)) plus the (heads, dim, dim) delta matrix — see
        # vllm.model_executor.layers.mamba.mamba_utils.kda_state_shape.
        kda_layers = num_layers - mla_layers
        attn_heads = _cfg_lookup(cfg, text_cfg, "num_attention_heads") or 0
        head_dim_val = _cfg_lookup(cfg, text_cfg, "head_dim") or 0
        conv_kernel = _cfg_lookup(cfg, text_cfg, "short_conv_kernel_size") or 4
        if kda_layers and attn_heads and head_dim_val:
            proj = attn_heads * head_dim_val
            state_elems = 3 * proj * (conv_kernel - 1) + proj * head_dim_val
            total_bytes += kda_layers * state_elems * 2
        kv_mb = int(total_bytes // (1024 * 1024))
        logger.debug(
            "KV cache from config.json (MLA): layers={} (latent), "
            "kv_lora_rank={}, rope_dim={}, dtype={}, ctx={} → {} MiB",
            mla_layers,
            kv_lora_rank,
            rope_dim,
            kv_cache_dtype,
            context_size,
            kv_mb,
        )
        return kv_mb

    # Extract architecture parameters
    params = _kv_arch_params(cfg)
    if params is None:
        return None
    num_layers, num_kv_heads, head_dim = params

    # Account for hybrid Mamba+attention models
    total_layers = num_layers
    attn_layers = _count_attn_layers(
        text_cfg.get("layer_types") or cfg.get("layer_types")
    )
    hybrid = bool(attn_layers and attn_layers < total_layers)
    if attn_layers:
        num_layers = attn_layers

    # Loop-transformer stacks re-use layers ``num_loops`` times and store
    # KV for every virtual layer — scale the effective depth accordingly.
    loops = _cfg_lookup(cfg, text_cfg, "num_loops")
    if loops:
        num_layers *= int(loops)

    # O(1) lookup for bytes per element
    bytes_per_elem = _kv_bytes_per_elem(kv_cache_dtype)
    if hybrid and bytes_per_elem < _HYBRID_COMPRESSED_KV_MIN_BYTES:
        # GDN state pages tie up memory that KV quantization does not shrink.
        bytes_per_elem = _HYBRID_COMPRESSED_KV_MIN_BYTES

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
        utilization,
        total_vram_mb,
        free_vram_mb,
        MIN_UTILIZATION,
    )
    # Convert to vLLM's accounting before the floor check: utilization is
    # applied to its usable total and the budget must fit its free VRAM.
    usable_total_mb = vllm_usable_total_mb(total_vram_mb)
    vllm_free_mb = max(free_vram_mb - 256, 0)
    utilization = _enforce_kv_floor(
        utilization,
        usable_total_mb,
        vllm_free_mb,
        effective_weights_mb(model_size_mb),
        model_path,
        context_size,
        kv_cache_dtype,
        MAX_UTILIZATION,
        enforce_eager=enforce_eager,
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

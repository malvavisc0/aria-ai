"""Context and KV-cache estimation mixin for VllmServerManager."""

import json
from pathlib import Path

from loguru import logger

from aria.helpers.nvidia import get_free_vram_per_gpu, get_per_gpu_vram_mb
from aria.helpers.vram_estimation import (
    _KV_BLOCK_TOKENS,
    _KV_FLOOR_SLACK,
    _estimate_kv_cache_mb,
    cudagraph_reserve_mb,
    effective_weights_mb,
    estimate_per_gpu_memory_mb,
    kv_floor_mb,
    kv_runtime_reserve_mb,
    vllm_usable_total_mb,
)
from aria.server.vllm_flags import _KvBreakdown


class _VllmContextMixin:
    """Context and KV-cache estimation helpers."""

    @staticmethod
    def _get_model_max_context(model_path: str) -> int | None:
        """Read the model's maximum context length from its config.json.

        Inspects ``max_position_embeddings``, ``model_max_length``, or
        ``max_seq_len`` fields in the model's config file.

        Args:
            model_path: Local path to the model directory.

        Returns:
            The model's maximum context length, or None if it cannot
            be determined.
        """
        config_path = Path(model_path) / "config.json"
        if not config_path.is_file():
            return None
        try:
            with open(config_path) as f:
                config = json.load(f)
            # Architecture parameters may live at the top level (e.g. Llama,
            # Mistral-7B) or nested inside "text_config" for multimodal /
            # vision models (e.g. Mistral3 / Pixtral, LLaVA).
            text_cfg = config.get("text_config") or {}
            for key in (
                "max_position_embeddings",
                "model_max_length",
                "max_seq_len",
            ):
                val = config.get(key) or text_cfg.get(key)
                if isinstance(val, (int, float)) and val > 0:
                    return int(val)
        except (json.JSONDecodeError, OSError) as e:
            logger.warning(f"Could not read model config at {config_path}: {e}")
        return None

    @classmethod
    def _resolve_max_model_len(cls, model_path: str, requested_context: int) -> int:
        """Clamp requested context length to the model's supported maximum."""
        model_max = cls._get_model_max_context(model_path)
        if model_max is not None and requested_context > model_max:
            logger.info(
                f"Clamping max_model_len from {requested_context} to "
                f"{model_max} (model's max_position_embeddings)"
            )
            return model_max
        return requested_context

    @staticmethod
    def _available_kv_breakdown(
        model_path: str,
        gpu_memory_utilization: float,
        tensor_parallel_size: int,
        enforce_eager: bool,
    ) -> _KvBreakdown | None:
        """Compute the per-GPU memory available for the KV cache.

        Returns ``None`` when VRAM or model size cannot be determined —
        the caller should then skip clamping and let vLLM decide.
        """
        from aria.helpers.memory import get_model_file_size

        total_vram_mb = get_per_gpu_vram_mb()
        if total_vram_mb <= 0:
            return None

        model_size_mb = get_model_file_size(Path(model_path))
        if model_size_mb <= 0:
            return None

        # Clamp against *free* VRAM, not total: another process (a second
        # vLLM, another GPU workload, a game) may already hold memory. Using
        # total would overestimate the KV budget and let vLLM OOM at startup.
        free_vram_list = get_free_vram_per_gpu()
        free_vram_mb = min(free_vram_list) if free_vram_list else total_vram_mb
        # Coerce: config values may arrive as strings from the env layer.
        gpu_memory_utilization = float(gpu_memory_utilization)
        # vLLM budgets against its usable total (nvidia total − CUDA ctx)
        # and refuses to start when the budget exceeds its free VRAM.
        usable_total_mb = vllm_usable_total_mb(total_vram_mb)
        # One CUDA margin, exactly like _clamp_to_free_vram in the
        # utilization calculator: deducting it twice here made the two
        # launch layers disagree by 256 MiB on usable free VRAM.
        vllm_free_mb = max(free_vram_mb - 256, 0)
        managed_vram_mb = int(
            min(
                usable_total_mb * gpu_memory_utilization,
                vllm_free_mb,
            )
        )

        # Runtime reserve: activation peak, torch reservation growth, and
        # committed blocks the extensible-KV finalizer withholds before it
        # sizes KV blocks (calibrated against vLLM 0.34 output — see
        # helpers.vram_estimation). Plus the CUDA-graph profiling reserve
        # (0 in eager mode). Both are shared with
        # calculate_gpu_memory_utilization() so the two layers agree.
        overhead_mb = kv_runtime_reserve_mb(managed_vram_mb)
        overhead_mb += cudagraph_reserve_mb(total_vram_mb, enforce_eager)
        tp = max(1, tensor_parallel_size)

        per_gpu_model_mb, _, _ = estimate_per_gpu_memory_mb(
            model_weights_mb=effective_weights_mb(model_size_mb),
            kv_cache_mb=0,
            tensor_parallel_size=tp,
            overhead_mb=overhead_mb,
        )
        available_kv_mb = managed_vram_mb - per_gpu_model_mb - overhead_mb
        # The need side already carries the calibrated block/mamba slack
        # (_KV_FLOOR_SLACK via _max_context_for_kv); do not shave here too
        # or the clamp becomes doubly conservative.
        if available_kv_mb <= 0:
            return None

        return _KvBreakdown(
            tp=tp,
            total_vram_mb=free_vram_mb,
            managed_vram_mb=managed_vram_mb,
            per_gpu_model_mb=per_gpu_model_mb,
            overhead_mb=overhead_mb,
            available_kv_mb=available_kv_mb,
        )

    @staticmethod
    def _max_context_for_kv(
        model_path: str,
        available_kv_mb: float,
        tp: int,
        kv_cache_dtype: str,
    ) -> int | None:
        """Derive the largest context length that fits *available_kv_mb*.

        Uses a small reference context to compute per-token KV bytes per
        GPU, then scales.  Returns ``None`` when the estimate fails.
        """
        reference_ctx = 4096
        kv_ref_mb = _estimate_kv_cache_mb(model_path, reference_ctx, kv_cache_dtype)
        if kv_ref_mb is None or kv_ref_mb <= 0:
            return None

        kv_ref_per_gpu_mb = kv_ref_mb / tp
        bytes_per_token_per_gpu = (kv_ref_per_gpu_mb * 1024 * 1024) / reference_ctx
        # Invert the same floor the utilization calculator enforces: the
        # block-rounded estimate carries slack, so only the un-slacked
        # budget may be spent on tokens.
        spendable_mb = available_kv_mb / _KV_FLOOR_SLACK
        max_context = int((spendable_mb * 1024 * 1024) / bytes_per_token_per_gpu)

        # Align down to the hybrid-GDN KV block size (1088 tokens) so the
        # clamped max_model_len always fits whole allocation blocks.
        return (max_context // _KV_BLOCK_TOKENS) * _KV_BLOCK_TOKENS

    @staticmethod
    def _clamp_context_to_gpu_kv(
        model_path: str,
        requested_context: int,
        gpu_memory_utilization: float,
        kv_cache_dtype: str,
        tensor_parallel_size: int = 1,
        enforce_eager: bool = False,
    ) -> int:
        """Clamp ``max_model_len`` to what the GPU KV cache can hold.

        vLLM requires the GPU KV cache to hold at least **one** request
        at ``max_model_len``.  KV offloading to CPU RAM only helps with
        *concurrent* requests — it cannot extend the per-request maximum.

        This method estimates the available per-GPU KV cache memory and
        auto-reduces ``max_model_len`` if the requested context would
        overflow.  A warning is logged with the full breakdown so the
        user understands why the clamp occurred.

        When ``tensor_parallel_size > 1``, model weights and KV cache are
        sharded across GPUs, so per-GPU memory is divided accordingly.

        Args:
            model_path: Path to the model directory.
            requested_context: Desired ``max_model_len``.
            gpu_memory_utilization: vLLM ``gpu_memory_utilization`` fraction.
            kv_cache_dtype: KV cache data type (``auto``, ``fp8``, etc.).
            tensor_parallel_size: Number of GPUs for tensor parallelism.
                Model weights and KV cache are divided by this to get
                per-GPU memory.  Default 1 (single GPU).

        Returns:
            Effective ``max_model_len`` — either the requested value or
            the maximum the GPU can support, whichever is smaller.
        """
        breakdown = _VllmContextMixin._available_kv_breakdown(
            model_path,
            gpu_memory_utilization,
            tensor_parallel_size,
            enforce_eager,
        )
        if breakdown is None:
            return requested_context

        # The "does it fit" check must use the same block-rounded, slacked
        # floor the utilization calculator enforces (and that
        # _max_context_for_kv inverts): the raw estimate can squeak under
        # the budget near the boundary while the real floor exceeds it,
        # and vLLM then refuses to start.
        floor_mb = kv_floor_mb(model_path, requested_context, kv_cache_dtype)
        if floor_mb is None or floor_mb <= 0:
            return requested_context

        per_gpu_kv_mb = floor_mb / breakdown.tp
        if per_gpu_kv_mb <= breakdown.available_kv_mb:
            return requested_context

        max_context = _VllmContextMixin._max_context_for_kv(
            model_path, breakdown.available_kv_mb, breakdown.tp, kv_cache_dtype
        )
        if max_context is None:
            return requested_context
        # Never clamp to 0: an empty max_model_len is falsy, the launch
        # flag would be omitted entirely, and vLLM would fall back to the
        # model default — the exact overflow the clamp exists to prevent.
        # One block is the minimum a functioning server can serve; if even
        # that cannot physically fit, vLLM fails loudly with its own error.
        max_context = max(max_context, _KV_BLOCK_TOKENS)
        if max_context >= requested_context:
            return requested_context

        per_gpu_kv_clamped_mb = _estimate_kv_cache_mb(
            model_path, max_context, kv_cache_dtype
        )
        if per_gpu_kv_clamped_mb is not None:
            per_gpu_kv_clamped_mb = int(per_gpu_kv_clamped_mb / breakdown.tp)
        else:
            per_gpu_kv_clamped_mb = 0
        logger.warning(
            "Auto-clamping max_model_len: {requested:,} → {clamped:,}\n"
            "  Reason: GPU KV cache cannot fit {requested:,} tokens.\n"
            "  vLLM requires the GPU KV cache to hold at least one\n"
            "  request at max_model_len.  KV offloading to CPU RAM\n"
            "  only helps with concurrent requests, not per-request\n"
            "  context length.\n"
            "  ─────────────────────────────────────────────\n"
            "  Tensor parallel:     {tp:>8}\n"
            "  Free VRAM per GPU:   {vram:>8,} MiB\n"
            "  GPU utilization:     {util:>8.0%}\n"
            "  Managed VRAM/GPU:    {managed:>8,} MiB\n"
            "  Model weights/GPU:   {model:>8,.0f} MiB\n"
            "  vLLM overhead:       {overhead:>8,} MiB\n"
            "  Available for KV:    {avail:>8,.0f} MiB\n"
            "  KV needed (orig):    {kv_orig:>8,.0f} MiB/GPU  "
            "({requested:,} tokens, {dtype})\n"
            "  KV needed (clamped): {kv_clmp:>8,.0f} MiB/GPU  "
            "({clamped:,} tokens, {dtype})",
            requested=requested_context,
            clamped=max_context,
            tp=breakdown.tp,
            vram=breakdown.total_vram_mb,
            util=gpu_memory_utilization,
            managed=breakdown.managed_vram_mb,
            model=breakdown.per_gpu_model_mb,
            overhead=breakdown.overhead_mb,
            avail=breakdown.available_kv_mb,
            kv_orig=per_gpu_kv_mb,
            kv_clmp=per_gpu_kv_clamped_mb,
            dtype=kv_cache_dtype,
        )
        return max_context

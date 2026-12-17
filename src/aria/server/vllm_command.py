"""Command-building mixin for VllmServerManager."""

import importlib.util
import math
import re
from pathlib import Path

from loguru import logger

from aria.helpers.nvidia import get_free_vram_per_gpu, get_per_gpu_vram_mb
from aria.helpers.vram_estimation import (
    _estimate_kv_cache_mb,
    calculate_gpu_memory_utilization,
)
from aria.server.vllm_context import _VllmContextMixin
from aria.server.vllm_flags import (
    _apply_flags,
    _kv_offload_flags,
    _kv_offloading_active,
    _resolve_kv_cache_flags,
    _resolve_quant_and_dtype,
)


class _VllmCommandMixin(_VllmContextMixin):
    """vLLM command construction."""

    _host: str

    @staticmethod
    def _kv_offloading_backend_available(backend: str) -> bool:
        """Return whether the requested KV offloading backend is usable."""
        if backend == "native":
            return True
        if backend == "lmcache":
            return importlib.util.find_spec("lmcache") is not None
        return False

    def _build_vllm_cmd(
        self,
        model_path: str,
        port: int,
        max_model_len: int | None = None,
        max_num_seqs: int | None = None,
        gpu_memory_utilization: float | None = None,
        quantization: str | None = None,
        tensor_parallel_size: int = 1,
        dtype: str = "auto",
        chat_template_file: str | None = None,
        kv_cache_dtype: str = "auto",
        kv_cache_memory_mb: int | None = None,
        api_key: str = "sk-aria",
        served_model_name: str | None = None,
        tool_call_parser: str | None = None,
        reasoning_parser: str | None = None,
        chat_template_kwargs: str | None = None,
        attention_backend: str = "",
        vision_enabled: bool = False,
        enforce_eager: bool = True,
        data_parallel_size: int = 1,
        expert_parallel: bool = False,
        moe_backend: str = "",
        linear_backend: str = "",
        mm_encoder_tp_mode: str = "",
        mm_processor_cache_type: str = "",
        prefix_caching: bool = False,
        kv_offload_mode: str = "off",
        kv_offloading_size_gb: float | None = None,
        kv_offloading_backend: str = "native",
    ) -> list[str]:
        """Build command to launch a vLLM server.

        Args:
            model_path: HuggingFace model ID or local path.
            port: Port to run the server on.
            max_model_len: Maximum sequence length.
            gpu_memory_utilization: Fraction of GPU memory to use (0.0–1.0).
            quantization: Quantization method (e.g. ``gptq``, ``awq``).
            tensor_parallel_size: Number of GPUs for tensor parallelism.
            dtype: Data type (``auto``, ``float16``, ``bfloat16``).
            chat_template_file: Optional Jinja2 chat template file path.
            chat_template_kwargs: JSON string of kwargs for the chat template
                (e.g. ``'{"enable_thinking": true}'``).
            vision_enabled: Enable multi-modal (vision) support. When
                disabled (default), skips the multi-modal warmup to save
                ~6s startup time.
            data_parallel_size: Number of data-parallel replicas.
            expert_parallel: Enable expert parallelism for MoE models.
            mm_encoder_tp_mode: Multi-modal encoder tensor parallelism mode
                (e.g. ``data``).
            mm_processor_cache_type: Multi-modal processor cache type
                (e.g. ``shm`` for shared memory).
            prefix_caching: Enable automatic prefix caching for faster
                inference with shared prompt prefixes.
            kv_offload_mode: KV cache offload strategy (``off``, ``auto``,
                ``ram``).  Default ``off``.
            kv_offloading_size_gb: KV cache offload buffer size in GiB.
                When None and mode is ``auto``/``ram``, calculated at
                launch time.
            kv_offloading_backend: Backend for KV cache offloading
                (``native``, ``lmcache``).  Default ``native``.
        Returns:
            List of command arguments.
        """
        from aria.config.api import Vllm as VllmConfig

        cmd = [
            str(VllmConfig.get_python_executable()),
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            model_path,
            "--port",
            str(port),
            "--host",
            self._host,
        ]

        effective_quant, effective_dtype = _resolve_quant_and_dtype(quantization, dtype)
        offloading_active = _kv_offloading_active(
            kv_offload_mode, kv_offloading_size_gb
        )

        flags: list[tuple[str, object, bool]] = [
            ("--max-model-len", max_model_len, bool(max_model_len)),
            ("--max-num-seqs", max_num_seqs, bool(max_num_seqs)),
            (
                "--kv-cache-memory",
                kv_cache_memory_mb * 1024 * 1024 if kv_cache_memory_mb else None,
                bool(kv_cache_memory_mb),
            ),
            (
                "--gpu-memory-utilization",
                gpu_memory_utilization,
                gpu_memory_utilization is not None,
            ),
            ("--quantization", effective_quant, effective_quant is not None),
            ("--dtype", effective_dtype, True),
            (
                "--tensor-parallel-size",
                tensor_parallel_size,
                tensor_parallel_size > 1,
            ),
            (
                "--chat-template",
                chat_template_file,
                bool(chat_template_file),
            ),
            ("--served-model-name", served_model_name, bool(served_model_name)),
            ("--enable-auto-tool-choice", None, bool(tool_call_parser)),
            ("--tool-call-parser", tool_call_parser, bool(tool_call_parser)),
            ("--reasoning-parser", reasoning_parser, bool(reasoning_parser)),
            (
                "--default-chat-template-kwargs",
                chat_template_kwargs,
                bool(chat_template_kwargs),
            ),
            ("--data-parallel-size", data_parallel_size, data_parallel_size > 1),
            ("--enable-expert-parallel", None, expert_parallel),
            ("--moe-backend", moe_backend, bool(moe_backend)),
            ("--linear-backend", linear_backend, bool(linear_backend)),
            ("--mm-encoder-tp-mode", mm_encoder_tp_mode, bool(mm_encoder_tp_mode)),
            (
                "--mm-processor-cache-type",
                mm_processor_cache_type,
                bool(mm_processor_cache_type),
            ),
            ("--enable-prefix-caching", None, prefix_caching),
            ("--limit-mm-per-prompt", '{"image": 0}', not vision_enabled),
            ("--trust-remote-code", None, True),
            ("--api-key", api_key, True),
            ("--enforce-eager", None, enforce_eager),
        ]
        _apply_flags(cmd, flags)

        # Prefix caching sets block_size to the Mamba page size (e.g. 2096);
        # vLLM requires block_size <= max_num_batched_tokens (default 2048).
        if prefix_caching:
            cmd.extend(["--max-num-batched-tokens", "4096"])

        cmd.extend(
            _resolve_kv_cache_flags(
                kv_cache_dtype,
                offloading_active,
                kv_offloading_backend,
                vision_enabled,
                model_path=model_path,
                attention_backend=attention_backend,
            )
        )
        cmd.extend(
            _kv_offload_flags(
                kv_offload_mode,
                kv_offloading_size_gb,
                kv_offloading_backend,
                offloading_active,
            )
        )
        return cmd

    @staticmethod
    def _mamba_clamped_cmd(cmd: list[str], log_file: Path | None) -> list[str] | None:
        """Return ``cmd`` with ``--max-num-seqs`` clamped to the Mamba cache
        capacity parsed from a failed startup log, or ``None`` if the
        failure was not the Mamba-cache error.

        Only fires on the exact "max_num_seqs exceeds available Mamba cache
        blocks (N)" error so an unrelated startup failure is never retried.
        ``N`` (vLLM's own computed capacity) is authoritative — it already
        accounts for the model's page-size alignment, so no re-derivation.
        """
        if log_file is None or not log_file.exists():
            return None
        match = re.search(
            r"max_num_seqs \(\d+\) exceeds available Mamba cache blocks \((\d+)\)",
            log_file.read_text(),
        )
        if match is None:
            return None
        capacity = int(match.group(1))
        if capacity < 1:
            return None

        new_cmd = list(cmd)
        flag = "--max-num-seqs"
        if flag in new_cmd:
            i = new_cmd.index(flag)
            # Only clamp down — never raise a user-set value.
            if int(new_cmd[i + 1]) <= capacity:
                return None
            new_cmd[i + 1] = str(capacity)
        else:
            new_cmd += [flag, str(capacity)]
        logger.info(
            f"Clamping --max-num-seqs to Mamba cache capacity {capacity} "
            "(hybrid model state-cache limit)."
        )
        return new_cmd

    @staticmethod
    def _kv_cache_memory_override(
        model_path: str,
        context_size: int,
        kv_cache_dtype: str,
        gpu_mem: float,
    ) -> int | None:
        """Explicit ``--kv-cache-memory`` (MiB, per GPU) so one max-len request fits.

        vLLM 0.34's extensible-KV finalizer withholds a large "torch may
        reserve" allowance before sizing blocks and then refuses to start
        ("KV cache smaller than one max_model_len request") even though
        the memory is physically available. An explicit ``--kv-cache-memory``
        bypasses that shrink (verified 2026-12-07: full 131072 context on a
        16 GiB card with vision enabled). Returns None when the floor does
        not physically fit — the caller then clamps ``max_model_len``.

        Like every vLLM worker memory budget, the flag is per GPU: with
        ``tensor_parallel_size > 1`` the weight share and the KV floor are
        divided by TP before the physical check.
        """
        # Lazy: defers config/hardware reads until the memory override is
        # needed instead of loading them with this module.
        from aria.config.api import Vllm as VllmConfig
        from aria.helpers.memory import get_model_file_size
        from aria.helpers.nvidia import get_per_gpu_vram_mb
        from aria.helpers.vram_estimation import (
            effective_weights_mb,
            kv_floor_mb,
            vllm_usable_total_mb,
        )

        floor_mb = kv_floor_mb(model_path, context_size, kv_cache_dtype)
        if floor_mb is None or floor_mb <= 0:
            return None
        tp = max(1, VllmConfig.tensor_parallel_size)
        usable = vllm_usable_total_mb(get_per_gpu_vram_mb())
        managed = int(usable * gpu_mem)
        weights = effective_weights_mb(get_model_file_size(Path(model_path))) / tp
        # Real consumption is weights + activation peak + torch growth
        # (~15% of the budget at this class) — far below the finalizer's
        # reserve, which is exactly why the override helps.
        physical = managed - weights - int(0.15 * managed)
        # 10% over the slacked floor: covers vLLM's per-block rounding plus
        # hybrid-model block allocation (mamba states counted per block),
        # which a 3% margin under-reserved by a few MiB at 128K.
        needed = int((floor_mb / tp) * 1.10)
        if needed > physical:
            return None
        return needed

    def _prepare_chat_cmd(self) -> list[str]:
        """Resolve hardware/context/KV-offload values and build the chat cmd."""
        from aria.config.api import Vllm as VllmConfig
        from aria.config.models import Chat

        # Clamp max_model_len to the model's actual maximum BEFORE gpu_mem
        # calculation so the KV cache estimate uses the real context size.
        max_model_len = self._resolve_max_model_len(
            Chat.model_path, VllmConfig.chat_context_size
        )

        backend = VllmConfig.kv_offloading_backend
        if not isinstance(backend, str) or not backend:
            backend = "native"
        if VllmConfig.kv_offload_mode in (
            "auto",
            "ram",
        ) and not self._kv_offloading_backend_available(backend):
            raise RuntimeError(
                "KV cache offloading backend "
                f"'{backend}' is not available. "
                "Install the required package or set "
                "ARIA_VLLM_KV_OFFLOADING_BACKEND=native."
            )

        gpu_mem = self._resolve_gpu_mem(max_model_len)

        requested_context = max_model_len
        # Prefer an explicit KV size sized for one full-context request;
        # only clamp max_model_len when that does not physically fit.
        kv_memory_mb = self._kv_cache_memory_override(
            Chat.model_path,
            max_model_len,
            VllmConfig.kv_cache_dtype,
            gpu_mem,
        )
        if kv_memory_mb is None:
            # Clamp max_model_len to GPU KV cache capacity. vLLM requires the GPU
            # KV cache to hold at least one request at max_model_len; RAM offload
            # helps concurrency but cannot extend the per-request maximum.
            max_model_len = self._clamp_context_to_gpu_kv(
                model_path=Chat.model_path,
                requested_context=max_model_len,
                gpu_memory_utilization=gpu_mem,
                kv_cache_dtype=VllmConfig.kv_cache_dtype,
                tensor_parallel_size=VllmConfig.tensor_parallel_size,
                enforce_eager=VllmConfig.enforce_eager,
            )

        kv_offload_size = self._resolve_kv_offload_size(
            requested_context, max_model_len, gpu_mem
        )

        return self._build_vllm_cmd(
            model_path=Chat.model_path,
            port=Chat.get_port(),
            max_model_len=max_model_len,
            max_num_seqs=VllmConfig.max_num_seqs,
            gpu_memory_utilization=gpu_mem,
            quantization=VllmConfig.quantization,
            tensor_parallel_size=VllmConfig.tensor_parallel_size,
            dtype=VllmConfig.dtype,
            chat_template_file=(
                str(VllmConfig.chat_template_file)
                if VllmConfig.chat_template_file
                else None
            ),
            kv_cache_dtype=VllmConfig.kv_cache_dtype,
            kv_cache_memory_mb=kv_memory_mb,
            api_key=VllmConfig.api_key,
            served_model_name=Chat.model,
            tool_call_parser=VllmConfig.tool_call_parser,
            attention_backend=VllmConfig.attention_backend,
            reasoning_parser=VllmConfig.reasoning_parser,
            chat_template_kwargs=VllmConfig.chat_template_kwargs or None,
            vision_enabled=VllmConfig.vision_enabled,
            data_parallel_size=VllmConfig.data_parallel_size,
            expert_parallel=VllmConfig.expert_parallel,
            moe_backend=VllmConfig.moe_backend,
            linear_backend=VllmConfig.linear_backend,
            mm_encoder_tp_mode=VllmConfig.mm_encoder_tp_mode,
            mm_processor_cache_type=VllmConfig.mm_processor_cache_type,
            prefix_caching=VllmConfig.prefix_caching,
            kv_offload_mode=VllmConfig.kv_offload_mode,
            kv_offloading_size_gb=kv_offload_size,
            kv_offloading_backend=backend,
            enforce_eager=VllmConfig.enforce_eager,
        )

    def _resolve_gpu_mem(self, max_model_len: int) -> float:
        """Return the explicit gpu_memory_utilization, or auto-calculate it."""
        from aria.config.api import Vllm as VllmConfig
        from aria.config.models import Chat

        gpu_mem = VllmConfig.gpu_memory_utilization
        if gpu_mem is not None:
            return gpu_mem

        total_vram = get_per_gpu_vram_mb()
        free_vram_list = get_free_vram_per_gpu()
        # Use the most-constrained GPU's free VRAM (relevant for TP)
        free_vram = min(free_vram_list) if free_vram_list else 0
        return calculate_gpu_memory_utilization(
            total_vram_mb=total_vram,
            model_path=Chat.model_path,
            context_size=max_model_len,
            kv_cache_dtype=VllmConfig.kv_cache_dtype,
            free_vram_mb=free_vram,
            tensor_parallel_size=VllmConfig.tensor_parallel_size,
            enforce_eager=VllmConfig.enforce_eager,
        )

    def _resolve_kv_offload_size(
        self, requested_context: int, effective_context: int, gpu_mem: float
    ) -> float | None:
        """Resolve KV offload size: explicit > auto (VRAM-tight) > None.

        ``auto`` enables offloading only when VRAM is actually
        insufficient — the requested context did not fit the GPU KV cache
        and was clamped. When the context fits, auto stays off so the
        documented 10-30% long-context latency hit (and the disabled
        hybrid KV manager) is not paid for nothing. ``ram`` always
        offloads.
        """
        from aria.config.api import Vllm as VllmConfig
        from aria.config.models import Chat

        kv_offload_size = VllmConfig.kv_offloading_size_gb
        if (
            VllmConfig.kv_offload_mode not in ("auto", "ram")
            or kv_offload_size is not None
        ):
            return kv_offload_size

        if VllmConfig.kv_offload_mode == "auto" and effective_context >= (
            requested_context
        ):
            # The context was not clamped — VRAM is sufficient, auto off.
            return None

        kv_mb = _estimate_kv_cache_mb(
            Chat.model_path, effective_context, VllmConfig.kv_cache_dtype
        )
        if kv_mb is None or kv_mb <= 0:
            return None
        size = math.ceil(kv_mb / 1024)  # MiB → GiB
        logger.info(
            "Auto-calculated KV offload size: {size} GiB "
            "(estimated KV cache: {kv_mb} MiB)",
            size=size,
            kv_mb=kv_mb,
        )
        return size

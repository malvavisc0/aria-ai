"""Tests for the KV-floor calibration (vLLM extensible-KV runtime reserve).

Regression suite for the 2026-12-06/07 calibration against vLLM 0.34 output
on a 16 GiB Ada GPU with the 9B hybrid-GDN AWQ default at 131072 context.
All VRAM figures are MiB on the nvidia-smi side unless noted:

- util 0.89: engine reported 2037 MiB available KV, need 2160 → refused
- util 0.90: engine reported 2140 MiB available KV, need 2160 → refused
  ("estimated maximum model length is 130560")
- util 0.91: ~2300 MiB available KV → starts with the full 131072
"""

from __future__ import annotations

import json
from pathlib import Path

from aria.helpers.vram_estimation import (
    _enforce_kv_floor,
    calculate_gpu_memory_utilization,
    effective_weights_mb,
    kv_floor_mb,
    kv_runtime_reserve_mb,
    vllm_usable_total_mb,
)

_TOTAL_NV = 16380
_FREE_NV = 14818
_WEIGHTS_FILES = 8603
_CTX = 131072
_VLLM_NEED = 2160  # "2.11 GiB KV cache is needed"


def _write_hybrid_config(model_dir: Path) -> None:
    config = {
        "model_type": "qwen3_5",
        "num_hidden_layers": 32,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "layer_types": ["linear_attention"] * 24 + ["full_attention"] * 8,
    }
    (model_dir / "config.json").write_text(json.dumps(config))


def test_runtime_reserve_matches_calibration_point() -> None:
    # 0.10 × 14228 + 1920 = 3342 MiB ≈ the ~3.3 GiB the finalizer withheld.
    assert kv_runtime_reserve_mb(14228) == 3342


def test_usable_total_matches_vllm_reported_budget() -> None:
    # nvidia reports 16380 MiB; vLLM budgets against 15.62 GiB = 15995 MiB.
    assert vllm_usable_total_mb(_TOTAL_NV) == 15995


def test_kv_floor_matches_vllm_stated_need(tmp_path: Path) -> None:
    _write_hybrid_config(tmp_path)
    floor = kv_floor_mb(str(tmp_path), _CTX, "fp8")
    assert floor is not None
    # Analytic 2057 MiB (8 attn layers, 131648 block-rounded tokens) × 1.05
    # must land on vLLM's own 2160 MiB figure.
    assert abs(floor - _VLLM_NEED) <= 4


def test_enforce_kv_floor_walks_to_the_value_that_boots(tmp_path: Path) -> None:
    _write_hybrid_config(tmp_path)
    usable = vllm_usable_total_mb(_TOTAL_NV)
    vllm_free = _FREE_NV - 256
    raised = _enforce_kv_floor(
        0.89,
        usable,
        vllm_free,
        effective_weights_mb(_WEIGHTS_FILES),
        str(tmp_path),
        _CTX,
        "fp8",
        0.95,
    )
    # 0.89 → 2014 MiB and 0.90 → 2158 MiB are both under the 2159 MiB
    # floor (mirroring vLLM's refusals); 0.91 → 2302 MiB clears it and is
    # still under the free-VRAM ceiling (14562 / 15995 = 0.9104).
    assert raised == 0.91


def test_enforce_kv_floor_keeps_ceiling_when_impossible(tmp_path: Path) -> None:
    _write_hybrid_config(tmp_path)
    result = _enforce_kv_floor(
        0.60,
        vllm_usable_total_mb(_TOTAL_NV),
        7000,  # free VRAM too small for any utilization that fits the floor
        effective_weights_mb(_WEIGHTS_FILES),
        str(tmp_path),
        _CTX,
        "fp8",
        0.95,
    )
    # Nothing fits under the free-VRAM ceiling (7000/15995 = 0.44): the
    # walk starts from the ceiling — vLLM would reject the caller's 0.60
    # budget outright — and the context clamp handles the shortfall.
    assert abs(result - 7000 / vllm_usable_total_mb(_TOTAL_NV)) < 0.01


def test_calculator_end_to_end_raises_after_free_clamp(
    tmp_path: Path, monkeypatch
) -> None:
    _write_hybrid_config(tmp_path)
    monkeypatch.setattr(
        "aria.helpers.memory.get_model_file_size",
        lambda _path: _WEIGHTS_FILES,
    )
    util = calculate_gpu_memory_utilization(
        total_vram_mb=_TOTAL_NV,
        model_path=str(tmp_path),
        context_size=_CTX,
        kv_cache_dtype="fp8",
        free_vram_mb=_FREE_NV,
        enforce_eager=True,
    )
    # Must end at a value whose KV budget fits the 131072 floor and that
    # vLLM's request_memory rule would accept.
    managed = int(vllm_usable_total_mb(_TOTAL_NV) * util)
    available = (
        managed - effective_weights_mb(_WEIGHTS_FILES) - kv_runtime_reserve_mb(managed)
    )
    floor = kv_floor_mb(str(tmp_path), _CTX, "fp8")
    assert floor is not None
    assert available >= floor
    assert managed <= _FREE_NV


def test_kv_cache_memory_override_sized_for_full_context(
    tmp_path: Path, monkeypatch
) -> None:
    """Explicit --kv-cache-memory must cover one full-context request."""
    from aria.server.vllm_command import _VllmCommandMixin

    _write_hybrid_config(tmp_path)
    monkeypatch.setattr(
        "aria.helpers.memory.get_model_file_size", lambda _p: _WEIGHTS_FILES
    )
    monkeypatch.setattr("aria.helpers.nvidia.get_per_gpu_vram_mb", lambda: _TOTAL_NV)
    override = _VllmCommandMixin._kv_cache_memory_override(
        str(tmp_path), _CTX, "fp8", 0.90
    )
    assert override is not None
    assert override >= _VLLM_NEED  # covers the floor vLLM states
    assert override <= 3000  # sane headroom, not the whole budget


def test_kv_cache_memory_override_none_when_unreachable(
    tmp_path: Path, monkeypatch
) -> None:
    """Without physical room the clamp path must take over (returns None)."""
    from aria.server.vllm_command import _VllmCommandMixin

    _write_hybrid_config(tmp_path)
    monkeypatch.setattr(
        "aria.helpers.memory.get_model_file_size", lambda _p: _WEIGHTS_FILES
    )
    monkeypatch.setattr("aria.helpers.nvidia.get_per_gpu_vram_mb", lambda: _TOTAL_NV)
    override = _VllmCommandMixin._kv_cache_memory_override(
        str(tmp_path), _CTX, "fp8", 0.50
    )
    assert override is None


def _write_looped_config(model_dir: Path) -> None:
    """Nanbeige4.3-3B-style looped transformer: 22 layers run twice."""
    config = {
        "model_type": "nanbeige",
        "num_hidden_layers": 22,
        "num_loops": 2,
        "num_key_value_heads": 8,
        "head_dim": 128,
    }
    (model_dir / "config.json").write_text(json.dumps(config))


def test_kv_floor_counts_loop_virtual_layers(tmp_path: Path) -> None:
    """``num_loops`` re-uses layers; KV is stored per virtual layer.

    Regression (Nanbeige4.3-3B-FP8, 2026-12-09): ignoring ``num_loops``
    underestimated the floor by 2x (5.9 GiB vs vLLM's stated 11.0 GiB
    need at 131072) and the engine refused to start.
    """
    _write_looped_config(tmp_path)
    floor = kv_floor_mb(str(tmp_path), _CTX, "fp8")
    assert floor is not None
    # 44 virtual layers x 2 (K+V) x 8 kv heads x 128 dim x 1 B (fp8)
    # x 131648 block-rounded tokens = 11313 MiB x 1.05 slack = 11878.
    assert floor == 11878


def _write_mla_config(model_dir: Path) -> None:
    """Ling-3.0-tiny-style MLA/KDA hybrid: 24 layers, one MLA per group of 4."""
    config = {
        "model_type": "bailing_hybrid",
        "num_hidden_layers": 24,
        "layer_group_size": 4,
        "num_attention_heads": 16,
        "num_key_value_heads": 16,
        "head_dim": 128,
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
    }
    (model_dir / "config.json").write_text(json.dumps(config))


def test_kv_floor_mla_uses_latent_cache(tmp_path: Path) -> None:
    """MLA caches one latent per token per MLA layer, not per-head K/V.

    Regression (Ling-3.0-tiny, 2026-12-09): the dense formula estimated
    12 GB for a 128K context when the latent cache needs ~0.43 GiB, and
    the VRAM budget check refused to start the engine.
    """
    _write_mla_config(tmp_path)
    floor = kv_floor_mb(str(tmp_path), _CTX, "fp8")
    assert floor is not None
    # 6 MLA layers x (512 lora + 64 rope) x 1 B (fp8) x 131648
    # block-rounded tokens = 433 MiB, plus 18 KDA recurrent states
    # (~10 MiB) = 443 MiB x 1.05 slack = 465.
    assert floor == 465


def test_hybrid_compressed_kv_floor_keeps_gdn_headroom(tmp_path: Path) -> None:
    """4-bit KV on hybrid GDN models cannot shrink below the state-page share.

    vLLM 0.35 measured need: 1.17 GiB for 131072 tokens with
    turboquant_4bit_nc on the 9B hybrid (GDN) model, where the attention-only
    0.5 B/elem formula gave 1079 MiB floor and the 10% override (1186 MiB)
    was refused. Floored at 0.75 B/elem the floor/override clear that need.
    """
    _write_hybrid_config(tmp_path)
    fp8_floor = kv_floor_mb(str(tmp_path), _CTX, "fp8")
    turbo_floor = kv_floor_mb(str(tmp_path), _CTX, "turboquant_4bit_nc")
    assert fp8_floor is not None
    assert turbo_floor is not None
    assert abs(fp8_floor - _VLLM_NEED) <= 4
    # 0.75x of the fp8 floor (bytes floored for the GDN state pages).
    assert abs(turbo_floor - int(fp8_floor * 0.75)) <= 4
    assert int(turbo_floor * 1.10) >= 1198  # vLLM's stated 1.17 GiB need

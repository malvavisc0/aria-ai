"""Tests for vLLM GPU memory utilization estimation."""

from unittest.mock import patch

import pytest

from aria.helpers.vram_estimation import calculate_gpu_memory_utilization

# ============================================================================
# Tests for calculate_gpu_memory_utilization()
# ============================================================================


class TestCalculateGpuMemoryUtilization:
    """Test suite for calculate_gpu_memory_utilization function (fallback path).

    When config.json is unavailable, the function uses a heuristic fallback:
        kv_cache = model_size × (context_size / 32768) × kv_dtype_factor
        needed   = (model_weights + kv_cache + overhead + headroom) × safety
        utilization = needed / total_vram

    When config.json IS available, the architecture-aware path computes:
        kv_cache = 2 × layers × kv_heads × head_dim × ctx × bytes_per_elem
    See TestArchitectureAwareKvEstimation for those tests.
    """

    def test_8gb_gpu_small_context(self):
        """Test 8 GB GPU, default model (4096 MiB), 32k context, auto KV.

        model=4096, kv=4096×1.0×1.0=4096, overhead=1536, headroom=1024
        raw=10752, needed=10752×1.2=12902
        utilization=12902/8192 → clamped to 0.95
        """
        result = calculate_gpu_memory_utilization(8192, context_size=32768)
        assert 0.95 <= result <= 0.95

    def test_8gb_gpu_large_context_fp8(self):
        """Test 8 GB GPU, default model, 128k context, fp8 KV.

        model=4096, kv=4096×4×0.5=8192, overhead=1536, headroom=1024
        raw=14848, needed=14848×1.2=17818
        utilization=17818/8192 → clamped to 0.95
        """
        result = calculate_gpu_memory_utilization(
            8192, context_size=131072, kv_cache_dtype="fp8"
        )
        assert 0.95 <= result <= 0.95

    def test_33gb_gpu_128k_fp8(self):
        """Test 33 GB GPU, default model, 128k context, fp8 KV.

        model=4096, kv=4096×4×0.5=8192, overhead=1536, cudagraph=0.22×34120≈7506,
        headroom=1024
        raw=18937, needed=18937×1.2=22724
        utilization=22724/34120 ≈ 0.67
        """
        result = calculate_gpu_memory_utilization(
            34120, context_size=131072, kv_cache_dtype="fp8"
        )
        assert 0.60 <= result <= 0.72

    def test_33gb_gpu_32k_fp8(self):
        """Test 33 GB GPU, default model, 32k context, fp8 KV.

        model=4096, kv=4096×1×0.5=2048, overhead=1536, cudagraph≈7506, headroom=1024
        raw=12793, needed=12793×1.2=15351
        utilization=15351/34120 ≈ 0.45 → clamped to 0.50
        """
        result = calculate_gpu_memory_utilization(
            34120, context_size=32768, kv_cache_dtype="fp8"
        )
        assert result == 0.50

    def test_24gb_gpu_128k_fp8(self):
        """Test 24 GB GPU, default model, 128k context, fp8 KV.

        model=4096, kv=4096×4×0.5=8192, overhead=1536, cudagraph=0.22×24576≈5406,
        headroom=1024
        raw=17657, needed=17657×1.2=21188
        utilization=21188/24576 ≈ 0.86
        """
        result = calculate_gpu_memory_utilization(
            24576, context_size=131072, kv_cache_dtype="fp8"
        )
        assert 0.80 <= result <= 0.92

    def test_large_gpu_low_utilization(self):
        """Test that a large GPU with a small model gets low utilization.

        48 GB GPU, 32k context, fp8 KV:
        model=4096, kv=2048, overhead=1536, headroom=1024
        raw=8704, needed=10445
        utilization=10445/49152 ≈ 0.21 → clamped to 0.50
        """
        result = calculate_gpu_memory_utilization(
            49152, context_size=32768, kv_cache_dtype="fp8"
        )
        assert result == 0.50

    def test_custom_safety_factor(self):
        """Test with a custom safety factor (1.50 = 50% margin)."""
        result = calculate_gpu_memory_utilization(
            34120,
            context_size=131072,
            kv_cache_dtype="fp8",
            safety_factor=1.50,
        )
        # raw=18937 (incl. cudagraph≈3889), needed=18937×1.5=28405
        # utilization=28405/34120 ≈ 0.83
        assert 0.78 <= result <= 0.88

    def test_custom_overhead(self):
        """Test with a custom vLLM overhead."""
        result = calculate_gpu_memory_utilization(
            34120,
            context_size=131072,
            kv_cache_dtype="fp8",
            vllm_overhead_mb=2048,
        )
        # model=4096, kv=8192, overhead=2048, cudagraph≈3889, headroom=1024
        # raw=19449, needed=19449×1.2=23338
        # utilization=23338/34120 ≈ 0.68
        assert 0.62 <= result <= 0.74

    def test_fp8_halves_kv_cache(self):
        """Test that fp8 KV cache produces lower utilization than auto."""
        result_fp8 = calculate_gpu_memory_utilization(
            24576, context_size=65536, kv_cache_dtype="fp8"
        )
        result_auto = calculate_gpu_memory_utilization(
            24576, context_size=65536, kv_cache_dtype="auto"
        )
        assert result_fp8 < result_auto

    def test_larger_context_increases_utilization(self):
        """Test that larger context size increases utilization."""
        result_32k = calculate_gpu_memory_utilization(
            24576, context_size=32768, kv_cache_dtype="fp8"
        )
        result_128k = calculate_gpu_memory_utilization(
            24576, context_size=131072, kv_cache_dtype="fp8"
        )
        assert result_128k > result_32k

    def test_zero_vram_returns_fallback(self):
        """Test that zero VRAM returns the fallback value."""
        result = calculate_gpu_memory_utilization(0)
        assert result == 0.85

    def test_negative_vram_returns_fallback(self):
        """Test that negative VRAM returns the fallback value."""
        result = calculate_gpu_memory_utilization(-1000)
        assert result == 0.85

    def test_tiny_gpu_clamped_to_maximum(self):
        """Test that a tiny GPU with a large model is clamped to max utilization.

        The default model (4096 MiB) is larger than the GPU (1024 MiB),
        so utilization exceeds 1.0 and clamps to 0.88.
        """
        result = calculate_gpu_memory_utilization(
            1024, context_size=32768, kv_cache_dtype="fp8"
        )
        assert result == 0.95

    def test_huge_gpu_with_huge_context(self):
        """Test 96 GB GPU with 512k context — should fit comfortably.

        model=4096, kv=4096×16×0.5=32768, overhead=1536,
        cudagraph=0.114×98304≈11206, headroom=1024
        raw=50630, needed=50630×1.2=60756
        utilization=60756/98304 ≈ 0.62
        """
        result = calculate_gpu_memory_utilization(
            98304, context_size=524288, kv_cache_dtype="fp8"
        )
        assert 0.56 <= result <= 0.68

    def test_no_model_path_uses_default(self):
        """Test that missing model path uses default 4096 MiB estimate."""
        result = calculate_gpu_memory_utilization(
            8192, model_path="", context_size=32768
        )
        # Should still produce a valid result using 4096 MiB default
        assert 0.50 <= result <= 0.95


class TestArchitectureAwareKvEstimation:
    """Tests for the config.json-based KV cache estimation path.

    Verifies that when a model directory contains a config.json with
    architecture info, the function produces accurate KV estimates instead
    of falling back to the model-size heuristic.

    Uses mock for get_model_file_size to avoid writing multi-GB test files.
    """

    def _make_model_dir(self, tmp_path, config: dict):
        """Create a model directory with only config.json (no large files)."""
        import json

        model_dir = tmp_path / "test-model"
        model_dir.mkdir(exist_ok=True)
        (model_dir / "config.json").write_text(json.dumps(config))
        return str(model_dir)

    @pytest.fixture()
    def qwen_9b_config(self):
        """Typical 9B GQA config (Qwen-style)."""
        return {
            "num_hidden_layers": 40,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "hidden_size": 4096,
        }

    def test_9b_gqa_model_128k_fp8(self, tmp_path, qwen_9b_config):
        """9B GQA model (40 layers, 8 KV heads, head_dim=128) at 128k fp8.

        KV = 2 × 40 × 8 × 128 × 131072 × 1 byte = 10,240 MiB
        raw = 5000 + 10240 + 1536 + cudagraph(0.114×33400≈3807) + 1024 = 21,607
        needed = 21607 × 1.2 = 25,928
        On 33 GiB GPU: util ≈ 25928/33400 ≈ 0.78
        """
        model_path = self._make_model_dir(tmp_path, qwen_9b_config)
        with patch("aria.helpers.memory.get_model_file_size", return_value=5000):
            result = calculate_gpu_memory_utilization(
                33400,
                model_path=model_path,
                context_size=131072,
                kv_cache_dtype="fp8",
            )
        assert 0.72 <= result <= 0.84

    def test_9b_gqa_model_128k_fp16(self, tmp_path, qwen_9b_config):
        """fp16 KV doubles the KV estimate → should use more VRAM.

        KV = 2 × 40 × 8 × 128 × 131072 × 2 = 20,480 MiB
        raw = 5000 + 20480 + 1536 = 27,016
        needed = 27016 × 1.2 = 32,419 → clamped to 0.95
        """
        model_path = self._make_model_dir(tmp_path, qwen_9b_config)
        with patch("aria.helpers.memory.get_model_file_size", return_value=5000):
            result = calculate_gpu_memory_utilization(
                33400,
                model_path=model_path,
                context_size=131072,
                kv_cache_dtype="auto",
            )
        assert result >= 0.95

    def test_7b_mha_model_32k_fp8(self, tmp_path):
        """7B MHA model (32 layers, 32 KV heads, head_dim=128) at 32k fp8.

        KV = 2 × 32 × 32 × 128 × 32768 × 1 = 8,192 MiB
        raw = 4000 + 8192 + 1536 + cudagraph(0.114×24576≈2801) + 1024 = 17,553
        needed = 17553 × 1.2 = 21,063
        On 24 GiB GPU: util ≈ 21063/24576 ≈ 0.86
        """
        model_path = self._make_model_dir(
            tmp_path,
            {
                "num_hidden_layers": 32,
                "num_attention_heads": 32,
                "num_key_value_heads": 32,
                "hidden_size": 4096,
            },
        )
        with patch("aria.helpers.memory.get_model_file_size", return_value=4000):
            result = calculate_gpu_memory_utilization(
                24576,
                model_path=model_path,
                context_size=32768,
                kv_cache_dtype="fp8",
            )
        assert 0.80 <= result <= 0.92

    def test_config_with_explicit_head_dim(self, tmp_path):
        """Model config that specifies head_dim directly."""
        model_path = self._make_model_dir(
            tmp_path,
            {
                "num_hidden_layers": 40,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "hidden_size": 4096,
            },
        )
        with patch("aria.helpers.memory.get_model_file_size", return_value=5000):
            result = calculate_gpu_memory_utilization(
                33400,
                model_path=model_path,
                context_size=131072,
                kv_cache_dtype="fp8",
            )
        assert 0.72 <= result <= 0.84

    def test_missing_config_falls_back_to_heuristic(self, tmp_path):
        """Without config.json, should use the fallback heuristic."""
        model_dir = tmp_path / "no-config-model"
        model_dir.mkdir()
        # No config.json — only model weights

        with patch("aria.helpers.memory.get_model_file_size", return_value=5000):
            result = calculate_gpu_memory_utilization(
                33400,
                model_path=str(model_dir),
                context_size=131072,
                kv_cache_dtype="fp8",
            )
        # Heuristic fallback: kv = 5000 * 4 * 0.5 = 10000
        # raw = 5000 + 10000 + 1536 + cudagraph≈3807 + 1024 = 21367,
        # needed = 25640, util = 25640/33400 ≈ 0.77
        assert 0.70 <= result <= 0.83

    def test_fp8_vs_auto_with_config(self, tmp_path, qwen_9b_config):
        """fp8 KV should produce lower utilization than auto/fp16."""
        model_path = self._make_model_dir(tmp_path, qwen_9b_config)

        with patch("aria.helpers.memory.get_model_file_size", return_value=5000):
            result_fp8 = calculate_gpu_memory_utilization(
                33400,
                model_path=model_path,
                context_size=131072,
                kv_cache_dtype="fp8",
            )
            result_auto = calculate_gpu_memory_utilization(
                33400,
                model_path=model_path,
                context_size=131072,
                kv_cache_dtype="auto",
            )
        assert result_fp8 < result_auto

    def test_small_gpu_with_config_clamps_to_max(self, tmp_path, qwen_9b_config):
        """8 GiB GPU with large model + context should clamp to 0.88."""
        model_path = self._make_model_dir(tmp_path, qwen_9b_config)

        with patch("aria.helpers.memory.get_model_file_size", return_value=5000):
            result = calculate_gpu_memory_utilization(
                8192,
                model_path=model_path,
                context_size=131072,
                kv_cache_dtype="fp8",
            )
        assert result == 0.95

    # ------------------------------------------------------------------
    # Multimodal / text_config nesting regression tests
    # ------------------------------------------------------------------

    def _make_multimodal_model_dir(self, tmp_path, text_config: dict):
        """Create a multimodal model directory with text_config nesting.

        Mimics models like Mistral3/Pixtral/LLaVA where the LLM architecture
        parameters live inside a nested ``text_config`` key rather than at
        the top level of config.json.
        """
        import json

        model_dir = tmp_path / "multimodal-model"
        model_dir.mkdir(exist_ok=True)
        config = {
            "model_type": "mistral3",
            "architectures": ["Mistral3ForConditionalGeneration"],
            "text_config": text_config,
            "vision_config": {
                "model_type": "pixtral",
                "num_hidden_layers": 24,
                "hidden_size": 1024,
            },
        }
        (model_dir / "config.json").write_text(json.dumps(config))
        return str(model_dir)

    def test_multimodal_text_config_kv_estimation(self, tmp_path):
        """Mistral3 multimodal model: architecture params in text_config.

        text_config: 34 layers, 8 KV heads, head_dim=128, 196608 ctx, auto (fp16)
        KV = 2 × 34 × 8 × 128 × 196608 × 2 = 27,262,976 B ≈ 26,000 MiB
        raw = 6490 + 26000 + 512 + 1024 = 34026
        needed = 34026 × 1.2 = 40831
        On 32 GB GPU (32768 MiB): util ≈ 40831/32768 → clamped to 0.95
        """
        text_config = {
            "num_hidden_layers": 34,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "hidden_size": 4096,
            "max_position_embeddings": 262144,
        }
        model_path = self._make_multimodal_model_dir(tmp_path, text_config)
        with patch("aria.helpers.memory.get_model_file_size", return_value=6490):
            result = calculate_gpu_memory_utilization(
                32768,
                model_path=model_path,
                context_size=196608,
                kv_cache_dtype="auto",
            )
        assert result >= 0.95

    def test_multimodal_text_config_fp8_lower_than_auto(self, tmp_path):
        """fp8 KV in text_config model should produce lower utilization."""
        text_config = {
            "num_hidden_layers": 34,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "hidden_size": 4096,
        }
        model_path = self._make_multimodal_model_dir(tmp_path, text_config)
        with patch("aria.helpers.memory.get_model_file_size", return_value=6490):
            result_fp8 = calculate_gpu_memory_utilization(
                32768,
                model_path=model_path,
                context_size=131072,
                kv_cache_dtype="fp8",
            )
            result_auto = calculate_gpu_memory_utilization(
                32768,
                model_path=model_path,
                context_size=131072,
                kv_cache_dtype="auto",
            )
        assert result_fp8 < result_auto

    def test_multimodal_text_config_estimates_correctly(self, tmp_path):
        """Verify exact KV estimate from text_config params.

        34 layers, 8 kv_heads, head_dim=128, 131072 ctx, fp8
        KV = 2 × 34 × 8 × 128 × 131072 × 1 = 9,113,600,000 B ≈ 8,691 MiB
        raw = 5000 + 8691 + 1536 + cudagraph(0.114×33400≈3807) + 1024 = 20,058
        needed = 20058 × 1.2 = 24,069
        On 33 GB GPU: util ≈ 24069/33400 ≈ 0.72
        """
        text_config = {
            "num_hidden_layers": 34,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "hidden_size": 4096,
        }
        model_path = self._make_multimodal_model_dir(tmp_path, text_config)
        with patch("aria.helpers.memory.get_model_file_size", return_value=5000):
            result = calculate_gpu_memory_utilization(
                33400,
                model_path=model_path,
                context_size=131072,
                kv_cache_dtype="fp8",
            )
        assert 0.66 <= result <= 0.78

    def test_multimodal_with_only_hidden_size_and_heads(self, tmp_path):
        """text_config with no head_dim (derived from hidden_size / num_heads)."""
        text_config = {
            "num_hidden_layers": 40,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "hidden_size": 4096,
            # head_dim = 4096 / 32 = 128
        }
        model_path = self._make_multimodal_model_dir(tmp_path, text_config)
        with patch("aria.helpers.memory.get_model_file_size", return_value=5000):
            result = calculate_gpu_memory_utilization(
                33400,
                model_path=model_path,
                context_size=131072,
                kv_cache_dtype="fp8",
            )
        # Same KV as qwen_9b_config: 2×40×8×128×131072×1 = 10240 MiB
        # raw = 5000 + 10240 + 1536 + cudagraph≈3807 + 1024 = 21607,
        # needed = 25928, util = 25928/33400 ≈ 0.78
        assert 0.72 <= result <= 0.84

    def test_top_level_params_take_precedence_over_text_config(self, tmp_path):
        """When both top-level and text_config have params, top-level wins."""
        import json

        model_dir = tmp_path / "both-levels-model"
        model_dir.mkdir(exist_ok=True)
        config = {
            "num_hidden_layers": 20,
            "num_key_value_heads": 4,
            "head_dim": 64,
            "text_config": {
                "num_hidden_layers": 40,
                "num_key_value_heads": 8,
                "head_dim": 128,
            },
        }
        (model_dir / "config.json").write_text(json.dumps(config))
        model_path = str(model_dir)

        with patch("aria.helpers.memory.get_model_file_size", return_value=5000):
            result = calculate_gpu_memory_utilization(
                33400,
                model_path=model_path,
                context_size=131072,
                kv_cache_dtype="fp8",
            )
        # Top-level: KV = 2×20×4×64×131072×1 = 2,684,354,560 B ≈ 2560 MiB
        # raw = 5000 + 2560 + 1536 + cudagraph≈3807 + 1024 = 13927,
        # needed = 16712, util = 16712/33400 ≈ 0.50
        assert result == 0.50

    def test_multimodal_empty_text_config_uses_fallback(self, tmp_path):
        """Empty text_config should trigger heuristic fallback."""
        import json

        model_dir = tmp_path / "empty-text-config-model"
        model_dir.mkdir(exist_ok=True)
        config = {
            "model_type": "some_model",
            "text_config": {},
        }
        (model_dir / "config.json").write_text(json.dumps(config))
        model_path = str(model_dir)

        with patch("aria.helpers.memory.get_model_file_size", return_value=5000):
            result = calculate_gpu_memory_utilization(
                33400,
                model_path=model_path,
                context_size=131072,
                kv_cache_dtype="fp8",
            )
        # Heuristic fallback: kv = 5000 × 4 × 0.5 = 10000
        # raw = 5000 + 10000 + 1536 + cudagraph≈3807 + 1024 = 21367 → util ≈ 0.77
        assert 0.70 <= result <= 0.83


class TestClampToFreeVram:
    """The clamp must bound by free VRAM, not by the MIN_UTILIZATION floor.

    With other CUDA processes holding most of the card, ``min_util ×
    total`` can exceed free VRAM — honoring the floor there would
    guarantee the OOM the clamp exists to prevent.
    """

    def test_utilization_within_free_vram_passes_through(self):
        from aria.helpers.vram_estimation import _clamp_to_free_vram

        # 0.50 × 24576 = 12288 ≤ (20000 - 256): unchanged.
        assert _clamp_to_free_vram(0.50, 24576, 20000, min_util=0.50) == 0.50

    def test_floor_below_safe_bound_clamps_to_safe(self):
        from aria.helpers.vram_estimation import _clamp_to_free_vram

        # free=2000 → safe=(2000-256)/24576≈0.07; the 0.50 floor would
        # reserve 12288 MiB that do not exist. The safe bound wins.
        assert _clamp_to_free_vram(0.90, 24576, 2000, min_util=0.50) == 0.07

    def test_floor_above_safe_bound_still_honored(self):
        from aria.helpers.vram_estimation import _clamp_to_free_vram

        # free=15000 minus the 256 margin over vLLM's usable total
        # (24576 − 385) → safe≈0.6097; rounded *down* to 0.60 so vLLM's
        # strict `util × usable_total <= free` check cannot fail.
        assert _clamp_to_free_vram(0.90, 24576, 15000, min_util=0.50) == 0.60

    def test_rounding_never_exceeds_the_safe_bound(self):
        from aria.helpers.vram_estimation import _clamp_to_free_vram

        # Regression (v0.6.5): 14459 MiB free on a 16380 MiB card with
        # vLLM's 15995 MiB usable total used to round 0.8879 up to 0.89;
        # vLLM then refused to start (needed 14236 MiB, free 14234 MiB).
        util = _clamp_to_free_vram(0.95, 16380, 14459, min_util=0.50)
        assert util == 0.88
        usable_total_mb = 16380 - 385
        assert util * usable_total_mb <= 14459 - 256

    def test_tiny_free_vram_clamps_to_zero_not_negative(self):
        from aria.helpers.vram_estimation import _clamp_to_free_vram

        # free=100 < margin=256 → safe is negative; must never return
        # a negative utilization.
        assert _clamp_to_free_vram(0.90, 24576, 100, min_util=0.50) == 0.0

    def test_zero_free_vram_passes_through(self):
        from aria.helpers.vram_estimation import _clamp_to_free_vram

        # No free-VRAM reading means "unknown", not "empty card" — the
        # original value is kept.
        assert _clamp_to_free_vram(0.90, 24576, 0, min_util=0.50) == 0.90

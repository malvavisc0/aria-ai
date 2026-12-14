# Model Memory Requirements

## Overview

When running LLM inference with vLLM, memory is primarily consumed by two components:

1. **Model weights** — Loaded into GPU VRAM for fast matrix operations
2. **KV cache** — Stored in GPU VRAM for attention computation during inference

Understanding these requirements is crucial for configuring context sizes and GPU memory utilization appropriately.

## Minimum Requirements

| Resource | Minimum | Recommended |
|----------|---------|-------------|
| GPU VRAM | 8 GB    | 12+ GB      |
| System RAM | 16 GB  | 32+ GB      |

These requirements are validated during preflight checks. Systems below minimums will receive warnings but can still run.

## Memory Allocation

### GPU VRAM (Model Weights)

The model weights are loaded into GPU VRAM by vLLM. The required VRAM depends on the model size and quantization method:

| Model Type | Quantization | Typical VRAM |
|------------|-------------|-------------|
| 8B model   | GPTQ-INT4   | ~5 GB       |
| 8B model   | AWQ-INT4    | ~5 GB       |
| 8B model   | FP16        | ~16 GB      |
| 13B model  | GPTQ-INT4   | ~8 GB       |
| 13B model  | FP16        | ~26 GB      |

### GPU VRAM (KV Cache)

vLLM allocates a portion of GPU VRAM for the KV cache, which stores key-value pairs for all tokens in the context window. The `ARIA_VLLM_GPU_MEMORY_UTILIZATION` setting controls how much VRAM vLLM uses total (model weights + KV cache).

By default, Aria auto-calculates the optimal GPU memory utilization at launch based on detected VRAM, model size, and a 10% headroom:

| GPU VRAM | Auto-calculated Utilization | Headroom |
|----------|---------------------------|----------|
| 8 GB     | ~0.83                     | ~1.4 GB  |
| 12 GB    | ~0.86                     | ~1.7 GB  |
| 24 GB    | ~0.87                     | ~3.1 GB  |

The exact utilization is calibrated at launch. vLLM 0.34 budgets against
the GPU's usable total after the CUDA context reserve, and its extensible-KV
finalizer withholds an activation/torch/committed-block reserve before
sizing blocks. Aria models both, rounds KV demand to the model's block size,
and passes an explicit `--kv-cache-memory` when one full-context request
needs it. If the floor still cannot fit, `max_model_len` is clamped and a
startup warning is emitted. These adjustments are automatic; an explicit
`ARIA_VLLM_GPU_MEMORY_UTILIZATION` remains the user override.

## Default Context Sizes

Aria uses per-model context sizes configured via environment variables:

| Model    | Env Variable              | Default  |
|----------|---------------------------|----------|
| Chat     | `CHAT_CONTEXT_SIZE`       | 65536    |
| Embed    | `EMBEDDINGS_CONTEXT_SIZE` | 8192     |

### Rationale

**Chat model (65536 tokens):**
- Balances conversation length with VRAM usage
- 64K context with a small quantized chat model fits on 8 GB VRAM
- The `docs/env` presets raise it per tier (up to 256K at 16–32 GB); Aria
  clamps `max_model_len` at launch when the GPU cannot hold it

**Embeddings model (8192 tokens):**
- Loaded in-process via FastEmbed ONNX int8 by default (not vLLM); set
  `ARIA_EMBEDDINGS_BACKEND=torch` for the HuggingFace/transformers rollback.
- 8K context is the memory flush budget, not the model's 512-token input
  window; only ~33 MB of int8 weights stay resident on CPU.

## vLLM Quantization

vLLM supports several quantization methods via `ARIA_VLLM_QUANT` (passed to
the engine as `--quantization`). The setting is **blank by default**: the
shipped presets use quantized checkpoints (e.g. W4A16-AutoRound, AWQ-4bit)
that embed their own quantization config and are auto-detected.

| Quantization | Method | Quality | VRAM (8B) | Best For |
|-------------|--------|---------|-----------|----------|
| *(blank)* | Checkpoint-embedded | Varies | ~5 GB | Shipped presets (auto-detected) |
| `gptq_marlin` | GPTQ INT4 | Excellent | ~5 GB | GPTQ checkpoints on ≤8 GB GPUs |
| `awq` | AWQ INT4 | Excellent | ~5 GB | AWQ checkpoints that need the flag |
| *(none)* | FP16 | Best | ~16 GB | Unquantized weights on 16+ GB VRAM |

Configure in `.env`:

```bash
ARIA_VLLM_QUANT =                # blank: quantized checkpoints embed their own config
# ARIA_VLLM_QUANT = gptq_marlin  # GPTQ checkpoints on ≤8 GB GPUs
# ARIA_VLLM_QUANT = awq          # AWQ checkpoints that need the flag
```

## KV Cache Data Type

vLLM supports FP8 KV cache, which halves the VRAM used by the KV cache at minimal quality cost. **FP8 is the default since 0.5.0** (it was `auto`/FP16 before):

```bash
ARIA_VLLM_KV_CACHE_DTYPE = fp8   # default — halves KV cache VRAM
# ARIA_VLLM_KV_CACHE_DTYPE = auto  # FP16 cache; use on hardware without fp8 support
```

Concrete saving: a 32K-context 8B INT4 model uses ~3 GB of KV cache at FP16 and ~1.5 GB at FP8 — the difference is what makes 8 GB cards comfortable.

## System RAM: Where It Goes, How to Reclaim 1–2 GB

VRAM gets the attention, but system RAM is what squeezes dev machines (running
the test suite next to the stack, small boxes, Docker). Measured footprints on
a dev machine (2026-12-02):

| Consumer | RAM | Notes |
|----------|-----|-------|
| `torch` + `transformers` import | ~230 MB RSS | Only on the torch rollback path; the default ONNX path does not import them. |
| Embeddings weights (33M, ONNX int8) | ~33 MB | Default in-process FastEmbed model. Torch rollback is ~130 MB. |
| Full test suite (pytest) | ~1.2 GB peak | Serial (`pytest-xdist` is deliberately off). |
| basedpyright | several GB | Run gates serially, not alongside test runs. |

**Quant-reduction playbook** (largest first):

1. **FP8 KV cache (default now)** — saves ~1.5 GB VRAM at 32K context. Nothing to do unless you overrode `ARIA_VLLM_KV_CACHE_DTYPE` before; delete the override to inherit `fp8`.
2. **Smaller chat quant** — a 14B 4-bit model carries ~8 GB of weights; a 9B 4-bit carries ~5 GB, and the 4B W4A16 distill shipped in `docs/env/.env.12gb.example` carries ~3 GB. Swapping saves 2–3 GB VRAM and the same again in transient host RAM during model load.
3. **Embeddings model** — defaults to `bge-small-en-v1.5` ONNX int8 (~33 MB); torch rollback is still available with `ARIA_EMBEDDINGS_BACKEND=torch`.
4. **Lower `CHAT_CONTEXT_SIZE`** — KV cache scales linearly; 32K → 16K halves it (~1.5 GB at fp8 for an 8B model) at the cost of conversation/memory budget.
5. **Don't stack processes** — the test suite, basedpyright, and the running stack are each fine alone; overlapping them is what drops a machine to a few GB available.

## KV Cache RAM Offloading

When GPU VRAM is insufficient for the full KV cache (especially with large
context sizes or small GPUs), vLLM can offload KV cache blocks to system RAM.

### When to Use

- Your model weights fit in VRAM but the KV cache does not
- You need large context windows (>32K) on 8-12 GB GPUs
- You have abundant system RAM (32+ GB recommended)

### Configuration

```bash
ARIA_VLLM_KV_OFFLOAD_MODE = auto   # off | auto | ram
# ARIA_VLLM_KV_OFFLOADING_SIZE_GB = 8   # Override auto-calculated size (GiB)
# ARIA_VLLM_KV_OFFLOADING_BACKEND = native  # native | lmcache
```

| Mode | Behavior |
|------|----------|
| `off` | Default. GPU-only. Preflight warns if KV cache may not fit in VRAM. |
| `auto` | Aria calculates KV cache size from model architecture, and if VRAM is insufficient, automatically enables RAM offload. Preflight fails if RAM is also insufficient. |
| `ram` | Force RAM offload. Uses `ARIA_VLLM_KV_OFFLOADING_SIZE_GB` if set, otherwise auto-calculates. For testing or permanently constrained GPUs. |

### Expected Impact

- **Latency:** 10-30% slower for long contexts (CPU-GPU transfer overhead)
- **Throughput:** Minimal impact for short conversations
- **System RAM usage:** Equal to KV cache size + 2 GB headroom

### How It Works

1. Aria estimates KV cache size from model architecture (`config.json`)
2. In `auto` mode, if VRAM cannot hold model weights + KV cache, offload is enabled automatically
3. Preflight validates that system RAM is sufficient before starting
4. If RAM is also insufficient, preflight fails with a clear error

## Checking Memory Requirements

Use preflight to check whether the configured models fit, or preview the
hardware-derived settings without writing them:

```bash
ax doctor preflight
aria config optimize --dry-run
```

These show:
- Model sizes (GPU VRAM requirement)
- Available hardware resources
- Whether models fit in available memory

## Adjusting Context Sizes

Override defaults in your `.env` file:

```bash
# Larger context for long conversations (requires more VRAM)
CHAT_CONTEXT_SIZE=49152

# Smaller context to save VRAM
CHAT_CONTEXT_SIZE=16384
```

## Adjusting GPU Memory Utilization

Override the auto-calculated GPU memory utilization:

```bash
# Manual override (e.g., 85% of VRAM)
ARIA_VLLM_GPU_MEMORY_UTILIZATION=0.85

# Leave unset for auto-calculation
# ARIA_VLLM_GPU_MEMORY_UTILIZATION =
```

## Preflight Validation

The preflight checks validate memory requirements before starting the server:
- Validates minimum 8 GB GPU VRAM
- Validates minimum 16 GB system RAM
- Warns if models exceed available VRAM
- Auto-calculates optimal GPU memory utilization

These are non-blocking warnings — the server can still start, but performance may be impacted.

## Tensor Parallelism

For multi-GPU setups, vLLM supports tensor parallelism:

```bash
ARIA_VLLM_TP_SIZE = 1    # Single GPU (default)
# ARIA_VLLM_TP_SIZE = 2  # Split across 2 GPUs
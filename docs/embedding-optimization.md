# Embedding Optimization Review

**Status:** R1, R3, R4, R5 implemented; R2 intentionally skipped (clean DBs); R6–R8 proposal
**Audited:** 2026-12-06
**Verified:** 2026-12-06 — all code references, config defaults, dependency sizes,
package versions, FastEmbed API surface, ONNX artifact names, granite/arctic/
harrier/Qwen3/EmbeddingGemma model specs, and the vLLM 0.28 prefix-caching
default were re-checked against the repo, the installed venv, Hugging Face, and
the vLLM v0.28.0 source. Corrections from the first draft are folded in below;
Appendix E is the verification log.
**Scope:** Embedding model, CPU runtime, vector retrieval quality, and model-migration safety.
**Current default:** `BAAI/bge-small-en-v1.5` (33M parameters, 384 dimensions, 512-token input, CPU FP32 via `sentence-transformers`/torch).

---

## Implementation status (2026-12-06)

- **R1 implemented.** FastEmbed ONNX int8 is the default embedding backend
  (`ARIA_EMBEDDINGS_BACKEND=onnx`) with torch as rollback; bge-small and the
  Granite profile have both been smoke-tested on the dev box.
- **R2 intentionally skipped.** Per product direction, no fingerprint or
  migration code was added; indexes are rebuilt from fresh databases.
- **R3 implemented.** Knowledge queries use `aget_query_embedding`, memory
  batches dedupe and skip already-stored nodes, embeddings warm up at
  startup, query vectors are cached, PDF merge uses a 2,000-character
  budget, and the code defaults now match the documented 8K/float32 values.
- **R4 implemented.** Granite's 384d/8K profile is documented and
  auto-registered in FastEmbed; its symmetric query mode ignores BGE's
  prefix.
- **R5 implemented.** SQLite FTS5 is indexed alongside Chroma and fused
  with dense results via RRF (`ARIA_KNOWLEDGE_HYBRID=true`).
- **R6–R8 remain proposals.** R9 is partially implemented: ONNX artifacts
  are cached/downloaded through `aria models download`, but Hub revision
  pinning remains.

---

## 1. Executive summary

The recent switch from `granite-embedding-english-r2` (149M, 768d) to
`bge-small-en-v1.5` (33M, 384d) was the right trade for a CPU-only,
in-process embedder. It cut model RAM and embedding time by roughly an
order of magnitude while keeping English retrieval quality essentially
flat.

The next improvements, in priority order:

1. **Run the current model through ONNX int8 via FastEmbed.** This is the
   lowest-risk, highest-value change. It keeps the same model and vector
   space, but measured **3.0x lower query latency**, **2.7x lower peak
   RSS**, and removes torch, transformers, and sentence-transformers from
   Aria's core install (~850 MB). Disk reduction depends on which ONNX
   artifact is shipped (see §7.1 — the FastEmbed built-in bge artifact is
   66.5 MB, not 33 MB).
2. **Add an embedding-space fingerprint and a reindex path.** The code
   currently has no guard against changing embedding models with the same
   output dimensions. `bge-small` and `granite-small` are both 384d, so a
   future swap would silently mix incompatible vectors instead of failing.
3. **Fix the retrieval-correctness bugs found in this audit:** knowledge
   queries never receive the configured query instruction
   (`knowledge_hub.py:303` uses the text-embedding path), duplicate
   messages inside one memory flush raise `DuplicateIDError` from Chroma,
   and code/env defaults disagree on `EMBEDDINGS_CONTEXT_SIZE` and
   `ARIA_EMBEDDINGS_DTYPE`.
4. **Evaluate `granite-embedding-small-english-r2` as the balanced
   default.** Same 384 dimensions and size class as bge-small, but 8K
   context, better long-document/table retrieval, and a higher MTEB
   average. On this CPU it is slower than bge-small in FP32; ONNX int8
   offsets most of that. Keep bge-small for Raspberry Pi/low-power boards.
5. **Add hybrid BM25 + dense retrieval.** The largest retrieval-quality
   gain left is not a bigger embedding model. Hybrid fusion plus optional
   reranking is where the measurable gains are, particularly for exact
   terms, code, filenames, and error codes.
6. **Do the operational cleanup:** skip duplicate embedding work, warm up
   the embedder, fix the PDF chunk-size mismatch, correct stale "18 s"
   comments, pin model revisions, and fix the vLLM prefix-caching flag
   (note: vLLM 0.28 already enables prefix caching by default — the flag
   currently cannot turn it *off*; see R6).

### Recommendation summary

| ID | Priority | Change | Expected impact | Effort |
|----|----------|--------|-----------------|--------|
| R1 | P0 | ONNX int8 backend via FastEmbed | 3.0x faster queries, 2.7x less RSS, ~850 MB smaller install | 2-4 d |
| R2 | P0 | Embedding-space fingerprint + reindex guard | Prevents silent mixed-vector retrieval | 1-2 d |
| R3 | P0 | Correctness + dedupe + defaults/docs/PDF fixes | Fixes query-prefix and in-batch-dup bugs, less wasted CPU, better PDF chunks | 1-2 d |
| R4 | P1 | `granite-small` profile, ONNX int8 | Better long-doc/table quality at similar interactive latency | 0.5-1 d + eval |
| R5 | P1 | Hybrid BM25 + dense (RRF) | +4% NDCG@10 on MTEB; larger gains on exact-term corpora | 3-5 d |
| R6 | P2 | Fix vLLM prefix-caching flag semantics | Correct disable path + consistent block-size handling | 0.5 d |
| R7 | P2 | Optional reranker | +8-15% precision on top of hybrid | 1-2 d |
| R8 | P2 | Quality/multilingual profiles | Opt-in accuracy tier for 16 GB+/GPU systems | 2-4 d |
| R9 | P1 | ONNX download path + revision pinning | Reproducible models and working `aria models download` for ONNX | 1 d |

The estimates are rough engineering days, not commitments. R9 is P1 (not P2
as in the first draft): the current download path cannot fetch ONNX files,
and R1 needs a defined model-location/download story. FastEmbed can download
artifacts through its own cache (`FASTEMBED_CACHE_PATH`), so R1 is not hard-
blocked, but then `load_embeddings_sync`'s "model must live under
`~/.aria/models`" rule and the preflight checks need to cover the new path.

---

## 2. Current state

### 2.1 Runtime pipeline

```
Chat turn
  ├─ Memory retrieval (short query embedding, every turn)
  ├─ Background memory flush (embeds overflowed user/assistant turns)
  └─ Optional knowledge grounding (`knowledge` command)
        └─ Query embedding + Chroma top-k

Knowledge hub indexing (startup/background)
  └─ Convert -> chunk -> embed batch -> Chroma
```

All embedding work currently runs **in-process on the CPU**:

- `src/aria/llm/_factory.py:229` constructs a LlamaIndex
  `HuggingFaceEmbedding` with `device="cpu"`, `trust_remote_code=True`,
  and a query instruction from `ARIA_EMBEDDINGS_QUERY_INSTRUCTION`.
  Normalization is **not** passed explicitly; it relies on the library
  default `normalize=True` (`llama-index-embeddings-huggingface` 0.9.0,
  `base.py:131`). Any replacement backend must normalize or Chroma L2
  ranking changes meaning.
- The `transformers`/`torch` import is deferred until the model is loaded,
  so CLI/help/test processes skip the ~230 MB import cost.
- The model is loaded concurrently with vLLM startup
  (`src/aria/core/lifecycle.py:461-485`).
- Embeddings are stored in ChromaDB 1.5.9. No collection sets
  `hnsw:space`, so the distance is L2; because embeddings are normalized,
  L2 ranking is equivalent to cosine ranking.

### 2.2 Configuration

| Variable | Code default | Notes |
|----------|--------------|-------|
| `EMBEDDINGS_MODEL` | required | Display name, e.g. `bge-small-en-v1.5` (`config/models.py:121`) |
| `EMBED_MODEL_PATH` | empty (optional) | HF repo or local path; resolved under `~/.aria/models/` (`config/models.py:178`). Startup falls back to `EMBEDDINGS_MODEL` and requires the model to exist locally (`core/startup.py:27-41`) |
| `EMBEDDINGS_CONTEXT_SIZE` | **`2048`** (`config/models.py:123`) | **Memory flush budget** (`token_flush_size`), not the model input limit. `src/aria/.env.example` sets `8192`; `docs/env/.env.12gb.example` sets `4096`; `docs/deploy-raspberry-pi.md` sets `512` |
| `ARIA_EMBEDDINGS_QUERY_INSTRUCTION` | empty (`_factory.py:213`) | `src/aria/.env.example` sets BGE's prefix. Prepended to **query** embeddings only |
| `ARIA_EMBEDDINGS_DTYPE` | `auto` (`_factory.py:216`) | `src/aria/.env.example` sets `float32`. Strongly recommended `float32` on CPU for Granite (see §4.4) |
| `ARIA_KNOWLEDGE_CHUNK_SIZE` | `512` | SentenceSplitter token budget (`config/services.py:213`) |
| `ARIA_KNOWLEDGE_CHUNK_OVERLAP` | `64` | |
| `ARIA_KNOWLEDGE_TOP_K` | `4` | Final knowledge chunks injected |
| `CHAT_HISTORY_TOKEN_RATIO` | `0.50` | Fraction of chat context kept as recent history |
| `ARIA_VLLM_PREFIX_CACHING` | off-string | Only *adds* `--enable-prefix-caching` when true; see R6 |

### 2.3 Code map

| Concern | Location |
|---------|----------|
| Model factory, dtype, query instruction | `src/aria/llm/_factory.py:172-235` |
| Embedding config | `src/aria/config/models.py:118-180` |
| Load in-process on CPU | `src/aria/core/startup.py:27-41` |
| Concurrent load with vLLM | `src/aria/core/lifecycle.py:461-485` |
| Background memory flush | `src/aria/llm/memory.py:72-142`, `145-305` |
| Memory node content hashing | `src/aria/llm/memory.py:59-69` |
| Knowledge chunk/embed/query | `src/aria/server/knowledge_hub.py:141-213`, `292-318` |
| Knowledge chunk merging | `src/aria/server/knowledge_hub.py:345-365` |
| Knowledge config | `src/aria/config/services.py:204-216` |
| Chroma init/cleanup | `src/aria/core/startup.py:44-105` |
| Model download | `src/aria/cli/models.py:175-189`; `src/aria/server/lifecycle.py:165-204` |
| vLLM prefix caching flag | `src/aria/config/services.py:118-120`; `src/aria/server/vllm_command.py:172,182-184` |
| Knowledge reindex (tool, not CLI) | `src/aria/tools/knowledge/functions.py:69`; `src/aria/tools/ax/dispatcher.py:61,177` |
| Preflight CLI | `src/aria/cli/check.py:146` (`aria check preflight`) |

### 2.4 Dependency and memory footprint

Measured in `.venv` (2026-12-06):

| Component | Size |
|-----------|------|
| `torch` (CPU wheel) | 776 MB |
| `transformers` | 67 MB |
| `sentence-transformers` | 5.8 MB |
| `onnxruntime` (already installed) | 74 MB |
| bge-small fp32 model file | 128 MB |
| bge-small int8 ONNX model file | 33 MB (provenance to confirm — see §7.1) |

Measured import RSS:

- `import torch` adds ~229 MB RSS.
- A bge-small FP32 encoding process peaked at ~655 MB in the production
  configuration (32 torch threads, batch 10).

Torch is only imported by the embeddings factory in non-test code
(`src/aria/llm/_factory.py:219`). Nothing else in Aria's own process needs
it; vLLM and Docling already live in isolated venvs (`~/.aria/venvs/vllm`,
`~/.aria/venvs/docling`, per `pyproject.toml`). That makes torch a
candidate for removal once an ONNX path exists.

Installed versions matching the benchmark environment:
`sentence-transformers 6.3.0`, `onnxruntime 1.32.0`, `torch 2.15.0+cpu`,
`chromadb 1.5.9`, `llama-index-embeddings-huggingface 0.9.0`.
`fastembed` is **not** currently installed (fastembed 0.9.1 and
`llama-index-embeddings-fastembed` 0.8.0 exist on PyPI).

### 2.5 Constraints and invariants

1. **CPU-only torch is intentional** (`pyproject.toml`, `[tool.uv]`
   pytorch-cpu index). Embeddings must not assume a GPU.
2. **vLLM owns the GPU.** Aria's venv cannot load CUDA torch without
   changing the dependency model. Keep embedding inference on CPU unless
   adding an explicit remote/embedding-server path.
3. **Normalized embeddings.** Any replacement backend must normalize, or
   Chroma L2 ranking changes.
4. **Same-model compatibility.** Quantizing the same model (fp32 -> int8)
   preserves the vector space closely enough for retrieval; changing the
   model does not, even at the same dimensionality.
5. **Background work must stay background.** Memory flushes and knowledge
   indexing must not block the turn.
6. **Chroma is disposable state.** Startup deletes and recreates the whole
   Chroma dir on corruption (`core/startup.py:58-68`) and the orphan
   cleanup deletes unknown collections (`core/startup.py:80-100`).
   Anything that must survive (fingerprints, index state) belongs in
   SQLite, not in an unregistered Chroma collection.

### 2.6 Issues found

| # | Issue | Evidence | Impact |
|---|-------|----------|--------|
| I1 | No embedding-space fingerprint | `startup.py` creates collections without model metadata; no dimension/model check | A same-dim model swap silently mixes incompatible vectors |
| I2 | Knowledge queries skip the query instruction | `knowledge_hub.py:303` calls `aget_text_embedding(q)`; the query path is `aget_query_embedding`. Memory retrieval uses the query path (`llama_index.core.memory.memory_blocks.vector:144`) | With BGE's prefix configured, knowledge retrieval runs in the wrong mode while memory retrieval does not — inconsistent, degraded knowledge ranking |
| I3 | In-batch duplicate node IDs raise | `memory.py:117-122` builds nodes keyed by content hash but never dedupes within a batch; chromadb 1.5.9 raises `DuplicateIDError` for in-batch duplicate IDs (verified empirically) while silently ignoring re-adds of existing IDs | Two identical messages in one flush crash the background embed task |
| I4 | Duplicate embedding compute | `memory.py:117-122` embeds all nodes before Chroma ignores duplicate IDs on re-add | Re-flush/resume re-embeds already-stored turns |
| I5 | `ARIA_EMBEDDINGS_DTYPE` code default is `auto` | `_factory.py:216` vs `src/aria/.env.example` `float32` | Granite loads bf16 on CPU and is several times slower for bulk encoding (§4.4) |
| I6 | `EMBEDDINGS_CONTEXT_SIZE` code default (2048) disagrees with `.env.example` (8192) and docs ("default 8K", `docs/memory-requirements.md:66`) | `config/models.py:123` | Upgraders without the env var get 4x smaller flushes than documented |
| I7 | PDF chunk merge uses characters, not tokens | `knowledge_hub.py:185` passes `chunk_size` (512) to `_merge_small`, which treats it as characters (`:345-365`) | PDF chunks are ~4x smaller than text/office chunks; more embeddings, less context |
| I8 | Stale "~18 s/batch" comments | `core/startup.py:121`; `llm/memory.py:5-7` and `:54`; `docs/token-budget-guide.md:93,118` | Misleading after the bge-small switch |
| I9 | ONNX files excluded from downloads | `cli/models.py:180`; `server/lifecycle.py:194` (`ignore_patterns=["onnx/*", ...]`) | An ONNX backend cannot use the normal download path |
| I10 | No model revision pinning | both `snapshot_download` calls omit `revision` | A Hub update can silently change vectors |
| I11 | Prefix-caching flag cannot disable caching | `services.py:118-120` only *adds* `--enable-prefix-caching` when true (`vllm_command.py:172`); vLLM 0.28 defaults `enable_prefix_caching=True` (verified in `vllm/config/cache.py` v0.28.0) | Users cannot turn APC off; the "off" default is illusory; the `--max-num-batched-tokens 4096` guard (`vllm_command.py:182-184`) only runs when the env flag is set even though APC is already on |
| I12 | Chroma default L2 space | `knowledge_hub.py:307`; `_factory.py:146` | Correct while embeddings are normalized; fragile otherwise |
| I13 | No `aria knowledge reindex` CLI | `cli/knowledge.py` exposes only `status`; reindex exists only as the in-chat `ax knowledge reindex` tool | Migration instructions cannot tell a user to run a recovery command from the shell |
| I14 | Fingerprint-in-Chroma would be self-destructing | `cleanup_orphaned_collections` (`startup.py:80-100`) deletes every collection except conversation IDs and `aria_knowledge`; corruption recovery wipes the whole Chroma dir | A fingerprint stored in a Chroma collection can be deleted or wiped exactly when it is needed |

---

## 3. Evaluation method

### 3.1 Web research

Tavily searches were run on 2026-12-06 for:

- Current small/CPU-friendly embedding models and MTEB rankings.
- Granite Embedding R2 small model details and speed claims.
- ONNX int8, FastEmbed, and Sentence Transformers efficiency data.
- FastEmbed custom model support.
- Hybrid BM25 + dense retrieval and reranking benchmarks.
- EmbeddingGemma 2, Qwen3-Embedding, and multilingual small models.

Key sources are listed in Appendix C. Vendor benchmark claims are labeled
as such; independent/reported MTEB numbers are labeled separately. The
2026-12-06 verification pass re-checked model cards and the FastEmbed/vLLM
sources directly (Appendix E).

### 3.2 Local benchmark

Hardware:

- AMD Ryzen Threadripper PRO 5975WX, 32 cores / 64 threads (Zen 3, AVX2,
  no AVX-512).
- 62 GiB RAM.
- NVIDIA RTX 2000 Ada, 16 GB (not used for these embeddings).
- Linux, Python 3.12, `sentence-transformers` 6.3.0, `onnxruntime` 1.32.0,
  torch 2.15.0+cpu.

Method:

- Synthetic text chunks of ~250-300 tokens, 32 documents per batch.
- Query: `"How do I rotate an API key without downtime?"`
- BGE queries use
  `"Represent this sentence for searching relevant passages: "`; Granite
  queries use no prefix.
- Throughput is 128 documents; query latency is the p50 of 30 calls after
  warmup.
- Peak RSS is `ru_maxrss`, so it includes Python, runtime, and batch
  tensors — not just weights. **Each configuration must be measured in a
  fresh process**; `ru_maxrss` is a process-lifetime high-water mark and
  is meaningless when several configurations share one process. See
  Appendix B for the three suspicious identical 1,411 MB rows.
- ONNX results use `CPUExecutionProvider`, 8 intra-op threads, 1 inter-op
  thread, and the CPU memory arena disabled unless noted.
- Int8 quality is a sanity check against FP32 embeddings on 8 documents
  (cosine and top-1 agreement), not a substitute for Aria's own eval.

### 3.3 Caveats

- A 32-core desktop is not representative of an 8-core laptop or a
  Raspberry Pi. ONNX gains are typically larger on low-core machines, and
  Granite's CPU cost is more painful there.
- The synthetic corpus is repeated prose. Real knowledge hubs contain
  PDFs, tables, code, and exact identifiers; results will differ.
- MTEB scores are not Aria's data. The model choice should be confirmed
  with a small labeled retrieval set built from Aria's own documents and
  chats.

---

## 4. Benchmark results

### 4.1 Headline comparison

Production baseline: torch defaults (32 threads), LlamaIndex default batch
size 10. Proposed: ONNX int8, 8 threads, batch 10, arena off.

| Setup | Query p50 | Ingest | Peak RSS | Model file |
|-------|----------:|-------:|---------:|-----------:|
| bge-small FP32, torch (current) | 8.5 ms | 87 docs/s | 655 MB | 128 MB |
| bge-small int8, ONNX | **2.8 ms** | 74 docs/s | **242 MB** | 33 MB* |
| granite-small FP32, torch | 10.4 ms | 51 docs/s | 910 MB | 91 MB |
| granite-small int8, ONNX | 4.4 ms | 40 docs/s | 552 MB | 47 MB |

\* The 33 MB figure needs artifact provenance (§7.1). FastEmbed's built-in
`BAAI/bge-small-en-v1.5` fetches `Qdrant/bge-small-en-v1.5-onnx-Q` →
`model_optimized.onnx` (66.5 MB). If that is the shipped artifact, the
disk win is ~1.9x, not 3.9x.

Relative to the current production path:

| Change | Query | Ingest | Peak RSS | Disk |
|--------|------:|-------:|---------:|-----:|
| bge FP32 -> bge int8 | **3.0x faster** | 15% slower | **2.7x lower** | 1.9-3.9x smaller (artifact-dependent) |
| bge FP32 -> granite int8 | **1.9x faster** | 54% slower | 1.2x lower | 2.7x smaller |

Granite int8 is slower than bge for bulk ingest, but:
- Interactive query latency is still ~4.4 ms.
- Knowledge indexing is a background task.
- Chat-memory flushes are small and already backgrounded.
- Granite brings 8K context and better long/structured-doc retrieval.

### 4.2 ONNX thread and arena tuning matter

Using ORT defaults on a many-core machine is a trap:

| ORT configuration (bge-small int8) | Query p50 | Ingest | Peak RSS |
|-------------------------------------|----------:|-------:|---------:|
| 32 threads, arena on, batch 32 | 6.7 ms | 79 docs/s | 1,411 MB |
| 8 threads, arena off, batch 32 | 2.7 ms | 67 docs/s | 368 MB |
| 8 threads, arena off, batch 10 | **2.8 ms** | **74 docs/s** | **242 MB** |

Recommended defaults for Aria:

- `threads = min(8, os.cpu_count())`.
- Batch size 10 (matches LlamaIndex's current `embed_batch_size`; fastembed
  would otherwise default to 256 — pass `batch_size` explicitly).
- Disable the CPU memory arena: FastEmbed exposes
  `enable_cpu_mem_arena=False` as a constructor kwarg. Also consider
  `max_batch_tokens` (FastEmbed default 2048) to bound memory on long docs.

### 4.3 Quantization quality

Int8 ONNX vs FP32 torch, same model, 8 documents:

| Model | Mean cosine | Min cosine | Same top-1 |
|-------|------------:|-----------:|------------|
| bge-small-en-v1.5 | 0.9979 | 0.9979 | 8/8 |
| granite-small-english-r2 | 0.9914 | 0.9914 | 8/8 |

This matches published FastEmbed/ONNX observations (~0.99 cosine). It is
safe for memory and knowledge retrieval, but a small labeled eval should
still gate the change.

### 4.4 The bf16 trap

The Granite model is published in bfloat16. On this Zen 3 CPU (no native
bf16), loading it without a dtype override produced:

- 16.1 docs/s at 32 threads / batch 32.
- 204 ms for a ~1024-token document.

Forcing `dtype=torch.float32` raised throughput to 56.3 docs/s and cut
the long-document time to 80.3 ms at the same settings.

Implication: make `float32` the **code default** when `device="cpu"`.
Relying on `.env.example` is insufficient for users upgrading an existing
`~/.aria/.env`. (bf16 does not error — it is just several times slower on
CPUs without native bf16 support.)

### 4.5 Interpretation

- **ONNX int8 is the best first move.** It improves the metric users feel
  (query latency), cuts RAM and disk, and does not require changing the
  model or reindexing everything.
- **Granite-small is the best "quality per MB" model** if paired with
  ONNX. It is not a drop-in free win in FP32 on CPU.
- **Vendor GPU speedups do not transfer to CPU.** IBM reports 199 docs/s
  for Granite-small vs 138 for bge-small on an H100 (512-token sliding
  window). On this CPU, Granite-small was slower in FP32. Benchmark the
  target hardware.
- **Don't raise the batch size blindly.** Batch 32 increased memory and
  reduced throughput in this test; batch 10 was the sweet spot.
- **Same dimensions do not mean compatible vectors.** Model changes need
  a reindex; quantized versions of the same model do not.

---

## 5. Model landscape (2026)

### 5.1 Shortlist

Score provenance matters — the table mixes MTEB(eng, v2) retrieval,
multilingual retrieval, and (where noted) vendor comparison tables.
Different tables/versions are not directly comparable. "Card" = verified
against the model card on 2026-12-06; "reported" = could not be
independently confirmed in this pass and should be re-checked before
decisions.

| Model | Params | Dims | Context | English retrieval | Multilingual retrieval | License | Notes |
|-------|-------:|-----:|--------:|------------------:|-----------------------:|---------|-------|
| `BAAI/bge-small-en-v1.5` | 33.4M | 384 | 512 | 53.9 (card: IBM table) | 36.26 (reported) | MIT | Current default; smallest/fastest |
| `ibm-granite/granite-embedding-small-english-r2` | 47.7M | 384 | 8,192 | 53.9 (card) | — | Apache 2.0 | Best same-dim quality upgrade; CLS pooling |
| `ibm-granite/granite-embedding-english-r2` | 149M | 768 | 8,192 | 56.4 (card) | — | Apache 2.0 | Previous model; reindex required |
| `Snowflake/snowflake-arctic-embed-m-v2.0` | 305M (113M non-emb) | 768 | 8,192 | 55.4 BEIR / 58.41 MTEB-eng (reported) | 55.2 MIRACL (card) | Apache 2.0 | Best under 350M; ~4x non-emb CPU cost; query prefix `query: ` |
| `Qwen/Qwen3-Embedding-0.6B` | 0.6B | 1,024 (MRL) | 32K | 61.83 (reported) | 64.65 (reported) | Apache 2.0 | Strongest small quality; GPU-friendly |
| `google/embeddinggemma-300m` | 303M | 768 (MRL to 128) | 2,048 | 55.69 (reported) | 62.49 (reported) | Gemma terms | Multilingual/on-device |
| `google/embeddinggemma-2` | 270M text (740M full) | 768 (MRL to 128) | 8,192 | 68.46 MTEB-eng mean (card; not retrieval-only) | 61.36 MTEB-multi mean (card) | Apache 2.0 | Multimodal/code; retrieval-only scores not on card — do not treat as an English-text-retrieval upgrade without an eval |
| `ibm-granite/granite-embedding-97m-multilingual-r2` | 97M | 384 | 32K | — | 60.32 (reported) | Apache 2.0 | Multilingual drop-in |
| `microsoft/harrier-oss-v1-270m` | 270M | 640 | 32,768 | not reported (card) | 66.5 MTEB-v2 mean (card) | MIT | Decoder-only, **last-token pooling**, **requires query instructions** |
| `sentence-transformers/all-MiniLM-L6-v2` | 22.7M | 384 | 256 wp | 42.92 (reported) | 32.51 (reported) | Apache 2.0 | Smaller but ~11 points worse |

### 5.2 Notes

**bge-small-en-v1.5 (current).** Good default. English-only, 512-token
limit, 384d, MIT. The tokenizer mismatch with Aria's 512-tiktoken chunks
means some knowledge chunks are silently truncated. Long chat turns are
also truncated at 512 wordpieces.

**granite-embedding-small-english-r2.** Same 384d, 47.7M parameters,
8K context, Apache 2.0, ModernBERT, CLS pooling, BF16 weights. Vendor
numbers vs bge-small (IBM model card, verified):

| Metric | bge-small | granite-small |
|--------|----------:|--------------:|
| MTEB-v2 average | 45.22 | **55.6** |
| MTEB-v2 retrieval (10) | 53.9 | 53.9 |
| CoIR (10) | 45.8 | **53.4** |
| MLDR (En) | 31.4 | **40.1** |
| LongEmbed (6) | 32.1 | **61.9** |
| Table IR (5) | 69.91 | **75.51** |
| MTRAG (4) | 38.2 | **48.9** |
| Encoding speed (H100, 512-token window, docs/s) | 138 | **199** |

The retrieval NDCG is a tie on MTEB English v2, but long documents,
long-context retrieval, code, tables, and multi-turn retrieval are
meaningfully better. That matches Aria's workload (PDFs, office docs,
long chat turns) more than a generic short-passage benchmark.

**granite-embedding-english-r2 (previous).** 149M, 768d, 8K, 56.4
English retrieval (card). Reverting would improve quality but reintroduce
the RAM/latency cost the bge switch intentionally removed. Not recommended
unless a quality regression is proven.

**snowflake-arctic-embed-m-v2.0.** 305M total but only 113M non-embedding
parameters, 768d, 8K (RoPE on GTE-multilingual-base), Apache 2.0. The
model card reports BEIR(15) 55.4 and MIRACL(4) 55.2; MTEB(eng,v2) figures
around 58 are leaderboard numbers. Requires the `query: ` prefix on
queries only. On CPU, expect roughly 4x the per-token compute of a 47M
model; it is an opt-in quality tier, not a default for 4-8 GB boards.

**Qwen3-Embedding-0.6B.** 0.6B, 1024d (MRL down to 32), 32K context,
~61.8 English / 64.65 multilingual (tech report). Strongest small model in
the current landscape, but in-process CPU inference is ~12x the compute of
bge-small and ~2.4 GB FP32. Best used through a GPU/vLLM embedding
endpoint for users who already have headroom, or as an optional "quality"
profile.

**EmbeddingGemma-300m.** 303M, 768d (MRL to 128), 2K context, ~55.7
English / 62.5 multilingual (reported), Gemma terms. A reasonable
multilingual on-device option, but larger and shorter-context than
Granite-small and not clearly better for English.

**EmbeddingGemma 2.** 270M text backbone (130M transformer + 140M
embedder) inside a 740M multimodal model, 768d, 8K, Apache 2.0, plus
optional vision/audio encoders. Model-card headline scores are MTEB(eng,
v2) **mean over all tasks** 68.46 and MTEB(multilingual, v2) mean 61.36 at
768d; retrieval-only English scores are not on the card. It is excellent
for code and multimodal retrieval. Do not adopt or reject it for English
text retrieval on the basis of mean-over-task numbers; if it matters, run
the Aria retrieval eval. Note its task instruction prefixes (`task: … |
query: …`) and mean pooling.

**granite-embedding-97m-multilingual-r2.** 97M, 384d, 32K context,
60.32 multilingual (reported), Apache 2.0. The clean multilingual upgrade
path if Aria adds non-English users: same dimensions as bge-small, 2x
parameters, much longer context.

**harrier-oss-v1-270m.** 270M, 640d, 32,768-token context, 66.5 MTEB v2
mean (card), MIT, 94 languages. Decoder-only with **last-token pooling**
and **mandatory query instructions** (`Instruct: …\nQuery: …`) — FastEmbed
registration would need `PoolingType.LAST_TOKEN` and per-call query
prefixes. Strong multilingual option when RAM/CPU allows. English
retrieval was not reported on the card; evaluate before adopting.

### 5.3 Recommended tiers

| Tier | Model | Runtime | When |
|------|-------|---------|------|
| Low-power / Pi | bge-small-en-v1.5 | ONNX int8, 4 threads | 4-8 GB boards; fastest ingest per watt |
| Balanced default | granite-small-english-r2 | ONNX int8, 8 threads | 16 GB+ desktops; better long docs/tables |
| Quality (English) | snowflake-arctic-embed-m-v2.0 | ONNX int8 or torch | 32 GB desktop or users who accept slower ingest |
| Quality (GPU) | Qwen3-Embedding-0.6B | vLLM/GPU endpoint | 16 GB+ GPU with VRAM headroom |
| Multilingual | granite-97m-multilingual-r2 | ONNX int8 | Non-English knowledge bases |
| Multilingual quality | harrier-oss-v1-270m | ONNX int8/GPU | Multilingual + accuracy priority; last-token pooling + query instructions required |

Do not make a tier the default without an Aria-specific retrieval eval.
The safest change is to expose profiles and let `aria init` recommend one
based on hardware and language. Every model with an asymmetric query
prefix (BGE, arctic, harrier, Qwen3-instruct) must set
`ARIA_EMBEDDINGS_QUERY_INSTRUCTION` for that model — profile presets must
carry the prefix, not just the model name.

---

## 6. Recommendations

### R1 (P0) — Add an ONNX int8 embedding backend via FastEmbed

**What.** Add `ARIA_EMBEDDINGS_BACKEND=torch|onnx`. Keep torch as the
default for one release; make ONNX the recommended path after validation.
Use FastEmbed (ONNX Runtime) rather than `sentence-transformers`' ONNX
backend, because the latter still pulls in torch (sentence-transformers
depends on it) and requires `optimum[onnxruntime]`.

**Why.** Measured on this machine:

- bge-small int8: query 8.5 -> 2.8 ms (3.0x), peak RSS 655 -> 242 MB
  (2.7x), model files smaller (artifact-dependent, §7.1).
- Install reduction: torch + transformers + sentence-transformers
  (~850 MB) leave the core install.
- Import RSS reduction: ~230 MB per process that would otherwise import
  torch.
- Cold start: published FastEmbed benchmarks show ~7x faster initialization
  than Sentence Transformers (blog claim — re-measure locally).
- Quality: cosine 0.9979 vs FP32; same top-1 on the sanity set.

**Implementation sketch.**

1. Add `fastembed` (and optionally `llama-index-embeddings-fastembed`) as
   a dependency. Keep `llama-index-embeddings-huggingface` for the torch
   fallback until ONNX is proven.
2. Implement a small `FastEmbedEmbedding(BaseEmbedding)` adapter, or use
   the LlamaIndex integration plus a wrapper. Implement:
   - `_get_text_embedding`
   - `_get_query_embedding` (prepend the BGE prefix for bge; none for
     Granite). **Centralize prefix handling in the adapter** — FastEmbed's
     `query_embed()` does not add prefixes (verified in
     `fastembed/text/text_embedding_base.py`).
   - `_aget_text_embedding_batch` using FastEmbed's batch API in a worker
     thread, so knowledge indexing does not degenerate into per-item
     calls.
3. For Granite, register the ONNX model (API verified against fastembed
   0.9.1 — signature matches):

```python
from fastembed import TextEmbedding
from fastembed.common.model_description import ModelSource, PoolingType

TextEmbedding.add_custom_model(
    model="ibm-granite/granite-embedding-small-english-r2",
    pooling=PoolingType.CLS,
    normalization=True,
    sources=ModelSource(hf="jrc2139/granite-embedding-small-english-r2-ONNX"),
    dim=384,
    model_file="onnx/model_quint8_avx2.onnx",  # arch-specific; see below
    description="Granite embedding small English r2 (int8 ONNX)",
    license="apache-2.0",
    size_in_gb=0.05,
)
```

   Choose the artifact by CPU (file names verified in the jrc2139 repo):
   - x86 with AVX-512 VNNI: `onnx/model_qint8_avx512_vnni.onnx` (48.4 MB)
   - x86 AVX2: `onnx/model_quint8_avx2.onnx` (48.5 MB)
   - ARM64: `onnx/model_qint8_arm64.onnx` (48.4 MB)
   - Generic fallback: `onnx/model_qint4.onnx` (95.8 MB) or the
     onnx-community `model_quantized.onnx` (portable, larger).

   Note: `add_custom_model` raises if the model name is already
   registered; pick a stable registry name and register once per process.
4. Expose:
   - `ARIA_EMBEDDINGS_THREADS` (default `min(8, cpu_count)`)
   - `ARIA_EMBEDDINGS_BATCH_SIZE` (default 10)
   - `ARIA_EMBEDDINGS_ONNX_FILE` (optional override)
5. FastEmbed always normalizes outputs (`OnnxTextEmbedding`
   `_post_process_onnx_output` calls `normalize()`). Verify and keep
   Chroma's L2 ranking unchanged. Construct with
   `enable_cpu_mem_arena=False`, `threads=…`, and an explicit
   `batch_size` on `embed()`.
6. Decide the model-location policy (this is the R9 interface):
   - Either download artifacts into `~/.aria/models/…` via `aria models
     download` (requires stopping the `onnx/*` exclusion — R9), or
   - let FastEmbed manage its cache (`FASTEMBED_CACHE_PATH`) and relax
     `load_embeddings_sync`'s local-dir requirement for the ONNX backend.
   Do not leave both paths half-working.
7. Validate against the torch implementation:
   - Mean cosine > 0.99 on a sample of real chunks.
   - Top-k overlap on a labeled query set.
   - No regression in the knowledge/memory tests.

**Acceptance criteria.**

- Query p50 <= 5 ms on the dev box; <= 15 ms on an 8-core laptop.
- Ingest >= 70 docs/s for bge, >= 35 docs/s for Granite on the dev box.
- Peak RSS <= 300 MB for bge, <= 600 MB for Granite.
- All existing tests pass; retrieval hit rate within 1 point of the
  torch baseline.
- `ARIA_EMBEDDINGS_BACKEND=torch` remains a one-env rollback.

**Risks and mitigations.**

- ONNX artifact unavailable or wrong architecture: ship a portable
  fallback and log the selected file.
- FastEmbed's tokenizer/pooling differs: verify with a golden-vector test.
- ONNX memory spikes: set threads/arena limits; measure with the same
  harness (one fresh process per config).
- Query prefix forgotten: centralize prefix handling in the adapter, not
  at call sites.

---

### R2 (P0) — Add an embedding-space fingerprint and migration guard

**What.** Persist the embedding identity and refuse to mix vector spaces.

Suggested metadata:

```
model: BAAI/bge-small-en-v1.5
revision: <HF commit hash>
dimensions: 384
normalize: true
backend: onnx-int8
query_instruction: "Represent this sentence for searching relevant passages: "
created_at: ...
```

**Store it in SQLite (`tools.db`), not in Chroma.** Two verified traps make
a Chroma-backed fingerprint unreliable (I14):
`cleanup_orphaned_collections` deletes every collection that is not a live
conversation or `aria_knowledge`, and the corruption-recovery path
`shutil.rmtree`s the entire Chroma directory. A fingerprint must survive
both. If a Chroma collection is used anyway, it must be added to the
protected-name set in `core/startup.py` and accepted as lossy.

Add a startup check:

- If the fingerprint is absent, write it.
- If it matches, continue.
- If it differs:
  - Knowledge collection: log an actionable error and require a forced
    reindex (`_open_collection(force=True)` already deletes and recreates
    the collection, and `force=True` bypasses the per-file state cache in
    `_index_one`, `knowledge_hub.py:171`).
  - Thread vector collections: rebuild from the SQL chat store if
    archived messages are retained, or delete them with an explicit
    command. Do not silently query old vectors with new query embeddings.
- If the model output dimension differs, fail early with the same message
  instead of waiting for Chroma's `InvalidDimensionException`.

**Why.** `bge-small` and `granite-small` are both 384d. Without a guard, a
model swap produces no Chroma error; retrieval silently degrades because
old documents and new queries live in different spaces. Published guidance
is explicit that vectors from different models are not comparable, even
at the same dimensionality.

**Implementation notes.**

- The recovery command must be runnable from the shell (I13). Add
  `aria knowledge reindex [--force]` to `cli/knowledge.py` (currently only
  `status` exists) and/or `aria embeddings status|rebuild`. The in-chat
  tool `ax knowledge reindex {force: true}` already exists — its arg is a
  JSON `force` flag, not a `--force` CLI switch.
- The SQL chat store is the source of truth for conversation history. If
  archived turns are retained, a rebuild command can re-embed them into
  fresh per-thread collections; otherwise delete the stale collections.
- Updating the model fingerprint should be part of `aria init` and the
  model-download flow.

**Acceptance criteria.**

- Swapping models without reindexing cannot silently return mixed-space
  results.
- Error messages name the old/new model and the exact shell command to
  run.
- The fingerprint survives Chroma wipes and orphan cleanup.
- A model swap followed by a rebuild returns collections whose metadata
  matches the configured model.

---

### R3 (P0) — Fix correctness bugs, stop wasting embedding work, tighten defaults

**Fix knowledge query embeddings (I2).** `knowledge_hub.py:303` must call
`aget_query_embedding(q)` (the query path), not `aget_text_embedding(q)`.
Memory retrieval already uses the query path; with BGE's instruction
configured the two paths currently disagree. Add a test that asserts the
query instruction reaches the encoder for knowledge retrieval.

**Deduplicate memory embeds (I3, I4).** `IdempotentVectorMemoryBlock._aput`
hashes node content but (a) can emit duplicate IDs within one batch —
chromadb 1.5.9 raises `DuplicateIDError` on in-batch duplicates while
silently ignoring re-adds of existing IDs (verified) — and (b) embeds every
node before Chroma drops already-stored IDs. Fix: dedupe nodes by ID
within the batch, query existing IDs first, and embed only the missing
ones. This removes repeated work on resume, re-flush, and thread reload,
and fixes the crash.

**Add a small query cache.** LRU cache keyed by `(model, normalized_text)`
for query embeddings can help repeated knowledge queries and utility
calls. Keep the cache small (128-256 entries) and never cache document
batches.

**Warm up the embedder.** After the model loads, encode one short string
(and optionally a small batch) on the loader thread. FastEmbed exposes
`TextEmbedding.warmup()`; the torch path just needs one dummy encode. This
pays lazy tokenizer/kernel initialization before the first turn.

**Align code defaults with documented intent (I5, I6).**

- Make `float32` the CPU default in `_factory.py:216` when `device="cpu"`
  (keep `auto` only as an explicit opt-in for hardware with native
  bf16/AMX). Granite's bf16 default was several times slower for bulk
  encoding on this CPU.
- Resolve the `EMBEDDINGS_CONTEXT_SIZE` mismatch (code 2048 vs
  `.env.example` 8192 vs docs claiming "default 8K"). Pick one, make code
  and docs agree, and note the value is the memory *flush* budget
  (`token_flush_size`), not the model input window.

**Fix PDF chunk merging (I7).** `_merge_small` is called with `chunk_size`
(512) but treats it as characters (`knowledge_hub.py:345-365`). PDF chunks
from docling are therefore ~4x smaller than text/office chunks. Add a
separate `ARIA_KNOWLEDGE_PDF_MERGE_CHARS` (default ~2000) or convert the
token budget to characters using the embedding tokenizer. Add tests that
assert PDF and text chunks land in the same size range.

**Update stale documentation (I8).** Replace "~18 s/batch" in
`core/startup.py:121`, `llm/memory.py:5-7` and `:54`, and
`docs/token-budget-guide.md:93,118` with the current measurements and the
note that bge-small made flushes much cheaper. Fix the "default 8K"
wording in `docs/memory-requirements.md`.

**Acceptance criteria.**

- Knowledge queries carry the configured query instruction (golden test).
- A flush containing two identical messages succeeds (no
  `DuplicateIDError`).
- A repeated flush embeds zero already-stored node IDs.
- First-turn embedding latency is reduced and no lazy-init stall appears
  in logs.
- PDF and text chunks have comparable token counts.
- No comment or doc claims an 18 s flush; no doc claims a context-size
  default the code does not implement.

---

### R4 (P1) — Add a Granite-small quality profile

**What.** Add a documented embedding profile:

```bash
EMBEDDINGS_MODEL = granite-embedding-small-english-r2
EMBED_MODEL_PATH = ibm-granite/granite-embedding-small-english-r2
ARIA_EMBEDDINGS_QUERY_INSTRUCTION =
ARIA_EMBEDDINGS_DTYPE = float32
ARIA_EMBEDDINGS_BACKEND = onnx
ARIA_EMBEDDINGS_ONNX_FILE = onnx/model_quint8_avx2.onnx
```

**Why.** Same dimensionality and size class as bge-small, but 8K context
and clearly better long-document, table, code, and multi-turn retrieval
(vendor table, §5.2). The measured interactive latency with ONNX int8 is
4.4 ms (vs 8.5 ms for the current torch path), with lower RSS. Bulk ingest
is slower than bge, but it is background work.

**Rollout.**

- Ship as an opt-in profile first, selected by `aria init` or an env
  flag. Keep bge-small as the default for low-power boards.
- Force a knowledge reindex and rebuild/clear thread memory when the
  profile changes (R2).
- Run Aria's own retrieval eval on PDFs, office docs, chat history, and
  exact-term queries before changing the default.

**Acceptance criteria.**

- Retrieval hit rate@4 no worse than bge on the eval set; better on
  long-doc/table cases.
- Query p50 <= 6 ms on the dev box; <= 20 ms on an 8-core laptop.
- Ingest >= 35 docs/s on the dev box.
- Peak RSS <= 600 MB.
- `ARIA_EMBEDDINGS_DTYPE=auto` is not allowed to silently select bf16 on
  CPU.

---

### R5 (P1) — Add hybrid BM25 + dense retrieval

**What.** Build a lexical index over the same knowledge chunks and fuse
it with the Chroma dense results using Reciprocal Rank Fusion (RRF).

Recommended shape:

- SQLite FTS5 table in `tools.db`:
  `chunks_fts(chunk_id UNINDEXED, source UNINDEXED, text)`.
- Keep it in sync in `_index_one` (delete by source, insert new chunks)
  and `_purge_removed`.
- Query:
  1. Dense top 20 from Chroma.
  2. FTS top 20 from SQLite.
  3. RRF: `score = sum(1 / (60 + rank))`.
  4. Take the configured top-k (default 4, optionally 8).
- Optional phase 2: rerank the fused top 20 with a small cross-encoder.

**Why.** Dense retrieval alone is weak on exact identifiers, code, names,
and rare terms. Published results show hybrid + rerank at 56.47 NDCG@10
vs 54.24 dense-only on MTEB retrieval, and larger gains (10-30% recall)
on specialized corpora. Aria handles code, filenames, error codes, and
document text, which is exactly the mixed-query case where hybrid wins.

**Acceptance criteria.**

- A labeled query set shows improved hit rate@4 or nDCG@10 versus dense
  only.
- Retrieval p95 <= 100 ms without reranking on the dev box.
- The FTS index is rebuilt/purged alongside Chroma, with tests for
  add/update/delete.
- No regression for semantic-only queries.

**Risks.**

- FTS tokenization for code and multilingual text; configure the
  tokenizer or normalize identifiers.
- Index synchronization bugs; make the lexical index derivable from the
  same source/chunk IDs.
- Extra disk; FTS5 is compact for personal knowledge bases.

---

### R6 (P2) — Fix the vLLM prefix-caching flag semantics

**What.** (Corrected from the first draft.) vLLM 0.28.0 — the version Aria
pins (`config/services.py:38`) — ships `enable_prefix_caching: bool = True`
by default (verified in `vllm/config/cache.py` at tag v0.28.0). Aria's
`ARIA_VLLM_PREFIX_CACHING` therefore does **not** gate caching: when it is
unset/false, Aria simply omits `--enable-prefix-caching` and vLLM enables
APC anyway; the flag can only redundantly re-enable it, never disable it.
Fix the semantics rather than "enabling" something that is already on:

- When false, pass `--no-enable-prefix-caching` so users can actually
  disable APC (hybrid Mamba/attention models or block-size conflicts).
- Apply the `--max-num-batched-tokens 4096` guard consistently with
  whether APC is actually active, not with the env string
  (`vllm_command.py:182-184` currently ties them together).
- Update `src/aria/cli/vllm.py` status display and docs to state the
  effective default (on, via vLLM).

**Why.** The old plan claimed repeated system/tool prompt prefill was not
being reused. On the pinned vLLM it is reused; the real defect is that the
config flag misreports and cannot disable it, and the Mamba block-size
workaround fires only when the env flag is set.

**Acceptance criteria.**

- `ARIA_VLLM_PREFIX_CACHING=false` verifiably disables APC (vLLM startup
  log / engine args).
- TTFT improvement on a multi-turn conversation is measured and recorded
  (expected: already present on default settings).
- No vLLM startup regressions on the supported version, including the
  `--max-num-batched-tokens` interaction.

---

### R7 (P2) — Optional reranker

**What.** Use FastEmbed's `TextCrossEncoder` (verified in
`fastembed/rerank/cross_encoder/`) with a small ONNX reranker
(`Xenova/ms-marco-MiniLM-L-6-v2`, ~22M, built-in) or
`granite-embedding-reranker-english-r2` (149M, 8K — register via
`TextCrossEncoder.add_custom_model`) over the fused top 20.

**Why.** Rerankers add 8-15% precision on top of hybrid fusion in
published benchmarks. They are most valuable after R5 raises the candidate
pool; reranking only 4 candidates is not worth the latency.

**Acceptance criteria.**

- Reranking top 20 -> 4 improves answer-grounded metrics or human
  preference on the eval set.
- Added latency is within the interactive budget (target < 150 ms on the
  dev box; measure on low-power hardware).
- A config flag disables it.

---

### R8 (P2) — Add quality and multilingual profiles

**Quality profile (English).** `snowflake-arctic-embed-m-v2.0` (305M,
768d, 8K, BEIR 55.4 per card) for 32 GB desktops, or
`Qwen3-Embedding-0.6B` (0.6B, 1024d, 32K, ~61.8 English / 64.65
multilingual) via a GPU/vLLM embedding endpoint for users with VRAM
headroom. Both require a full reindex and roughly 2-2.7x the raw vector
storage of 384d. Arctic needs the `query: ` prefix on queries only.

**Multilingual profile.** `granite-embedding-97m-multilingual-r2` (97M,
384d, 32K, ~60.3 multilingual) is the cleanest drop-in: same dimensions
as bge-small, much longer context, Apache 2.0.
`harrier-oss-v1-270m` (270M, 640d, 32K, 66.5 MTEB-v2 mean, MIT) is the
higher-quality option when CPU/RAM allows, but it is decoder-only with
last-token pooling and **requires** query instructions — the adapter and
profile must account for both.

**Why.** A single default cannot serve a 4 GB Pi, a 16 GB desktop, and a
multilingual user. Profiles make the trade-off explicit without silently
changing the vector space.

**Acceptance criteria.**

- Each profile has a documented env preset (including the exact query
  instruction) and a hardware recommendation.
- The fingerprint guard forces the required reindex.
- Storage and latency expectations are documented.
- Qwen3 on GPU is served through an embedding endpoint, not loaded into
  Aria's CPU-only torch venv.

---

### R9 (P1) — Fix model downloads and pin revisions

**What.**

- Stop excluding `onnx/*` for the embeddings download path
  (`cli/models.py:180`, `server/lifecycle.py:194`). Either allow ONNX
  artifacts for the embeddings alias or download only the required ONNX
  file (the arch-specific artifact), matching the model-location policy
  chosen in R1.
- Add a `revision` (commit hash) setting for chat and embeddings;
  store the resolved hash in the fingerprint.
- Include the ONNX file and tokenizer files in `aria models list`
  status/verification.

**Why.** The current download path cannot fetch ONNX files, which blocks
`aria models download` for the ONNX backend. Unpinned revisions mean a Hub
update can silently change the vector space, defeating the fingerprint
guard. (P1, not P2: this is part of shipping R1 cleanly.)

**Acceptance criteria.**

- `aria models download --model embeddings` fetches the configured ONNX
  artifact on a clean machine.
- `aria models list` shows the resolved revision.
- Two installs at the same revision produce identical embeddings.

---

## 7. Migration playbook

### 7.1 ONNX int8 swap (same model)

This is the low-risk change: same model, same dimensions, quantized
weights. No full reindex is required, although reindexing makes the stored
vectors exactly match the new encoder.

1. Resolve the artifact question first: which ONNX file ships for bge, at
   what size. FastEmbed's built-in `BAAI/bge-small-en-v1.5` fetches
   `model_optimized.onnx` (66.5 MB) from `Qdrant/bge-small-en-v1.5-onnx-Q`.
   If a smaller true-int8 artifact (e.g. 33 MB) is intended, it must be
   named explicitly — FastEmbed's built-in registry is not it.
2. Add the ONNX backend and download the artifact (R9 path).
3. Set `ARIA_EMBEDDINGS_BACKEND=onnx`.
4. Run `aria check preflight` and start Aria.
5. Verify:
   - Query embedding cosine vs the torch path > 0.99 on a sample.
   - Knowledge retrieval returns comparable results on a few known
     queries (note: fix I2 first, or knowledge results will shift for
     reasons unrelated to quantization).
   - Memory recall still surfaces relevant turns.
6. Optional: force a knowledge reindex to remove any quantization drift
   from stored vectors.
7. Keep `ARIA_EMBEDDINGS_BACKEND=torch` as the rollback until the ONNX
   path has shipped for a release.

### 7.2 Model swap (bge-small -> Granite-small or a quality tier)

This changes the vector space. Same dimensions do not make it safe.

1. Set the new model, query instruction, dtype, and backend.
2. Let the fingerprint guard detect the change.
3. Force a knowledge reindex — from the shell via the new
   `aria knowledge reindex --force` (to be added in R2), or from chat via
   `ax knowledge reindex {force: true}` (the ax tool takes a JSON `force`
   flag; there is no `--force` switch on `ax` today).
4. Rebuild thread memory:
   - Preferred: re-embed archived SQL history into fresh per-thread
     collections.
   - Otherwise: delete the old thread vector collections; the chat text
     remains in SQLite.
5. Verify retrieval on a labeled sample before declaring success.
6. Keep the old model directory and env until the eval passes.

### 7.3 Rollback

- Backend rollback: `ARIA_EMBEDDINGS_BACKEND=torch`.
- Model rollback: restore the old env values and reindex again; never mix
  vectors from two models in the same collection.
- Keep the old model snapshot until the new profile has passed eval.

---

## 8. Validation plan

### 8.1 Build an Aria-specific retrieval set

- Sample 50-200 real queries from chat history and knowledge-hub usage.
- Label the chunk/turn IDs that should be retrieved.
- Include exact identifiers (error codes, filenames, part numbers),
  paraphrases, vague follow-ups, and unanswerable questions.
- Keep a held-out split for final comparison.

### 8.2 Metrics

| Metric | Why |
|--------|-----|
| Hit rate@4 | Did the right chunk enter the injected context? |
| MRR@4 | How high did it rank? |
| nDCG@10 | Ranking quality across the candidate pool |
| Query p50/p95 | Interactive latency |
| Ingest docs/s | Knowledge indexing time |
| Peak RSS | Fit on 4-8 GB boards |
| Cold start | Time to first usable turn |
| Answer-grounded score | Retrieval quality that actually reaches the model |

### 8.3 Test matrix

| Runtime | Model | Purpose |
|---------|-------|---------|
| torch FP32 | bge-small | Current baseline |
| ONNX int8 | bge-small | Safe runtime upgrade |
| torch FP32 | granite-small | Quality delta without quantization |
| ONNX int8 | granite-small | Proposed balanced default |
| ONNX int8 | snowflake-arctic-m-v2 | Quality tier (if hardware allows) |

### 8.4 Gates

- Int8 vs FP32 mean cosine >= 0.99 on real chunks.
- Retrieval hit rate no worse than -1 point vs the current baseline.
- Query p50 <= 5 ms (dev box) and <= 15 ms (8-core laptop) for bge;
  <= 6 ms / <= 20 ms for Granite.
- Peak RSS within the target board's budget (Pi 4 GB, desktop 16 GB).
- No regression in the existing test suite.
- One fresh process per measured configuration for RSS numbers.

---

## Appendix A — FastEmbed custom model registration

API verified against fastembed 0.9.1 (see Appendix E).

```python
from fastembed import TextEmbedding
from fastembed.common.model_description import ModelSource, PoolingType

TextEmbedding.add_custom_model(
    model="ibm-granite/granite-embedding-small-english-r2",
    pooling=PoolingType.CLS,
    normalization=True,
    sources=ModelSource(hf="jrc2139/granite-embedding-small-english-r2-ONNX"),
    dim=384,
    model_file="onnx/model_quint8_avx2.onnx",
    description="Granite embedding small English r2 (int8 ONNX)",
    license="apache-2.0",
    size_in_gb=0.05,
)

model = TextEmbedding(
    model_name="ibm-granite/granite-embedding-small-english-r2",
    threads=8,
    enable_cpu_mem_arena=False,
)
embeddings = list(model.embed(documents, batch_size=10))
model.warmup()
```

Notes:

- `add_custom_model` kwargs match the sketch exactly
  (`model`, `pooling`, `normalization`, `sources`, `dim`, `model_file`,
  `description`, `license`, `size_in_gb`, optional `additional_files`,
  `output_name`). `PoolingType` supports `CLS`, `MEAN`, `LAST_TOKEN`,
  `DISABLED` — harrier needs `LAST_TOKEN`, bge/granite need `CLS`.
- Registering a name that already exists raises `ValueError`; register
  once per process.
- Pick the ONNX file matching the target CPU (see R1 step 3).
- FastEmbed normalizes outputs (`OnnxTextEmbedding._post_process_onnx_output`
  always calls `normalize()`), so the Chroma L2/cosine equivalence is
  preserved.
- FastEmbed does **not** add query prefixes: `query_embed()` is just
  `embed()` on the raw text (verified). For bge, prepend
  `"Represent this sentence for searching relevant passages: "` in the
  adapter's query path; Granite uses none; arctic uses `query: `; harrier
  needs its `Instruct:` template.
- Useful constructor kwargs: `threads`, `enable_cpu_mem_arena`, `max_batch_tokens`
  (default 2048), `local_files_only`, `specific_model_path`.
- Keep the torch implementation behind `ARIA_EMBEDDINGS_BACKEND=torch`
  until the ONNX path is validated.

## Appendix B — Raw benchmark notes

Hardware and software:

- Ryzen Threadripper PRO 5975WX (32C/64T, Zen 3, AVX2, no AVX-512).
- 62 GiB RAM; RTX 2000 Ada 16 GB (unused).
- `sentence-transformers` 6.3.0; `onnxruntime` 1.32.0; torch 2.15.0+cpu.
- Synthetic chunks ~250-300 tokens; 128-document ingest; query p50 of 30
  calls after warmup.
- Peak RSS is `ru_maxrss`, including Python/runtime/batch tensors.

Additional measurements:

| Setup | Query p50 | Ingest | Peak RSS |
|-------|----------:|-------:|---------:|
| bge FP32, torch 32t, batch 32 | 7.9 ms | 84 docs/s | 1,411 MB ? |
| bge FP32, torch 8t, batch 10 | 9.4 ms | 53 docs/s | 643 MB |
| granite FP32, torch 32t, batch 32 | 10.1 ms | 56 docs/s | 1,411 MB ? |
| granite bf16 (model default), torch 32t, batch 32 | 8.2 ms | 16 docs/s | — |
| granite FP32, torch 32t, batch 10 | 10.4 ms | 51 docs/s | 910 MB |
| bge int8 ONNX, 32t, arena on, batch 32 | 6.7 ms | 79 docs/s | 1,411 MB ? |
| bge int8 ONNX, 8t, arena off, batch 32 | 2.7 ms | 67 docs/s | 368 MB |
| bge int8 ONNX, 8t, arena off, batch 10 | 2.8 ms | 74 docs/s | 242 MB |
| granite int8 ONNX, 8t, arena off, batch 10 | 4.4 ms | 40 docs/s | 552 MB |

The 32-thread ORT rows demonstrate why explicit thread/arena settings are
required; the 8-thread rows are the recommended configuration.

Three rows report exactly 1,411 MB peak RSS across different setups
(marked `?`). Identical peaks across torch-b32, granite-torch-b32, and
ORT-32t-arena are suspicious: either a real shared plateau or a
measurement artifact (e.g. several configs run in one process, where
`ru_maxrss` is a lifetime high-water mark). Re-measure each row in a fresh
process before trusting those numbers. The 8-thread rows (242-368 MB) are
consistent and are the ones the recommendations rely on.

## Appendix C — Sources

Accessed 2026-12-06.

1. Granite Embedding Small English R2 model card:
   https://huggingface.co/ibm-granite/granite-embedding-small-english-r2
2. Granite Embedding R2 paper:
   https://arxiv.org/html/2508.21085v1
3. IBM Granite embedding models repository:
   https://github.com/ibm-granite/granite-embedding-models
4. Best free embedding models in 2026 (small/fast rankings, Oct 2026):
   https://supermemory.ai/blog/best-open-source-embedding-models-benchmarked-and-ranked
5. Sentence Transformers efficiency and ONNX backend:
   https://sbert.net/docs/sentence_transformer/usage/efficiency.html
6. FastEmbed vs Sentence Transformers CPU/memory benchmark:
   https://www.stackmindset.com/articles/gen-ai/fastembed-vs-sentence-transformers-local-embeddings
7. FastEmbed supported models and custom model API:
   https://github.com/qdrant/fastembed
8. Granite Small ONNX export:
   https://huggingface.co/onnx-community/granite-embedding-small-english-r2-ONNX
9. Sentence Transformers ONNX-ready Granite export (artifact names used
   in R1 verified against this repo's `onnx/` folder):
   https://huggingface.co/jrc2139/granite-embedding-small-english-r2-ONNX
10. Hybrid search and reranking benchmark:
    https://denser.ai/blog/hybrid-search-for-rag
11. Qwen3-Embedding vs EmbeddingGemma comparison:
    https://faun.dev/toolbox/embeddinggemma-vs-qwen3-embedding
12. BGE-small model card:
    https://huggingface.co/BAAI/bge-small-en-v1.5
13. Snowflake Arctic Embed M v2.0:
    https://huggingface.co/Snowflake/snowflake-arctic-embed-m-v2.0
14. Qwen3-Embedding:
    https://huggingface.co/Qwen/Qwen3-Embedding-0.6B
15. Granite multilingual R2:
    https://huggingface.co/ibm-granite/granite-embedding-97m-multilingual-r2
16. FastEmbed built-in bge-small ONNX artifact
    (`Qdrant/bge-small-en-v1.5-onnx-Q`, `model_optimized.onnx` 66.5 MB):
    https://huggingface.co/Qdrant/bge-small-en-v1.5-onnx-Q
17. EmbeddingGemma 2 model card:
    https://huggingface.co/google/embeddinggemma-2
18. Harrier-oss-v1-270m model card:
    https://huggingface.co/microsoft/harrier-oss-v1-270m
19. vLLM v0.28.0 cache config (`enable_prefix_caching: bool = True`):
    https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/config/cache.py

## Appendix D — Glossary

- **RRF:** Reciprocal Rank Fusion; combines ranked lists by summing
  `1 / (k + rank)`.
- **MRL:** Matryoshka Representation Learning; allows truncating an
  embedding to a shorter prefix with graceful quality loss.
- **ONNX:** Open Neural Network Exchange; a portable model format run by
  ONNX Runtime.
- **int8 dynamic quantization:** Stores weights in 8-bit integers and
  computes activations dynamically; roughly 4x smaller weights than FP32.
- **Fingerprint:** Stored identity of the embedding model and its vector
  space; used to prevent mixing incompatible vectors.
- **APC:** vLLM automatic prefix caching; reuses KV cache for shared prompt
  prefixes (e.g. the system prompt) across requests.

## Appendix E — Verification log (2026-12-06)

Checked directly; corrections relative to the first draft are marked.

**Repo / venv (verified):**

- `_factory.py:229` constructs `HuggingFaceEmbedding` with
  `device="cpu"`, `trust_remote_code=True`, `query_instruction`; `:216`
  dtype default `auto`; `:219` torch import is the only non-test torch
  import; `:146` Chroma collection without space metadata.
- `normalize=True` is the llama-index-embeddings-huggingface 0.9.0 default
  (`base.py:131`), not an explicit factory argument — corrected in §2.1.
- `config/models.py:123`: `EMBEDDINGS_CONTEXT_SIZE` code default is
  **2048**, not 8192 — corrected (I6). `EMBED_MODEL_PATH` is optional.
- `config/services.py:213-215`: chunk 512 / overlap 64 / top_k 4 confirmed.
- `memory.py:59-69` content-hash IDs; `:117-122` embeds all nodes then
  `async_add` — confirmed; no within-batch dedupe (I3).
- chromadb 1.5.9 behavior confirmed empirically: re-add of an existing ID
  is silently ignored (count unchanged); in-batch duplicate IDs raise
  `DuplicateIDError`.
- `knowledge_hub.py:185` passes `chunk_size` to `_merge_small` whose
  budget is characters (`:345-365`) — confirmed (I7). `:303`
  `aget_text_embedding(q)` — query-instruction bug confirmed (I2); the
  memory path uses `aget_query_embedding`
  (`llama_index/core/memory/memory_blocks/vector.py:144`).
- `cli/models.py:180`, `server/lifecycle.py:194`: `ignore_patterns` with
  `onnx/*`; neither `snapshot_download` passes `revision` — confirmed.
- `core/startup.py:121`, `llm/memory.py:6,54`,
  `docs/token-budget-guide.md:93,118` carry stale "~18 s" text — confirmed.
- Dependency sizes re-measured: torch 776M, transformers 67M,
  sentence-transformers 5.8M, onnxruntime 74M — confirmed. Versions
  confirmed. fastembed not installed.
- `aria knowledge` CLI has only `status`; reindex exists only as the ax
  tool (`dispatcher.py:61,177`). Preflight is `aria check preflight`
  (`cli/check.py:146`) — command corrections (I13).
- `pyproject.toml` confirms CPU-only torch index and isolated vLLM/Docling
  venvs.
- No `hnsw:space`/cosine configuration anywhere — Chroma L2 default
  confirmed.
- Hardware confirmed on the running box (64 logical CPUs, 62 GiB RAM).

**External (verified):**

- FastEmbed 0.9.1: `TextEmbedding.add_custom_model` signature matches the
  sketch; `PoolingType` in `fastembed.common.model_description` with
  CLS/MEAN/LAST_TOKEN/DISABLED; `ModelSource(hf=…)`; `TextEmbedding(threads=…)`
  plus `enable_cpu_mem_arena`, `max_batch_tokens` kwargs; `warmup()`;
  outputs always normalized; `query_embed()` adds no prefix;
  `TextCrossEncoder` exists with built-in `Xenova/ms-marco-MiniLM-L-6-v2`
  and its own `add_custom_model`.
- jrc2139 ONNX repo file names verified:
  `model.onnx` 191 MB, `model_qint4.onnx` 95.8 MB, `model_qint8_arm64.onnx`
  48.4 MB, `model_qint8_avx512.onnx` 48.4 MB,
  `model_qint8_avx512_vnni.onnx` 48.4 MB, `model_quint8_avx2.onnx` 48.5 MB.
- FastEmbed built-in bge-small artifact is
  `Qdrant/bge-small-en-v1.5-onnx-Q` `model_optimized.onnx` **66.5 MB** —
  the "33 MB / 3.9x smaller" claim has no matching artifact in that path
  (I-new; corrected in §4.1/§7.1).
- Granite-small model card: 47M/47.7M params, 384d, 8192 ctx, CLS pooling,
  Apache 2.0, BF16 weights; vendor table (45.22 vs 55.6 etc.) matches the
  doc exactly.
- arctic-embed-m-v2.0 card: 305M (113M non-emb), 768d, 8192 ctx, BEIR
  55.4 / MIRACL 55.2; the doc's 58.41 is a leaderboard figure — labeled.
- harrier-oss-v1-270m card: **270M** (not 268M), 640d, **32,768** context
  (not unknown), MTEB-v2 66.5 (not 66.38), decoder-only, last-token
  pooling, mandatory query instructions — corrected.
- EmbeddingGemma-2 card: 740M total / 270M text, 768d, 8K, Apache 2.0;
  card scores are MTEB means over all tasks (68.46 eng / 61.36 multi),
  not retrieval-only — corrected the interpretation.
- Param counts confirmed via HF API: granite-97m 97.4M, granite reranker
  149.6M, Qwen3-0.6B 595.8M, embeddinggemma-300m 302.9M.
- vLLM v0.28.0 `vllm/config/cache.py`: `enable_prefix_caching: bool = True`
  — R6 rewritten (I11).
- PyPI: `llama-index-embeddings-fastembed` 0.8.0 and `fastembed` 0.9.1
  exist.
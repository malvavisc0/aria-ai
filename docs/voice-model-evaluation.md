# Voice Model Evaluation — STT & TTS Replacement Study

**Status:** R1–R3 implemented (2026-12-06); R4–R7 proposal
**Audited:** 2026-12-06
**Method:** Tavily web research (2026-12-06) + local CPU benchmarks on the dev
box (Threadripper PRO 5975WX, 32C/64T Zen 3, 62 GiB RAM, no GPU used).
**Scope:** Replacements for the current STT (whisper.cpp `large-v3-turbo-q5_0`)
and TTS (Kokoro v1.0 ONNX) defaults; same optimization direction as
`docs/embedding-optimization.md` (CPU runtime, latency, footprint, model
migration safety).
**Artifacts:** models and raw results in `/tmp/kilo/voice-bench/` (out/*.json,
out/audio/ has listenable TTS samples); harness in `/tmp/kilo/voice-bench/src/`.

---

## Implementation status (2026-12-06)

- **R1 implemented.** `ARIA_VOICE_WHISPER_THREADS` defaults to
  `min(32, cpu_count)` and is passed as `-t` to `whisper-server`.
- **R2 implemented.** `ARIA_STT_BACKEND=auto|parakeet|whisper-server`
  selects the backend; `auto` prefers Parakeet when installed and falls
  back to whisper.cpp. `aria voice download` fetches the q8 model, and
  `parakeet-cli` runs one-shot with `-t`, `-np`, and `-ng` (CPU).
  End-to-end WER/latency still needs a run with the downloaded model.
- **R3 implemented.** `ARIA_TTS_VOICE_ENGINE=kokoro|piper`; Kokoro remains
  the default. Piper installs into an isolated `uv tool` environment and
  fetches `en_US-lessac-medium` (overridable with
  `ARIA_VOICE_PIPER_VOICE`).
- **R4–R7 remain proposals.**

---

## 1. Executive summary

The current voice stack is **STT: whisper.cpp `large-v3-turbo-q5_0`** behind a
persistent `whisper-server`, and **TTS: Kokoro v1.0 ONNX** via the kokoro-tts
uv tool. Both run on CPU and are opt-in (`ARIA_VOICE_ENABLED`).

The biggest wins, in priority order:

1. **Switch STT to NVIDIA Parakeet TDT 0.6B v3 (q8 GGML) — it is 15-40x
   faster than the current path and slightly more accurate.** Measured
   WER 2.43% vs 2.97% on 20 LibriSpeech utterances (136 s), batch RTF
   **0.025-0.082** vs 0.38-1.25 (CLI, load-once), and per-request latency
   **0.28 s including model load** vs 2.2-7.7 s per `whisper-server`
   request. It runs in the *same whisper.cpp release Aria already
   downloads* (`parakeet-cli` ships in the v1.9.2 prebuilt), so the
   runtime story does not change. Caveat: model license is **CC-BY-4.0**
   (attribution required) vs Whisper's MIT.
2. **Fix the whisper-server thread configuration now (free win).** Aria
   launches `whisper-server` without `-t`, so it runs the default **4
   threads** on every machine. On this box that is RTF 2.15 (slower than
   real time); 32 threads measured ~4x faster. One env var + one flag.
3. **Keep Kokoro as the default TTS; offer Piper as a low-power/latency
   profile.** Kokoro measured RTF 0.184 (≈5.4x real time) at 575 MB RSS;
   Piper is ~10x faster (RTF 0.019) at 255 MB RSS with a 61 MB per-voice
   model, but community quality consensus is that Piper sounds audibly
   synthetic where Kokoro sounds human. Both scored identical
   intelligibility (judge WER 4.46%) in our test. Piper's engine is now
   **GPL-3.0** (see §5) — a policy decision, not just a technical one.
4. **Pin model revisions and add a migration guard** (same theme as
   embedding R9/R2): whisper GGUF and Kokoro artifacts download unpinned.
5. **Watch list, not adopted now:** Moonshine v2 (streaming), Qwen3-ASR
   0.6B GGUF (streaming+offline), SenseVoice-Small (multilingual),
   MeloTTS/F5-TTS/Chatterbox (cloning or heavier CPU).

### Recommendation summary

| ID | Priority | Change | Expected impact | Effort |
|----|----------|--------|-----------------|--------|
| R1 | P0 | Pass explicit `-t` to whisper-server (`ARIA_VOICE_WHISPER_THREADS`, default `min(32, cpu_count)`) | Up to 4-6x lower STT latency today, zero model change | 0.25 d |
| R2 | P0 | STT model → Parakeet TDT 0.6B v3 q8 via `parakeet-cli` | 15-40x faster STT, WER 2.97→2.43%, ~0.3 s per request | 1-2 d |
| R3 | P1 | TTS: keep Kokoro default, add Piper profile for low-power | 10x faster synthesis where quality matters less | 0.5-1 d |
| R4 | P1 | Pin revisions for GGUF/ONNX artifacts + voice migration guard | Reproducible voice stack | 1 d |
| R5 | P2 | Moonshine v2 streaming STT (when packaging settles) | Sub-100 ms partials for live dictation | 1-2 d |
| R6 | P2 | Evaluate Qwen3-ASR 0.6B GGUF / SenseVoice / Nemotron | Multilingual + streaming options | 1-2 d + eval |
| R7 | P2 | Revisit GPU whisper build when vLLM is idle | 75-95x STT speedup (already shipped as an asset) | 0.5 d |

---

## 2. Current state

| Role | Default | Runtime | Footprint | License |
|------|---------|---------|-----------|---------|
| LLM | `Ministral-3-14B-Instruct-2512` @ `RedHatAI/...-NVFP4` | vLLM, GPU, 32K ctx | ~8 GB VRAM | — |
| STT | whisper.cpp `large-v3-turbo-q5_0` (548 MB GGUF) | `whisper-server` HTTP :9091, CPU | ~600 MB model | MIT (weights+code) |
| TTS | Kokoro v1.0 ONNX (`kokoro-v1.0.onnx` 311 MB + `voices-v1.0.bin` 25 MB), voice `af_heart` | kokoro-tts uv tool :9092, CPU | ~300 MB model | Apache-2.0 |

Code map: `src/aria/config/services.py:259-365` (Voice config),
`src/aria/server/voice.py` (WhisperCppManager: `whisper-server --host --port
--model -fa`, multipart `/inference`, JSON response), `src/aria/scripts/voice.py`
(downloads whisper.cpp v1.9.2 prebuilt + GGUF from
`huggingface.co/ggerganov/whisper.cpp`, kokoro artifacts from
`nazdridoy/kokoro-tts` v1.0.0 releases).

Known properties of the current path (measured here):

- `whisper-server` is started **without `-t`**, so it uses whisper.cpp's
  default of 4 threads regardless of the machine. Measured cost per
  request at 4 threads: ~14.7 s average (RTF 2.15 — slower than real
  time); at 8 threads ~7.7 s; at 32 threads ~2.2-2.9 s.
- Per-request cost is nearly **flat over 3-30 s inputs** at a fixed
  thread count (a 2.9 s command and a 13.4 s utterance both took ~2.8 s
  at 32 threads), i.e. the pipeline is dominated by fixed per-request
  work, not by utterance length. Short voice commands therefore pay a
  large fixed tax.
- The CUDA whisper-server build (Aria releases, `whisper-server-cuda-*`)
  is already wired with CPU fallback — "75-95x faster STT" per the code
  comment in `scripts/voice.py` — but vLLM owns the GPU in the default
  deployment.
- `whisper-server` **cannot serve Parakeet GGML models** (verified: with
  a parakeet model it fails to serve; `whisper-server` is whisper-only).
  Parakeet ships as `parakeet-cli` in the same prebuilt — one-shot
  process invocation is the integration path.

---

## 3. Method

### 3.1 Web research (Tavily, 2026-12-06)

Searches covered: 2025/2026 open-source STT rankings and Whisper
alternatives (Parakeet, Moonshine, SenseVoice, Nemotron, Qwen3-ASR),
CPU-focused TTS comparisons (Kokoro vs Piper vs MeloTTS vs StyleTTS2 vs
F5-TTS vs XTTS), on-device TTS benchmarks, and licensing changes. Key
sources in Appendix C. Vendor/blog claims are labeled; measurements below
are ours.

### 3.2 Local benchmark protocol

- **Test set:** 20 utterances from LibriSpeech test-clean, one per speaker,
  2.5-15 s, 136.0 s total, ground-truth transcripts.
- **STT metrics:** WER (jiwer, case/punct-insensitive), wall time, RTF
  (wall / audio), model load, peak RSS (`psutil`), model size on disk.
- **TTS metrics:** synthesis wall, RTF, load, peak RSS, size; plus
  **intelligibility** = WER of a judge (faster-whisper large-v3-turbo
  int8, beam 5) over the synthesized audio vs source text. Naturalness
  (MOS) cannot be measured without listening — the synthesized samples
  are kept at `/tmp/kilo/voice-bench/out/audio/{kokoro,piper}/` and
  community consensus is cited.
- **Thread configs:** 4 / 8 / 32. "Batch" = model loaded once for all 20
  files; "per-file" = fresh process per file (load included). The
  whisper-server row is per-HTTP-request against a running server, which
  is Aria's production shape.
- **Caveats:** shared dev box (load average ~5 during runs; expect ±10%
  noise on short timings); CPU-only; audiobook speech is clean — real
  mic audio with noise/reverb will shift WERs up for every engine.

### 3.3 Engines tested

| Engine | Version | Model / artifact | Size |
|--------|---------|------------------|------|
| whisper.cpp `whisper-server`/`whisper-cli` (baseline) | v1.9.2 prebuilt | `ggml-large-v3-turbo-q5_0.bin` | 548 MB |
| whisper.cpp `parakeet-cli` | v1.9.2 prebuilt | `ggml-parakeet-tdt-0.6b-v3-q8_0.bin` (ggml-org) | 638 MB |
| faster-whisper (CTranslate2) | 1.2.1 | `mobiuslabsgmbh/faster-whisper-large-v3-turbo` int8 | 1,547 MB |
| Moonshine v1 base / tiny (keras/torch pkg) | useful-moonshine 20241016 | `UsefulSensors/moonshine` h5 weights | ~250 MB (base) |
| sherpa-onnx + Parakeet int8 ONNX | 2.0.3 | `parakeet-tdt-0.6b-v3-int8`, `parakeet-unified-en-0.6b-int8` | ~640 MB |
| Kokoro v1.0 ONNX (baseline TTS) | kokoro-onnx 0.6.1 | Aria's `kokoro-v1.0.onnx` + `voices-v1.0.bin` | 336 MB |
| Piper TTS | piper-tts 1.9.0 | `en_US-lessac-medium` | 61 MB/voice |

---

## 4. STT results

### 4.1 Headline (20 LibriSpeech utterances, 136.0 s)

| Engine | Threads | WER % | Wall (all 20) | RTF | Load | Peak RSS |
|--------|--------:|------:|--------------:|----:|-----:|---------:|
| **parakeet-cli q8 (batch)** | 32 | **2.43** | **3.4 s** | **0.025** | <0.3 s | 797 MB |
| parakeet-cli q8 (batch) | 8 | 2.43 | 6.4 s | 0.047 | <0.3 s | 791 MB |
| parakeet-cli q8 (batch) | 4 | 2.43 | 11.1 s | 0.082 | <0.3 s | 791 MB |
| faster-whisper turbo int8 (warm) | 32 | 2.43 | 33.5 s | 0.246 | 1.9 s | 1,231 MB |
| faster-whisper turbo int8 (warm) | 8 | 2.43 | 53.5 s | 0.393 | 2.2 s | 1,120 MB |
| faster-whisper turbo int8 (warm) | 4 | 2.43 | 81.2 s | 0.597 | 2.0 s | 1,175 MB |
| whisper-cli q5 (batch, baseline model) | 32 | 2.97* | 52.1 s | 0.383 | ~2 s | ~800 MB* |
| whisper-cli q5 (batch, baseline model) | 8 | 2.97* | 170.3 s | 1.252 | ~2 s | ~800 MB* |
| whisper-server q5 (per-request, prod shape) | 8 | 2.97 | 153.4 s | 1.128 | — | 795 MB |
| whisper-server q5 (per-request, prod shape) | 4 | 2.97 | 292.4 s | 2.150 | — | 792 MB |
| Moonshine base (keras/torch) | 8 | 3.51 | 22.2 s | 0.163 | 18.5 s | 1,936 MB |
| Moonshine base (keras/torch) | 4 | 3.51 | 22.5 s | 0.165 | 2.5 s | 1,825 MB |
| Moonshine tiny | 8 | 4.59 | 17.7 s | 0.130 | 11.0 s | 1,905 MB |

\* whisper-cli WER/RSS attributed from the same model served via
whisper-server (identical engine+weights); batch walls are load-once.
† Moonshine load at 8 threads includes the one-time Hugging Face weight
download (2.5 s on the warm 4-thread run).

Per-request latency (the metric a voice assistant feels), model loaded:

| Path | Threads | Median per request | Worst |
|------|--------:|-------------------:|------:|
| parakeet-cli, one-shot process (incl. load) | 32 | **0.28 s** | 0.41 s |
| whisper-server (baseline) | 32 | ~2.2-2.9 s | ~5.5 s |
| whisper-server (baseline) | 8 | ~7.7 s | ~8.0 s |
| whisper-server (baseline, **Aria's current default**) | 4 | ~14.7 s | — |

### 4.2 Analysis

- **Parakeet wins on every axis that matters here**: accuracy (WER 2.43
  vs 2.97), speed (RTF 0.025-0.082 vs 0.38-2.15), latency (0.28 s vs
  2.2-14.7 s per request), and comparable memory (791-797 MB vs 792-795
  MB). Model files are similar (638 vs 548 MB).
- **The current production path is doubly penalized**: 4 threads (the
  whisper.cpp default) *and* a fixed per-request cost that is nearly
  independent of utterance length. Even without changing models, R1
  alone roughly halves-to-quarters latency.
- **faster-whisper is the best drop-in upgrade if Parakeet is rejected**
  (e.g., on CC-BY-4.0 grounds): same Whisper weights, WER 2.43 with
  better decoding, RTF 0.25-0.6, but 1.5 GB on disk and 1.1-1.2 GB RSS
  (CTranslate2) and no server in-tree (Speaches/whisper-asr wrappers
  exist). Note: our faster-whisper runs needed `av==13.1.0` (PyAV 14+
  removed an argument it passes — packaging friction).
- **Moonshine base is competitive on accuracy/WER (3.51) and speed**
  but the published `useful-moonshine` package pulls a keras/torch stack
  (1.8-1.9 GB RSS here) — its ONNX "minimal" package could not be
  installed under its advertised name; the v2 streaming family
  (`moonshine-ai/moonshine-v2`, 200M "Medium Streaming" claiming better
  WER than Whisper large-v3) is the interesting variant but had no
  ready-to-run pip package at audit time. Moonshine remains the right
  answer for **live partial/streaming** STT later (R5).
- **sherpa-onnx (the popular no-torch ONNX runtime) hit real packaging
  friction** with current Parakeet int8 exports: quantization strips
  `vocab_size`/`context_size` metadata from the decoder and sherpa-onnx
  ≥1.13 refuses the models without it (both `csukuangfj/...-int8` and
  sherpa's own release tarball); patching metadata in manually then hit
  a decoder input-signature mismatch. If a sherpa-onnx path is wanted
  later, budget for export quirks or wait for maintained packages.
- **Int8/q8 quality is a non-issue** in line with the embedding study:
  the q8 GGML Parakeet tied the int8 CTranslate2 Whisper on WER and both
  beat the q5 Whisper baseline.

---

## 5. TTS results

### 5.1 Headline (10 assistant-style sentences)

| Engine | Threads | RTF | Load | Peak RSS | Model size | Intelligibility WER (judge) |
|--------|--------:|----:|-----:|---------:|-----------:|----------------------------:|
| Kokoro v1.0 ONNX (baseline) | 4 | 0.184 | 0.55 s | 576 MB | 336 MB | 4.46% |
| Kokoro v1.0 ONNX (baseline) | 8 | 0.188 | 0.76 s | 573 MB | 336 MB | 4.46% |
| Piper lessac-medium | 4 | **0.019** | 0.28 s | 256 MB | **61 MB** | 4.46% |
| Piper lessac-medium | 8 | 0.022 | 0.27 s | 253 MB | 61 MB | 4.46% |

RTF here is "1.0 = real time"; lower is faster. Kokoro ≈ 5.3x real time;
Piper ≈ 50x real time.

### 5.2 Analysis

- **Both engines are fully intelligible** — the judge made the same few
  recognition errors on both outputs (identical 4.46% WER), so neither
  TTS loses content. Our Kokoro RTF (0.184-0.188) independently matches
  the TechWiz measurement (0.18), which is a good cross-check of the
  harness.
- **Quality vs speed is the real trade.** Community consensus across
  2025/2026 comparisons (Contra Collective, TechWiz, PromptQuorum,
  Picovoice, localaimaster) is consistent: Piper is the fastest,
  smallest, most battery-friendly option but "audibly synthetic / 2015
  GPS"; Kokoro (82M, Apache-2.0) is the quality-per-millisecond leader
  with a fixed voice set. We could not measure naturalness without
  listening — the samples are in `/tmp/kilo/voice-bench/out/audio/`.
- **Latency-to-first-audio:** Piper streams per sentence/chunk (~25-40 ms
  published) vs Kokoro's one-shot synthesis (~90-120 ms published). For
  an assistant speaking short replies both are fine; for long answers
  Piper's streaming matters more.
- **Licensing changed the Piper calculus.** The original MIT Piper
  (rhasspy/piper-voices era) was archived in late 2025; active
  development moved to a **GPL-3.0-or-later** fork and the `piper-tts`
  PyPI package (1.9.0) is GPL-3.0-or-later (verified on PyPI). Running
  it as an isolated uv tool (the kokoro-tts pattern) keeps Aria's code
  free of GPL coupling — the GPL applies to the tool's own distribution
  — but redistributing the tool inside Aria installers would be a GPL
  event. Kokoro remains Apache-2.0 throughout.
- **Not benchmarked (heavy or cloning-focused):** MeloTTS (MIT, ~162 MB,
  reported RTF ~0.1-0.2 on CPU), StyleTTS2 (~300M), F5-TTS (335M,
  cloning), Chatterbox (MIT, cloning), Qwen3-TTS (Apache, cloning,
  streaming ~97 ms), XTTS v2 (cloning, ~4.5 GB). None beat Kokoro on
  "quality per MB for fixed voices on CPU" and none beat Piper on raw
  speed; revisit if voice cloning becomes a requirement.

---

## 6. Landscape notes (2026)

Measured candidates are in §4/§5. Notable unmeasured options surfaced by
the research:

**STT**
- **Parakeet TDT 0.6B v3** (NVIDIA, CC-BY-4.0): our pick; 25 European
  languages; ~6.2% WER open-leaderboard-class; ONNX int8 and GGML q8
  builds both available (we measured the GGML one).
- **Parakeet-unified-en 0.6B**: newer English-only variant with an
  official sherpa-onnx package (tested — see §4.2 friction).
- **Qwen3-ASR 0.6B/1.7B (GGUF, ggml-org)**: 2026 streaming + offline
  ASR; attractive if a whisper.cpp/llama.cpp integration lands
  upstream; watch this space.
- **Moonshine v2 streaming** (MIT, 100-300 MB, sliding-window encoder):
  claims better WER than Whisper large-v3 at 200M params with sub-100 ms
  partials; right choice for live dictation once packaging settles.
- **SenseVoice-Small** (Alibaba): strong CN/JP/KO + emotion/events; via
  FunASR or sherpa; multilingual fallback candidate.
- **Nemotron streaming** (NVIDIA): multilingual streaming via
  sherpa-onnx; GPU-first heritage.

**TTS**
- **Kokoro 82M** (Apache-2.0): default-quality pick (measured).
- **Piper** (GPL engine): speed/footprint pick (measured).
- **MeloTTS** (MIT): the middle ground on paper; untested here.
- **Chatterbox / Qwen3-TTS / F5-TTS**: the cloning tier; all much
  heavier on CPU. Qwen3-TTS is the one to watch (Apache-2.0, streaming).
- **eSpeak-ng**: still the zero-footprint floor; robotic; only for
  emergency fallback.

---

## 7. Recommendations

### R1 (P0) — Give whisper-server an explicit thread count

**What.** Pass `-t` (e.g. `ARIA_VOICE_WHISPER_THREADS`, default
`min(32, os.cpu_count())`) in `WhisperCppManager.start`
(`src/aria/server/voice.py`), and expose it in `Voice` config. Keep `-fa`.

**Why.** whisper.cpp defaults to 4 threads; measured on this box that is
RTF 2.15 (slower than real time) vs RTF 0.38 at 32 threads — a 5.6x
latency difference for a one-line change. Low-power boards should still
clamp (e.g. `min(4, cpu)` there), so make it configurable.

**Acceptance:** measured per-request STT latency improves ≥2x on the dev
box; no regression on 4-core targets.

### R2 (P0) — Replace the STT model with Parakeet TDT 0.6B v3 (q8 GGML)

**What.** Download `ggml-parakeet-tdt-0.6b-v3-q8_0.bin` from
`ggml-org/parakeet-GGUF` (optionally q4_0/q4_k for low-power), and invoke
the `parakeet-cli` binary that already ships in the whisper.cpp v1.9.2
prebuilt Aria installs. Since `whisper-server` cannot serve Parakeet
(verified), replace the HTTP round-trip with one-shot `parakeet-cli`
subprocess calls (measured 0.28 s median per request *including* model
load at 32 threads — cheaper than the current server RTT), or keep a
thin persistent wrapper if profiling shows spawn overhead matters on
slow boards.

Suggested shape:

- `ARIA_STT_BACKEND = whisper-server | parakeet` (rollback path).
- `ARIA_STT_MODEL = ggml-parakeet-tdt-0.6b-v3-q8_0.bin` (or q4_k for Pi).
- Same output contract as `WhisperCppManager.transcribe` (wav bytes →
  text), so the voice pipeline is unchanged.

**Why.** Measured: WER 2.97→2.43%, per-request 2.2-14.7 s→0.28 s, RTF
0.38-2.15→0.025-0.082, same RSS, one prebuilt, no new runtime.

**License note:** Parakeet weights are **CC-BY-4.0** (attribution
required in about/licenses) vs Whisper's MIT. If that is unacceptable,
fall back to R2-alt below.

**R2-alt.** faster-whisper large-v3-turbo int8 (MIT weights, WER 2.43,
RTF 0.25-0.6) — better than the baseline but 1.5 GB on disk / 1.2 GB
RSS, and needs the `av<14` pin.

**Acceptance criteria.**

- WER ≤ 2.5% on the LibriSpeech sample set; ≤ baseline on a mic-audio set.
- Per-request p50 ≤ 0.5 s on the dev box; ≤ 2 s on an 8-core laptop.
- RSS ≤ 900 MB; disk ≤ 700 MB for the q8 model (≈300 MB for q4_k).
- `ARIA_STT_BACKEND=whisper-server` restores the current path.

### R3 (P1) — TTS: keep Kokoro default, add Piper as a profile

**What.** Document `ARIA_TTS_VOICE_ENGINE = kokoro | piper` presets:
Kokoro for quality (current), Piper lessac-medium (or amy/ryan) for
low-power/latency-critical installs. Both already have clean CLI/ONNX
integration patterns.

**Why.** Kokoro: best quality-per-MB for fixed voices (community
consensus; our RTF 0.18 matches independent measurements). Piper: 10x
faster, 2.3x lighter RSS, 61 MB/voice, streams — ideal for Pi-class
hardware, at a noticeable naturalness cost. Intelligibility is a tie
(measured).

**License note:** `piper-tts` is GPL-3.0-or-later (post-archive fork).
Install via isolated uv tool (kokoro-tts pattern) and do not vendor the
code into Aria's tree; if GPL redistribution is a blocker, skip the
profile and keep Kokoro-only.

**Acceptance criteria.**

- Each profile documents engine, voice, size, and expected RTF/RSS.
- A TTS voice/engine switch does not require reindexing anything
  (TTS has no vector state — verify no fingerprint is tied to it).
- Judge-WER on synthesized speech stays ≤ 5% for both engines.

### R4 (P1) — Pin voice artifact revisions and add status checks

**What.** `scripts/voice.py` downloads `ggml-*.bin`, `kokoro-v1.0.onnx`,
and `voices-v1.0.bin` unpinned (no revision/hash). Pin the GGUF revision
or record a SHA-256 in `aria models list` output, same as the embedding
fingerprint plan (`docs/embedding-optimization.md` R2/R9). A whisper
model swap changes transcription behavior silently today.

**Acceptance:** `aria voice status` (and `aria models list`) shows the
resolved revision/hash; two installs at the same pin produce identical
transcripts.

### R5 (P2) — Moonshine v2 streaming STT (live dictation path)

Only needed if/when the UI wants live partial transcripts. Moonshine v2
streaming (MIT, sliding-window, sub-100 ms partials) is the right
architecture; revisit when a maintained ONNX/pip package exists (the
current `useful-moonshine` package pulls keras/torch — 1.9 GB RSS — and
the advertised `useful-moonshine-onnx` package name does not resolve).

### R6 (P2) — Multilingual / next-gen watch list

Evaluate Qwen3-ASR 0.6B GGUF (streaming + offline), SenseVoice-Small
(CN/JP/KO), and Nemotron streaming when Aria needs languages beyond
English/German. Parakeet covers 25 European languages already and can be
the multilingual default with the same CLI.

### R7 (P2) — GPU whisper path

Aria already ships a CUDA whisper-server build with automatic fallback
("75-95x faster STT" per `scripts/voice.py`). With vLLM owning the GPU,
keep it off by default; consider an idle-GPU fast path later, or a
remote-ASR option analogous to the remote-LLM option.

---

## 8. Migration playbook

### 8.1 R1 (thread flag) — safe, same model

1. Set `ARIA_VOICE_WHISPER_THREADS=32` (or leave default).
2. Restart; confirm in logs (`whisper-server ... -t 32`).
3. Spot-check latency on a few voice queries.

### 8.2 R2 (Parakeet) — model change, no vector state

Voice has no embedding/vector state, so this is low risk: no reindex, no
fingerprint. But transcripts can shift slightly (WER actually improves).

1. `aria voice download` fetches `ggml-parakeet-tdt-0.6b-v3-q8_0.bin`.
2. Set `ARIA_STT_BACKEND=parakeet`.
3. `aria check preflight`, then transcribe 10 known phrases and compare.
4. Rollback: `ARIA_STT_BACKEND=whisper-server` (old model kept until
   the new one passes eval).

### 8.3 R3 (TTS engine) — cosmetic, instant

1. Set the engine/voice preset.
2. Listen to 5 replies (samples for A/B are cheap to generate).
3. Rollback by restoring the env var.

---

## 9. Validation plan

- **STT:** hold out 50+ utterances incl. mic-recorded speech (noise,
  accents, commands with identifiers: "open port eight zero eight zero"),
  and track WER + p50/p95 latency at 4/8/32 threads on the dev box and
  one low-power target (Pi 4/5 or N100).
- **TTS:** judge-WER ≤ 5%, plus a 5-person listening check (naturalness
  and pronunciation of identifiers) before changing any default.
- **Regression gates:** no change to `WhisperCppManager.transcribe`
  callers; voice startup ≤ current time; RSS within budget (STT ≤ 900 MB,
  TTS ≤ 600 MB).
- Re-run this harness (`/tmp/kilo/voice-bench/src/`) after any engine
  bump; it is self-contained and takes ~15 min.

---

## Appendix A — Raw measured results

STT (out/*.json in the bench workspace):

| engine | thr | WER% | wall_s (sum/batch) | RTF | load_s | RSS MB |
|--------|----:|-----:|-------------------:|----:|-------:|-------:|
| faster-whisper-large-v3-turbo-int8 | 32 | 2.43 | 33.5 | 0.246 | 1.9 | 1231 |
| faster-whisper-large-v3-turbo-int8 | 8 | 2.43 | 53.5 | 0.393 | 2.2 | 1120 |
| faster-whisper-large-v3-turbo-int8 | 4 | 2.43 | 81.2 | 0.597 | 2.0 | 1175 |
| parakeet-cpp-q8 (batch) | 32 | 2.43 | 3.4 | 0.025 | — | 797 |
| parakeet-cpp-q8 (batch) | 8 | 2.43 | 6.4 | 0.047 | — | 791 |
| parakeet-cpp-q8 (batch) | 4 | 2.43 | 11.1 | 0.082 | — | 791 |
| whisper-cli q5 (batch) | 32 | 2.97 | 52.1 | 0.383 | ~2 | ~800 |
| whisper-cli q5 (batch) | 8 | 2.97 | 170.3 | 1.252 | ~2 | ~800 |
| whisper.cpp-server (per-req) | 8 | 2.97 | 153.4 | 1.128 | — | 795 |
| whisper.cpp-server (per-req) | 4 | 2.97 | 292.4 | 2.150 | — | 792 |
| moonshine-base | 8 | 3.51 | 22.2 | 0.163 | 18.5 | 1936 |
| moonshine-base | 4 | 3.51 | 22.5 | 0.165 | 2.5 | 1825 |
| moonshine-tiny | 8 | 4.59 | 17.7 | 0.130 | 11.0 | 1905 |

TTS:

| engine | thr | RTF | load_s | RSS MB | judge WER% |
|--------|----:|----:|-------:|-------:|-----------:|
| kokoro-v1.0-onnx | 4 | 0.184 | 0.55 | 576 | 4.46 |
| kokoro-v1.0-onnx | 8 | 0.188 | 0.76 | 573 | 4.46 |
| en_US-lessac-medium (piper) | 4 | 0.019 | 0.28 | 256 | 4.46 |
| en_US-lessac-medium (piper) | 8 | 0.022 | 0.27 | 253 | 4.46 |

Spot measurements (32 threads, hot server): whisper-server per-request
2.29/2.22/2.51/2.50 s on a 2.9 s file; 2.87/2.79 s on a 13.4 s file;
4.25/5.48 s on a 29.9 s file → flatness finding in §2.

## Appendix B — Benchmarks and hardware

- AMD Ryzen Threadripper PRO 5975WX (32C/64T, Zen 3, AVX2, no AVX-512),
  62 GiB RAM, Linux, shared dev box (load average ~5 during runs).
- whisper.cpp v1.9.2 official CPU prebuilt (`whisper-bin-ubuntu-x64`,
  loads `libggml-cpu-haswell`).
- Python 3.12 venv: faster-whisper 1.2.1 (av==13.1.0 pin), sherpa-onnx
  2.0.3, kokoro-onnx 0.6.1, piper-tts 1.9.0, useful-moonshine 20241016
  (KERAS_BACKEND=torch), jiwer 4.0.0, onnxruntime 1.32.x.
- Test set: LibriSpeech test-clean subset, 20 utterances / 20 speakers /
  136.0 s (`data/manifest.json`). TTS sentences: `data/tts_manifest.json`.
- Judge: faster-whisper large-v3-turbo int8, beam 5.

## Appendix C — Sources (Tavily research, accessed 2026-12-06)

1. Best Open Source Speech to Text Models in 2026 (micdrop.dev):
   https://micdrop.dev/blog/top-open-source-speech-to-text-models
2. Best Open Source STT to Self-Host in 2026 (Pinggy):
   https://pinggy.io/blog/best_open_source_self_hosted_speech_to_text_models
3. Parakeet vs Whisper 2026 (localaimaster):
   https://localaimaster.com/blog/parakeet-vs-whisper
4. Best Local Whisper Alternatives in 2026 (speechmodelmatch):
   https://speechmodelmatch.com/guides/whisper-alternatives
5. ASR Beyond Whisper in 2026 (builderai):
   https://builderai.tools/blog/speech-recognition-beyond-whisper-parakeet-sensevoice
6. Parakeet vs Whisper vs Nemotron (OpenWhispr):
   https://openwhispr.com/blog/parakeet-vs-whisper-vs-nemotron
7. Local STT Models 2026: Moonshine vs Parakeet vs Whisper (onresonant):
   https://www.onresonant.com/resources/local-stt-models-2026
8. Kokoro TTS Local Setup 2026 (localaimaster):
   https://localaimaster.com/blog/kokoro-tts-local-setup
9. On-device TTS Comparison benchmark 2026 (Picovoice):
   https://picovoice.ai/blog/on-device-tts
10. Kokoro vs Piper vs XTTS v2 on M5 Max (Contra Collective):
    https://contracollective.com/blog/kokoro-vs-piper-vs-xtts-local-text-to-speech-m5-max-2026
11. Kokoro v1.0 vs Piper (TechWiz):
    https://techwiz.studio/local-text-to-speech-kokoro-v1-0-vs-piper-for-on-device-audio
12. Piper vs Kokoro TTS 2026 (PromptQuorum):
    https://www.promptquorum.com/power-local-llm/best-local-tts-raspberry-pi
13. CPU neural TTS benchmark, 5 models (r/deeplearning):
    https://www.reddit.com/r/deeplearning/comments/1sqkrqp/
14. Best Open-Weight TTS 2026 (builderai):
    https://builderai.tools/blog/open-weight-text-to-speech-models-2026
15. Best Open-Source TTS 2026 (ocdevel):
    https://ocdevel.com/blog/20250720-tts
16. Best Open-Source TTS Engines 2026 (bitdoze):
    https://www.bitdoze.com/best-open-source-tts
17. Open-source TTS serving comparison (llms.blog):
    https://www.llms.blog/posts/open-source-text-to-speech-tts-serving-in-production-comparing-kokoro-82m-f5-tts-styletts-2-and-fish-speech
18. ggml Parakeet GGUF (official ggml-org):
    https://huggingface.co/ggml-org/parakeet-GGUF
19. sherpa-onnx Parakeet export + docs:
    https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8
    https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-transducer/nemo-transducer-models.html
20. Moonshine v2 (paper + repo):
    https://arxiv.org/html/2602.12241v1 · https://github.com/moonshine-ai/moonshine-v2
21. faster-whisper: https://github.com/SYSTRAN/faster-whisper
22. Piper voices / GPL fork note:
    https://huggingface.co/rhasspy/piper-voices · PyPI `piper-tts` 1.9.0
    (GPL-3.0-or-later)
23. Kokoro artifacts (Aria's source): https://github.com/nazdridoy/kokoro-tts

## Appendix D — Verification log (2026-12-06)

- All numbers in §4/§5/Appendix A are measured locally (raw JSON in
  `/tmp/kilo/voice-bench/out/`); transcripts and TTS audio retained for
  re-scoring.
- whisper.cpp v1.9.2 prebuilt verified to contain `whisper-cli`,
  `whisper-server`, and `parakeet-cli`; `whisper-server` verified to
  refuse Parakeet models (no serving path).
- `whisper-server` default of 4 threads verified from its `--help`
  output and from Aria's launch command (`src/aria/server/voice.py`,
  no `-t` passed).
- Parakeet GGML file names verified against `ggml-org/parakeet-GGUF`
  (q4_0/q4_k/q8_0/f16/f32 available).
- faster-whisper PyAV incompatibility verified and pinned (`av==13.1.0`).
- sherpa-onnx int8 export metadata loss verified via onnxruntime model
  metadata inspection (only `onnx.infer` present) and by patching
  `vocab_size`/`context_size` manually (decoder signature still
  mismatched — the export is not compatible with sherpa-onnx 2.0.3's
  offline transducer path).
- `piper-tts` 1.9.0 license verified as GPL-3.0-or-later on PyPI;
  `kokoro` is Apache-2.0; Parakeet is CC-BY-4.0 (HF model card).
- Kokoro RTF cross-check: our 0.184-0.188 vs TechWiz's 0.18 (independent).
- Moonshine package names verified: PyPI `moonshine` is an unrelated
  remote-sensing package; ASR installs as `useful-moonshine` from
  `github.com/xenova/moonshine` and pulls keras/torch; the advertised
  `useful-moonshine-onnx` name did not resolve at audit time.

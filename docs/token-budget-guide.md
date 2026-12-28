# Token Budget Configuration Guide

## How the Token Budget Works

Every LLM call has a fixed **context window** — a maximum number of tokens
the model can process at once. This window must accommodate **everything**
in a single request:

```
┌─────────────────────────────────────────────────────────┐
│                    CONTEXT WINDOW                        │
│                                                         │
│  ┌─────────────┐ ┌──────────┐ ┌──────────────────────┐ │
│  │   System     │ │  Memory  │ │     Scratchpad       │ │
│  │   Prompt     │ │ (recent  │ │  (tool calls within  │ │
│  │   + Tools    │ │  history │ │   a single agent     │ │
│  │              │ │  buffer  │ │   turn — accumulates │ │
│  │  ~8-12k     │ │  + mem   │ │   tool results)      │ │
│  │  tokens      │ │  blocks) │ │                      │ │
│  └─────────────┘ └──────────┘ └──────────────────────┘ │
│                                                         │
│  ┌─────────────────────────────────────────────────────┐│
│  │              Output Reservation (max_tokens)         ││
│  │                    8,192 tokens                      ││
│  └─────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────┘
```

### Components

| Component | What it is | Typical size | Configurable? |
|---|---|---|---|
| **System prompt** | Agent instructions, tool schemas, runtime extras | 8-12k tokens | Via agent markdown files |
| **Memory** | Recent history buffer + memory blocks (vector retrieval) | `CHAT_CONTEXT_SIZE × TOKEN_LIMIT_RATIO` | ✅ `TOKEN_LIMIT_RATIO` |
| **Scratchpad** | Tool call results accumulated during a single agent turn | Compacts when prompt exceeds 60% of served window | ✅ `ARIA_SCRATCHPAD_COMPACTION_THRESHOLD` |
| **Output** | Tokens reserved for the model's response | 8,192 tokens | `max_tokens` in LLM factory |

When the prompt (history + scratchpad) crosses
`ARIA_SCRATCHPAD_COMPACTION_THRESHOLD` (default `0.60`) of the served window,
the oldest tool results are saved to `storage/context_output/` and replaced
by a short head/tail preview, so tool outputs keep the protocol valid while
staying bounded.

### The Key Formula

```
Effective context = served window from endpoint /models (fallback: CHAT_CONTEXT_SIZE)

Memory token_limit = min(CHAT_CONTEXT_SIZE, Effective context) × TOKEN_LIMIT_RATIO

Chat history buffer = token_limit × CHAT_HISTORY_TOKEN_RATIO  (~50%)
Memory blocks       = token_limit × (1 - CHAT_HISTORY_TOKEN_RATIO)  (~50%)

Available for scratchpad = Effective context
                         - Memory token_limit
                         - System prompt (~10k)
                         - Output (max_tokens = 8,192)
```

> ⚠️ **`CHAT_CONTEXT_SIZE` is a fallback, not a guarantee.** Aria reads
> the window your engine actually serves from its `/models` payload and
> uses that for the context meter, scratchpad pressure, and memory budget.
> If your engine serves a smaller window than expected (model cap, GPU
> KV-cache limit, or remote provider limit), set `CHAT_CONTEXT_SIZE` and
> `TOKEN_LIMIT_RATIO` so the memory budget stays usable.

### How to Avoid Budget Collapse

| Symptom | Cause | Fix |
|---|---|---|
| Agent forgets the previous turn | `token_limit` < ~3k | Check the served context window, raise `TOKEN_LIMIT_RATIO`, or use a larger-context model |
| Buffer < 1 message pair (~500 tok) | `token_limit × CHAT_HISTORY_TOKEN_RATIO` too small | Increase `CHAT_HISTORY_TOKEN_RATIO` to 0.50 or higher, or use a smaller model |
| Retrieved context dropped entirely | Retrieved tokens > `token_limit` → `atruncate()` returns `None` | Ensure `token_limit` comfortably exceeds expected retrieval size (~5k+) |

---

## Embeddings-First Architecture

Aria uses an **embeddings-first** approach to conversation memory. Instead
of keeping large amounts of raw message text in context, it relies on
semantic retrieval:

1. The **most recent turns** (default ~50% of `token_limit`) are kept as
   raw text in the chat history buffer — typically ~8-10 interactions
2. When the buffer fills, oldest messages are **flushed to a vector
   memory block** (`VectorMemoryBlock`) which stores them in ChromaDB
3. On each `aget()`, the vector block is queried and the most relevant
   old messages are injected as system context

This means the LLM mostly sees **retrieved context** (relevant old
messages), not raw conversation history. Old messages are preserved in
Chroma; each recalled message is capped to ~800 characters before
injection so a long old answer cannot fill the budget. They are *not*
compressed into derived facts — the original text is what is retrieved.

> ⚠️ **Do not lower `CHAT_HISTORY_TOKEN_RATIO` below ~0.50.** A
> smaller buffer drives the waterfall to flush on every turn, paying
> a CPU embedding batch on the UI critical path. Keep `--chat_history_token_ratio`
> at 0.50 or higher and rely on the vector block for older context.
> (A startup warning is logged when the ratio is set below 0.30.)

### Why embeddings-first?

- **Predictable context usage** — the buffer stays small regardless of
  conversation length
- **More room for tool calls** — scratchpad gets ~60% of the context
  window instead of being squeezed by a large history buffer
- **Better long-term recall** — vector retrieval surfaces relevant old
  messages on demand, rather than dumping all recent text

### Configuring the buffer size

The chat history buffer size is controlled by `CHAT_HISTORY_TOKEN_RATIO`
(default `0.50`):

```bash
# In .env
CHAT_HISTORY_TOKEN_RATIO=0.50  # 50% of token_limit → ~8-10 interactions
```

- **Lower ratio** (e.g., 0.30) → Fewer recent interactions as text —
  more frequent flushes of older messages to the vector block
  (**avoid** — each flush costs a CPU embedding batch on the UI
  thread)
- **Higher ratio** (e.g., 0.70) → More recent interactions in raw text
  — less scratchpad room but more immediate context

---

## What is `TOKEN_LIMIT_RATIO`?

This controls how much of the context window is reserved for **Memory**
(the recent history buffer + memory blocks combined). The rest is
available for the system prompt, scratchpad (tool call accumulation),
and output.

- **Higher ratio** (e.g., 0.85) → More total memory budget → More room
  for vector retrieval results and facts
- **Lower ratio** (e.g., 0.50) → Less memory → More scratchpad room
  for complex tool-call loops

### How Memory Works

Memory uses a **waterfall** approach:

1. Recent messages stay in the **chat history buffer** (default 50% of
   `token_limit`, ~8-10 interactions)
2. When the buffer fills, oldest messages are **flushed to the vector
   memory block** (`VectorMemoryBlock`), which stores them in ChromaDB
   for semantic retrieval
3. On each `aget()`, the vector block is queried and the most relevant
   old messages are injected as system context

This means the **original old messages** are preserved (in Chroma) and
recalled with a per-message character cap. The `token_limit` controls the
*total memory budget*, while `CHAT_HISTORY_TOKEN_RATIO` controls how much
of that goes to raw recent text vs. the vector block.

---

## Context Budget Examples

> Context sizes below are illustrative — your engine determines the window it
> serves. Aria records the served window from `GET /models` at startup and
> falls back to `CHAT_CONTEXT_SIZE` only when it advertises none.

### Example: 131k context

| Parameter | Value | Notes |
|---|---|---|
| `CHAT_CONTEXT_SIZE` | `131072` | Fallback if the endpoint advertises none |
| `TOKEN_LIMIT_RATIO` | `0.50` | Balanced — room for memory and scratchpad |
| `CHAT_HISTORY_TOKEN_RATIO` | `0.50` | Keeps ~8-10 interactions as raw text |

| Component | Tokens | % |
|---|---|---|
| Memory (`token_limit`) | 65,536 | 50% |
| ↳ Chat history buffer | ~32,768 | ~50% of memory |
| ↳ Vector memory block | ~32,768 | ~50% of memory |
| System prompt + tools | ~10,000 | 8% |
| Output (`max_tokens`) | 8,192 | 6% |
| **Scratchpad (available)** | **~47,344** | **36%** |

### Example: 262k context

| Parameter | Value | Notes |
|---|---|---|
| `CHAT_CONTEXT_SIZE` | `262144` | Fallback if the endpoint advertises none |
| `TOKEN_LIMIT_RATIO` | `0.50` | Balanced |
| `CHAT_HISTORY_TOKEN_RATIO` | `0.50` | Keeps ~8-10 interactions as raw text |

| Component | Tokens | % |
|---|---|---|
| Memory (`token_limit`) | 131,072 | 50% |
| ↳ Chat history buffer | ~65,536 | ~50% of memory |
| ↳ Vector memory block | ~65,536 | ~50% of memory |
| System prompt + tools | ~10,000 | 4% |
| Output (`max_tokens`) | 8,192 | 3% |
| **Scratchpad (available)** | **~112,880** | **43%** |

---

## Tuning Tips

### Maximizing conversation length

1. **Set `CHAT_HISTORY_TOKEN_RATIO` to 0.50** — keeps recent history in
   raw text, reducing per-turn flush cost; lower values reduce the
   buffer further and trigger the embedding waterfall on every turn
2. **Increase `CHAT_CONTEXT_SIZE`** — larger context = more total room
   for vector retrieval results
3. **Use `ax memory`** for facts worth keeping across sessions
4. **Keep messages concise** — shorter messages = better embeddings

### Maximizing tool-call capacity

1. **Lower `TOKEN_LIMIT_RATIO`** (e.g., 0.50) — less memory budget =
   more scratchpad room
2. **Keep `CHAT_HISTORY_TOKEN_RATIO` at 0.50** — balance between raw
   text and vector retrieval (do not lower this — it drives per-turn
   flushing)
3. **Use chunked `read_file`** — never dump entire files into context
4. **Convert HTML to markdown** — reduces tokens by 85-90%
5. **Use `search_files` before `read_file`** — find what you need first

### Warning signs

| Symptom | Cause | Fix |
|---|---|---|
| `400: context length exceeded` | Total tokens > model limit | Lower `TOKEN_LIMIT_RATIO` or `CHAT_CONTEXT_SIZE` and match your engine's served window |
| Agent forgets the previous turn | Served context / `token_limit` too small | Check `aria server status` / endpoint window; raise `TOKEN_LIMIT_RATIO` |
| Agent loses old context | `token_limit` too small → retrieved content dropped by `atruncate()` | Increase `token_limit` (smaller model or higher `TOKEN_LIMIT_RATIO`) |
| Agent loops on tool calls | Scratchpad overflow | Lower `MAX_ITERATIONS`, add tool output truncation |
| Slow responses | Context too large for your engine | Lower `CHAT_CONTEXT_SIZE` or use a smaller model/engine config |

---

## How `CHAT_CONTEXT_SIZE` Interacts with Your Engine

Your engine chooses its own `max_model_len` / context setting. Aria reads
the window the endpoint actually serves from its `GET {CHAT_OPENAI_API}/models`
payload at startup and records it:

```
.env: CHAT_CONTEXT_SIZE = 262144
  → engine serves max_model_len = 131072
  → Aria records 131072 and uses it for budget calculations
  → CHAT_CONTEXT_SIZE remains the fallback only if /models advertises nothing
```

**Always keep `CHAT_CONTEXT_SIZE` aligned** with what your engine serves so
preflight estimates stay honest. A mismatch no longer overfills Memory,
because Aria caps the memory budget at `served window × TOKEN_LIMIT_RATIO`
when that is smaller than the configured budget.

---

## Environment Variables Reference

| Variable | Default | Description |
|---|---|---|
| `CHAT_CONTEXT_SIZE` | `65536` | Fallback context window when the endpoint advertises none |
| `TOKEN_LIMIT_RATIO` | `0.25` | Fraction of context window reserved for Memory (history + blocks) |
| `CHAT_HISTORY_TOKEN_RATIO` | `0.50` | Fraction of Memory budget for recent raw messages (~8-10 interactions) |
| `ARIA_SCRATCHPAD_PRESSURE_THRESHOLD` | `0.40` | Fraction of served window where the agent is warned to consolidate |
| `ARIA_SCRATCHPAD_COMPACTION_THRESHOLD` | `0.60` | Fraction of served window where oldest tool results are compacted |

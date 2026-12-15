# Aria Startup Guide

This guide covers first-run setup, the terminal assistant, and the headless API.

## Prerequisites

- Python 3.12+
- `uv` (recommended) or `pip`
- 16 GB+ system RAM
- GPU with 8 GB+ VRAM for local vLLM (or a remote OpenAI-compatible endpoint)

## First run

```bash
uv sync
aria init
```

`aria init` detects hardware, chooses local vLLM or a remote endpoint, installs
the optional binaries, downloads models, writes `.env`, and creates the native
SQLite schema. It is idempotent; re-running preserves your `.env` edits.

Non-interactive and remote examples:

```bash
aria init --non-interactive
aria init --mode remote --remote-url https://api.openai.com/v1 \
  --api-key sk-... --model gpt-4o
aria init --dry-run
```

The first successful init writes `$ARIA_HOME/.init-completed.json`; the `aria`
and `ax` entry points refuse non-init commands until it exists.

## Chat

```bash
aria chat                 # Textual TUI
aria chat --plain         # inline Rich/prompt_toolkit REPL
aria chat --continue      # resume the most recent thread
aria chat --thread <id>   # resume a specific thread
```

One-shot and scripted use:

```bash
aria ask "summarize the attached report" --file report.pdf
aria ask "research solid-state batteries" --json
```

Thread management:

```bash
aria threads list
aria threads show <id>
aria threads export <id> --output thread.md
aria threads delete <id> --yes
```

## Headless API

```bash
aria server run       # foreground
aria server start     # background
aria server status
aria server stop
```

The service listens on `http://localhost:9876` by default:

| Endpoint | Purpose |
|:---------|:--------|
| `GET /health` | Health and startup status |
| `GET /v1/threads` | List threads |
| `POST /v1/threads` | Create a thread |
| `GET /v1/threads/{id}` | Fetch a thread with messages, tool runs, and artifacts |
| `DELETE /v1/threads/{id}` | Delete a thread |
| `POST /v1/threads/{id}/messages` | Stream a turn as Server-Sent Events (`steer: true` injects into the running turn; `409` if a turn is already active) |

The API always requires `Authorization: Bearer <token>` — the expected
token is `ARIA_API_TOKEN` when set, else the `ARIA_AUTH_SECRET` that
`aria init` generates; with neither configured, protected endpoints fail
closed with `503`. `/health` is the only unauthenticated endpoint. The API
streams the same typed events the TUI consumes.

Threads are scoped to the requesting user. Send an `x-aria-user` header
with a stable identifier (e.g. `x-aria-user: alice`) on every request;
each identifier sees only its own threads, and per-user tool state
(memory) is namespaced under the same id. Omit the
header for a shared default user, and note that multi-user deployments
should always send it — without it all callers share one namespace.

## Runtime lifecycle

`aria.core.lifecycle.startup()` performs, in order:

1. Logging/tracing and the native conversation store.
2. Embeddings load (concurrent with vLLM).
3. Local vLLM start (or adopt an already-healthy server) / remote probe.
4. Chat LLM client, ChromaDB, and orphaned-collection cleanup.
5. Agent workflow and prompt enhancer.
6. Browser and knowledge-hub services.

`shutdown()` drains memory, stops browser/vLLM, disposes the store, and
removes log sinks. The CLI and API both call these functions.

## Data layout

```
~/.aria/
├── workspace/      agent workspace (uploads, reports, citations)
├── bin/            downloaded binaries
├── venvs/          isolated vLLM/docling environments
├── logs/           runtime logs
├── models/         model files
├── db/             aria.db + chromadb
├── knowledge/      knowledge-hub documents
├── storage/        tool file storage
└── processes.json  background jobs started with ax processes
```

## Troubleshooting

- **Legacy database error** — the new store does not migrate the Chainlit
  schema. Delete `~/.aria/db/aria.db` and `~/.aria/db/chromadb/` (or use a
  fresh `ARIA_HOME`), then rerun `aria init`.
- **vLLM not healthy** — run `aria llm status` / `aria llm install`, or set
  `ARIA_VLLM_REMOTE=true` and configure `CHAT_OPENAI_API`.
- **Logs** — `~/.aria/logs/debug.log`, `tools.log`, and the vLLM logs.
- **Preflight** — `ax doctor preflight`.

## Entry points

| CLI | Purpose |
|:----|:--------|
| `aria` | Assistant (`chat`, `ask`, `threads`) + management |
| `ax` | Agent-facing tool dispatcher (browser, knowledge, memory, processes, python, web, …) |

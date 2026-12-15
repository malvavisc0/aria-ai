<div align="center">

# 🧠 Aria

**Your local AI assistant with a unified tool-driven architecture**

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![CI](https://github.com/malvavisc0/aria-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/malvavisc0/aria-ai/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/aria-ai)](https://pypi.org/project/aria-ai/)
[![Docker](https://img.shields.io/badge/docker-ghcr.io%2Fmalvavisc0%2Faria--ai--cuda-2496ED?logo=docker&logoColor=white)](https://github.com/malvavisc0/aria-ai/pkgs/container/aria-ai-cuda)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

*Run a local AI assistant in your terminal, with a CLI and headless API*

</div>

---

## ✨ Features

| | Feature | Description |
|:--|:--------|:------------|
| 🎯 | **Unified Tool Architecture** | Centralized registry of named tools + an `ax` dispatcher routing to 10 domain families (37 commands) |
| 🖥️ | **Terminal-first** | Textual TUI, plain REPL, one-shot CLI, and headless API |
| 🤖 | **Local LLM Support** | Run models locally with vLLM (GPU-accelerated inference with GPTQ/AWQ quantization) |
| 🌐 | **Browser Automation** | Obscura self-contained headless browser with CDP/Playwright, rendering, and screenshots |
| 🔒 | **Privacy First** | Your data stays on your machine |
| 🌐 | **Web & Academic Research** | Web search, arXiv/PubMed/Semantic Scholar, video transcripts, and more |
| 🔬 | **Deep Research** | `ax(family="research", command="run")` plans sub-questions, searches web + papers + your documents, fetches open-access full text, verifies quotes, audits citations, and writes a cited report |
| 💻 | **Code Execution** | Safe Python sandbox and shell commands |
| 📊 | **Knowledge & Memory** | Hybrid RRF retrieval + in-process reranker, verified citations, automatic memory capture with a TUI browser |
| ⏳ | **Background Jobs & Briefs** | Long crawls, downloads, and scheduled research briefs keep going after Aria replies (`ax processes`, `ax(family="research", command="schedule_add")`) |
| 📄 | **Document Conversion** | Convert office/HTML/PDF uploads to markdown on demand via `ax(family="documents", command="convert")` (MarkItDown + optional local Granite-Docling for scanned PDFs) |
| 🔌 | **MCP Integration** | Connect stdio, SSE, and streamable-HTTP MCP servers from the CLI, TUI, and API |
| 🔧 | **CLI Tool Commands** | Domain-specific CLI commands for web, memory, processes, knowledge, and more |

---

## 🚀 Quick Start

### Option A — Run from source

> **Breaking change in v0.5.0:** the browser UI and desktop GUI are gone,
> and chat history is **not** migrated. Before the first run, delete the
> old database (`rm -rf ~/.aria/db/aria.db ~/.aria/db/chromadb/` — or point
> `ARIA_HOME` at a fresh directory), run `aria init`, re-add accounts with
> `aria users add` if you used multi-user mode, then start `aria chat`.
> Threads now live in a fresh native store; the old Chainlit database is
> refused with a reset hint if left in place.

```bash
git clone git@github.com:malvavisc0/aria-ai.git
cd aria-ai
uv sync   # pins CPU-only torch automatically (embeddings run on CPU; vLLM has its own isolated CUDA venv)
aria init            # detect hardware, install binaries, download models (run once)
aria chat            # Textual TUI; use --plain for the inline REPL
```

`aria init` walks you through setup: it detects your GPU, picks a chat
mode (local vLLM when an NVIDIA GPU is present, or a remote
OpenAI-compatible endpoint), installs vLLM/Obscura/docling as
appropriate, and downloads the required models. Re-running it is safe —
every step is idempotent and your `.env` customizations are preserved.

### Option B — Install from PyPI

```bash
pip install aria-ai
aria init
aria chat
```

### Option C — One-shot and scripted use

```bash
aria ask "summarize the attached report" --file report.pdf
aria ask "research solid-state batteries" --json
```

### Option D — Docker (CUDA)

```bash
docker run --gpus all -p 9876:9876 -v ./data:/app/data ghcr.io/malvavisc0/aria-ai-cuda:latest
curl http://localhost:9876/health
```

The container entrypoint runs `aria init --non-interactive` on every boot
(idempotent — a populated `/app/data` volume makes it a no-op) before
`aria server run`, so a fresh volume is bootstrapped automatically. The
container runs the headless FastAPI service; use `aria chat` locally or
call the API.

---

## 🤖 Agent System

Aria uses a **tool-first architecture** centered around one primary agent with a centralized tool registry. The agent registers its core and file tools directly and routes every domain task through a single **`ax` dispatcher**. Long-running jobs start as background processes and keep running after Aria replies.

### How It Works

```
User Request → Aria → Registry-selected tools → Response
                ↓ (long jobs)
            ax processes start → Background process → Output file + log
```

Aria evaluates each request, keeps core capabilities available by default, and pulls in domain-specific tools only when the task requires them. Work that takes more than about 30 seconds and doesn't need watching (crawls, downloads, batch conversions) starts as a background job: Aria reports its name and returns control, and the TUI's session panel shows it until it finishes.

---

## 🛠️ Tools

Aria registers a small set of named tools and route everything else through a single **`ax` dispatcher**. Tool loading is managed by a centralized registry (`src/aria/tools/registry.py`).

**Registered tools** — called directly by the agent:

| Group | Tools |
|:------|:------|
| 🧠 Core | `shell` |
| 📁 Files | `read_file`, `write_file`, `edit_file`, `search_files` |
| 🔀 `ax` | The dispatcher above — routes to the domain families below |

**`ax` domain families** — 10 families, 37 commands (call `ax help` in-app to list them live):

| Family | Commands |
|:-------|:---------|
| `web` | search, academic, fetch, youtube |
| `browser` | visit, click, screenshot, close |
| `memory` | store, recall, search, list, update, delete |
| `knowledge` | status, search, reindex |
| `research` | run, schedule_add, schedule_list, schedule_remove, schedule_pause, schedule_resume |
| `http` | request |
| `python` | run |
| `processes` | start, stop, status, logs, list, restart, signal |
| `documents` | convert, extract, status |
| `mcp` | list, call |

Domain tools are also available as CLI commands via `ax` (e.g., `ax web search`, `ax browser visit`, `ax memory store`, `ax python run`).

For the full inventory with parameter reference, see [`docs/tools-inventory.md`](docs/tools-inventory.md).

---

## 📦 Installation

### Prerequisites

- Python 3.12 or higher
- `uv` package manager (recommended)
- Git
- **16 GB+ system RAM**
- **GPU with 8 GB+ VRAM** (8 GB minimum; 12 GB+ recommended) — *only for local LLM inference.* With no GPU, point Aria at a remote OpenAI-compatible endpoint via `ARIA_VLLM_REMOTE=true`. The `aria-ai-arm64` image provides the no-GPU layout for Raspberry Pi and other ARM boards.

> See [`docs/memory-requirements.md`](docs/memory-requirements.md) for detailed VRAM/RAM breakdown per model.

### Install

```bash
# Clone the repository
git clone git@github.com:malvavisc0/aria-ai.git
cd aria-ai

# Install dependencies
uv sync   # CPU-only torch pinned automatically via [tool.uv] index
```

### First Run

Run `aria init` once to bootstrap ARIA_HOME, detect your hardware, pick a
chat mode, and install/download everything needed:

```bash
aria init            # interactive: detect, ask mode, install, download
aria init --mode remote --remote-url https://api.openai.com/v1 --api-key sk-... --model gpt-4o
aria init --dry-run  # print the plan, change nothing
aria init --non-interactive  # derive everything from env vars (Docker)
```

Then start chatting:

```bash
aria chat            # Textual TUI
aria ask "..."       # One-shot
ax doctor preflight   # Verify installation
```

---

## 💻 CLI Commands

Aria ships with two CLI entry points:

| CLI | Purpose | Commands |
|:----|:--------|:---------|
| `aria` | Assistant + management | Ask, browser, chat, config, documents, init, knowledge, llm, mcp, models, server, storage, system, threads, users |
| `ax` | Agent Experience CLI | Browser, doctor, knowledge, memory, processes, python, web |

### `aria` — Management CLI

Human-facing commands for infrastructure and system management.

```bash
# Setup (run once before starting the server)
aria init               # Bootstrap, detect hardware, install binaries, download models
aria init --mode remote # Configure a remote OpenAI-compatible endpoint

# Assistant
aria chat              # Textual TUI (--plain for the inline REPL)
aria ask "question"    # One-shot answer
aria threads list      # List threads
aria threads show ID   # Inspect a thread
aria threads export ID # Export a thread as markdown
aria threads delete ID # Delete a thread

# API service
aria server run       # Run in foreground (preflight verifies, then serves)
aria server start     # Start in background (no auto-install — run `aria init` first)
aria server stop      # Stop the service
aria server status    # Check status

# Inference engine
aria llm install         # Build isolated vLLM venv + install pinned wheel
aria llm install --version 0.35.0  # Install a specific pinned release
aria llm update          # Recreate the isolated venv at the latest PyPI release
aria llm status          # Check installation status, version, venv path, and endpoint health
aria llm info            # Show vLLM configuration details
aria llm start           # Start the vLLM server
aria llm stop            # Stop the vLLM server
aria llm restart         # Restart only the vLLM server (no API side effects)
aria llm uninstall       # Remove the isolated vLLM venv

# Browser
aria browser download     # Download the Obscura headless browser
aria browser status       # Check Obscura installation

# Model management
aria models download      # Download a model from Hugging Face
aria models list          # Show configured models and download status

# User management
aria users list           # List users
aria users add            # Add new user
aria users reset          # Reset user password
aria users edit           # Update user details
aria users delete         # Delete a user
aria users clean          # Delete a user's stored chats

# MCP servers (CLI/TUI/API)
aria mcp list                                  # List configured MCP servers
aria mcp add fs --command "uvx mcp-server-fs ~"  # Add a stdio server
aria mcp add remote --url "https://mcp.example.com/mcp"  # Add a remote server
aria mcp remove fs                             # Remove a server

# System info
aria system info          # Full system overview
aria system gpu           # GPU information
aria system vram          # VRAM details
aria system nvlink        # NVLink connectivity between GPUs
aria system hardware      # Host hardware summary as JSON

# Configuration
aria config show          # Show current config
aria config paths         # Show configured paths
aria config database      # Show database info
aria config api           # Show API endpoints
aria config optimize      # Tune .env context/KV settings for your hardware
```

### `ax` — Agent Experience CLI

Agent-facing commands for research, knowledge, code execution, and workflow management.

```bash
# Web research
ax web search "query"         # Web search
ax web fetch "url"            # Fetch URL content
ax web youtube "url"          # Fetch a YouTube transcript

# Browser
ax browser visit "url"        # Open a page (stays open for click)
ax browser click "selector"   # Click an element
ax browser screenshot         # Capture the page as PNG
ax browser close              # Close the page

# Memory (facts)
ax memory store "key" "v"     # Store a fact
ax memory recall "key"        # Retrieve a fact

# Knowledge hub — enable with ARIA_KNOWLEDGE_ENABLED=true
# Add files under ~/.aria/knowledge (or ARIA_KNOWLEDGE_DIR)
ax knowledge search "query"   # Autonomous retrieval with citations
aria knowledge status         # Index status
aria knowledge reindex        # Index new/changed documents
aria knowledge reindex --force
# Reranking is enabled by default and runs in-process (ARIA_KNOWLEDGE_RERANK_ENABLED)

# Python
ax python run "code"          # Execute Python code

# Processes & checks
ax processes list             # List background processes
ax doctor preflight            # Verify installation
```

Deep research (`run`, `schedule_add`, `schedule_list`) and academic search are
agent tool families, not `ax` CLI subcommands: the agent calls
`ax(family="research", command="run")` or `ax(family="web", command="academic")`,
and the chat accepts `/research <question>`.

---

## 🖥️ Terminal UI

`aria chat` opens the Aria notebook: a focused reading column with streaming
Markdown, collapsible tool activity, numbered sources, and `@path` attachments.

```bash
aria chat              # Textual TUI
aria chat --plain      # inline Rich REPL
aria chat --continue   # resume the most recent thread
```

Use `Ctrl+K` for commands and starter prompts, `Ctrl+B` for threads, `Ctrl+N`
for a new thread, `Ctrl+O` for activity, and `Ctrl+J` to inspect an answer's
sources and files. The composer is multiline: `Enter` sends, while
`Shift+Enter` or `Alt+Enter` adds a line. The **Enhance** button (hidden on
narrow terminals) or `Ctrl+E` rewrites the draft in place with the prompt
enhancer, and `/enhance` toggles enhancement for the next send. Armed
knowledge or enhancement modes stay visible as **◆ Knowledge** / **✦ Enhance**
chips above the composer until the turn starts. `Ctrl+T` previews the Aria Ink, Paper, Sage, and Mono
themes, including system light/dark detection; `^R` renames the current
thread. Press `?` or `F1` for the full keyboard reference. While a turn runs, the primary button becomes **Stop**
(`Ctrl+C` also cancels). A failed turn keeps its partial answer and offers
**Retry** (or press `r`). Long threads open on the latest page; **Load earlier
messages** at the top fetches the previous page. The session panel shows chat endpoint health
(`✓ endpoint host`, `! endpoint host` when the server rejects the API key,
or `? endpoint host` when a probe is inconclusive), context as a charge gauge
(`◈ 18k/128k  █▏░░░░░░░░ 14%`), and the last turn's approximate decode
speed (`◷ 43 tok/s`). Turns fail fast when the connection is refused or the
API key is rejected; a slow probe never blocks a turn by itself. It keeps
failures visible while folding healthy tools
behind **N more tools**. Evidence and Activity hints appear only
when they apply. On narrow terminals, the Threads drawer opens over the
transcript, the wordmark hides, and the model block compacts to **N fixes**.
Press `F2` or choose **Capabilities** from `Ctrl+K` to see which tools and
integrations are loaded, disabled, or not yet checked. The inspector does not
start services or run health checks. Press `F3` or choose **Knowledge** to
manage indexed documents: add a path, remove a file, reindex, or force a
full reindex. Use `/knowledge on` or **Knowledge for next turn** from `Ctrl+K`
to ground the next reply in indexed documents. Press `F4` or choose **Memory**
to browse and delete the facts Aria has stored about you. `/research <question>`
runs the deep-research pipeline and writes a cited report to the workspace.

## 🌐 Headless API

`aria server start` runs the FastAPI service on `http://localhost:9876`.

| Endpoint | Purpose |
|:---------|:--------|
| `GET /health` | Health and startup status |
| `GET /v1/threads` | List threads |
| `POST /v1/threads` | Create a thread |
| `GET /v1/threads/{id}` | Fetch a thread with messages, tool runs, and artifacts |
| `DELETE /v1/threads/{id}` | Delete a thread |
| `POST /v1/threads/{id}/messages` | Stream a turn as Server-Sent Events (`steer: true` injects into the running turn; `409` if a turn is already active) |

The API always requires a bearer token: `aria init` generates
`ARIA_AUTH_SECRET`, or set `ARIA_API_TOKEN` to use a separate API token.
Send `Authorization: Bearer <token>`; only `/health` is unauthenticated. The
API streams the same typed `TurnEvent` values the TUI consumes.

---

## 🐳 Docker

### Quick start

```bash
# NVIDIA / CUDA
docker run --gpus all -p 9876:9876 -v ./data:/app/data ghcr.io/malvavisc0/aria-ai-cuda:latest

# ARM64 (Raspberry Pi and similar boards — remote LLM or CPU-only)
# Requires a configured .env with ARIA_VLLM_REMOTE=true (see Docker Compose).
docker run -p 9876:9876 -v ./data:/app/data -v ./.env:/app/.env:ro ghcr.io/malvavisc0/aria-ai-arm64:latest
```

### Docker Compose

```bash
# Copy and configure environment. Start from the generic template at
# src/aria/.env.example, or from a VRAM-tuned preset in docs/env/.
cp src/aria/.env.example .env
#   e.g. for a 16 GB GPU use the tuned preset instead:
#   cp docs/env/.env.16gb.example .env

# NVIDIA / CUDA
docker compose up -d

# ARM64 (Raspberry Pi and similar boards)
docker compose up -d aria-arm64
```

| Image | Base | GPU |
|-------|------|-----|
| `ghcr.io/malvavisc0/aria-ai-cuda:latest` | vLLM (CUDA/CPU) | NVIDIA |
| `ghcr.io/malvavisc0/aria-ai-arm64:latest` | Debian (no vLLM) | None — remote or CPU-only |

> **First run:** the container auto-generates an `ARIA_AUTH_SECRET` and
> persists it to the data volume. The ARM64 image has no vLLM, so its
> `.env` must set `ARIA_VLLM_REMOTE=true` plus `CHAT_OPENAI_API` and
> `CHAT_MODEL`. Create a login user in the running container:
> ```bash
> docker exec -it aria aria users add --identifier admin@example.com --name "Admin" --role admin       # CUDA
> docker exec -it aria-arm64 aria users add --identifier admin@example.com --name "Admin" --role admin # ARM64
> ```

---

## ⚙️ Configuration

Aria uses environment variables stored in `$ARIA_HOME/.env` (defaults to
`~/.aria/.env`):

```bash
# Runtime data lives under ~/.aria (override with ARIA_HOME)
#ARIA_HOME=~/.aria
ARIA_AUTH_SECRET=<auto-generated>

# Chat model — aria init picks the tier that matches your VRAM
# (see docs/env/.env.*gb.example for the per-tier model/context)
CHAT_MODEL = Qwen3.8-4B-Distill
CHAT_MODEL_PATH = OpenTensorLab/Qwen3.8-4B-Distill-W4A16-AutoRound
CHAT_CONTEXT_SIZE = 65536

# Embeddings model (CPU ONNX int8 by default; torch is the rollback)
EMBEDDINGS_MODEL = bge-small-en-v1.5
EMBED_MODEL_PATH = BAAI/bge-small-en-v1.5
ARIA_EMBEDDINGS_BACKEND = onnx
ARIA_EMBEDDINGS_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
ARIA_EMBEDDINGS_DTYPE = float32
EMBEDDINGS_CONTEXT_SIZE = 8192

# vLLM engine (blank values are auto-calculated at launch)
ARIA_VLLM_QUANT =
ARIA_VLLM_GPU_MEMORY_UTILIZATION =

# vLLM isolated venv (advanced overrides)
#ARIA_VLLM_VERSION = 0.35.0          # pinned PyPI release tag
#ARIA_VLLM_VENV = /opt/vllm          # use a pre-existing venv (Aria won't create/delete it)
#ARIA_VLLM_REMOTE = true            # skip local process mgmt (external server)
```

> **Upgrading from an in-`.venv` vLLM install (before the detach)**
> vLLM is now an **external tool** installed into an isolated venv at
> `~/.aria/venvs/vllm` (Aria's own dependency tree no longer imports it).
> A vLLM copy left in Aria's `.venv` from before the detach is ignored at
> runtime. Reclaim the multi-GB CUDA/torch stack by pruning Aria's `.venv`
> (see the CPU-torch pin note below), then install the isolated copy with
> `aria llm install`.

> **Reclaiming unused CUDA wheels from Aria's `.venv` (CPU-torch pin)**
> Aria's venv now installs CPU-only torch — embeddings run on CPU by default
> (`device="cpu"`), so the multi-GB CUDA/torch wheel set was loaded but
> never used. This is enforced automatically via the `[tool.uv]` pytorch-cpu
> index in `pyproject.toml`; plain `uv sync` resolves `torch==+cpu`. An
> existing `.venv` still holds the old CUDA wheels after re-syncing; prune
> them explicitly:
> ```bash
> uv pip uninstall torch nvidia-cuda-runtime nvidia-cudnn-cu13 \
>     nvidia-cusparselt-cu13 nvidia-nccl-cu13 nvidia-nvshmem-cu13 \
>     cuda-toolkit cuda-bindings triton
> uv sync
> ```
> vLLM's GPU stack is unaffected — it lives in its own isolated venv at
> `~/.aria/venvs/vllm`, and the vLLM installer passes `--no-config` so Aria's
> CPU index never leaks into it.

<details>
<summary>📁 Directory Structure</summary>

```
~/.aria/                   # Runtime data root (ARIA_HOME)
├── .env                   # Configuration
├── workspace/             # Agent-facing workspace (uploads, reports, citations)
├── bin/                   # Downloaded binaries (obscura, etc.)
├── venvs/                 # Isolated vLLM and Docling virtualenvs
├── db/                    # SQLite (aria.db, tools.db) and ChromaDB
├── models/                # Downloaded model files
├── knowledge/             # Knowledge-hub documents
├── logs/                  # Runtime logs
├── processes.json         # Background jobs started with ax processes
└── storage/               # Tool file storage
```

</details>

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit issues and pull requests.

### Development Setup

```bash
# Install dev dependencies
uv sync --group dev

# Lint, format, type-check, and audit dead code
uv run ruff check src/
uv run ruff format --check src/
uv run basedpyright
uv run vulture src/aria

# Run the CI test suite
uv run pytest
```

See [docs/coding-standards.md](docs/coding-standards.md) for the full standards,
the legacy-code exceptions, and the enforcement ratchet.

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

<div align="center">

**Made with ❤️ by malvavisc0**

[Report Bug](https://github.com/malvavisc0/aria-ai/issues) · [Request Feature](https://github.com/malvavisc0/aria-ai/issues)

</div>

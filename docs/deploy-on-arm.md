# Deploy Aria on ARM64 (Raspberry Pi, Jetson, and other ARM boards)

This guide walks through deploying Aria on a 64-bit ARM host using Docker — a Raspberry Pi, an NVIDIA Jetson, another ARM64 single-board computer, or an ARM64 server/VM. Aria runs on CPU and connects to an external OpenAI-compatible LLM endpoint, so it does not need a GPU. Web search is provided by webserp — a metasearch CLI that queries multiple search engines in parallel with browser impersonation — or Tavily when `TAVILY_API_KEY` is set, so no additional SearXNG service is required.

> The examples below use `/home/ubuntu/...` paths and the `ubuntu` user; adjust them to your host's user/home directory.

## Table of Contents

- [Supported ARM64 hosts](#supported-arm64-hosts)
- [Hardware Requirements](#hardware-requirements)
- [Architecture Overview](#architecture-overview)
- [Prerequisites](#prerequisites)
- [Directory Structure](#directory-structure)
- [Docker Compose](#docker-compose)
- [Docker Compose Environment](#docker-compose-environment)
- [Aria Environment](#aria-environment)
- [Deploy](#deploy)
- [Verify the Deployment](#verify-the-deployment)
- [Access Aria](#access-aria)
- [Running Without Docker](#running-without-docker)
- [Performance Tuning](#performance-tuning)
- [Upgrading](#upgrading)
- [Troubleshooting](#troubleshooting)

---

## Supported ARM64 hosts

The `aria-ai-arm64` Docker image is a Linux ARM64 (`linux/arm64`) Debian image. Common places to run it:

| Host | Examples | Notes |
|------|----------|-------|
| **Raspberry Pi** | Pi 4 (2–8 GB), Pi 5 (4–8 GB) | 64-bit Raspberry Pi OS, Ubuntu, or DietPi; use a USB SSD when possible |
| **NVIDIA Jetson** | Jetson Nano, Orin Nano, Orin NX, AGX Orin | ARM64 Ubuntu/JetPack; Aria's own stack runs on CPU and uses an external LLM endpoint. Jetson GPUs are only relevant if you opt into the isolated Docling worker |
| **Other ARM64 SBCs** | Orange Pi 5, Radxa Rock 5, Khadas VIM/Edge | 64-bit Linux with 4 GB+ RAM recommended; SSD storage strongly recommended |
| **ARM64 servers / VMs** | Ampere Altra, AWS Graviton, Hetzner ARM64 | CPU-only host for a shared or multi-user API; no local GPU needed |
| **Apple Silicon (Docker Desktop)** | M1–M4 Macs | Handy for local testing with the `linux/arm64` image; production hosts are usually Linux |

> **No GPU required.** Aria's ARM64 image connects to a self-hosted or remote OpenAI-compatible engine and runs in CPU-only mode. Local LLM inference on a Pi is not practical, and Jetson GPUs are not required for Aria itself.

---

## Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| **Host** | 64-bit ARM64 Linux, 2 GB RAM (Pi 4 2 GB / small ARM board) | 4 GB+ RAM (Pi 4/5, Jetson Orin, ARM64 VM) |
| **Storage** | 16 GB microSD | 32 GB+ microSD or USB SSD |
| **Network** | Ethernet or Wi-Fi | Ethernet (for stability) |
| **OS** | 64-bit Raspberry Pi OS / Ubuntu / DietPi / JetPack | Raspberry Pi OS Lite (64-bit) or Ubuntu Server ARM64 |

---

## Architecture Overview

```
┌──────────────────────────────────────────┐
│       ARM64 host (Pi / Jetson / VM)      │
│                                          │
│  ┌──────────┐                            │
│  │  Aria    │                            │
│  │  :9876   │                            │
│  └────┬─────┘                            │
│       │                                  │
└───────┼──────────────────────────────────┘
        │
        ▼
  ┌───────────────┐
  │  Remote LLM   │   (GPU server, OpenRouter, etc.)
  │  Endpoint     │
  └───────────────┘
```

- **Aria** — the AI assistant API on port 9876
- Web search is handled by **webserp** — a metasearch CLI that queries Google, DuckDuckGo, Brave, and others in parallel with browser impersonation; set `TAVILY_API_KEY` to try Tavily first.

---

## Prerequisites

### 1. Install Docker and Docker Compose

On a 64-bit ARM Linux host (Raspberry Pi OS, Ubuntu, JetPack, DietPi):

```bash
# Install Docker
curl -fsSL https://get.docker.com | sh

# Add your user to the docker group (avoids sudo for every command)
sudo usermod -aG docker $USER
newgrp docker

# Verify
docker --version
docker compose version
```

### 2. Create the directory structure

```bash
# Data directory (persistent storage for Aria)
mkdir -p /home/ubuntu/docker/data/aria

# Project directory (compose file and docker .env)
mkdir -p /home/ubuntu/docker/projects/aria
cd /home/ubuntu/docker/projects/aria
```

---

## Directory Structure

After deployment, the data directory will look like this:

```
/home/ubuntu/docker/data/aria/
├── workspace/          # Agent workspace (uploads, reports, citations)
├── db/                 # SQLite (aria.db) + ChromaDB
├── logs/               # Runtime logs
├── models/             # Model files
├── storage/            # Tool file storage
└── .env                # Aria configuration (you create this)
```

> **Note:** The runtime directories are auto-created by Aria on first launch. You only need to create `.env`.

---

## Docker Compose

Create `docker-compose.yml` in the project directory (`/home/ubuntu/docker/projects/aria/`):

```yaml
services:
  aria:
    image: ghcr.io/malvavisc0/aria-ai-arm64:latest
    container_name: aria
    hostname: aria
    ports:
      - 9876:9876
    volumes:
      - ${DATA_PATH}/aria:/app
    environment:
      ARIA_HOME: /app
      TZ: ${TZ:-Europe/Berlin}
    healthcheck:
      test: ["CMD", "curl", "-sf", "http://localhost:9876/health"]
      interval: 30s
      timeout: 10s
      retries: 5
      start_period: 300s   # 5 min grace for first-run model download
    restart: unless-stopped
```

> **Volume mapping:** `${DATA_PATH}/aria` is mounted as `/app` inside the container. Aria's `.env` file must live at `${DATA_PATH}/aria/.env` (which maps to `/app/.env`).

---

## Docker Compose Environment

Create a `.env` file in the **project directory** (`/home/ubuntu/docker/projects/aria/.env`). This file is used by Docker Compose for variable substitution:

```bash
TZ=Europe/Berlin
UID=1000
GID=1000
DATA_PATH=/home/ubuntu/docker/data
PROJECTS_PATH=/home/ubuntu/docker/projects
```

> **Tip:** Run `id` on the host to find your `UID` and `GID`.

---

## Aria Environment

Create the Aria `.env` file at `${DATA_PATH}/aria/.env` (i.e., `/home/ubuntu/docker/data/aria/.env`). This file is read by Aria at runtime:

```bash
# ── Debug ───────────────────────────────────────────────────────────────────
DEBUG = false

# ── Aria home (must match the container volume mount) ───────────────────────
ARIA_HOME = /app

# ── Server ──────────────────────────────────────────────────────────────────
# Must bind to 0.0.0.0 inside the container (not a specific host IP)
ARIA_SERVER_HOST = 0.0.0.0
ARIA_SERVER_PORT = 9876

# ── Aria auth secret ────────────────────────────────────────────────────────
# Leave blank to auto-generate on first boot, or set a generated secret:
# python3 -c "import secrets; print(secrets.token_urlsafe(32))"
ARIA_AUTH_SECRET =

# ── Agent loop safety ───────────────────────────────────────────────────────
MAX_ITERATIONS = 50
TOKEN_LIMIT_RATIO = 0.25

# ── LLM endpoint (OpenAI-compatible engine) ────────────────────────────────
CHAT_OPENAI_API = https://freellm.getalife.foundation/v1
CHAT_MODEL = auto
CHAT_CONTEXT_SIZE = 262144
ARIA_MAX_TOKENS = 16384
CHAT_API_KEY = <your-api-key>

# ── Embeddings model (in-process ONNX/FastEmbed on CPU) ─────────────────────
# Use a lightweight model for 2–4 GB ARM boards to avoid OOM.
# all-MiniLM-L6-v2 (~90 MB) is fast and low-memory; for multilingual
# support use intfloat/multilingual-e5-small (~470 MB) instead.
EMBEDDINGS_MODEL = all-MiniLM-L6-v2
EMBED_MODEL_PATH = sentence-transformers/all-MiniLM-L6-v2
ARIA_EMBEDDINGS_BACKEND = onnx
EMBEDDINGS_CONTEXT_SIZE = 8192

# ── Database ────────────────────────────────────────────────────────────────
ARIA_DB_FILENAME = aria.db
CHROMADB_PERSISTENT_PATH = chromadb
```

### LLM Backend Options

The example above uses a free OpenAI-compatible endpoint. You can replace it with any of these:

**Option A — Free OpenAI-compatible API (as shown above):**

```bash
CHAT_OPENAI_API = https://freellm.getalife.foundation/v1
CHAT_MODEL = auto
CHAT_API_KEY = <your-api-key>
```

**Option B — Self-hosted engine on a GPU machine:**

```bash
CHAT_OPENAI_API = http://YOUR-GPU-SERVER:9090/v1
CHAT_MODEL = <model-name>
CHAT_API_KEY = sk-aria
```

**Option C — OpenRouter (cloud API):**

```bash
CHAT_OPENAI_API = https://openrouter.ai/api/v1
CHAT_MODEL = anthropic/claude-sonnet-4
CHAT_CONTEXT_SIZE = 131072
CHAT_API_KEY = sk-or-YOUR-KEY
```

### Key Configuration Notes

| Variable | Description |
|----------|-------------|
| `ARIA_HOME = /app` | Must match the container volume mount path |
| `ARIA_SERVER_HOST = 0.0.0.0` | Must bind to all interfaces inside Docker |
| `TOKEN_LIMIT_RATIO = 0.25` | Fraction of context window reserved for memory (0.25 = 25%) |
| `EMBEDDINGS_CONTEXT_SIZE` | Chat-history token flush budget per overflow cycle — not the model's input window |

---

## Deploy

### Ensure files exist before starting

Docker cannot mount files that don't exist. Create them first:

```bash
# Create the Aria .env
nano /home/ubuntu/docker/data/aria/.env
```

### Pre-download the embedding model (recommended)

On first launch the container entrypoint runs `aria init`, which downloads
the embedding model. On a Pi or other small ARM board this can take several minutes and
blocks the server from starting. Pre-downloading avoids startup timeouts and
potential OOM issues:

```bash
cd /home/ubuntu/docker/projects/aria

docker compose run --rm aria aria models download --model embeddings
```

> **Tip:** The model is stored under `${DATA_PATH}/aria/models/` and persists
> across container restarts. You only need to run this once.

### Start the service

From the project directory:

```bash
cd /home/ubuntu/docker/projects/aria
docker compose up -d
```

This starts Aria.

### What gets launched

| Container | Image | Port | Purpose |
|-----------|-------|------|---------|
| `aria` | `ghcr.io/malvavisc0/aria-ai-arm64:latest` | `9876` | Aria API |

### Check status

```bash
# View running containers
docker compose ps

# Follow Aria logs
docker compose logs -f aria

```

---

## Verify the Deployment

### 1. Confirm Aria is healthy

```bash
curl -s http://localhost:9876/health
```

A `200 OK` response means the server is ready.

### 2. Run preflight checks (inside the container)

```bash
docker exec aria ax doctor preflight
```

---

## Access Aria

The container runs the headless API. Check that it is serving:

```
curl http://<arm-host-ip-address>:9876/health
```

### Authentication

Set `ARIA_API_TOKEN` in `.env` to require `Authorization: Bearer <token>`
on the `/v1` endpoints. `aria users add` manages accounts in the native store
for future multi-user API support; it is not required for the single-user
local API.

### Other user management commands

```bash
# List all users
docker exec aria aria users list

# Reset a user's password
docker exec -it aria aria users reset --identifier <email>

# Update user details
docker exec -it aria aria users edit --identifier <email> --role admin

# Delete a user
docker exec -it aria aria users delete --identifier <email>
```

---

## Running Without Docker

If you prefer to run Aria directly on the ARM host (without Docker), install it from uv:

```bash
# Install uv if you haven't already
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install Aria
uv tool install aria-ai

# Configure the endpoint and download models
aria init
```

No additional search service is needed — webserp is bundled as a dependency and runs as a subprocess.

---

## Performance Tuning

### Raspberry Pi 4 (2–4 GB RAM)

- Use a lightweight LLM on a remote/self-hosted endpoint to minimize response latency
- Keep `MAX_ITERATIONS` at the default (50) or lower to prevent runaway tool loops
- **Use a small embedding model.** The default `BAAI/bge-small-en-v1.5` (~150 MB RAM) works on 4 GB boards; `all-MiniLM-L6-v2` (~100 MB RAM) is the lightest option. Do **not** use the 311M Granite embedding model (~1.2 GB disk / ~600 MB+ RAM) on boards with less than 4 GB.

### Embedding model alternatives

| Model | Params | Download | RAM | Multilingual |
|-------|--------|----------|-----|--------------|
| `sentence-transformers/all-MiniLM-L6-v2` | 22 M | ~90 MB | ~100 MB | ❌ English |
| `intfloat/multilingual-e5-small` | 118 M | ~470 MB | ~500 MB | ✅ Yes |
| `BAAI/bge-small-en-v1.5` | 33 M | ~130 MB | ~150 MB | ❌ English |
| `ibm-granite/granite-embedding-311m-multilingual-r2` | 311 M | ~1.2 GB | ~600 MB | ✅ Yes |

To switch models, update both `EMBEDDINGS_MODEL` and `EMBED_MODEL_PATH` (and
`ARIA_EMBEDDINGS_QUERY_INSTRUCTION` for BGE/E5-style retrieval models) in
Aria's `.env`, then re-run the pre-download step.

### Raspberry Pi 5 (4–8 GB RAM)

- The Pi 5's faster CPU and I/O will noticeably improve search response times
- Use a USB SSD instead of a microSD card for better database and Docker performance

### NVIDIA Jetson

- Jetson boards (Nano, Orin Nano/NX, AGX Orin) run the same ARM64 image; use Ubuntu/JetPack's 64-bit userland.
- Point `CHAT_OPENAI_API` at an engine on another GPU machine (or a local engine if you run one separately); Aria's own embeddings/reranker stay on CPU.
- The optional Docling worker auto-detects CUDA and installs a generic PyTorch wheel. If that wheel is incompatible with your JetPack release, set `ARIA_PDF_BACKEND=markitdown` or install a JetPack-compatible PyTorch into `~/.aria/venvs/docling`.

### Other ARM64 boards and servers

- 4 GB+ RAM and SSD storage are recommended for comfortable long-running use.
- ARM64 VMs/servers (Graviton, Ampere, etc.) are a good fit for a shared headless API; tune `TOKEN_LIMIT_RATIO` and embedding model size like any CPU-only host.

### Storage

Docker images consume ~1–2 GB total. Data (Aria's SQLite database, ChromaDB, logs) grows over time. Mount persistent volumes on fast storage:

```yaml
# In docker-compose.yml, the data volume is:
volumes:
  - ${DATA_PATH}/aria:/app
```

### Network

For best results, use a wired Ethernet connection. Webserp makes outbound HTTP requests to multiple search engines in parallel — Wi-Fi latency compounds across backends.

### Reduce memory usage

If RAM is tight, limit Docker container memory:

```yaml
# Add to the aria service in docker-compose.yml
deploy:
  resources:
    limits:
      memory: 1G
```

---

## Upgrading

### Docker Compose

```bash
cd /home/ubuntu/docker/projects/aria

# Pull latest images
docker compose pull

# Restart with new images
docker compose up -d

# Clean up old images
docker image prune -f
```

### Aria uv package (non-Docker)

```bash
uv tool upgrade aria-ai
```

## Troubleshooting

### Web search returns no results

1. Search engines can block or rate-limit ARM64/datacenter IPs — set `TAVILY_API_KEY` in Aria's `.env` to query Tavily first, or continue with another source
2. Check `docker compose logs aria` for provider cooldown/failure notes

### Aria can't reach the remote LLM

1. Verify the endpoint from the host: `curl -H "Authorization: Bearer YOUR_KEY" http://YOUR-SERVER/v1/models`
2. Check the Aria logs: `docker compose logs aria`

### Aria fails to bind on an address

If you see `could not bind on any address`, `ARIA_SERVER_HOST` is set to a specific IP. Change it to:

```bash
ARIA_SERVER_HOST = 0.0.0.0
```

Aria must bind to all interfaces inside the Docker container.

### Port 9876 is already in use

Change the port mapping in `docker-compose.yml`:

```yaml
ports:
  - 8080:9876
```

### Container restarts on boot

This is expected — all services use `restart: unless-stopped`. To prevent auto-restart:

```bash
docker compose stop
```

To disable permanently, remove `restart: unless-stopped` from the relevant service in `docker-compose.yml`.

### Out of memory

Monitor container memory usage:

```bash
docker stats --no-stream
```

If the host runs out of memory, consider:
- Switching to a smaller embedding model (see [Embedding model alternatives](#embedding-model-alternatives))
- Limiting Aria's memory allocation (see Performance Tuning)
- Using a host with more RAM

### Embedding model download takes too long

On first startup `aria init` downloads the embedding model (FastEmbed ONNX
cache). On slow networks this can block for 10+ minutes, during which the
`/health` endpoint is unavailable. Pre-download the model before starting the
stack:

```bash
docker compose run --rm aria aria models download --model embeddings
```
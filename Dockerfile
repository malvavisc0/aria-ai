# ─────────────────────────────────────────────────────────────────────────────
# Dockerfile — Aria assistant image (Debian-based)
#
# Aria connects to an external OpenAI-compatible engine; run your engine
# separately and point CHAT_OPENAI_API at it. Keep `--gpus all` only if you
# want the optional docling worker to use an NVIDIA GPU.
#
# Build:
#   docker build -t aria .
#
# Run:
#   docker run -p 9876:9876 \
#     -v ./data:/app/data \
#     -v ./.env:/app/.env:ro \
#     ghcr.io/malvavisc0/aria-ai:latest
# ─────────────────────────────────────────────────────────────────────────────

FROM debian:trixie-slim

LABEL org.opencontainers.image.source="https://github.com/malvavisc0/aria-ai"
LABEL org.opencontainers.image.description="Aria — local AI assistant with a terminal UI, CLI, and API"
LABEL org.opencontainers.image.licenses="MIT"

# ── Install Python and minimal system dependencies ──────────────────────────
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-venv \
    curl \
    tini && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# ── Install uv (fast Python package installer) ───────────────────────────────
RUN curl -LsSf https://astral.sh/uv/install.sh | sh && \
    ln -s /root/.local/bin/uv /usr/local/bin/uv

# ── Install Aria ──────────────────────────────────────────────────────────────
# `--no-config --torch-backend cpu` pins CPU torch for Aria's own venv
# (embeddings run on CPU). The optional docling worker installs its own
# CUDA/CPU torch into an isolated venv at runtime.
RUN uv pip install --no-config --torch-backend cpu --system --break-system-packages --no-cache aria-ai

# ── Runtime configuration ─────────────────────────────────────────────────────
ENV ARIA_HOME=/app/data

# ── Create data directory for persistent storage ──────────────────────────────
RUN mkdir -p /app/data
WORKDIR /app

# ── Expose the Aria API port ──────────────────────────────────────────────────
EXPOSE 9876

# ── Entrypoint ────────────────────────────────────────────────────────────────
# `aria init --non-interactive` bootstraps a fresh /app/data volume (env file,
# dirs, binaries, models) on every boot — idempotent, so restarts with a
# populated volume are no-ops. Then execs into `aria server run`. `tini`
# stays as PID 1 for signal handling.
COPY packaging/docker-entrypoint.sh /usr/local/bin/aria-entrypoint.sh
RUN chmod +x /usr/local/bin/aria-entrypoint.sh
ENTRYPOINT ["tini", "--", "/usr/local/bin/aria-entrypoint.sh"]

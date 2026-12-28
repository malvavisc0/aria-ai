# Release & Deployment

This document describes how Aria is released: the CI/CD pipeline, versioning strategy, and how to publish a new release.

---

## Overview

When a version tag (e.g. `v0.1.0`) is pushed to GitHub, a GitHub Actions workflow automatically:

1. **Validates** that the tag version matches `__version__` in `src/aria/__init__.py`
2. **Publishes** the Python package to [PyPI](https://pypi.org/project/aria-ai/) using trusted publishing (OIDC)
3. **Builds** two Docker image variants and pushes them to GitHub Container Registry (`ghcr.io`)
4. **Creates** a GitHub Release

---

## Versioning

The version is defined in a **single source of truth**:

```
src/aria/__init__.py
```

```python
__version__ = "0.1.0"
```

At build time, `setuptools` reads this value dynamically via:

```toml
# pyproject.toml
[project]
dynamic = ["version"]

[tool.setuptools.dynamic]
version = { attr = "aria.__version__" }
```

There is **no hardcoded version** in `pyproject.toml`. This eliminates the risk of version drift between files.

### Version Validation

The CI pipeline enforces that the git tag and the `__version__` string match before any build or publish job runs:

| Source | Example |
|--------|---------|
| Git tag | `v0.1.0` |
| Tag after stripping `v` prefix | `0.1.0` |
| `__version__` in `src/aria/__init__.py` | `0.1.0` |

If they don't match, the `validate-version` job fails immediately with a clear error message.

---

## How to Create a Release

### 1. Update the version

Edit `src/aria/__init__.py`:

```python
__version__ = "X.Y.Z"
```

### 2. Commit and tag

```bash
git add src/aria/__init__.py
git commit -m "bump version to X.Y.Z"
git tag vX.Y.Z
git push origin main --tags
```

### 3. CI takes over

The push of `vX.Y.Z` triggers `.github/workflows/release.yml`. You can monitor progress in the [Actions tab](https://github.com/malvavisc0/aria-ai/actions).

---

## Workflow Jobs

```
        ┌──────────────────┐
        │ validate-version │ ← fails fast if tag ≠ __version__
        └─────────┬────────┘
        ┌─────────┴──────────┐
        ▼                    ▼
┌───────────────┐    ┌───────────────┐
│ publish pypi  │    │  build-docker │
│   (static)    │    │     (×2)      │
└───────────────┘    └───────────────┘
        │                    │
        └─────────┬──────────┘
                  ▼
      ┌───────────────┐
      │    release    │ ← needs version validation + lint
      └───────────────┘
```

### Job Details

| Job | Runner | Description |
|-----|--------|-------------|
| `validate-version` | ubuntu-latest | Compares tag version against `__version__` |
| `publish-pypi` | ubuntu-latest | `uv build` → `pypa/gh-action-pypi-publish` |
| `build-docker` | ubuntu-latest | Docker matrix (×2) → GHCR: AMD64 + ARM64 |
| `release` | ubuntu-latest | Creates GitHub Release |

The standalone desktop GUI has been removed. Aria is terminal-first (Textual TUI + CLI) with an optional headless API.

All build and publish jobs depend on `validate-version` succeeding.
`publish-pypi` needs only `validate-version` and runs in
parallel. `build-docker` depends on `publish-pypi` (so the image gets the
freshly published package). The `release` job depends on `validate-version` and `lint`.

---

## PyPI Publishing

Aria uses **trusted publishing** (OIDC) — no API tokens or secrets are needed in the repository. The workflow authenticates to PyPI using GitHub's `id-token: write` permission.

### One-Time Setup on PyPI

Before the first release, configure trusted publishing on [pypi.org](https://pypi.org):

1. Go to the `aria-ai` project on PyPI (or create it)
2. Navigate to **Manage** → **Publishing**
3. Add a new publisher:
   - **Owner**: `malvavisc0`
   - **Repository**: `aria-ai`
   - **Workflow name**: `release.yml`
   - **Environment name**: `pypi`

After this one-time setup, every tagged release automatically publishes to PyPI.

### Installation

```bash
pip install aria-ai
```

---

## Docker Images

Two Docker image variants are built and pushed to GitHub Container Registry (`ghcr.io`) on every release:

| Variant | Base Image | Tag |
|---------|-----------|-----|
| AMD64 | `debian:trixie-slim` | `ghcr.io/malvavisc0/aria-ai:latest` |
| ARM64 | `debian:trixie-slim` | `ghcr.io/malvavisc0/aria-ai-arm64:latest` |

Both images are lightweight Debian images containing Aria's CLI/TUI/headless API. Inference runs on the external OpenAI-compatible engine configured via `CHAT_OPENAI_API` — it is not bundled in the image. Each image is tagged with both `latest` and the version number (e.g. `0.1.0`).

### Usage

```bash
# Configure .env first (CHAT_OPENAI_API / CHAT_API_KEY / CHAT_MODEL)
cp src/aria/.env.example .env

# AMD64
docker run -p 9876:9876 -v ./data:/app/data \
  -v ./.env:/app/.env:ro ghcr.io/malvavisc0/aria-ai:latest

# ARM64 (Raspberry Pi, Jetson, etc.)
docker run -p 9876:9876 -v ./data:/app/data \
  -v ./.env:/app/.env:ro ghcr.io/malvavisc0/aria-ai-arm64:latest
```

| Flag | Purpose |
|------|---------|
| `-p 9876:9876` | Expose the Aria API |
| `-v ./data:/app/data` | Persist databases, models, and runtime data across restarts |
| `-v ./.env:/app/.env:ro` | Mount the configured environment file read-only |

Both images build from the same `Dockerfile`, one per platform (AMD64 and ARM64). Authentication to GHCR uses OIDC (`packages: write` permission) — no secrets required.

### Building Locally

```bash
# AMD64
docker build -t aria .

# ARM64 (build on an ARM64 host, or set up cross-platform builds)
docker build --platform linux/arm64 -t aria-arm64 .
```

---

## Manual Trigger

The workflow can also be triggered manually via the GitHub Actions UI with `workflow_dispatch`. This is useful for testing or re-running a failed release. You'll be prompted to enter the tag (defaults to `v0.1.0`).

> **Note:** Manual dispatch runs all build and publish jobs (PyPI, Docker, platform binaries), but the **GitHub Release creation is skipped** because it requires a real tag ref (`if: startsWith(github.ref, 'refs/tags/')`). To create a full release with attached artifacts, push a version tag instead.
"""Headless HTTP API for Aria."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# The CLI parent (``aria/__init__.py``) loads .env before spawning the
# uvicorn child via ``aria server``, but a directly-run
# ``uvicorn aria.api.server:app`` gets no such pass — the API package is
# the first Aria module imported in that process, so it must load .env
# itself before the server module (and its env-derived config imports)
# execute. load_dotenv never overrides variables already present, so this
# is idempotent in every launch mode.
load_dotenv()
# ``aria init`` persists ARIA_AUTH_SECRET to ARIA_HOME/.env rather than the
# CWD file, so load that location too for the auth fallback; variables
# already in the environment still win.
load_dotenv(Path(os.environ.get("ARIA_HOME", Path.home() / ".aria")) / ".env")

from aria.api.server import app  # noqa: E402 — .env must load before server imports

__all__ = ["app"]

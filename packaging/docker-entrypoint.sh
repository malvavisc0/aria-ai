#!/bin/sh
# docker-entrypoint.sh — Aria container entrypoint.
#
# Runs `aria init --non-interactive` once on every boot so a fresh
# /app/data volume is bootstrapped (env file, dirs, binaries, models),
# then execs `aria server run` (or the supplied command, e.g.
# `aria models download`). Init is idempotent: a populated volume makes
# every step a no-op (env file exists, binaries present, model dirs
# present), so restarts stay fast.
#
# The read-only `./.env:/app/.env:ro` mount is handled by init's
# non-interactive read-only branch — env vars in the process environment
# are adopted as-is.
set -e

aria init --non-interactive
if [ "$#" -gt 0 ]; then
    exec "$@"
fi
exec aria server run

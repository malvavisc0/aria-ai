"""Endpoint and feature-choice resolution for ``aria init``.

Everything that turns flags / env vars / interactive prompts into a
``FeatureChoices`` instance lives here so ``init.py`` stays a thin command
driver. The interactive prompts use Typer; the non-interactive and dry-run
paths are pure derivation.
"""

from __future__ import annotations

import os
import sys

import typer
from rich.console import Console

from aria.bootstrap import FeatureChoices

console = Console()

_ENDPOINT_ENV_VARS = ("CHAT_OPENAI_API", "CHAT_API_KEY", "CHAT_MODEL")


def _stdin_is_tty() -> bool:
    """True when stdin is an interactive terminal.

    Split out so tests (which run under Typer's CliRunner, whose piped
    stdin object is swapped in after any attribute patch) can stub the
    decision directly.
    """
    return sys.stdin.isatty()


def _probe_endpoint_or_raise(url: str, api_key: str) -> None:
    """Probe *url* and abort init when the endpoint is unreachable."""
    from aria.server.lifecycle import endpoint_reachable

    result = endpoint_reachable(url=f"{url}/models", api_key=api_key)
    if not result.ok:
        raise typer.BadParameter(
            result.error or "LLM endpoint unreachable",
            param_hint="--endpoint-url / CHAT_OPENAI_API",
        )
    console.print("[green]✓[/green] LLM endpoint reachable")


def _prompt_endpoint_interactive() -> FeatureChoices:
    """Prompt for endpoint fields and probe their reachability.

    The probe targets the prompted values directly (no ``os.environ``
    mutation, no ``reload_env()``) — fail fast at init, not at first
    server start. The values travel on the returned
    :class:`FeatureChoices` so the writer persists them.
    """
    url = typer.prompt("OpenAI-compatible endpoint URL (e.g. http://localhost:9090/v1)")
    api_key = typer.prompt("API key", hide_input=True)
    model = typer.prompt("Model name")
    # Normalize before probing and persisting: a trailing slash would
    # produce "//models" (a probe against the wrong path) and trailing
    # whitespace breaks the request outright.
    url = url.strip().rstrip("/")
    api_key = api_key.strip()
    model = model.strip()
    _probe_endpoint_or_raise(url, api_key)
    return FeatureChoices(endpoint_url=url, api_key=api_key, model=model)


def _resolve_vision_choice(no_vision: bool, with_vision: bool) -> bool | None:
    if with_vision:
        return True
    if no_vision:
        return False
    current = os.environ.get("CHAT_VISION_ENABLED", "").strip().lower()
    if current == "true":
        return True
    if current == "false":
        return False
    return None


def _endpoint_fields(
    url: str | None, api_key: str | None, model: str | None
) -> tuple[str, str, str]:
    """Resolve the endpoint fields — all-or-nothing.

    If any endpoint flag is given, all three are required: a partial set
    would silently mix given values with the stock template ones. When none
    are given the existing ``.env`` values win. Values are stripped and the
    URL loses any trailing slash so probes/runtime ``/models`` joins are clean.
    """
    present = tuple((value or "").strip() for value in (url, api_key, model))
    if any(present) and not all(present):
        missing = [
            flag
            for flag, value in (
                ("--endpoint-url", present[0]),
                ("--api-key", present[1]),
                ("--model", present[2]),
            )
            if not value
        ]
        raise typer.BadParameter(
            "Endpoint setup is all-or-nothing — missing: " + ", ".join(missing)
        )
    normalized_url = present[0].rstrip("/")
    return normalized_url, present[1], present[2]


def _missing_endpoint_env() -> list[str]:
    return [name for name in _ENDPOINT_ENV_VARS if not os.environ.get(name, "").strip()]


def _resolve_endpoint(
    non_interactive: bool,
    dry_run: bool,
    endpoint_url: str | None,
    api_key: str | None,
    model: str | None,
) -> FeatureChoices:
    """Resolve endpoint choices from flags, prompts, or existing env."""
    if any((endpoint_url, api_key, model)):
        url, key, name = _endpoint_fields(endpoint_url, api_key, model)
        if not dry_run:
            _probe_endpoint_or_raise(url, key)
        return FeatureChoices(endpoint_url=url, api_key=key, model=name)
    if dry_run:
        return FeatureChoices()
    if non_interactive or not _stdin_is_tty():
        missing = _missing_endpoint_env()
        if missing:
            raise typer.BadParameter(
                "Endpoint is not configured — set "
                + ", ".join(_ENDPOINT_ENV_VARS)
                + f" (missing: {', '.join(missing)}) or pass "
                "--endpoint-url / --api-key / --model"
            )
        return FeatureChoices()
    if not _missing_endpoint_env():
        console.print(
            "[dim]Using existing endpoint configuration "
            f"(model: {os.environ.get('CHAT_MODEL', '').strip()}).[/dim]"
        )
        return FeatureChoices()
    return _prompt_endpoint_interactive()


def _resolve_choices(
    *,
    non_interactive: bool,
    dry_run: bool,
    endpoint_url: str | None,
    api_key: str | None,
    model: str | None,
    with_vision: bool,
    no_vision: bool,
) -> FeatureChoices:
    """Assemble the FeatureChoices from flags / env / prompts."""
    endpoint = _resolve_endpoint(non_interactive, dry_run, endpoint_url, api_key, model)
    vision = _resolve_vision_choice(no_vision, with_vision)
    return FeatureChoices(
        vision=vision,
        endpoint_url=endpoint.endpoint_url,
        api_key=endpoint.api_key,
        model=endpoint.model,
    )

"""Model management commands for the Aria CLI.

This module provides commands to download and inspect HuggingFace model
snapshots that back Aria's embeddings and, optionally, the chat engine you
run separately. Models are configured via environment variables and stored
as local snapshot directories.

Commands:
    download: Download a model snapshot from HuggingFace Hub
    list: Show configured models and their download status

Example:
    ```bash
    # Download the chat model
    aria models download --model chat

    # Download the embeddings model
    aria models download --model embeddings

    # Force re-download of the chat model
    aria models download --model chat --force

    # List all configured models and their status
    aria models list
    ```
"""

import os
from pathlib import Path
from typing import Annotated

import typer
from huggingface_hub import snapshot_download
from rich.console import Console
from rich.table import Table

from aria.config.huggingface import HuggingFace
from aria.config.models import Chat, Embeddings

app = typer.Typer(
    name="models",
    help="Model management commands (download, list).",
)

console = Console()
error_console = Console(stderr=True, style="bold red")

# Maps alias -> (config_class, env_var)
_MODEL_CONFIGS: dict[str, tuple] = {
    "chat": (Chat, "CHAT_MODEL_PATH"),
    "embeddings": (Embeddings, "EMBED_MODEL_PATH"),
}


def _is_model_downloaded(model_path: str) -> bool:
    """Check if a model directory exists under ~/.aria/models/.

    All models must reside under ~/.aria/models/. This function
    checks for local directory existence only — HF cache is not used.

    Args:
        model_path: Resolved absolute path to the model directory.

    Returns:
        True if the model directory exists locally.
    """
    if not model_path:
        return False
    path = Path(model_path)
    return path.is_absolute() and path.exists() and path.is_dir()


def _resolve_model_config(alias: str) -> tuple[str, str]:
    """Resolve a model alias to (repo_id, local_path) using config classes.

    Args:
        alias: One of 'chat', 'embeddings'.

    Returns:
        Tuple of (repo_id, local_path) where repo_id is the raw env var
        value (HuggingFace repo ID) and local_path is the resolved path
        under ~/.aria/models/.

    Raises:
        typer.BadParameter: If the alias is unknown or config is not set.
    """
    if alias not in _MODEL_CONFIGS:
        raise typer.BadParameter(
            f"Unknown model alias '{alias}'. Choose from: {', '.join(_MODEL_CONFIGS)}"
        )

    config_cls, env_var = _MODEL_CONFIGS[alias]
    model_path = config_cls.model_path

    if not model_path:
        raise typer.BadParameter(
            f"{env_var} is not set. Please configure it in your .env file."
        )

    # The env var may hold either an HF repo ID or an absolute local path
    # (both documented); only a repo ID is meaningful for a download.
    # Read the RAW env value for this check — ``config_cls.model_path`` is
    # always the resolved absolute path under ``~/.aria/models/``, even
    # when the env value is a plain HuggingFace repo ID.
    raw = os.environ.get(env_var, "").strip()
    repo_id = "" if (not raw or Path(raw).is_absolute()) else raw

    return repo_id, model_path


@app.command("download")
def download_command(
    model: Annotated[
        str,
        typer.Option(
            "--model",
            "-m",
            help="Model alias: 'chat' or 'embeddings'.",
        ),
    ],
    token: Annotated[
        str | None,
        typer.Option(
            "--token",
            help="HuggingFace API token. Falls back to HF_TOKEN env var.",
        ),
    ] = None,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            "-F",
            help="Force re-download even if the model already exists.",
        ),
    ] = False,
):
    """Download a model snapshot from HuggingFace Hub to ~/.aria/models/.

    Reads the HF repo ID from the .env config and downloads to the
    resolved local path under ~/.aria/models/.

    Example:
        ```bash
        aria models download --model chat
        aria models download --model embeddings
        aria models download --model embeddings --force
        ```
    """
    try:
        repo_id, local_dir = _resolve_model_config(model)
    except typer.BadParameter as e:
        error_console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1) from e

    # ONNX/FastEmbed embeddings live in the FastEmbed cache, not the
    # ~/.aria/models snapshot layout; handle them BEFORE the generic
    # resolver's EMBED_MODEL_PATH requirement (Embeddings.source falls back
    # to EMBEDDINGS_MODEL).
    if model == "embeddings" and (Embeddings.backend or "torch") == "onnx":
        source = Embeddings.source
        if not source or Path(source).is_absolute():
            error_console.print(
                "[red]Error:[/red] ARIA_EMBEDDINGS_BACKEND=onnx needs "
                "EMBED_MODEL_PATH (or EMBEDDINGS_MODEL) to be a HuggingFace repo ID."
            )
            raise typer.Exit(1)
        from aria.llm._embeddings_onnx import prefetch_fastembed_model

        console.print("[bold]ONNX Embedding Download[/bold]")
        console.print(f"  Repo: {source}")
        console.print(f"  Cache: {Embeddings.fastembed_cache}")
        if force:
            console.print(
                "  [yellow]--force has no effect for ONNX cache prefetch[/yellow]"
            )
        try:
            prefetch_fastembed_model(
                source,
                cache_dir=Embeddings.fastembed_cache,
                threads=Embeddings.threads,
                onnx_file=Embeddings.onnx_file,
            )
            console.print("[green]✓[/green] ONNX embedding model cached")
        except Exception as e:
            error_console.print(f"[red]✗[/red] Download failed: {e}")
            raise typer.Exit(1) from e
        return

    if not repo_id:
        error_console.print(
            f"[red]Error: {model} model is configured as a local path "
            f"({local_dir}) — nothing to download. Point "
            f"{'CHAT_MODEL_PATH' if model == 'chat' else 'EMBED_MODEL_PATH'} "
            "at a HuggingFace repo ID to download.[/red]"
        )
        raise typer.Exit(1)

    resolved_token = token or HuggingFace.token

    console.print("[bold]Model Download[/bold]")
    console.print(f"  Repo: {repo_id}")
    console.print(f"  Destination: {local_dir}")
    token_status = (
        "[green]set[/green]"
        if resolved_token
        else "[yellow]not set (public only)[/yellow]"
    )
    console.print(f"  Token: {token_status}")
    if force:
        console.print("  [yellow]Force: yes[/yellow]")
    console.print()

    try:
        download_kwargs: dict = {
            "repo_id": repo_id,
            "local_dir": local_dir,
            "token": resolved_token,
            "ignore_patterns": ["onnx/*", "openvino/*", "openvino_model.*"],
        }
        if force:
            download_kwargs["force_download"] = True

        dest = snapshot_download(**download_kwargs)
        console.print(f"[green]✓[/green] Model ready at: [dim]{dest}[/dim]")
    except Exception as e:
        error_console.print(f"[red]✗[/red] Download failed: {e}")
        raise typer.Exit(1)


@app.command("list")
def list_command():
    """Show configured models and their download status.

    Displays a table of all models configured in the environment, showing
    the model path and whether the model has been downloaded.

    Example:
        ```bash
        aria models list
        ```
    """
    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Alias", style="cyan", width=12)
    table.add_column("Model Path", style="white")
    table.add_column("Downloaded", style="green", width=12)

    model_configs = [
        ("chat", Chat.model_path),
        (
            "embeddings",
            (
                Embeddings.fastembed_cache
                if Embeddings.backend == "onnx"
                else Embeddings.model_path
            ),
        ),
    ]

    for alias, model_path in model_configs:
        if not model_path:
            table.add_row(
                alias,
                "[dim]not configured[/dim]",
                "[dim]N/A[/dim]",
            )
            continue

        if alias == "embeddings" and Embeddings.backend == "onnx":
            cache = Path(model_path)
            downloaded = cache.is_dir() and any(cache.rglob("*.onnx"))
            label = f"{model_path} [dim](FastEmbed cache)[/dim]"
        else:
            downloaded = _is_model_downloaded(model_path)
            label = model_path
        status = "[green]✓ Yes[/green]" if downloaded else "[red]✗ No[/red]"
        table.add_row(alias, label, status)

    console.print("[bold]Configured Models[/bold]\n")
    console.print(table)

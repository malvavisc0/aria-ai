"""``aria init`` — bootstrap Aria_HOME, detect hardware, configure the
LLM endpoint, install binaries, and download models.

Feature application lives in :mod:`aria.bootstrap`; choice resolution lives
in :mod:`aria.cli.init_mode`; this command drives them and prints a progress
+ summary report.

Flow: bootstrap → detect → choose endpoint/vision → apply features →
install binaries → download models → preflight → summary.
Any failure aborts with a non-zero exit and a hint (fail fast, no partial
state silently kept). Idempotent: re-runs skip already-installed pieces.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from aria.bootstrap import (
    FeatureChoices,
    HardwareProfile,
    InitReport,
    detect_hardware,
    is_init_completed,
    run_init,
    write_init_completed_marker,
)
from aria.cli.init_mode import _resolve_choices

app = typer.Typer(
    name="init",
    help="Bootstrap ARIA_HOME, detect hardware, install binaries, and "
    "download models. Run once before `aria server start`.",
    invoke_without_command=False,
)
console = Console()
error_console = Console(stderr=True, style="bold red")


def _print_hardware_summary(hw: HardwareProfile) -> None:
    if hw.has_nvidia_gpu:
        gb = hw.vram_mb / 1024
        cuda = hw.cuda_version or "unknown"
        console.print(
            f"[green]✓[/green] NVIDIA GPU detected: {gb:.0f} GB VRAM, CUDA {cuda}"
        )
    elif hw.has_rocm:
        console.print(
            "[dim]AMD ROCm detected — docling will run on CPU unless configured.[/dim]"
        )
    else:
        console.print("[dim]No NVIDIA GPU detected — docling will run on CPU.[/dim]")


def _install_binaries(dry_run: bool) -> list[str]:
    """Install binaries. Returns the list of installed labels."""
    if dry_run:
        console.print("[dim][dry-run] would install binaries[/dim]")
        return []
    installed: list[str] = []
    from aria.config.api import Browser
    from aria.server.lifecycle import ensure_browser_installed

    was_installed = Browser.is_available()
    ensure_browser_installed(progress=lambda m: console.print(f"[dim]{m}[/dim]"))
    if not was_installed:
        installed.append("browser")
    if was_installed:
        console.print("[green]✓[/green] Obscura already installed")

    from aria.config.pdf import Pdf
    from aria.scripts.docling import install_docling
    from aria.scripts.docling import is_installed as docling_installed

    if Pdf.backend == "markitdown":
        console.print(
            "[dim]ARIA_PDF_BACKEND=markitdown — skipping docling install[/dim]"
        )
    elif not docling_installed():
        console.print("[cyan]→[/cyan] Installing docling worker...")
        install_docling()
        installed.append("docling")
    else:
        console.print("[green]✓[/green] docling worker already installed")

    return installed


def _download_embeddings() -> list[str]:
    """Download the embeddings model via the shared building block.

    Returns the aliases that were newly downloaded (skip-if-present is
    handled by ``ensure_models_downloaded``). The chat model is served by
    the external engine.
    """
    from aria.config.models import Embeddings

    if Embeddings.backend == "onnx":
        try:
            source = Embeddings.source
        except ValueError:
            return []
        cache = Path(Embeddings.fastembed_cache)
        if cache.is_dir() and any(cache.rglob("*.onnx")):
            console.print("[green]✓[/green] ONNX embeddings already cached")
            return []
        console.print(f"[cyan]→[/cyan] Downloading ONNX embeddings ({source})...")
        from aria.llm._embeddings_onnx import prefetch_fastembed_model

        prefetch_fastembed_model(
            source,
            cache_dir=Embeddings.fastembed_cache,
            threads=Embeddings.threads,
            onnx_file=Embeddings.onnx_file,
        )
        return ["embeddings"]

    from aria.server.lifecycle import ensure_models_downloaded

    candidates: list[tuple[str, str]] = [("embeddings", Embeddings.model_path)]
    present_before = {alias: bool(p and Path(p).is_dir()) for alias, p in candidates}
    ensure_models_downloaded(progress=lambda m: console.print(f"[dim]{m}[/dim]"))
    return [
        alias
        for alias, p in candidates
        if not present_before.get(alias) and p and Path(p).is_dir()
    ]


def _download_docling_model() -> str | None:
    """Download the docling model if missing; return ``"docling"`` if downloaded."""
    from aria.config.huggingface import HuggingFace
    from aria.config.pdf import Pdf

    if Pdf.backend == "markitdown":
        console.print(
            "[dim]ARIA_PDF_BACKEND=markitdown — skipping docling model download[/dim]"
        )
        return None
    if Pdf.is_model_cached():
        console.print("[green]✓[/green] Docling model already downloaded")
        return None
    console.print(f"[cyan]→[/cyan] Downloading docling model {Pdf.vlm_model_id}...")
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=Pdf.vlm_model_id, token=HuggingFace.token)
    return "docling"


def _download_models(dry_run: bool, preload_reranker: bool = False) -> list[str]:
    """Download models. Returns the list of downloaded labels."""
    if dry_run:
        console.print("[dim][dry-run] would download models[/dim]")
        return []
    downloaded = _download_embeddings()
    if (label := _download_docling_model()) is not None:
        downloaded.append(label)
    if preload_reranker and (label := _download_reranker_model()) is not None:
        downloaded.append(label)
    return downloaded


def _download_reranker_model() -> str | None:
    """Preload the small in-process FastEmbed reranker when enabled."""
    from aria.config.api import KnowledgeHub
    from aria.config.folders import Models

    if not KnowledgeHub.rerank_enabled:
        return None
    cache_dir = (
        Path(KnowledgeHub.rerank_cache_dir).expanduser()
        if KnowledgeHub.rerank_cache_dir
        else Models.path / "fastembed"
    )
    try:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        cache_dir.mkdir(parents=True, exist_ok=True)
        console.print(
            f"[cyan]→[/cyan] Downloading reranker ({KnowledgeHub.rerank_model})..."
        )
        TextCrossEncoder(model_name=KnowledgeHub.rerank_model, cache_dir=str(cache_dir))
        return f"reranker ({KnowledgeHub.rerank_model})"
    except Exception as exc:
        console.print(
            f"[yellow]⚠[/yellow] Reranker download failed (retrieval will "
            f"fall back to fused order): {exc}"
        )
        return None


def _vision_note(interactive: bool, choices: FeatureChoices) -> str | None:
    """Make off-by-default vision discoverable in interactive mode."""
    if interactive and not choices.vision:
        return "off (re-run with --with-vision to enable)"
    return None


def _print_summary(
    report: InitReport,
    installed: list[str],
    downloaded: list[str],
    interactive: bool,
    choices: FeatureChoices,
) -> None:
    table = Table(title="Aria init complete", show_header=True)
    table.add_column("Property", style="cyan", width=18)
    table.add_column("Value", style="green")
    table.add_row("NVIDIA GPU", "yes" if report.hardware.has_nvidia_gpu else "no")
    if choices.endpoint_url:
        table.add_row("LLM endpoint", choices.endpoint_url)
    if choices.model:
        table.add_row("Chat model", choices.model)
    note = _vision_note(interactive, choices)
    if note:
        table.add_row("Vision", note)
    for label, values in (
        (".env changed", report.changed_env_keys),
        ("Installed", installed),
        ("Downloaded", downloaded),
    ):
        if values:
            table.add_row(label, ", ".join(values))
    console.print(table)
    if report.warning:
        console.print(f"[yellow]⚠ {report.warning}[/yellow]")
    console.print(
        Panel(
            "[bold]Next:[/bold] run [cyan]aria server start[/cyan] to launch.",
            border_style="green",
            expand=False,
            padding=(0, 2),
        )
    )


def _print_preflight_failures(out: Console, failures) -> None:
    for failure in failures:
        out.print(f"{failure.name}: {failure.error}")
        if failure.hint:
            out.print(f"[dim]  → {failure.hint}[/dim]")


def _verify_preflight(dry_run: bool) -> None:
    """Run preflight; exit 1 on any failure."""
    if dry_run:
        return
    from aria.preflight import run_preflight_checks

    result = run_preflight_checks()
    if result.failures:
        _print_preflight_failures(error_console, result.failures)
        raise typer.Exit(1)

    console.print("[green]✓[/green] Preflight passed")


def _bootstrap_aria_home() -> None:
    """Step 1 — env file, dirs, DB, logs (idempotent)."""
    from aria.bootstrap import env_path
    from aria.initializer import (
        is_initialized,
        run_initialization,
    )

    if not is_initialized() or not env_path().exists():
        console.print("[cyan]→[/cyan] Bootstrapping ARIA_HOME...")
        run_initialization()


def _apply_features(
    hw: HardwareProfile,
    choices: FeatureChoices,
    dry_run: bool,
) -> InitReport:
    """Write init choices to .env, then reload env from disk."""
    console.print("[cyan]→[/cyan] Applying configuration...")
    report = run_init(
        hw,
        choices,
        dry_run=dry_run,
        progress=lambda m: console.print(f"[dim]{m}[/dim]"),
        write_marker=False,
    )
    if not dry_run:
        from aria.config import reload_env

        reload_env()
    return report


def _finalize(report: InitReport, dry_run: bool) -> None:
    """Warning, marker, and sanity check tail.

    The marker lands only after a fully successful init:
    ``run_init`` deferred it (``write_marker=False``) so install/download/
    preflight failures abort before the entry-point gate passes.
    """
    if dry_run:
        return
    if report.warning:
        console.print(f"[yellow]⚠ {report.warning}[/yellow]")
    write_init_completed_marker()
    if not is_init_completed():
        error_console.print("[red]✗[/red] Init completed but marker missing")
        raise typer.Exit(1)


def _restore_env_snapshot(env_file: Path, snapshot: bytes | None) -> None:
    """Roll back init's ``.env`` writes after a later step fails."""
    if snapshot is None:
        if env_file.exists():
            env_file.unlink()
        return
    if env_file.exists() and env_file.read_bytes() == snapshot:
        return
    try:
        env_file.write_bytes(snapshot)
    except OSError:
        # Read-only mount was never written anyway; nothing to roll back.
        pass


@app.callback(invoke_without_command=True)
def init_command(
    endpoint_url: Annotated[
        str | None,
        typer.Option("--endpoint-url", help="OpenAI-compatible endpoint URL."),
    ] = None,
    api_key: Annotated[
        str | None, typer.Option("--api-key", help="Endpoint API key.")
    ] = None,
    model: Annotated[
        str | None, typer.Option("--model", help="Chat model name.")
    ] = None,
    with_vision: Annotated[
        bool, typer.Option("--with-vision", help="Enable vision/image uploads.")
    ] = False,
    no_vision: Annotated[
        bool, typer.Option("--no-vision", help="Disable vision/image uploads.")
    ] = False,
    non_interactive: Annotated[
        bool,
        typer.Option(
            "--non-interactive",
            help="Derive everything from env vars (Docker); no prompts.",
        ),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Print the plan, change nothing."),
    ] = False,
) -> None:
    """Bootstrap ARIA_HOME, configure the LLM endpoint, install binaries, download models."""
    if dry_run:
        # A dry run changes nothing: bootstrapping (env file, dirs, DB,
        # logs) would violate that contract on a fresh ARIA_HOME.
        console.print("[dim][dry-run] skipping ARIA_HOME bootstrap — plan only[/dim]")
    else:
        _bootstrap_aria_home()

    # Detect hardware
    hw = detect_hardware()
    _print_hardware_summary(hw)

    # Resolve endpoint + vision choices
    choices = _resolve_choices(
        non_interactive=non_interactive,
        dry_run=dry_run,
        endpoint_url=endpoint_url,
        api_key=api_key,
        model=model,
        with_vision=with_vision,
        no_vision=no_vision,
    )

    from aria.bootstrap import env_path

    env_file = env_path()
    env_snapshot = env_file.read_bytes() if env_file.exists() else None
    try:
        # Apply choices + reload env
        report = _apply_features(hw, choices, dry_run)

        # Install binaries + download models
        installed = _install_binaries(dry_run)
        preload_reranker = sys.stdin.isatty() and not non_interactive and not dry_run
        downloaded = _download_models(dry_run, preload_reranker=preload_reranker)

        # Verify (preflight)
        _verify_preflight(dry_run)

        # Summary, then the completion marker on success only
        _print_summary(
            report,
            installed,
            downloaded,
            interactive=not non_interactive and not dry_run,
            choices=choices,
        )
        _finalize(report, dry_run)
    except BaseException:
        _restore_env_snapshot(env_file, env_snapshot)
        raise

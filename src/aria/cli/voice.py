"""Voice assistant component management commands for the Aria CLI.

Provides commands to download and check the whisper.cpp (STT) and
kokoro-tts (TTS) components. Mirrors ``cli/lightpanda.py``.

Commands:
    download: Download whisper.cpp + kokoro-tts and their models
    status: Check installed voice components and status
    enable: Turn the voice assistant on (ARIA_VOICE_ENABLED=true)
    disable: Turn the voice assistant off (ARIA_VOICE_ENABLED=false)
"""

import os
import re
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from aria.config import reload_env
from aria.config.api import Voice
from aria.config.folders import Bin, Models
from aria.scripts.voice import (
    download_kokoro,
    download_parakeet,
    download_piper,
    download_whisper_cpp,
)

app = typer.Typer(
    name="voice",
    help="Voice assistant component management commands.",
)

console = Console()
error_console = Console(stderr=True, style="bold red")


@app.command("download")
def download_command(
    model: str = typer.Option(
        None, help="Whisper GGUF model to download (default: Voice.whisper_model)"
    ),
):
    """Download the configured STT bundle and TTS profile.

    The whisper.cpp prebuilt includes both ``whisper-server`` and
    ``parakeet-cli``. Parakeet weights are fetched when the STT backend is
    not explicitly ``whisper-server``. The TTS profile downloads Kokoro by
    default or Piper when ``ARIA_TTS_VOICE_ENGINE=piper``.

    Example:
        ```bash
        aria voice download
        ```
    """
    try:
        console.print("[bold]=> Whisper.cpp / Parakeet (STT)[/bold]")
        download_whisper_cpp(model=model or Voice.whisper_model)
        if Voice.stt_backend != "whisper-server":
            console.print("[bold]=> Parakeet model[/bold]")
            download_parakeet()
        if Voice.tts_engine == "piper":
            console.print("[bold]=> Piper TTS[/bold]")
            download_piper()
        else:
            console.print("[bold]=> Kokoro TTS[/bold]")
            download_kokoro()
        console.print("[green]✓[/green] Voice components installed")
    except Exception as e:
        error_console.print(f"[red]✗[/red] Installation failed: {e}")
        raise typer.Exit(1)


@app.command("status")
def check_status():
    """Check installed voice component status.

    Displays the whisper.cpp binary, GGUF model, kokoro model directory,
    and whether voice features are available.

    Example:
        ```bash
        aria voice status
        ```
    """
    console.print("[bold]Voice Assistant Status[/bold]\n")

    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Property", style="cyan", width=20)
    table.add_column("Value", style="green")

    table.add_row("Bin Directory", str(Bin.path))
    table.add_row("Models Directory", str(Models.path))
    table.add_row(
        "Enabled", "[green]true[/green]" if Voice.enabled else "[yellow]false[/yellow]"
    )
    table.add_row("STT Backend", Voice.resolve_stt_backend() or "unavailable")
    table.add_row("STT Model", Voice.stt_model)
    table.add_row("Whisper Model", Voice.whisper_model)
    table.add_row("Whisper Port", str(Voice.whisper_port))
    table.add_row("Whisper Threads", str(Voice.whisper_threads))
    table.add_row("TTS Engine", Voice.resolve_tts_engine() or "unavailable")
    if Voice.tts_engine == "piper":
        table.add_row("Piper Voice", Voice.piper_voice)
    else:
        table.add_row("Kokoro Voice", Voice.kokoro_voice)
        table.add_row("Kokoro Lang", Voice.kokoro_lang)

    if not Voice.enabled:
        table.add_row(
            "Voice Features", "[yellow]Disabled (ARIA_VOICE_ENABLED=false)[/yellow]"
        )
    else:
        backend = Voice.resolve_stt_backend()
        if backend == "parakeet":
            parakeet = Voice.get_parakeet_binary_path()
            table.add_row(
                "Parakeet Binary", str(parakeet) if parakeet else "[red]missing[/red]"
            )
            table.add_row("Parakeet Model", str(Voice.get_parakeet_model_path()))
        else:
            whisper = Voice.get_whisper_binary_path()
            if whisper:
                table.add_row("Whisper Binary", str(whisper))
                table.add_row("Whisper Model File", str(Voice.get_whisper_model_path()))
                build_tag = whisper.parent / ".build_type"
                if build_tag.is_file():
                    table.add_row("Build Type", build_tag.read_text().strip())
                else:
                    table.add_row("Build Type", "[dim]unknown[/dim]")
            else:
                table.add_row("Whisper", "[yellow]✗ Not installed[/yellow]")

        if Voice.resolve_tts_engine() == "piper":
            table.add_row("Piper Model", str(Voice.get_piper_model_path()))
            table.add_row(
                "Piper Python",
                str(Voice.get_piper_python() or "[yellow]missing[/yellow]"),
            )
        elif Voice.is_kokoro_available():
            table.add_row("Kokoro Model", str(Voice.get_kokoro_model_path()))
        else:
            table.add_row("Kokoro Model", "[yellow]✗ Not installed[/yellow]")

        if Voice.is_available() and Voice.resolve_tts_engine() is not None:
            table.add_row("Voice Features", "[green]Available[/green]")
        else:
            table.add_row("Voice Features", "[yellow]Disabled[/yellow]")
            table.add_row("Install Command", "aria voice download")

    console.print(table)


def _set_env_flag(key: str, value: str) -> Path:
    """Upsert ``key = value`` in ``ARIA_HOME/.env`` and return its path."""
    env_path = Path(os.environ.get("ARIA_HOME", Path.home() / ".aria")) / ".env"
    env_path.parent.mkdir(parents=True, exist_ok=True)
    pattern = re.compile(rf"^{re.escape(key)}\s*=.*$", re.MULTILINE)
    text = env_path.read_text() if env_path.exists() else ""
    line = f"{key} = {value}"
    if pattern.search(text):
        text = pattern.sub(line, text)
    else:
        text = text.rstrip("\n") + ("\n\n" if text.strip() else "") + line + "\n"
    env_path.write_text(text)
    return env_path


@app.command("enable")
def enable_command():
    """Enable the voice assistant (writes ARIA_VOICE_ENABLED=true to .env)."""
    env_path = _set_env_flag("ARIA_VOICE_ENABLED", "true")
    reload_env()
    console.print(f"[green]✓[/green] Voice enabled in {env_path}")
    if not Voice.is_available():
        console.print(
            "[yellow]![/yellow] Components not installed — run: aria voice download"
        )
    console.print(
        "[dim]Restart Aria (aria chat / aria server) to start the STT/TTS backends.[/dim]"
    )


@app.command("disable")
def disable_command():
    """Disable the voice assistant (writes ARIA_VOICE_ENABLED=false to .env)."""
    env_path = _set_env_flag("ARIA_VOICE_ENABLED", "false")
    reload_env()
    console.print(f"[green]✓[/green] Voice disabled in {env_path}")
    console.print("[dim]Restart Aria to stop any running STT/TTS backends.[/dim]")

"""Download and manage voice assistant binaries and models.

Mirrors ``scripts/lightpanda.py``: a prebuilt whisper.cpp bundle (which
also contains parakeet-cli), plus the selected STT model. Kokoro and Piper
are installed via isolated ``uv tool`` environments, with their voice
artifacts fetched separately under ``~/.aria/models``.
"""

import platform
import shutil
import stat
import subprocess
import tarfile
from pathlib import Path

from loguru import logger
from rich.console import Console

from aria.config.folders import Bin, Models
from aria.scripts.lightpanda import _download_file

console = Console(width=200)

_WHISPER_REPO = "ggml-org/whisper.cpp"
_WHISPER_VERSION = "v1.9.2"
_WHISPER_RELEASES = f"https://github.com/{_WHISPER_REPO}/releases/download"
_WHISPER_MODEL_BASE = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main"
_PARAKEET_MODEL_BASE = "https://huggingface.co/ggml-org/parakeet-GGUF/resolve/main"
_PIPER_VOICES_BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0"
_KOKORO_RELEASES = "https://github.com/nazdridoy/kokoro-tts/releases/download/v1.0.0"

# Aria's own GitHub releases (where we host the CUDA build).
_ARIA_RELEASES = "https://github.com/malvavisc0/aria-ai/releases/download"

# Static CUDA whisper-server tarball name. Single source of truth — the
# release workflow (.github/workflows/release.yml) reads this constant to
# name the built artifact, the GitHub Release asset, and the download URL
# so the producer and consumer never drift. The "12.6" segment must match
# the CUDA toolkit pinned in release.yml and _MIN_CUDA_VERSION_FOR_GPU.
_WHISPER_CUDA_ASSET = "whisper-server-cuda-12.6-x86_64.tar.gz"

# CUDA minimum driver version (matches the 12.6 segment in _WHISPER_CUDA_ASSET
# and the toolkit pinned in release.yml).
_MIN_CUDA_VERSION_FOR_GPU = (12, 6)


def download_whisper_cpp(model: str | None = None) -> Path:
    """Fetch the whisper.cpp server binary plus the GGUF model.

    Detects the hardware and downloads the appropriate build:
    - NVIDIA GPU + compatible CUDA driver -> static CUDA build from
      Aria's GitHub releases (GPU-accelerated, ~75-95x faster STT).
    - No NVIDIA GPU -> official CPU prebuilt from whisper.cpp releases.

    Args:
        model: HuggingFace GGUF model name (e.g. ``large-v3-turbo-q5_0``).
            Defaults to the configured ``Voice.whisper_model`` so the
            downloaded file matches the preflight check's expected path.

    Returns:
        The whisper-server binary path.

    Raises:
        RuntimeError: On download failure or unsupported platform.
    """
    Bin.path.mkdir(parents=True, exist_ok=True)

    if model is None:
        from aria.config.api import Voice

        model = Voice.whisper_model

    target = _detect_whisper_target()
    url = _whisper_download_url(target)
    asset_name = url.rsplit("/", 1)[-1]
    archive = Bin.path / asset_name

    console.print(f"[cyan]Downloading[/cyan] whisper-server ({target} build)...")
    try:
        _download_file(url, archive)
    except RuntimeError as exc:
        # The CUDA build is hosted on Aria's own releases and may not be
        # published for every version (asset 404). Fall back to the
        # official CPU prebuilt so the install still succeeds for both
        # the GUI wizard and `aria init` — parity by construction.
        if target != "cuda" or "404" not in str(exc):
            raise
        logger.warning(
            "CUDA whisper build unavailable ({}); falling back to CPU build",
            exc,
        )
        target = "cpu"
        url = _whisper_download_url(target)
        asset_name = url.rsplit("/", 1)[-1]
        archive = Bin.path / asset_name
        console.print(f"[cyan]Downloading[/cyan] whisper-server ({target} build)...")
        _download_file(url, archive)

    dest_dir = Bin.path
    dest_dir.mkdir(parents=True, exist_ok=True)
    binary = _extract_whisper_binary(archive, dest_dir)
    archive.unlink()
    if platform.system() != "Windows":
        binary.chmod(binary.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        parakeet = dest_dir / "parakeet-cli"
        if parakeet.is_file():
            parakeet.chmod(
                parakeet.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
            )

    # Tag the build type for status reporting.
    (dest_dir / ".build_type").write_text(target)

    # Fetch the GGUF model from HuggingFace into ~/.aria/models.
    Models.path.mkdir(parents=True, exist_ok=True)
    model_path = Models.path / f"ggml-{model}.bin"
    console.print(f"[cyan]Downloading[/cyan] model ggml-{model}.bin...")
    _download_file(f"{_WHISPER_MODEL_BASE}/ggml-{model}.bin", model_path)

    console.print(f"[green]✓[/green] whisper.cpp ({target}) installed at {binary}")
    return binary


def download_parakeet(model: str | None = None) -> Path:
    """Download the configured Parakeet GGML model.

    ``parakeet-cli`` itself arrives with the whisper.cpp prebuilt, so this
    only fetches the model weights. The file is CC-BY-4.0; see the model card
    and Aria's voice documentation for attribution.
    """
    from aria.config.api import Voice

    name = model or Voice.stt_model
    if not name.endswith(".bin"):
        name = f"{name}.bin"
    Models.path.mkdir(parents=True, exist_ok=True)
    model_path = Models.path / name
    console.print(f"[cyan]Downloading[/cyan] Parakeet model {name}...")
    _download_file(f"{_PARAKEET_MODEL_BASE}/{name}", model_path)
    console.print(f"[green]✓[/green] Parakeet model installed at {model_path}")
    return model_path


def download_piper(voice: str | None = None) -> Path:
    """Install the isolated piper-tts tool and fetch one voice.

    The piper-tts engine is GPL-3.0-or-later; installing it into its own
    uv tool environment keeps it out of Aria's package tree and interactive
    dependency graph.
    """
    from aria.config.api import Voice

    voice_name = voice or Voice.piper_voice
    try:
        language, name, quality = voice_name.split("-", 2)
    except ValueError as exc:
        raise RuntimeError(
            f"Piper voice must look like en_US-lessac-medium, got {voice_name!r}"
        ) from exc

    console.print("[cyan]Installing[/cyan] piper-tts (isolated uv tool env)")
    subprocess.run(
        ["uv", "tool", "install", "--python", "3.12", "piper-tts"],
        check=True,
        timeout=600,
    )
    piper_dir = Models.path / "piper"
    piper_dir.mkdir(parents=True, exist_ok=True)
    base = (
        f"{_PIPER_VOICES_BASE}/{language[:2]}/{language}/{name}/{quality}/{voice_name}"
    )
    for suffix in (".onnx", ".onnx.json"):
        console.print(f"[cyan]Downloading[/cyan] {voice_name}{suffix}...")
        _download_file(f"{base}{suffix}", piper_dir / f"{voice_name}{suffix}")

    python_exe = Voice.get_piper_python()
    if python_exe is not None:
        console.print(f"[green]✓[/green] piper interpreter: {python_exe}")
    console.print(f"[green]✓[/green] Piper voice installed at {piper_dir}")
    return piper_dir


def download_kokoro() -> Path:
    """Install kokoro-tts via ``uv tool install`` and fetch its model files.

    Returns:
        The kokoro model directory.

    Raises:
        RuntimeError: On install or download failure.
    """
    kokoro_dir = Models.path / "kokoro"
    kokoro_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Installing kokoro-tts (isolated uv tool env)")
    subprocess.run(
        ["uv", "tool", "install", "--python", "3.12", "kokoro-tts"],
        check=True,
        timeout=600,
    )

    for fname in ("kokoro-v1.0.onnx", "voices-v1.0.bin"):
        console.print(f"[cyan]Downloading[/cyan] {fname}...")
        _download_file(f"{_KOKORO_RELEASES}/{fname}", kokoro_dir / fname)

    from aria.config.api import Voice

    python_exe = Voice.get_kokoro_python()
    if python_exe is not None:
        console.print(f"[green]✓[/green] kokoro-tts interpreter: {python_exe}")
    console.print(f"[green]✓[/green] kokoro-tts model installed at {kokoro_dir}")
    return kokoro_dir


def _detect_whisper_target() -> str:
    """Detect which whisper.cpp build to download for this system.

    Returns one of:
        - "cuda"  — NVIDIA GPU with a compatible CUDA driver
        - "cpu"   — no NVIDIA GPU, or CUDA driver too old

    Raises:
        RuntimeError: On non-Linux platforms (no prebuilt available).
    """
    system = platform.system().lower()

    if system != "linux":
        raise RuntimeError(
            f"No prebuilt whisper.cpp binary for {system}. "
            "Only Linux is supported by 'aria voice download'; build "
            "whisper.cpp from source on other platforms."
        )

    try:
        from aria.helpers.nvidia import get_cuda_version, get_total_vram_mb

        if get_total_vram_mb() > 0:
            cuda_ver = get_cuda_version()
            if cuda_ver:
                major, minor = cuda_ver.split(".", 1)
                if (int(major), int(minor)) >= _MIN_CUDA_VERSION_FOR_GPU:
                    return "cuda"
                logger.warning(
                    f"CUDA {cuda_ver} detected but whisper GPU build "
                    f"requires >= {_MIN_CUDA_VERSION_FOR_GPU[0]}."
                    f"{_MIN_CUDA_VERSION_FOR_GPU[1]}; "
                    "falling back to CPU build"
                )
    except Exception as exc:
        logger.debug(f"NVIDIA detection failed: {exc}")
    return "cpu"


def _whisper_download_url(target: str) -> str:
    """Resolve the whisper-server download URL for a build target.

    - "cuda": static CUDA build from Aria's GitHub releases
    - "cpu":  official CPU prebuilt from whisper.cpp releases
    """
    if target == "cuda":
        from aria import __version__

        return f"{_ARIA_RELEASES}/v{__version__}/{_WHISPER_CUDA_ASSET}"
    # CPU prebuilt from official whisper.cpp releases
    machine = platform.machine().lower()
    if any(tok in machine for tok in ("aarch64", "arm64")):
        asset = "whisper-bin-ubuntu-arm64.tar.gz"
    else:
        asset = "whisper-bin-ubuntu-x64.tar.gz"
    return f"{_WHISPER_RELEASES}/{_WHISPER_VERSION}/{asset}"


def _ensure_soname_links(dest_dir: Path) -> None:
    """Recreate missing SONAME symlinks for bundled ``lib*.so.N.M`` files.

    The binaries load their companions by SONAME (``libparakeet.so.1``,
    ``libwhisper.so.1``, ``libggml.so.0``). Older installers could drop the
    tarball's symlink chains during flattening, leaving the runtime with only
    the versioned real files — the binaries then fail with "error while
    loading shared libraries". Repair idempotently: for every real library
    ``libX.so.N.M`` create ``libX.so.N`` → ``libX.so.N.M`` and ``libX.so`` →
    ``libX.so.N`` when absent.
    """
    for real in sorted(dest_dir.glob("lib*.so.*.*")):
        if real.is_symlink() or not real.is_file():
            continue
        # e.g. libparakeet.so.1.9.2 -> soname libparakeet.so.1 -> dev link libparakeet.so
        name = real.name
        base = name[: name.rfind(".", 0, name.rfind("."))]  # libparakeet.so.1
        dev = base[: base.rfind(".")]  # libparakeet.so
        soname = dest_dir / base
        if not soname.exists():
            soname.symlink_to(real.name)
        devlink = dest_dir / dev
        if not devlink.exists():
            devlink.symlink_to(base)


def _extract_whisper_binary(archive: Path, dest_dir: Path) -> Path:
    """Extract the whisper bundle flat into ``dest_dir`` and return the binary.

    The prebuilt tarballs nest ``whisper-server`` (plus the ``libggml*.so``
    it loads from its own directory) under a release dir such as
    ``whisper-bin-ubuntu-x64/``. The runtime contract is the flat layout
    ``<dest_dir>/whisper-server``, so the archive contents are flattened
    into ``dest_dir`` — anything less silently breaks the path
    ``Voice.get_whisper_binary_path()`` resolves.

    Args:
        archive: The downloaded tarball.
        dest_dir: Directory to install into (flat).

    Returns:
        The path ``<dest_dir>/whisper-server``.

    Raises:
        RuntimeError: If the archive has no whisper-server binary.
    """
    try:
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(dest_dir, filter="data")
    except (tarfile.TarError, OSError) as e:
        raise RuntimeError(f"Failed to extract whisper.cpp archive: {e}") from e

    binary = dest_dir / "whisper-server"
    if binary.is_file():
        _ensure_soname_links(dest_dir)
        return binary

    for nested in sorted(dest_dir.rglob("whisper-server")):
        if not nested.is_file():
            continue
        for sibling in nested.parent.iterdir():
            # Symlinks must move too: if a real library is renamed first its
            # symlink dangles, is_file() reports False, and the link would be
            # silently skipped — breaking libparakeet.so.1/libwhisper.so.1.
            if sibling.is_file() or sibling.is_symlink():
                sibling.rename(dest_dir / sibling.name)
        nested_dir = nested.parent
        try:
            nested_dir.rmdir()
        except OSError:
            shutil.rmtree(nested_dir, ignore_errors=True)
        if binary.is_file():
            _ensure_soname_links(dest_dir)
            return binary
        break

    raise RuntimeError("whisper-server binary not found in downloaded archive")

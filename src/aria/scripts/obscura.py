"""Download and manage the Obscura browser binary from GitHub releases.

Obscura is a self-contained headless browser with a CDP server, rendering,
and screenshots. The ``-stealth`` release build is used so the same binary
can run with ``--stealth`` when configured.

Example:
    ```python
    from pathlib import Path
    from aria.scripts.obscura import download_obscura

    # Download the pinned release to the default bin directory
    download_obscura(bin_dir=Path("bin"))
    ```
"""

from __future__ import annotations

import hashlib
import platform
import shutil
import stat
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

from loguru import logger
from rich.console import Console
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)

console = Console(width=200)

GITHUB_REPO = "h4ckf0r0day/obscura"
BINARY_NAME = "obscura"
_BASE_URL = f"https://github.com/{GITHUB_REPO}/releases/download"
_DOWNLOAD_TIMEOUT = 300
_CHECKSUM_TIMEOUT = 60


def download_obscura(bin_dir: Path, version: str | None = None) -> Path:
    """Download the Obscura browser binary for the current platform.

    Args:
        bin_dir: Directory to install the binary to.
        version: Specific release tag (default: configured ``Obscura.version``).

    Returns:
        Path to the installed binary.

    Raises:
        RuntimeError: If the platform is unsupported, the download fails,
            the checksum does not match, or the archive has no binary.
    """
    bin_dir = Path(bin_dir)
    bin_dir.mkdir(parents=True, exist_ok=True)

    from aria.config.api import Obscura

    raw_version = (version or Obscura.version).strip()
    # Named tags ("nightly") pass through; bare semver gets the "v" prefix.
    tag = f"v{raw_version}" if raw_version[:1].isdigit() else raw_version
    logger.info(f"Downloading Obscura {tag}")

    asset_name = _get_platform_asset_name()
    if not asset_name:
        raise RuntimeError(
            "No Obscura binary available for platform: "
            f"{platform.system()}-{platform.machine()}"
        )

    base = f"{_BASE_URL}/{tag}"
    archive_path = bin_dir / f".{asset_name}.part"
    binary_path = bin_dir / BINARY_NAME
    expected = _fetch_checksum(f"{base}/SHA256SUMS", asset_name)

    try:
        console.print(f"[cyan]Downloading[/cyan] {asset_name}...")
        _download_file(f"{base}/{asset_name}", archive_path)
        actual = _sha256(archive_path)
        if actual != expected:
            raise RuntimeError(
                f"Checksum mismatch for {asset_name}: expected {expected}, got {actual}"
            )
        _extract_binary(archive_path, binary_path)
    finally:
        archive_path.unlink(missing_ok=True)

    console.print(f"[green]✓[/green] Downloaded to {binary_path}")
    console.print("[green]✓[/green] Obscura ready (rendering and screenshots included)")

    return binary_path


def _get_platform_asset_name() -> str | None:
    """Return the stealth-build asset name for this platform.

    Returns:
        Asset name string, or None when the platform is unsupported.
    """
    system = platform.system().lower()
    machine = platform.machine().lower()

    if system == "linux":
        arch = "aarch64" if "aarch64" in machine or "arm64" in machine else "x86_64"
        return f"obscura-{arch}-linux-stealth.tar.gz"
    if system == "darwin":
        arch = "aarch64" if "arm" in machine or "aarch64" in machine else "x86_64"
        return f"obscura-{arch}-macos-stealth.tar.gz"
    return None


def _fetch_checksum(url: str, asset_name: str) -> str:
    """Fetch the SHA256SUMS release asset and return the asset's hash."""
    try:
        with urllib.request.urlopen(url, timeout=_CHECKSUM_TIMEOUT) as response:
            text = response.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, OSError) as exc:
        raise RuntimeError(f"Failed to fetch Obscura checksums: {exc}") from exc

    checksum = _parse_checksum(text, asset_name)
    if checksum is None:
        raise RuntimeError(f"SHA256SUMS does not list {asset_name}")
    return checksum


def _parse_checksum(text: str, asset_name: str) -> str | None:
    """Return the checksum for ``asset_name`` from a SHA256SUMS file."""
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 2:
            continue
        digest, listed_name = parts
        if listed_name.lstrip("*") == asset_name:
            return digest.lower()
    return None


def _sha256(path: Path) -> str:
    """Return the lowercase SHA-256 digest of *path*."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_file(url: str, dest: Path) -> None:
    """Download *url* to *dest* with a progress bar.

    The caller owns *dest* cleanup. Writes to the given temporary path so
    an interrupted download never leaves a truncated binary behind.
    """
    import sys

    in_tty = sys.stdout.isatty()
    try:
        request = urllib.request.Request(
            url, headers={"Accept": "application/octet-stream"}
        )
        with urllib.request.urlopen(request, timeout=_DOWNLOAD_TIMEOUT) as response:
            total_size = int(response.headers.get("Content-Length", 0) or 0)
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                DownloadColumn(),
                TransferSpeedColumn(),
                TimeRemainingColumn(),
                console=console,
                disable=not in_tty,
            ) as progress:
                task = progress.add_task(
                    "Downloading", total=total_size if total_size > 0 else None
                )
                with open(dest, "wb") as f:
                    downloaded = 0
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                        downloaded += len(chunk)
                        progress.update(
                            task,
                            completed=downloaded,
                            total=total_size or downloaded,
                        )
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"Failed to download from {url}: HTTP {exc.code} {exc.reason}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to download from {url}: {exc.reason}") from exc
    except OSError as exc:
        raise RuntimeError(f"Download failed: {exc}") from exc


def _extract_binary(archive_path: Path, binary_path: Path) -> None:
    """Extract the ``obscura`` member from the release archive.

    Only the exact member is read, so archive paths cannot escape the
    destination. The binary is chmod'ed and atomically replaced.
    """
    tmp_binary = binary_path.with_name(binary_path.name + ".part")
    try:
        with tarfile.open(archive_path, "r:gz") as archive:
            try:
                member = archive.getmember(BINARY_NAME)
            except KeyError as exc:
                raise RuntimeError(
                    f"Obscura archive does not contain {BINARY_NAME!r}"
                ) from exc
            if not member.isfile():
                raise RuntimeError(
                    f"Obscura archive member {BINARY_NAME!r} is not a file"
                )
            source = archive.extractfile(member)
            if source is None:
                raise RuntimeError(f"Could not read {BINARY_NAME!r} from archive")
            with source, open(tmp_binary, "wb") as dest:
                shutil.copyfileobj(source, dest)

        mode = tmp_binary.stat().st_mode
        tmp_binary.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        tmp_binary.replace(binary_path)
    finally:
        tmp_binary.unlink(missing_ok=True)

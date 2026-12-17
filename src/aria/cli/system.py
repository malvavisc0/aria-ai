"""System information commands for the Aria CLI.

Provides hardware inspection (CPU, RAM, GPU, OS), VRAM diagnostics,
and NVLink status.

Example:
    ```bash
    aria system hardware        # CPU, RAM, OS, GPU summary (JSON)
    aria system gpu             # Detailed NVIDIA GPU table
    aria system vram            # VRAM per GPU
    ```
"""

import json
import os
import platform
import subprocess

import typer
from loguru import logger
from rich.console import Console
from rich.table import Table

from aria.helpers.nvidia import (
    check_nvidia_smi_available,
    detect_gpu_count,
    detect_gpus_with_details,
    detect_nvlink,
    get_cuda_version,
    get_free_vram_per_gpu,
    get_nvidia_smi_version,
    get_total_vram_mb,
)

app = typer.Typer(
    name="system",
    help="Hardware inspection and GPU diagnostics.",
)

console = Console()
error_console = Console(stderr=True, style="bold red")


@app.command("gpu")
def show_gpu_info():
    """Display detailed GPU information.

    Shows comprehensive information about all detected NVIDIA GPUs:
    - GPU index and name
    - UUID
    - Memory (total, used, free)
    - Memory utilization percentage
    - Power (limit and current draw)
    - Temperature
    - Fan speed
    - Driver version
    - Display and compute mode status

    Example:
        ```bash
        aria system gpu
        ```
    """
    if not check_nvidia_smi_available():
        error_console.print(
            "[red]✗[/red] nvidia-smi not available. Ensure NVIDIA drivers are installed."
        )
        raise typer.Exit(1)

    gpus = detect_gpus_with_details()

    if not gpus:
        console.print("[yellow]No NVIDIA GPUs detected.[/yellow]")
        return

    console.print("[bold]GPU Summary[/bold]\n")

    summary_table = Table(show_header=True, header_style="bold cyan")
    summary_table.add_column("Property", style="cyan", width=20)
    summary_table.add_column("Value", style="green")

    summary_table.add_row("GPU Count", str(len(gpus)))
    summary_table.add_row("Driver Version", gpus[0].driver_version)
    summary_table.add_row("nvidia-smi Version", get_nvidia_smi_version())
    cuda_ver = get_cuda_version()
    summary_table.add_row("CUDA Version", cuda_ver if cuda_ver else "N/A")

    console.print(summary_table)
    console.print()

    console.print("[bold]GPU Details[/bold]\n")

    detail_table = Table(show_header=True, header_style="bold cyan")
    detail_table.add_column("Index", style="cyan", width=6)
    detail_table.add_column("Name", style="green")
    detail_table.add_column("Memory (MiB)", style="yellow")
    detail_table.add_column("Util %", style="magenta", width=8)
    detail_table.add_column("Power (W)", style="blue", width=10)
    detail_table.add_column("Temp (°C)", style="red", width=10)
    detail_table.add_column("Fan %", style="dim", width=8)

    for gpu in gpus:
        detail_table.add_row(
            str(gpu.index),
            gpu.name,
            f"{gpu.used_memory}/{gpu.total_memory} ({gpu.free_memory} free)",
            f"{gpu.memory_utilization:.1f}%",
            f"{gpu.power_draw}/{gpu.power_limit}",
            str(gpu.temperature),
            str(gpu.fan_speed),
        )

    console.print(detail_table)


@app.command("vram")
def show_vram():
    """Show VRAM usage per GPU.

    Displays VRAM information for each GPU:
    - Total VRAM
    - Used VRAM
    - Free VRAM
    - Utilization percentage

    Example:
        ```bash
        aria system vram
        ```
    """
    if not check_nvidia_smi_available():
        error_console.print(
            "[red]✗[/red] nvidia-smi not available. Ensure NVIDIA drivers are installed."
        )
        raise typer.Exit(1)

    total_vram = get_total_vram_mb()
    free_vram_list = get_free_vram_per_gpu()
    gpu_count = detect_gpu_count()

    if gpu_count == 0:
        console.print("[yellow]No NVIDIA GPUs detected.[/yellow]")
        return

    console.print("[bold]VRAM Usage[/bold]\n")

    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("GPU Index", style="cyan", width=10)
    table.add_column("Free VRAM (MiB)", style="green")
    table.add_column("Free VRAM (GiB)", style="green")

    for i, free_vram in enumerate(free_vram_list):
        table.add_row(
            str(i),
            str(free_vram),
            f"{free_vram / 1024:.2f}",
        )

    console.print(table)
    console.print(
        f"\n[dim]Total VRAM: {total_vram} MiB ({total_vram / 1024:.2f} GiB)[/dim]"
    )


@app.command("nvlink")
def check_nvlink():
    """Check NVLink connectivity status.

    Detects NVLink connections between GPUs and reports bonding status.
    NVLink provides high-bandwidth GPU-to-GPU interconnect.

    Example:
        ```bash
        aria system nvlink
        ```
    """
    if not check_nvidia_smi_available():
        error_console.print(
            "[red]✗[/red] nvidia-smi not available. Ensure NVIDIA drivers are installed."
        )
        raise typer.Exit(1)

    has_nvlink, bond_type = detect_nvlink()

    console.print("[bold]NVLink Status[/bold]\n")

    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Property", style="cyan", width=20)
    table.add_column("Value", style="green")

    if has_nvlink:
        table.add_row("NVLink Detected", "[green]✓ Yes[/green]")
        if bond_type:
            table.add_row("Bond Type", bond_type)
        else:
            table.add_row("Bond Type", "Not bonded")
    else:
        table.add_row("NVLink Detected", "[red]✗ No[/red]")

    console.print(table)


@app.command("info")
def system_overview():
    """Display system overview with GPU and driver information.

    Shows a quick summary of:
    - NVIDIA driver availability
    - GPU count
    - Total VRAM
    - NVLink status

    Example:
        ```bash
        aria system info
        ```
    """
    console.print("[bold]System Overview[/bold]\n")

    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Property", style="cyan", width=20)
    table.add_column("Value", style="green")

    if check_nvidia_smi_available():
        table.add_row("NVIDIA Driver", "[green]✓ Available[/green]")
        table.add_row("nvidia-smi Version", get_nvidia_smi_version())
        cuda_ver = get_cuda_version()
        table.add_row("CUDA Version", cuda_ver if cuda_ver else "N/A")
        table.add_row("GPU Count", str(detect_gpu_count()))

        total_vram = get_total_vram_mb()
        table.add_row("Total VRAM", f"{total_vram} MiB ({total_vram / 1024:.2f} GiB)")

        has_nvlink, bond_type = detect_nvlink()
        if has_nvlink:
            nvlink_status = f"[green]✓ Available[/green] ({bond_type or 'unbonded'})"
        else:
            nvlink_status = "[red]✗ Not available[/red]"
        table.add_row("NVLink", nvlink_status)
    else:
        table.add_row("NVIDIA Driver", "[red]✗ Not available[/red]")
        table.add_row("GPU Count", "0")

    console.print(table)


@app.command("hardware")
def hardware_cmd():
    """Show host hardware summary as JSON (CPU, RAM, OS, GPU).

    Returns a JSON object with OS details, CPU core count, memory,
    and detected NVIDIA GPUs. Useful for agent introspection.
    """

    def _physical_cores() -> int | None:
        """Physical CPU cores; None when the platform hides them."""
        try:
            if platform.system() == "Linux":
                # Count unique (physical socket, core) pairs — logical
                # siblings (SMT) share both ids.
                pairs: set[tuple[str, str]] = set()
                physical_id = core_id = ""
                with open("/proc/cpuinfo") as f:
                    for line in f:
                        if line.startswith("physical id"):
                            physical_id = line.split(":", 1)[1].strip()
                        elif line.startswith("core id"):
                            core_id = line.split(":", 1)[1].strip()
                            pairs.add((physical_id, core_id))
                return len(pairs) or None
            if platform.system() == "Darwin":
                result = subprocess.run(
                    ["sysctl", "-n", "hw.physicalcpu"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if result.returncode == 0 and result.stdout.strip().isdigit():
                    return int(result.stdout.strip())
        except (OSError, ValueError, subprocess.SubprocessError):
            # SubprocessError covers a hung sysctl hitting its timeout;
            # the count is best-effort, None means "platform hides it".
            pass
        return None

    info = {
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "cpu": {
            # os.cpu_count() counts hardware threads (SMT); physical
            # cores come from the platform cache — report both, keyed
            # accurately, so consumers do not double the core count.
            "physical_cores": _physical_cores(),
            "logical_cores": os.cpu_count(),
        },
    }
    try:
        if platform.system() == "Darwin":
            result = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode == 0:
                total_bytes = int(result.stdout.strip())
                info["memory"] = {
                    "total_bytes": total_bytes,
                    "total_gb": round(total_bytes / (1024**3), 2),
                }
        elif platform.system() == "Linux":
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        info["memory"] = {
                            "total_kb": kb,
                            "total_gb": round(kb / (1024**2), 2),
                        }
                        break
    except (OSError, ValueError, subprocess.SubprocessError):
        # Memory reporting is best-effort; the key is omitted when the
        # platform does not expose it.
        pass

    try:
        if check_nvidia_smi_available():
            gpus = detect_gpus_with_details()
            info["gpus"] = [
                {
                    "index": gpu.index,
                    "name": gpu.name,
                    "total_memory_mb": gpu.total_memory,
                    "free_memory_mb": gpu.free_memory,
                    "temperature": gpu.temperature,
                }
                for gpu in gpus
            ]
    except Exception:
        # GPU detection must never fail the whole report; an empty list
        # is the accurate answer when probing fails — but the failure
        # must still be diagnosable in --json output triage.
        logger.opt(exception=True).debug("GPU detection failed for system report")
        info["gpus"] = []

    typer.echo(json.dumps(info, indent=2))

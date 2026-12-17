"""NVIDIA GPU detection and nvidia-smi parsing helpers."""

import re
import subprocess

from loguru import logger
from pydantic import BaseModel

# Every nvidia-smi probe is bounded: a wedged driver must fail the probe
# (and fall back to "no GPU") instead of hanging preflight or startup.
_NVIDIA_SMI_TIMEOUT = 10.0


class GPUMetadata(BaseModel):
    """
    Pydantic model to store detailed information about a GPU.
    """

    index: int
    name: str
    uuid: str
    total_memory: int  # in MiB
    used_memory: int  # in MiB
    free_memory: int  # in MiB
    memory_utilization: float  # percentage
    power_limit: int  # in watts
    power_draw: int  # in watts
    temperature: int  # in Celsius
    fan_speed: int  # in percent
    driver_version: str
    display_active: bool
    compute_mode: str


def _parse_memory(values: list[str]) -> tuple[int, int, int] | None:
    try:
        total_mem = int(float(values[3])) if values[3] else 0
        used_mem = int(float(values[4])) if values[4] else 0
        free_mem = int(float(values[5])) if values[5] else 0
    except (ValueError, IndexError):
        return None
    return total_mem, used_mem, free_mem


def _parse_numeric(value: str, suffixes: list[str] | None = None) -> int:
    """Parse numeric value, optionally removing unit suffixes."""
    if not value:
        return 0
    try:
        cleaned = value
        if suffixes:
            for suffix in suffixes:
                cleaned = cleaned.replace(suffix, "")
        return int(float(cleaned))
    except (ValueError, AttributeError):
        return 0


def _parse_display_active(value: str) -> bool:
    return value.lower() in ("enabled", "yes", "true", "1")


def _parse_gpu_line(line: str) -> GPUMetadata | None:
    values = [v.strip() for v in line.split(",")]
    if len(values) < 13:
        return None
    memory = _parse_memory(values)
    if memory is None:
        return None
    total_mem, used_mem, free_mem = memory
    memory_util = round((used_mem / total_mem * 100), 2) if total_mem > 0 else 0.0
    return GPUMetadata(
        index=int(values[0]),
        name=values[1],
        uuid=values[2],
        total_memory=total_mem,
        used_memory=used_mem,
        free_memory=free_mem,
        memory_utilization=memory_util,
        power_limit=_parse_numeric(values[8], ["W", "w"]),
        power_draw=_parse_numeric(values[9], ["W", "w"]),
        temperature=_parse_numeric(values[10], ["C", "c"]),
        fan_speed=_parse_numeric(values[11], ["%"]),
        driver_version=values[7],
        display_active=_parse_display_active(values[12]),
        compute_mode=values[6],
    )


def _query_nvidia_smi() -> str:
    return subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,uuid,memory.total,memory.used,memory.free,"
            "compute_mode,driver_version,power.limit,power.draw,temperature.gpu,"
            "fan.speed,display_active",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=_NVIDIA_SMI_TIMEOUT,
    ).stdout


def detect_gpus_with_details(log_errors: bool = False) -> list[GPUMetadata]:
    """
    Detect all installed NVIDIA GPUs with detailed information.

    Executes nvidia-smi query to gather comprehensive GPU information
    including memory, power, temperature, fan speed, and more.

    Args:
        log_errors: If True, log warnings when nvidia-smi fails.

    Returns:
        List[GPUMetadata]: A list of GPUMetadata objects, one for each detected GPU.
                          Returns empty list if nvidia-smi is unavailable or fails.
    """
    try:
        stdout = _query_nvidia_smi()
    except Exception as exc:
        if log_errors:
            logger.warning(f"Failed to detect GPUs: {exc}")
        return []

    gpus = []
    for line in stdout.strip().split("\n"):
        if not line.strip():
            continue
        gpu = _parse_gpu_line(line)
        if gpu is not None:
            gpus.append(gpu)
    return gpus


def detect_gpu_count() -> int:
    """
    Detect the number of available GPUs on the system.

    Executes `nvidia-smi -L` via subprocess to list all GPUs and counts the
    non-empty lines in the output. Returns 0 if nvidia-smi is not available
    or fails to execute.

    Returns:
        int: Number of GPUs detected (0 if nvidia-smi fails or is unavailable)
    """
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "-L",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=_NVIDIA_SMI_TIMEOUT,
        )
        lines = [
            line.strip() for line in result.stdout.strip().split("\n") if line.strip()
        ]
        return len(lines)
    except (
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
        FileNotFoundError,
    ):
        return 0


def get_total_vram_mb() -> int:
    """
    Calculate the total VRAM across all available GPUs.

    Executes `nvidia-smi --query-gpu=memory.total` to query VRAM for each GPU,
    sums all values, and returns the total in MiB. Returns 0 if nvidia-smi
    is unavailable or parsing fails.

    Returns:
        int: Total VRAM across all GPUs in MiB (0 on failure)
    """
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=_NVIDIA_SMI_TIMEOUT,
        )
        vram_values = [
            vram.strip() for vram in result.stdout.strip().split("\n") if vram.strip()
        ]
        total_vram = sum(int(vram) for vram in vram_values)
        return total_vram
    except (
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
        FileNotFoundError,
        ValueError,
    ):
        return 0


def get_per_gpu_vram_mb() -> int:
    """Get VRAM of a single GPU (assumes homogeneous GPUs for TP).

    Queries per-GPU VRAM directly via a single ``nvidia-smi`` call.
    For single-GPU systems this is identical to ``get_total_vram_mb()``.
    For multi-GPU systems this returns the per-GPU VRAM, which is what
    vLLM's ``--gpu-memory-utilization`` actually applies to.

    Returns:
        Per-GPU VRAM in MiB, or 0 if nvidia-smi is unavailable.
    """
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=_NVIDIA_SMI_TIMEOUT,
        )
        vram_values = [
            int(vram.strip())
            for vram in result.stdout.strip().split("\n")
            if vram.strip()
        ]
        if not vram_values:
            return 0
        # Return the minimum per-GPU VRAM (most constrained for TP)
        return min(vram_values)
    except (
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
        FileNotFoundError,
        ValueError,
    ):
        return 0


def get_free_vram_per_gpu() -> list[int]:
    """
    Get the free VRAM for each available GPU.

    Executes `nvidia-smi --query-gpu=memory.free` to query free memory for
    each GPU and returns a list of free VRAM values in MiB. Returns empty
    list if nvidia-smi is unavailable or parsing fails.

    Returns:
        List[int]: List of free VRAM values per GPU in MiB (empty list on failure)
    """
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=_NVIDIA_SMI_TIMEOUT,
        )
        free_vram_values = [
            int(vram.strip())
            for vram in result.stdout.strip().split("\n")
            if vram.strip()
        ]
        return free_vram_values
    except (
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
        FileNotFoundError,
        ValueError,
    ):
        return []


def detect_nvlink() -> tuple[bool, str | None]:
    """
    Detect NVLink connectivity and bonding status between GPUs.

    Executes `nvidia-smi topo -m` to check GPU topology and searches for
    NVLink indicators (NV1-NV9 pattern) and bonded connections.

    Returns:
        Tuple[bool, Optional[str]]: A tuple containing:
            - bool: True if NVLink is detected, False otherwise
            - Optional[str]: "Bonded" if bonded connection found, None otherwise
    """
    try:
        result = subprocess.run(
            ["nvidia-smi", "topo", "-m"],
            capture_output=True,
            text=True,
            check=True,
            timeout=_NVIDIA_SMI_TIMEOUT,
        )

        nvlink_pattern = re.compile(r"NV\d")
        bond_pattern = re.compile(r"Bonded")

        has_nvlink = bool(nvlink_pattern.search(result.stdout))
        bond_type = "Bonded" if bond_pattern.search(result.stdout) else None

        return (has_nvlink, bond_type)

    except (
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
        FileNotFoundError,
    ):
        return (False, None)


def check_nvidia_smi_available() -> bool:
    """
    Check if nvidia-smi is available and executable on the system.

    Executes `nvidia-smi --version` to verify availability. Returns True if
    nvidia-smi is found and executable, False otherwise.

    Returns:
        bool: True if nvidia-smi is available, False otherwise
    """
    try:
        subprocess.run(
            ["nvidia-smi", "--version"],
            capture_output=True,
            text=True,
            check=True,
            timeout=_NVIDIA_SMI_TIMEOUT,
        )
        return True
    except (
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
        FileNotFoundError,
    ):
        return False


def get_cuda_version() -> str:
    """Get the CUDA version from nvidia-smi.

    Parses the CUDA version from ``nvidia-smi --version`` output. Newer
    drivers (>= 610) deprecate the classic ``CUDA Version: 12.4`` line in
    favour of ``CUDA UMD version    : 13.3``; both are matched
    case-insensitively.

    Returns:
        CUDA version string (e.g. ``"13.2"``, ``"12.4"``), or ``""
        if unavailable.

    Example:
        ```python
        cuda = get_cuda_version()
        # "13.2"
        ```
    """
    try:
        result = subprocess.run(
            ["nvidia-smi", "--version"],
            capture_output=True,
            text=True,
            check=True,
            timeout=_NVIDIA_SMI_TIMEOUT,
        )
        match = re.search(
            r"CUDA\s+(?:UMD\s+)?version\s*:\s*(\d+\.\d+)",
            result.stdout,
            re.IGNORECASE,
        )
        return match.group(1) if match else ""
    except (
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
        FileNotFoundError,
    ):
        return ""


def pypi_torch_supports_cuda(cuda_version: str) -> bool:
    """Whether PyPI's default torch wheels cover the given CUDA version.

    CUDA 13+ is served by PyPI's default ``torch`` wheels (they bundle
    the CUDA 13 runtime), so no ``--extra-index-url`` is needed.  Older
    CUDA versions require the pytorch.org ``cuXXX`` index.  Returns
    ``False`` on empty or unparseable input so callers can fall back to
    the explicit extra index.

    Used by both ``scripts/vllm.py`` and ``scripts/docling.py`` to keep
    the CUDA-13 skip decision in one place.
    """
    if not cuda_version:
        return False
    try:
        return int(cuda_version.split(".", 1)[0]) >= 13
    except (ValueError, IndexError):
        return False


def get_nvidia_smi_version() -> str:
    """
    Get the version of nvidia-smi installed on the system.

    Executes `nvidia-smi --version` and parses the version number using
    regex pattern matching. Returns empty string if version cannot be retrieved.

    Returns:
        str: The nvidia-smi version string (e.g., "535.104.05")
             Returns empty string if version cannot be retrieved
    """
    try:
        result = subprocess.run(
            ["nvidia-smi", "--version"],
            capture_output=True,
            text=True,
            check=True,
            timeout=_NVIDIA_SMI_TIMEOUT,
        )
        # Handles both "NVIDIA-SMI 535.104.05" and "NVIDIA-SMI version  : 590.48.01"
        match = re.search(
            r"NVIDIA-SMI\s+(?:version\s*:\s*)?(\d+\.\d+(?:\.\d+)?)",
            result.stdout,
        )
        return match.group(1) if match else ""
    except (
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
        FileNotFoundError,
    ):
        return ""

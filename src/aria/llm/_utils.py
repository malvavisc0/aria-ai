"""Miscellaneous utility helpers for agent identity and instruction context."""

import os
import platform
from datetime import datetime
from pathlib import Path

from aria.config.api import Browser
from aria.config.api import Vllm as VllmConfig
from aria.config.folders import Bin, Workspace


def _default_shell() -> str:
    """Return the user's configured default shell name."""
    shell_path = os.environ.get("SHELL")
    if not shell_path:
        try:
            import pwd

            shell_path = pwd.getpwuid(os.getuid()).pw_shell
        except (ImportError, KeyError):
            return "unknown"
    return Path(shell_path).name or "unknown"


def _gpu_line() -> str | None:
    """Return a compact GPU summary, or None when no NVIDIA GPU is detected."""
    from aria.helpers.nvidia import detect_gpus_with_details

    gpus = detect_gpus_with_details()
    if not gpus:
        return None
    devices = ", ".join(
        f"{gpu.name} ({gpu.total_memory / 1024:g} GiB VRAM)" for gpu in gpus
    )
    return f"- **GPU**: {devices}"


def get_instructions_extras(agent_name: str) -> str:
    """
    Generates a formatted string containing additional information for
    instructions.

    This provides the agent with runtime context:
    - Current date and time with the system's timezone
    - Host operating system name and version
    - Default shell and workspace directory
    - Detected NVIDIA GPUs
    - Vision and browser availability
    - The managed-tools directory on $PATH

    Args:
        agent_name (str): The name of the agent (kept for API stability).

    Returns:
        str: A formatted string containing the current date, time, timezone,
            host information, and capability availability.
    """

    def _ordinal_suffix(day: int) -> str:
        # 11th, 12th, 13th are special-cased.
        if 11 <= (day % 100) <= 13:
            return "th"
        return {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")

    timestamp = datetime.now()
    host = f"{platform.system()} {platform.release()}"

    day = timestamp.day
    date_str = (
        f"{timestamp.strftime('%B')} {day}{_ordinal_suffix(day)} {timestamp.year}"
    )

    tz = timestamp.astimezone().tzinfo

    shell_name = _default_shell()

    # Vision support — so the agent knows if it can analyze images.
    vision = VllmConfig.vision_enabled

    # Browser availability — so the agent knows if browser tools work.
    browser = Browser.is_available()

    # Workspace path so agents know their default operating directory
    workspace_path = str(Workspace.path)

    lines: list[str] = [
        "Runtime context (current session values):",
        f"- **Date**: {date_str} {timestamp.strftime('%H:%M')} ({tz})",
        f"- **System OS**: {host} | **Shell**: {shell_name}",
        f"- **Workspace**: `{workspace_path}` (default for files and shell)",
    ]
    gpu_line = _gpu_line()
    if gpu_line:
        lines.append(gpu_line)
    lines.append(
        f"- **Vision**: {'yes' if vision else 'no'} | "
        f"**Browser**: {'yes' if browser else 'no'}"
    )
    lines.append(
        f"- **Managed tools**: `{Bin.path}` on PATH; list with `ax doctor extras`."
    )

    return "\n".join(lines)

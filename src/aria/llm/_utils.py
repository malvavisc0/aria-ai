"""Miscellaneous utility helpers for agent identity and instruction context."""

import os
import platform
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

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


# US zones (states, DC, and the territories that use customary units). Legacy
# ``US/*`` aliases are matched separately in ``unit_conventions``.
_US_TIMEZONES = frozenset(
    {
        "America/Adak",
        "America/Anchorage",
        "America/Chicago",
        "America/Denver",
        "America/Detroit",
        "America/Indiana/Indianapolis",
        "America/Indiana/Knox",
        "America/Indiana/Marengo",
        "America/Indiana/Petersburg",
        "America/Indiana/Tell_City",
        "America/Indiana/Vevay",
        "America/Indiana/Vincennes",
        "America/Indiana/Winamac",
        "America/Juneau",
        "America/Kentucky/Louisville",
        "America/Kentucky/Monticello",
        "America/Los_Angeles",
        "America/Menominee",
        "America/Metlakatla",
        "America/New_York",
        "America/Nome",
        "America/North_Dakota/Beulah",
        "America/North_Dakota/Center",
        "America/North_Dakota/New_Salem",
        "America/Phoenix",
        "America/Puerto_Rico",
        "America/Sitka",
        "America/Virgin",
        "America/Yakutat",
        "Pacific/Honolulu",
        "Pacific/Pago_Pago",
    }
)


@dataclass(frozen=True)
class Conventions:
    """Everyday unit, temperature, and clock conventions for a locale."""

    units: Literal["metric", "imperial"]
    temperature: Literal["°C", "°F"]
    clock: Literal["24-hour", "12-hour"]

    def describe(self) -> str:
        """One instruction line naming the system, scale, and clock."""
        if self.units == "metric":
            return f"metric units (km, m, kg) · {self.temperature} · {self.clock} clock"
        return (
            f"US customary units (mi, ft, lb) · {self.temperature} · {self.clock} clock"
        )


def unit_conventions(tz_name: str) -> Conventions:
    """Derive everyday conventions from an IANA timezone name.

    US zones use customary units, Fahrenheit, and a 12-hour clock; every
    other zone is treated as metric, Celsius, and 24-hour.

    Args:
        tz_name: IANA timezone name, e.g. ``Europe/Berlin``.

    Returns:
        The conventions to state in the agent's runtime context.
    """
    if tz_name in _US_TIMEZONES or tz_name.startswith("US/"):
        return Conventions("imperial", "°F", "12-hour")
    return Conventions("metric", "°C", "24-hour")


def _timezone_from_localtime(path: str) -> str:
    """Zone name from a ``/etc/localtime``-style zoneinfo symlink."""
    try:
        target = os.path.realpath(path)
    except OSError:
        return ""
    marker = "zoneinfo/"
    return target.split(marker, 1)[1] if marker in target else ""


def _timezone_from_file(path: str) -> str:
    """Zone name from a ``/etc/timezone``-style file."""
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def host_timezone() -> str:
    """Best-effort IANA timezone name from the host system settings.

    Order: the ``TZ`` environment variable (the standard override), the
    ``/etc/localtime`` zoneinfo symlink, the ``/etc/timezone`` file, then a
    plain zone abbreviation from the running clock.
    """
    tz = os.environ.get("TZ", "").removeprefix(":").strip()
    if tz:
        return tz
    return (
        _timezone_from_localtime("/etc/localtime")
        or _timezone_from_file("/etc/timezone")
        or datetime.now().astimezone().strftime("%Z")
        or "UTC"
    )


def get_instructions_extras(agent_name: str) -> str:
    """
    Generates a formatted string containing additional information for
    instructions.

    This provides the agent with runtime context:
    - Current date and time with the host's timezone
    - Unit, temperature, and clock conventions derived from that timezone
    - Host operating system name and version
    - Default shell and workspace directory
    - Detected NVIDIA GPUs
    - Vision and browser availability
    - The managed-tools directory on $PATH

    Args:
        agent_name (str): The name of the agent (kept for API stability).

    Returns:
        str: A formatted string containing the current date, time, timezone,
            conventions, host information, and capability availability.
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

    tz_name = host_timezone()
    conventions = unit_conventions(tz_name)
    clock_str = (
        timestamp.strftime("%I:%M %p").removeprefix("0")
        if conventions.clock == "12-hour"
        else timestamp.strftime("%H:%M")
    )

    shell_name = _default_shell()

    # Vision support — so the agent knows if it can analyze images.
    vision = VllmConfig.vision_enabled

    # Browser availability — so the agent knows if browser tools work.
    browser = Browser.is_available()

    # Workspace path so agents know their default operating directory
    workspace_path = str(Workspace.path)

    lines: list[str] = [
        "Runtime context (current session values):",
        f"- **Date**: {date_str} {clock_str} ({tz_name})",
        f"- **Conventions**: {conventions.describe()}",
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

"""Human-readable formatting for byte counts."""

from __future__ import annotations


def format_size(n: int) -> str:
    """Render a byte count as a human-readable size string."""
    size = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024:
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"

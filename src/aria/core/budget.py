"""Tool-output budgets derived from the served context window.

Tools cap their inline result size so a local model always has room for the
system prompt, history and reasoning. The constants in the tool modules
assume a 64K-token served context (the 8-16 GB profiles); when the GPU
forces a smaller served window, budgets scale down linearly (floor 0.25x)
to match it. The constants remain the upper bounds.
"""

from __future__ import annotations

REFERENCE_CONTEXT_WINDOW = 65_536
MIN_SCALE = 0.25
MIN_CHARS = 200


def output_scale() -> float:
    """Return the tool-output budget scale for the served context window.

    Returns:
        A factor in ``[MIN_SCALE, 1.0]``: 1.0 at or above the reference
        64K-token window, scaling down with the served window.
    """
    # Lazy: aria.core.state pulls the whole runtime; tools import the
    # budget helpers at module load and must stay lightweight.
    from aria.core.state import get_state

    window = get_state().served_context_window() or REFERENCE_CONTEXT_WINDOW
    return max(MIN_SCALE, min(1.0, window / REFERENCE_CONTEXT_WINDOW))


def scaled_chars(chars: int) -> int:
    """Scale a character budget sized for a 64K window to the served context.

    Never returns more than *chars* (the upper bound) and keeps a small
    floor so results stay readable on tiny windows.
    """
    if chars <= 0:
        return chars
    scaled = min(chars, int(chars * output_scale()))
    return max(scaled, min(chars, MIN_CHARS))


def scaled_items(items: int) -> int:
    """Scale an item-count budget (never above *items*, at least 1)."""
    if items <= 1:
        return items
    return max(1, min(items, int(items * output_scale())))

from __future__ import annotations

from types import SimpleNamespace
from typing import Any


def _mock_message(**kwargs: Any) -> Any:
    """Create a mock cl.Message from keyword attributes."""
    return SimpleNamespace(**kwargs)

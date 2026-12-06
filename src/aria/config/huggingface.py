"""HuggingFace configuration for the Aria application.

This module provides configuration for HuggingFace Hub access, including
authentication tokens.

Environment Variables:
    HF_TOKEN: Optional API token for accessing gated/private models.
        Leave empty for public models.

Example:
    ```python
    from aria.config.huggingface import HuggingFace

    # Get the token (may be None for public models)
    token = HuggingFace.token
    ```
"""

from __future__ import annotations

from aria.config import get_optional_env


class _HuggingFaceMeta(type):
    """Metaclass so ``token`` stays an attribute-style, lazily-read class value.

    ``classmethod @property`` chaining returns the raw property object
    on Python 3.13+; the metaclass keeps the access working on every
    supported interpreter.
    """

    @property
    def token(cls) -> str | None:
        return get_optional_env("HF_TOKEN") or None


class HuggingFace(metaclass=_HuggingFaceMeta):
    """HuggingFace Hub configuration (``HuggingFace.token``).

    The token is read lazily on each access so ``reload_env`` (used after
    the init wizard writes a fresh ``.env``) is honored without a restart.
    """

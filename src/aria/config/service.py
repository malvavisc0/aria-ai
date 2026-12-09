"""Web server bind configuration, evaluated per read.

``Server.host``/``Server.port`` stay attribute-style class accessors
through a metaclass: ``classmethod @property`` chaining returns the raw
property object on Python 3.13+, silently corrupting every URL built
from it.
"""

from aria.config import get_optional_env, get_required_env


class _ServerMeta(type):
    """Metaclass so ``host``/``port`` re-read the environment per access.

    A ``reload_env()`` after the init wizard writes a new ``.env`` is
    honored without a process restart (this module is not in the
    re-executed ``_ENV_CLASS_BODIES`` set, so eager attributes would go
    stale).
    """

    @property
    def host(cls) -> str:
        return get_optional_env(
            "ARIA_SERVER_HOST", get_optional_env("SERVER_HOST", "localhost")
        )

    @property
    def port(cls) -> int:
        value = get_optional_env("ARIA_SERVER_PORT", "")
        if not value:
            value = get_required_env("SERVER_PORT")
        return int(value)


class Server(metaclass=_ServerMeta):
    """Web server bind configuration (``Server.host``/``Server.port``)."""

    @classmethod
    def get_base_url(cls) -> str:
        return f"http://{cls.host}:{cls.port}/"

"""Reachability probe for the chat-completion endpoint."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from time import monotonic
from urllib.parse import urlsplit, urlunsplit

import httpx

_UNAUTHORIZED = frozenset({401, 403})


@dataclass(frozen=True)
class EndpointStatus:
    """Result of one endpoint reachability probe.

    ``reachable`` is ``True`` when the server answered with any HTTP
    response, ``False`` when the connection definitively failed, and
    ``None`` when the probe was inconclusive (timeout, malformed URL, or
    missing configuration). Callers should only treat ``False`` as an
    outage verdict; ``None`` means the probe could not decide.
    """

    url: str
    reachable: bool | None
    detail: str
    authorized: bool = True

    @property
    def usable(self) -> bool:
        """True when the probe confirmed a reachable, authenticated endpoint."""
        return self.reachable is True and self.authorized

    @property
    def failed(self) -> bool:
        """True when the probe proved the endpoint unusable for a turn."""
        return self.reachable is False or not self.authorized


# How long a healthy (or inconclusive) probe may be reused before asking the
# endpoint again. Definitive failures are never cached, so recovery is seen
# on the next attempt.
_ENDPOINT_CACHE_TTL = 30.0
_endpoint_cache: dict[str, tuple[float, EndpointStatus]] = {}


def clear_endpoint_cache() -> None:
    """Forget cached probe verdicts; the next probe talks to the server."""
    _endpoint_cache.clear()


def display_url(url: str) -> str:
    """Return *url* without credentials, query, or fragment.

    Endpoint URLs occasionally embed a token as userinfo or a query
    parameter; neither belongs in the terminal, a tooltip, or a log line.

    Args:
        url: Configured or probed endpoint URL.

    Returns:
        The URL with userinfo, query, and fragment removed, or *url*
        unchanged when it has no parseable host.
    """
    parts = urlsplit(url)
    if not parts.netloc:
        return url
    host = parts.netloc.rsplit("@", 1)[-1]
    return urlunsplit((parts.scheme, host, parts.path, "", ""))


def _auth_headers() -> dict[str, str]:
    """Bearer header for the configured chat endpoint, when one is set."""
    try:
        from aria.config.api import Vllm as VllmConfig

        api_key = VllmConfig.api_key
    except Exception:
        return {}
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


async def check_endpoint(
    api_base: str | None = None,
    *,
    timeout: float = 2.0,
    cache: bool = False,
    client: httpx.AsyncClient | None = None,
) -> EndpointStatus:
    """Probe ``GET {api_base}/models`` and report reachability.

    Any HTTP response counts as reachable — the server answered, even when
    it rejects the request. Definitive transport failures (refused
    connection, DNS failure) mean the endpoint is unavailable. Timeouts and
    probe-side errors (malformed URL, missing configuration) are reported as
    inconclusive so a slow probe never blocks a turn by itself.

    The configured ``ARIA_VLLM_API_KEY`` is sent as a bearer token so the
    probe can distinguish "server up, credentials rejected" from "server
    down". A 401/403 response sets ``authorized=False``.

    Args:
        api_base: OpenAI-compatible base URL (e.g. ``http://host:8000/v1``).
            Defaults to the configured ``CHAT_OPENAI_API``.
        timeout: Per-probe timeout in seconds.
        cache: Reuse a recent healthy or inconclusive verdict for the same
            base URL. Definitive failures are never cached.
        client: Optional pre-created client for tests and connection reuse.

    Returns:
        The reachability verdict with a human-readable detail string.
    """
    if api_base is None:
        try:
            from aria.config.models import Chat as ChatConfig  # lazy: loads .env

            api_base = str(ChatConfig.api_url)
        except Exception as exc:
            detail = str(exc).strip() or type(exc).__name__
            return EndpointStatus(url="", reachable=None, detail=detail)
    if not api_base.strip():
        return EndpointStatus(url="", reachable=None, detail="CHAT_OPENAI_API is empty")
    base = api_base.strip().rstrip("/")

    if cache:
        cached = _endpoint_cache.get(base)
        if cached is not None and monotonic() - cached[0] < _ENDPOINT_CACHE_TTL:
            return cached[1]

    def _finish(status: EndpointStatus) -> EndpointStatus:
        if cache:
            if status.usable or status.reachable is None:
                _endpoint_cache[base] = (monotonic(), status)
            else:
                _endpoint_cache.pop(base, None)
        return status

    owns_client = client is None
    client = client or httpx.AsyncClient()
    try:
        response = await client.get(
            f"{base}/models", timeout=timeout, headers=_auth_headers()
        )
    except httpx.TimeoutException as exc:
        detail = str(exc).strip() or type(exc).__name__
        return _finish(EndpointStatus(url=base, reachable=None, detail=detail))
    except httpx.HTTPError as exc:
        detail = str(exc).strip() or type(exc).__name__
        return _finish(EndpointStatus(url=base, reachable=False, detail=detail))
    except Exception as exc:
        # Malformed URLs and client-side errors prove nothing about the
        # server; let the real chat request report the real problem.
        detail = str(exc).strip() or type(exc).__name__
        return _finish(EndpointStatus(url=base, reachable=None, detail=detail))
    finally:
        if owns_client:
            await client.aclose()
    authorized = response.status_code not in _UNAUTHORIZED
    detail = f"HTTP {response.status_code}"
    if not authorized:
        detail += " (unauthorized)"
    return _finish(
        EndpointStatus(
            url=base,
            reachable=True,
            detail=detail,
            authorized=authorized,
        )
    )


def _iter_exceptions(exc: BaseException) -> Iterator[BaseException]:
    """Walk explicit causes, including members of exception groups.

    Implicit ``__context__`` chaining is deliberately ignored: an unrelated
    exception raised while handling a transport error must not be mistaken
    for an endpoint outage.
    """
    seen: set[int] = set()
    stack: list[BaseException] = [exc]
    while stack:
        current = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        if isinstance(current, BaseExceptionGroup):
            stack.extend(current.exceptions)
        if current.__cause__ is not None:
            stack.append(current.__cause__)


def _openai_connection_errors() -> tuple[type[BaseException], ...]:
    """OpenAI SDK connection error types, when the SDK is importable."""
    try:
        import openai
    except Exception:
        return ()
    return (openai.APIConnectionError, openai.APITimeoutError)


def is_transport_failure(exc: BaseException) -> bool:
    """Return True when *exc* is a chat-client connection failure.

    The chat client wraps transport failures in ``openai.APIConnectionError``
    (or ``APITimeoutError``), which keeps the ``httpx`` error as an explicit
    cause. A bare ``httpx.TransportError``/``ConnectionError`` is trusted only
    at the top level or as a member of an exception group; arbitrary wrapped
    causes are not blamed on the model endpoint.

    Args:
        exc: The exception raised by the turn.

    Returns:
        True when the exception represents a model-client transport failure.
    """
    openai_errors = _openai_connection_errors()
    for current in _iter_exceptions(exc):
        if openai_errors and isinstance(current, openai_errors):
            return True
        if isinstance(current, BaseExceptionGroup) and any(
            isinstance(member, (httpx.TransportError, ConnectionError))
            for member in current.exceptions
        ):
            return True
    return isinstance(exc, (httpx.TransportError, ConnectionError))

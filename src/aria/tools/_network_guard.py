"""Shared SSRF guard for tools that fetch URLs.

Tool fetches must never reach loopback, link-local, private, or otherwise
non-global addresses (for example ``127.0.0.1``, ``169.254.169.254``, or
``10.0.0.0/8``). This module checks every host through DNS before a request
is issued and is used by the sync tools (``http_request``, ``download``) and
the browser navigation guard.

The browser additionally routes every request through this guard, so
redirects and subresource loads are checked too. Sync HTTP clients re-check
each redirect hop before following it and apply :func:`redirect_request`
so credentials are not replayed to a redirect target.
"""

from __future__ import annotations

import errno
import socket
import ssl
import threading
import time
from urllib.parse import urlsplit

from aria.core.citations import _ip_is_global
from aria.tools.errors import ToolError


class URLNotPublicError(ToolError):
    """Raised when a URL does not resolve exclusively to public addresses."""

    code = "url_not_public"
    recoverable = False
    how_to_fix = (
        "Use a public http(s) URL; loopback, private, and link-local "
        "addresses are blocked."
    )


class URLUnresolvableError(URLNotPublicError):
    """Raised when DNS cannot resolve the URL's host at all.

    A missing host is usually a typo or a stale API URL, not an SSRF
    attempt. Tell the model not to retry it, because repeating the same
    lookup cannot change the result.
    """

    code = "url_unresolvable"
    how_to_fix = (
        "The host does not exist or DNS failed. Check the URL for typos; "
        "search for the correct page instead of retrying this URL."
    )


class HostUnreachableError(ToolError):
    """Raised just after the host was already proven unreachable this run."""

    code = "host_unreachable"
    recoverable = False
    how_to_fix = (
        "This host could not be reached moments ago (no route, DNS, or "
        "certificate failure). Do not retry it or open it in the browser; "
        "pick a different source."
    )


# Hosts that failed with a network-level error (DNS, no route, SSL
# hostname mismatch) recently. A dead or spoofed host from search results
# would otherwise be retried by every fetch and by the browser (each with
# its own timeout); remembering it makes the next attempt fail fast.
_HOST_UNREACHABLE_TTL_SECONDS = 600.0
_host_memory: dict[str, tuple[float, str]] = {}
_host_memory_lock = threading.Lock()


def _host_key(url: str) -> str:
    try:
        parts = urlsplit(url)
    except ValueError:
        return ""
    return (parts.hostname or "").lower()


def _now() -> float:
    """Monotonic clock (indirection so tests can control expiry)."""
    return time.monotonic()


def reset_host_memory() -> None:
    """Forget previously marked dead hosts (tests only)."""
    with _host_memory_lock:
        _host_memory.clear()


def host_is_unreachable(url: str) -> str | None:
    """Return the recorded reason if *url*'s host failed recently.

    Args:
        url: URL whose host should be looked up.

    Returns:
        The recorded failure reason while the memo entry is live, else None.
    """
    host = _host_key(url)
    if not host:
        return None
    now = _now()
    with _host_memory_lock:
        entry = _host_memory.get(host)
        if entry is None:
            return None
        failed_at, reason = entry
        if now - failed_at >= _HOST_UNREACHABLE_TTL_SECONDS:
            del _host_memory[host]
            return None
        return reason


def mark_host_unreachable(url: str, reason: str) -> None:
    """Remember that *url*'s host just failed with a network-level error.

    Args:
        url: URL whose host failed.
        reason: Why it failed (DNS, no route, TLS certificate mismatch).
    """
    host = _host_key(url)
    if host:
        with _host_memory_lock:
            _host_memory[host] = (_now(), reason)


def ensure_host_reachable(url: str) -> None:
    """Raise :class:`HostUnreachableError` if *url*'s host recently failed.

    Args:
        url: URL about to be fetched or navigated to.

    Raises:
        HostUnreachableError: The host failed with a network-level error
            within the last ``_HOST_UNREACHABLE_TTL_SECONDS``.
    """
    reason = host_is_unreachable(url)
    if reason is not None:
        raise HostUnreachableError(
            f"Host for {url} was unreachable moments ago: {reason}"
        )


def is_permanent_network_error(exc: BaseException) -> bool:
    """Whether *exc* is a network-level failure that will not fix itself.

    DNS failure, "no route to host", and TLS certificate/hostname errors
    are deterministic for a given host; timeouts and resets are transient.

    Args:
        exc: Exception raised while fetching, including its cause chain.

    Returns:
        True for permanent host-level failures, False otherwise.
    """
    cause: BaseException | None = exc
    while cause is not None:
        if isinstance(cause, (URLUnresolvableError, ssl.SSLCertVerificationError)):
            return True
        if isinstance(cause, OSError) and cause.errno in (
            errno.EHOSTUNREACH,
            errno.ENETUNREACH,
        ):
            return True
        cause = cause.__cause__ or cause.__context__
    return False


def _default_port(scheme: str) -> int | None:
    return {"http": 80, "https": 443}.get(scheme)


def _same_origin(left: str, right: str) -> bool:
    src, dst = urlsplit(left), urlsplit(right)
    return (
        src.scheme == dst.scheme
        and (src.hostname or "").lower() == (dst.hostname or "").lower()
        and (src.port or _default_port(src.scheme))
        == (dst.port or _default_port(dst.scheme))
    )


def _is_https_upgrade(left: str, right: str) -> bool:
    src, dst = urlsplit(left), urlsplit(right)
    return (
        (src.hostname or "").lower() == (dst.hostname or "").lower()
        and src.scheme == "http"
        and (src.port or 80) == 80
        and dst.scheme == "https"
        and (dst.port or 443) == 443
    )


def _pop_header(headers: dict[str, str], name: str) -> None:
    for key in list(headers):
        if key.lower() == name.lower():
            del headers[key]


def redirect_request(
    status_code: int,
    method: str,
    from_url: str,
    to_url: str,
    headers: dict[str, str] | None,
) -> tuple[str, dict[str, str] | None]:
    """Return the ``(method, headers)`` to use for a redirect hop.

    The manual redirect loops in ``http_request`` and ``download`` replace
    ``follow_redirects=True`` and must reproduce its policy, or
    caller-supplied credentials would be replayed verbatim to the redirect
    target: an open redirector could otherwise collect another host's
    ``Authorization`` or ``Cookie`` header.

    Method (httpx parity):

    * 303 turns any method except HEAD into GET.
    * 302 turns any method except HEAD into GET (browser behaviour).
    * 301 turns only POST into GET; other methods are preserved.

    Headers (httpx parity):

    * ``Authorization`` is dropped when the hop changes origin, unless
      the hop is an http→https upgrade of the same host.
    * ``Cookie`` is always dropped; the client cookie jar, not the
      original request, decides cookies for the hop.
    * ``Host`` is dropped on cross-origin hops so the client derives it
      from the target URL.
    * ``Content-Length`` and ``Transfer-Encoding`` are dropped once the
      method becomes GET (the body is not re-sent).
    """
    new_method = method
    if status_code == 303 and method != "HEAD":
        new_method = "GET"
    elif status_code == 302 and method != "HEAD":
        new_method = "GET"
    elif status_code == 301 and method == "POST":
        new_method = "GET"

    if headers is None:
        return new_method, None

    hop_headers = dict(headers)
    if not _same_origin(from_url, to_url):
        if not _is_https_upgrade(from_url, to_url):
            _pop_header(hop_headers, "Authorization")
        _pop_header(hop_headers, "Host")
    if new_method != method and new_method == "GET":
        _pop_header(hop_headers, "Content-Length")
        _pop_header(hop_headers, "Transfer-Encoding")
    _pop_header(hop_headers, "Cookie")
    return new_method, hop_headers


def validate_public_url(url: str) -> str:
    """Validate that *url* is http(s) and resolves only to public IPs.

    Args:
        url: URL about to be requested.

    Returns:
        The original URL when it is safe to fetch.

    Raises:
        URLUnresolvableError: When the host cannot be resolved via DNS.
        URLNotPublicError: For non-http(s) URLs or any resolved address
            that is not globally routable.
    """
    try:
        parts = urlsplit(url)
    except ValueError as exc:
        raise URLNotPublicError(f"Malformed URL: {url}") from exc
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise URLNotPublicError(f"Unsupported or malformed URL: {url}")
    ensure_host_reachable(url)

    try:
        port = parts.port
        infos = socket.getaddrinfo(parts.hostname, port)
    except socket.gaierror as exc:
        error = URLUnresolvableError(
            f"Could not resolve host {parts.hostname!r}: {exc}"
        )
        if exc.errno == getattr(socket, "EAI_AGAIN", None):
            # Temporary resolver failure, not a nonexistent host.
            error.recoverable = True
            error.how_to_fix = (
                "Temporary DNS failure. Retry once later; if it persists, "
                "check the network."
            )
        else:
            mark_host_unreachable(url, f"DNS: {exc}")
        raise error from exc
    except ValueError as exc:
        raise URLNotPublicError(f"Malformed URL: {url}") from exc

    addresses = {str(info[4][0]) for info in infos}
    try:
        if not addresses or not all(_ip_is_global(addr) for addr in addresses):
            raise URLNotPublicError(
                f"URL host {parts.hostname!r} is not publicly routable"
            )
    except ValueError as exc:
        raise URLNotPublicError(f"Invalid address for host {parts.hostname!r}") from exc
    return url

"""Tests for the SSRF guard shared by fetch tools."""

import socket
import ssl
from collections.abc import Iterator
from unittest.mock import patch

import httpx
import pytest

from aria.tools import _network_guard as guard
from aria.tools._network_guard import (
    HostUnreachableError,
    URLNotPublicError,
    URLUnresolvableError,
    ensure_host_reachable,
    is_permanent_network_error,
    mark_host_unreachable,
    redirect_request,
    reset_host_memory,
    validate_public_url,
)


def _resolver(*addresses: str):
    def fake(host, port, *args, **kwargs):
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", (addr, port or 0))
            for addr in addresses
        ]

    return fake


def test_public_address_is_allowed():
    with patch(
        "aria.tools._network_guard.socket.getaddrinfo",
        _resolver("93.184.216.34"),
    ):
        assert validate_public_url("https://example.com/page") == (
            "https://example.com/page"
        )


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1",
        "10.0.0.1",
        "192.168.1.1",
        "169.254.169.254",
        "::1",
        "0.0.0.0",
    ],
)
def test_non_public_addresses_are_rejected(address: str):
    with patch(
        "aria.tools._network_guard.socket.getaddrinfo",
        _resolver(address),
    ):
        with pytest.raises(URLNotPublicError):
            validate_public_url("http://internal.example/")


def test_mixed_public_and_private_addresses_are_rejected():
    with patch(
        "aria.tools._network_guard.socket.getaddrinfo",
        _resolver("93.184.216.34", "10.0.0.1"),
    ):
        with pytest.raises(URLNotPublicError):
            validate_public_url("https://example.com/")


@pytest.mark.parametrize(
    "url", ["ftp://example.com/file", "not-a-url", "file:///etc/passwd"]
)
def test_non_http_urls_are_rejected(url: str):
    with pytest.raises(URLNotPublicError):
        validate_public_url(url)


def test_unresolvable_host_is_rejected():
    with patch(
        "aria.tools._network_guard.socket.getaddrinfo",
        side_effect=socket.gaierror("name not known"),
    ):
        with pytest.raises(URLUnresolvableError) as exc_info:
            validate_public_url("https://does-not-exist.invalid/")

    assert exc_info.value.code == "url_unresolvable"
    assert exc_info.value.recoverable is False
    assert "does-not-exist.invalid" in str(exc_info.value)
    assert "instead of retrying" in exc_info.value.how_to_fix


def test_temporary_dns_failure_is_recoverable():
    """EAI_AGAIN can succeed later, unlike a nonexistent host."""
    with patch(
        "aria.tools._network_guard.socket.getaddrinfo",
        side_effect=socket.gaierror(socket.EAI_AGAIN, "temporary failure"),
    ):
        with pytest.raises(URLUnresolvableError) as exc_info:
            validate_public_url("https://example.com/")

    assert exc_info.value.recoverable is True
    assert "Retry once later" in exc_info.value.how_to_fix


class TestRedirectMethod:
    """Redirect hop methods must match httpx's native redirect policy."""

    @pytest.mark.parametrize("status", [301, 302, 303])
    def test_post_becomes_get(self, status):
        method, _ = redirect_request(
            status, "POST", "http://a.com/x", "http://a.com/y", None
        )
        assert method == "GET"

    @pytest.mark.parametrize("status", [302, 303])
    def test_delete_becomes_get_on_302_303_only(self, status):
        method, _ = redirect_request(
            status, "DELETE", "http://a.com/x", "http://a.com/y", None
        )
        assert method == "GET"

    def test_delete_is_preserved_on_301(self):
        method, _ = redirect_request(
            301, "DELETE", "http://a.com/x", "http://a.com/y", None
        )
        assert method == "DELETE"

    def test_put_is_preserved_on_301(self):
        method, _ = redirect_request(
            301, "PUT", "http://a.com/x", "http://a.com/y", None
        )
        assert method == "PUT"

    @pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
    def test_head_is_preserved(self, status):
        method, _ = redirect_request(
            status, "HEAD", "http://a.com/x", "http://a.com/y", None
        )
        assert method == "HEAD"

    @pytest.mark.parametrize("status", [307, 308])
    def test_method_and_body_semantics_preserved_on_307_308(self, status):
        method, _ = redirect_request(
            status, "POST", "http://a.com/x", "http://a.com/y", None
        )
        assert method == "POST"


class TestRedirectHeaders:
    """Caller credentials must never be replayed to a redirect target."""

    def test_cross_origin_strips_authorization(self):
        _, headers = redirect_request(
            302,
            "GET",
            "http://a.com/x",
            "http://b.com/y",
            {"Authorization": "Bearer secret", "Accept": "text/html"},
        )
        assert headers is not None
        assert "Authorization" not in headers
        assert headers["Accept"] == "text/html"

    def test_same_origin_keeps_authorization(self):
        _, headers = redirect_request(
            302,
            "GET",
            "http://a.com/x",
            "http://a.com/y",
            {"Authorization": "Bearer secret"},
        )
        assert headers is not None
        assert headers["Authorization"] == "Bearer secret"

    def test_https_upgrade_same_host_keeps_authorization(self):
        _, headers = redirect_request(
            302,
            "GET",
            "http://a.com/x",
            "https://a.com/y",
            {"Authorization": "Bearer secret"},
        )
        assert headers is not None
        assert headers["Authorization"] == "Bearer secret"

    def test_downgrade_to_http_strips_authorization(self):
        _, headers = redirect_request(
            302,
            "GET",
            "https://a.com/x",
            "http://a.com/y",
            {"Authorization": "Bearer secret"},
        )
        assert headers is not None
        assert "Authorization" not in headers

    def test_different_port_strips_authorization(self):
        _, headers = redirect_request(
            302,
            "GET",
            "http://a.com/x",
            "http://a.com:8080/y",
            {"Authorization": "Bearer secret"},
        )
        assert headers is not None
        assert "Authorization" not in headers

    def test_cookie_is_always_dropped_on_hop(self):
        _, headers = redirect_request(
            302,
            "GET",
            "http://a.com/x",
            "http://a.com/y",
            {"Cookie": "session=abc"},
        )
        assert headers is not None
        assert "Cookie" not in headers

    def test_body_headers_dropped_when_method_becomes_get(self):
        _, headers = redirect_request(
            302,
            "POST",
            "http://a.com/x",
            "http://a.com/y",
            {"Content-Length": "10", "transfer-encoding": "chunked", "X-Keep": "1"},
        )
        assert headers is not None
        assert "Content-Length" not in headers
        assert "transfer-encoding" not in headers
        assert headers["X-Keep"] == "1"

    def test_body_headers_kept_when_method_preserved(self):
        _, headers = redirect_request(
            301,
            "DELETE",
            "http://a.com/x",
            "http://a.com/y",
            {"Content-Length": "10"},
        )
        assert headers is not None
        assert headers["Content-Length"] == "10"

    def test_none_headers_stay_none(self):
        method, headers = redirect_request(
            302, "GET", "http://a.com/x", "http://b.com/y", None
        )
        assert method == "GET"
        assert headers is None

    def test_caller_headers_are_not_mutated(self):
        original = {"Authorization": "Bearer secret", "Cookie": "a=b"}
        redirect_request(302, "GET", "http://a.com/x", "http://b.com/y", original)
        assert original == {"Authorization": "Bearer secret", "Cookie": "a=b"}


@pytest.fixture(autouse=True)
def _clear_host_memory() -> Iterator[None]:
    reset_host_memory()
    yield
    reset_host_memory()


def test_dns_failure_marks_host_unreachable_and_fails_fast_next_time():
    with patch(
        "aria.tools._network_guard.socket.getaddrinfo",
        side_effect=socket.gaierror(-2, "Name or service not known"),
    ):
        with pytest.raises(URLUnresolvableError):
            validate_public_url("https://dead.invalid/page")

    # No DNS lookup this time: the memo short-circuits before getaddrinfo.
    with patch("aria.tools._network_guard.socket.getaddrinfo") as resolver:
        with pytest.raises(HostUnreachableError):
            validate_public_url("https://dead.invalid/other")
        resolver.assert_not_called()

    with pytest.raises(HostUnreachableError):
        ensure_host_reachable("https://DEAD.invalid/x")


def test_transient_dns_failure_does_not_mark_host():
    eai_again = getattr(socket, "EAI_AGAIN", -3)
    with patch(
        "aria.tools._network_guard.socket.getaddrinfo",
        side_effect=socket.gaierror(eai_again, "temporary failure"),
    ):
        with pytest.raises(URLUnresolvableError):
            validate_public_url("https://flaky.example/page")
    ensure_host_reachable("https://flaky.example/page")  # not marked


def test_host_memo_expires(monkeypatch: pytest.MonkeyPatch):
    now = {"t": 100.0}
    monkeypatch.setattr(guard, "_now", lambda: now["t"])
    mark_host_unreachable("https://x.test/a", "no route")
    assert guard.host_is_unreachable("https://x.test/b") == "no route"
    now["t"] += guard._HOST_UNREACHABLE_TTL_SECONDS + 1
    assert guard.host_is_unreachable("https://x.test/b") is None


def test_permanent_network_errors_are_classified():
    host_unreachable = OSError(113, "No route to host")
    err1 = httpx.ConnectError("connect failed")
    err1.__cause__ = host_unreachable

    cert_err = httpx.ConnectError("ssl failed")
    cert_err.__cause__ = ssl.SSLCertVerificationError("Hostname mismatch")

    timeout = httpx.ConnectTimeout("timed out")

    assert is_permanent_network_error(err1) is True
    assert is_permanent_network_error(cert_err) is True
    assert is_permanent_network_error(URLUnresolvableError("no dns")) is True
    assert is_permanent_network_error(timeout) is False

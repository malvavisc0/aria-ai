"""SSRF-guard and citation-fetch tests (ported from the retired web suite)."""

from __future__ import annotations

import socket
from typing import cast
from unittest.mock import AsyncMock

import httpx
import pytest

from aria.core import citations


class _FakeResp:
    """Duck-typed httpx streaming response."""

    def __init__(
        self,
        *,
        status: int = 200,
        body: bytes = b"",
        content_type: str | None = "text/html",
        url: str = "https://example.com/",
        location: str | None = None,
    ) -> None:
        self.status_code = status
        self._body = body
        self.url = url
        self.headers: dict[str, str] = {}
        if content_type:
            self.headers["content-type"] = content_type
        if location:
            self.headers["location"] = location

    @property
    def is_redirect(self) -> bool:
        return self.status_code in (301, 302, 303, 307, 308)

    async def aiter_bytes(self, chunk_size: int):
        for i in range(0, len(self._body), chunk_size):
            yield self._body[i : i + chunk_size]


class _FakeStream:
    def __init__(self, resp: _FakeResp) -> None:
        self._resp = resp

    async def __aenter__(self) -> _FakeResp:
        return self._resp

    async def __aexit__(self, *exc: object) -> bool:
        return False


class _FakeClient:
    """Duck-typed httpx.AsyncClient serving canned responses per URL."""

    def __init__(self, responses: dict[str, list[_FakeResp]]) -> None:
        self._responses = responses
        self.seen: list[str] = []

    async def __aenter__(self) -> _FakeClient:
        return self

    async def __aexit__(self, *exc: object) -> bool:
        return False

    def stream(self, method: str, url: str) -> _FakeStream:
        self.seen.append(url)
        if url not in self._responses:  # unreachable host → ConnectError
            raise httpx.ConnectError("boom")
        return _FakeStream(self._responses[url].pop(0))


@pytest.fixture
def allow_all_hosts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bypass DNS so fetch tests never touch the network."""
    monkeypatch.setattr(citations, "_is_public_http", AsyncMock(return_value=True))


def _as_client(fake: _FakeClient) -> httpx.AsyncClient:
    return cast(httpx.AsyncClient, fake)


class TestIsPublicHttp:
    def _resolve_to(self, monkeypatch: pytest.MonkeyPatch, *ips: str) -> None:
        infos = [(None, None, None, None, (ip, 0)) for ip in ips]
        monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: infos)

    async def test_rejects_loopback(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._resolve_to(monkeypatch, "127.0.0.1")
        assert not await citations._is_public_http("http://localhost:9090/")

    @pytest.mark.parametrize(
        "ip",
        ["10.0.0.1", "172.16.0.1", "192.168.1.1", "169.254.169.254", "0.0.0.0"],
    )
    async def test_rejects_private_ranges(
        self, monkeypatch: pytest.MonkeyPatch, ip: str
    ) -> None:
        self._resolve_to(monkeypatch, ip)
        assert not await citations._is_public_http("http://internal/")

    async def test_rejects_mixed_resolution(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._resolve_to(monkeypatch, "93.184.216.34", "192.168.1.1")
        assert not await citations._is_public_http("http://mixed/")

    async def test_accepts_public_ip(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._resolve_to(monkeypatch, "93.184.216.34")
        assert await citations._is_public_http("http://example.com/")

    async def test_rejects_nat64_embedded_private(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._resolve_to(monkeypatch, "64:ff9b::c0a8:101")  # embeds 192.168.1.1
        assert not await citations._is_public_http("http://nat64-private/")

    async def test_accepts_nat64_embedded_global(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._resolve_to(monkeypatch, "64:ff9b::808:808")  # embeds 8.8.8.8
        assert await citations._is_public_http("http://nat64-public/")

    async def test_rejects_non_http_scheme(self) -> None:
        assert not await citations._is_public_http("ftp://example.com/file")

    async def test_rejects_unresolvable_host(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _raise(*args: object, **kwargs: object) -> None:
            raise socket.gaierror("nope")

        monkeypatch.setattr(socket, "getaddrinfo", _raise)
        assert not await citations._is_public_http("http://does-not-exist.invalid/")


class TestFetch:
    async def test_success_returns_body_and_content_type(
        self, allow_all_hosts: None
    ) -> None:
        client = _FakeClient({"https://example.com/": [_FakeResp(body=b"<h1>Hi</h1>")]})
        fetched = await citations._fetch(_as_client(client), "https://example.com/")
        assert fetched == ("https://example.com/", b"<h1>Hi</h1>", "text/html")

    async def test_non_200_returns_none(self, allow_all_hosts: None) -> None:
        client = _FakeClient({"https://example.com/": [_FakeResp(status=404)]})
        assert (
            await citations._fetch(_as_client(client), "https://example.com/") is None
        )

    async def test_redirects_are_followed(self, allow_all_hosts: None) -> None:
        client = _FakeClient(
            {
                "https://a.com/": [
                    _FakeResp(
                        status=301, location="https://b.com/page", url="https://a.com/"
                    )
                ],
                "https://b.com/page": [_FakeResp(body=b"ok", url="https://b.com/page")],
            }
        )
        fetched = await citations._fetch(_as_client(client), "https://a.com/")
        assert fetched is not None
        assert client.seen == ["https://a.com/", "https://b.com/page"]

    async def test_redirect_to_private_host_blocked(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        guard = AsyncMock(side_effect=[True, False])
        monkeypatch.setattr(citations, "_is_public_http", guard)
        client = _FakeClient(
            {
                "https://a.com/": [
                    _FakeResp(
                        status=302,
                        location="http://localhost:9090/",
                        url="https://a.com/",
                    )
                ]
            }
        )
        assert await citations._fetch(_as_client(client), "https://a.com/") is None

    async def test_private_host_never_streamed(self) -> None:
        """The SSRF guard runs before any request is made."""
        client = _FakeClient({})
        assert (
            await citations._fetch(
                _as_client(client), "http://localhost:9090/v1/models"
            )
            is None
        )
        assert client.seen == []

    async def test_oversized_body_returns_none(self, allow_all_hosts: None) -> None:
        client = _FakeClient(
            {
                "https://example.com/big": [
                    _FakeResp(body=b"x" * (citations._MAX_BODY_BYTES + 1))
                ]
            }
        )
        assert (
            await citations._fetch(_as_client(client), "https://example.com/big")
            is None
        )


class TestToContent:
    async def test_html_becomes_markdown_text(self) -> None:
        content = await citations._to_content(
            "doc",
            "https://example.com/doc",
            b"<html><head><title> My Page </title></head><body><p>Hi</p></body></html>",
            "text/html; charset=utf-8",
        )
        assert content is not None
        assert content.text is not None and "Hi" in content.text
        assert content.name == "My Page"
        assert content.content_type == "text/markdown"

    async def test_plain_text_passthrough(self) -> None:
        content = await citations._to_content(
            "notes", "https://example.com/notes", b"hello", "text/plain"
        )
        assert content is not None
        assert content.text == "hello"

    async def test_pdf_by_content_type(self) -> None:
        content = await citations._to_content(
            "doc", "https://example.com/doc", b"%PDF", "application/pdf"
        )
        assert content is not None
        assert content.body == b"%PDF"

    async def test_pdf_by_extension_with_octet_stream(self) -> None:
        content = await citations._to_content(
            "doc", "https://example.com/doc.pdf", b"%PDF", "application/octet-stream"
        )
        assert content is not None
        assert content.content_type == "application/pdf"

    async def test_unsupported_type_is_skipped(self) -> None:
        content = await citations._to_content(
            "img", "https://example.com/cat.png", b"\x89PNG", "image/png"
        )
        assert content is None

    async def test_long_title_is_capped(self) -> None:
        html = (
            b"<html><head><title>" + b"T" * 100 + b"</title></head>"
            b"<body>hi</body></html>"
        )
        content = await citations._to_content(
            "doc", "https://example.com/doc", html, "text/html"
        )
        assert content is not None
        assert len(content.name) == 70
        assert content.name.endswith("…")

    async def test_no_title_keeps_provided_name(self) -> None:
        content = await citations._to_content(
            "the guide",
            "https://example.com/guide",
            b"<html><body>hi</body></html>",
            "text/html",
        )
        assert content is not None
        assert content.name == "the guide"


class TestParseHtml:
    def test_relative_links_and_images_are_absolutized(self) -> None:
        html = (
            b"<html><body>"
            b'<a href="/next">next</a> <img src="img.png"> '
            b'<a href="#top">top</a> <a href="mailto:x@y.z">mail</a>'
            b"</body></html>"
        )
        text, _ = citations._parse_html(
            html, "text/html", "https://example.com/dir/page"
        )
        assert "https://example.com/next" in text
        assert "https://example.com/dir/img.png" in text
        assert "#top" in text
        assert "mailto:x@y.z" in text

    def test_html_site_chrome_is_dropped(self) -> None:
        html = (
            b"<html><body><nav>Menu junk</nav>"
            b"<article><p>Keep me</p></article></body></html>"
        )
        text, _ = citations._parse_html(html, "text/html", "https://example.com/")
        assert "Keep me" in text
        assert "Menu junk" not in text


class TestTruncateText:
    def test_short_text_unchanged(self) -> None:
        assert citations.truncate_text(" hello ") == "hello"

    def test_long_text_capped_with_marker(self) -> None:
        text = "x" * (citations._MAX_TEXT_CHARS + 500)
        out = citations.truncate_text(text)
        assert len(out) < len(text)
        assert out.endswith("…")

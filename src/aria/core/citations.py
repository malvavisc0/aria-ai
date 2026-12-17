"""Server-side citation fetching with an SSRF guard.

Only public http(s) hosts are fetched; every redirect target is re-validated.
Failures degrade to ``None`` — a broken citation must never lose the answer.
"""

from __future__ import annotations

import asyncio
import ipaddress
import re
import socket
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx
from bs4 import BeautifulSoup
from loguru import logger
from markdownify import markdownify

MAX_CITATIONS = 5
_MAX_BODY_BYTES = 5 * 1024 * 1024
_MAX_TEXT_CHARS = 30_000
_MAX_REDIRECTS = 5
_DEADLINE = 10.0
_TIMEOUT = httpx.Timeout(8.0, connect=3.0)
_HEADERS = {"User-Agent": "aria-ai/1.0 (citation fetch)"}
_CHARSET_RE = re.compile(r'charset="?([\w.-]+)"?', re.IGNORECASE)
_NAT64_WELL_KNOWN = ipaddress.ip_network("64:ff9b::/96")


@dataclass(frozen=True)
class CitationContent:
    """A fetched citation, either text or raw bytes (PDF)."""

    name: str
    url: str
    content_type: str
    text: str | None = None
    body: bytes | None = None
    source_url: str | None = None


async def fetch_citations(
    refs: Sequence[tuple[str, str]],
) -> list[CitationContent]:
    """Fetch each ``(name, url)`` ref, dropping failures and capping the count."""
    refs = refs[:MAX_CITATIONS]
    async with httpx.AsyncClient(
        timeout=_TIMEOUT, headers=_HEADERS, follow_redirects=False
    ) as client:
        results = await asyncio.gather(
            *(_fetch_one(client, name, url) for name, url in refs)
        )
    return [item for item in results if item is not None]


async def _fetch_one(
    client: httpx.AsyncClient, name: str, url: str
) -> CitationContent | None:
    try:
        # The deadline covers fetch AND content conversion: parsing a
        # pathological body must not blow the per-citation budget either.
        return await asyncio.wait_for(
            _fetch_and_convert(client, name, url), timeout=_DEADLINE
        )
    except Exception as exc:
        logger.debug(f"Citation skipped for {url}: {exc}")
        return None


async def _fetch_and_convert(
    client: httpx.AsyncClient, name: str, url: str
) -> CitationContent | None:
    fetched = await _fetch(client, url)
    if fetched is None:
        logger.debug(f"Citation fetch failed for {url}")
        return None
    final_url, body, content_type = fetched
    content = await _to_content(name, final_url, body, content_type)
    return replace(content, source_url=url) if content is not None else None


async def _fetch(client: httpx.AsyncClient, url: str) -> tuple[str, bytes, str] | None:
    for _ in range(_MAX_REDIRECTS + 1):
        if not await _is_public_http(url):
            return None
        async with client.stream("GET", url) as resp:
            if resp.is_redirect:
                location = resp.headers.get("location")
                if not location:
                    return None
                url = urljoin(str(resp.url), location)
                continue
            if resp.status_code != 200:
                return None
            body = bytearray()
            async for chunk in resp.aiter_bytes(65536):
                body.extend(chunk)
                if len(body) > _MAX_BODY_BYTES:
                    return None
            return str(resp.url), bytes(body), resp.headers.get("content-type", "")
    return None


async def _is_public_http(url: str) -> bool:
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return False
    try:
        infos = await asyncio.to_thread(socket.getaddrinfo, parts.hostname, None)
    except socket.gaierror:
        return False
    addrs = {str(info[4][0]) for info in infos}
    try:
        return bool(addrs) and all(_ip_is_global(a) for a in addrs)
    except ValueError:
        return False


def _ip_is_global(addr: str) -> bool:
    ip = ipaddress.ip_address(addr)
    if ip in _NAT64_WELL_KNOWN:
        return ipaddress.ip_address(ip.packed[-4:]).is_global
    return ip.is_global


async def _to_content(
    name: str, url: str, body: bytes, content_type: str
) -> CitationContent | None:
    ct = content_type.split(";", 1)[0].strip().lower()
    pdf_by_extension = urlsplit(url).path.lower().endswith(".pdf")
    if ct == "application/pdf" or (
        pdf_by_extension and ct in ("application/octet-stream", "")
    ):
        return CitationContent(
            name=name, url=url, content_type="application/pdf", body=body
        )
    if ct == "text/html":
        text, title = await asyncio.to_thread(_parse_html, body, content_type, url)
        return CitationContent(
            name=title or name, url=url, content_type="text/markdown", text=text
        )
    if ct.startswith("text/"):
        # Decoding up to the 5 MB body cap is CPU work: keep it off the loop.
        text = await asyncio.to_thread(_decode, body, content_type)
        return CitationContent(
            name=name,
            url=url,
            content_type="text/plain",
            text=text,
        )
    return None


def _parse_html(body: bytes, content_type: str, url: str) -> tuple[str, str | None]:
    soup = BeautifulSoup(_decode(body, content_type), "html.parser")
    title = " ".join(soup.title.get_text(" ", strip=True).split()) if soup.title else ""
    if len(title) > 70:
        title = title[:69].rstrip() + "…"
    main = soup.find("article") or soup.find("main") or soup.body or soup
    _absolutize_links(main, url)
    return markdownify(str(main)), title or None


def _absolutize_links(main: Any, url: str) -> None:
    for tag in main.find_all(["a", "img"]):
        attr = "href" if tag.name == "a" else "src"
        value = tag.get(attr, "")
        if (
            isinstance(value, str)
            and value
            and not value.startswith(("#", "data:", "mailto:"))
        ):
            tag[attr] = urljoin(url, value)


def _decode(body: bytes, content_type: str) -> str:
    match = _CHARSET_RE.search(content_type)
    try:
        encoding = match.group(1) if match else "utf-8"
        return body.decode(encoding, errors="replace")
    except LookupError:
        return body.decode("utf-8", errors="replace")


def truncate_text(text: str) -> str:
    """Collapse *text* to the citation body cap, marking the cut with an ellipsis."""
    text = text.strip()
    if len(text) > _MAX_TEXT_CHARS:
        return text[:_MAX_TEXT_CHARS] + "\n\n…"
    return text

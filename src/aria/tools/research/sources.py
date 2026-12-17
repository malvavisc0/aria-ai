"""Source gathering for the research pipeline.

Mixes the knowledge hub, scholarly APIs, and general web search into one
normalised source list, then fetches readable text with an SSRF guard.
Every failure is local to a source; one dead URL never fails a run.
"""

from __future__ import annotations

import asyncio
import json
import re
import socket
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import (
    parse_qsl,
    urlencode,
    urljoin,
    urlsplit,
    urlunsplit,
)

import httpx
from loguru import logger

from aria.config.api import Research
from aria.core.citations import _decode, _ip_is_global, _parse_html
from aria.tools.search.academic import academic_results
from aria.tools.search.webserp import web_search

_MAX_BODY_BYTES = 8 * 1024 * 1024
_MAX_TEXT_CHARS = 60_000
_MAX_REDIRECTS = 3
_FETCH_TIMEOUT = httpx.Timeout(20.0, connect=5.0)
_HEADERS = {"User-Agent": "aria-ai/1.0 (research)"}
_DEFAULT_PORTS = {"http": 80, "https": 443}
_TRACKING_PARAMS = {
    "fbclid",
    "gclid",
    "mc_cid",
    "mc_eid",
    "ref",
    "ref_src",
}


@dataclass
class Source:
    """One evidence source, normalised across web, papers, and documents."""

    url: str
    title: str
    text: str = ""
    abstract: str = ""
    source_type: str = "web"
    year: str | None = None
    authors: list[str] = field(default_factory=list)
    venue: str = ""
    pdf_url: str = ""
    doi: str | None = None
    citations: int | None = None
    fetch_ok: bool = False
    full_text: bool = False
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "url": self.url,
            "title": self.title,
            "source_type": self.source_type,
            "year": self.year,
            "authors": self.authors,
            "venue": self.venue,
            "pdf_url": self.pdf_url,
            "doi": self.doi,
            "citations": self.citations,
            "fetch_ok": self.fetch_ok,
            "full_text": self.full_text,
            "error": self.error,
        }

    def readable_text(self) -> str:
        return (self.text or self.abstract or "").strip()


def _canonical_url(url: str) -> str:
    """Canonical identity for dedupe: keep identifying query parameters.

    Tracking parameters are dropped, but page identity parameters (for
    example YouTube's ``v``) must survive or distinct sources collapse.
    """
    parts = urlsplit(url)
    path = parts.path.rstrip("/") or "/"
    query = urlencode(
        [
            (key, value)
            for key, value in parse_qsl(parts.query, keep_blank_values=True)
            if key.lower() not in _TRACKING_PARAMS
            and not key.lower().startswith("utm_")
        ]
    )
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, query, ""))


async def _resolve_public_ip(host: str, port: int) -> str | None:
    """Resolve *host* and return a vetted global IP, or None.

    The request is then pinned to this IP so a DNS rebinding between the
    check and the connection cannot redirect the fetch to internal space.
    """
    try:
        infos = await asyncio.to_thread(
            socket.getaddrinfo, host, port, type=socket.SOCK_STREAM
        )
    except socket.gaierror:
        return None
    addrs = {str(info[4][0]) for info in infos}
    try:
        if not addrs or not all(_ip_is_global(addr) for addr in addrs):
            return None
    except ValueError:
        return None
    return sorted(addrs)[0]


def _pinned_url(url: str, ip: str) -> str:
    """Replace the URL host with *ip* while preserving scheme/path/query."""
    parts = urlsplit(url)
    port = parts.port or _DEFAULT_PORTS.get(parts.scheme, 0)
    netloc = f"[{ip}]" if ":" in ip else ip
    if port != _DEFAULT_PORTS.get(parts.scheme):
        netloc = f"{netloc}:{port}"
    return urlunsplit((parts.scheme, netloc, parts.path or "/", parts.query, ""))


def _host_header(url: str) -> str:
    parts = urlsplit(url)
    host = parts.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    port = parts.port
    if port and port != _DEFAULT_PORTS.get(parts.scheme):
        return f"{host}:{port}"
    return host


def _parse_pdf(body: bytes) -> str:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(body)
    try:
        pages = [
            pdf[i].get_textpage().get_text_range() for i in range(min(len(pdf), 20))
        ]
    finally:
        pdf.close()
    return "\n\n".join(page.strip() for page in pages if page and page.strip())


async def _fetch_bytes(url: str) -> tuple[str, bytes, str] | None:
    """Fetch a URL pinned to a vetted IP, with redirect re-validation."""
    async with httpx.AsyncClient(
        timeout=_FETCH_TIMEOUT, headers=_HEADERS, follow_redirects=False
    ) as client:
        logical_url = url
        for _ in range(_MAX_REDIRECTS + 1):
            parts = urlsplit(logical_url)
            if parts.scheme not in _DEFAULT_PORTS or not parts.hostname:
                return None
            port = parts.port or _DEFAULT_PORTS[parts.scheme]
            ip = await _resolve_public_ip(parts.hostname, port)
            if ip is None:
                return None
            extensions = (
                {"sni_hostname": parts.hostname} if parts.scheme == "https" else None
            )
            async with client.stream(
                "GET",
                _pinned_url(logical_url, ip),
                headers={"Host": _host_header(logical_url)},
                extensions=extensions,
            ) as response:
                if response.is_redirect:
                    location = response.headers.get("location")
                    if not location:
                        return None
                    logical_url = urljoin(logical_url, location)
                    continue
                if response.status_code != 200:
                    return None
                body = bytearray()
                async for chunk in response.aiter_bytes(65536):
                    body.extend(chunk)
                    if len(body) > _MAX_BODY_BYTES:
                        return None
                return (
                    logical_url,
                    bytes(body),
                    response.headers.get("content-type", ""),
                )
    return None


async def _body_to_text(body: bytes, content_type: str, url: str) -> str:
    """Convert a fetched body to readable text (HTML, PDF, or plain text)."""
    ct = content_type.split(";", 1)[0].strip().lower()
    if ct == "text/html" or (not ct and b"<html" in body[:2048].lower()):
        text, _ = await asyncio.to_thread(_parse_html, body, content_type, url)
        return text
    if ct == "application/pdf" or (
        ct in ("", "application/octet-stream") and body[:5] == b"%PDF-"
    ):
        return await asyncio.to_thread(_parse_pdf, body)
    if ct.startswith("text/") or ct in ("application/json", "application/xml"):
        return _decode(body, content_type)
    return ""


_STOPWORDS = {
    "about",
    "after",
    "also",
    "among",
    "and",
    "are",
    "because",
    "been",
    "before",
    "between",
    "both",
    "but",
    "can",
    "could",
    "does",
    "during",
    "each",
    "from",
    "have",
    "into",
    "more",
    "most",
    "other",
    "over",
    "such",
    "than",
    "that",
    "their",
    "there",
    "these",
    "they",
    "this",
    "those",
    "through",
    "under",
    "using",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "while",
    "with",
    "would",
}


def _tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9][a-z0-9-]{3,}", text.lower())
        if token not in _STOPWORDS
    }


def select_relevant_text(
    text: str,
    question: str,
    *,
    max_chars: int = 8_000,
    max_paragraphs: int = 8,
) -> str:
    """Pick the paragraphs most relevant to *question* from a full paper.

    Full-text PDFs are far larger than the claim-extraction prompt can hold.
    Scoring paragraphs by question-term overlap keeps methods/results that
    matter while dropping unrelated sections. Falls back to a prefix when
    the text has no paragraph structure.
    """
    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n{2,}", text)
        if len(paragraph.strip()) >= 80
    ]
    if len(paragraphs) < 2:
        # PDF text often has single newlines rather than blank lines. Score
        # fixed-size windows so the results/discussion section still wins.
        window = 1_500
        paragraphs = [
            text[index : index + window]
            for index in range(0, len(text), window)
            if len(text[index : index + window]) >= 80
        ]
    if not paragraphs:
        return text[:max_chars]
    terms = _tokens(question)
    if not terms:
        return text[:max_chars]
    scored = []
    for index, paragraph in enumerate(paragraphs):
        score = len(terms & _tokens(paragraph)) / len(terms)
        scored.append((score, index, paragraph))
    selected = sorted(scored, reverse=True)[:max_paragraphs]
    selected.sort(key=lambda item: item[1])
    return "\n\n".join(paragraph for _, _, paragraph in selected)[:max_chars]


async def fetch_source(source: Source) -> Source:
    """Populate *source.text* from full text or its abstract/snippet."""
    if source.source_type == "knowledge":
        source.fetch_ok = True
        source.full_text = True
        return source

    academic = source.source_type in {"arxiv", "semantic_scholar", "pubmed"}
    if academic and Research.full_text and source.pdf_url and not source.text:
        try:
            fetched = await _fetch_bytes(source.pdf_url)
        except Exception as exc:
            logger.debug(f"research full-text fetch failed for {source.pdf_url}: {exc}")
            fetched = None
        if fetched is not None:
            final_url, body, content_type = fetched
            try:
                text = await _body_to_text(body, content_type, final_url)
            except Exception as exc:
                logger.debug(
                    f"research full-text parse failed for {source.pdf_url}: {exc}"
                )
                text = ""
            if text.strip():
                source.text = text.strip()[:_MAX_TEXT_CHARS]
                source.fetch_ok = True
                source.full_text = True
                return source
        source.error = "full_text_unavailable"

    if academic and source.readable_text():
        # The abstract fallback succeeded: the earlier "full text
        # unavailable" note must not mark this source as errored.
        source.error = None
        source.fetch_ok = True
        return source
    if source.source_type != "web" and source.readable_text():
        source.error = None
        source.fetch_ok = True
        return source

    try:
        fetched = await _fetch_bytes(source.url)
    except Exception as exc:
        logger.debug(f"research fetch failed for {source.url}: {exc}")
        source.error = str(exc)
        return source
    if fetched is None:
        source.error = "unreachable_or_blocked"
        return source
    final_url, body, content_type = fetched
    try:
        text = await _body_to_text(body, content_type, final_url)
    except Exception as exc:
        logger.debug(f"research parse failed for {source.url}: {exc}")
        source.error = f"parse_error:{exc}"
        return source
    if not text.strip():
        source.error = "empty_or_unsupported_content"
        return source
    source.text = text.strip()[:_MAX_TEXT_CHARS]
    source.fetch_ok = True
    source.full_text = True
    return source


def _web_search_sync(query: str, limit: int) -> list[Source]:
    try:
        payload = json.loads(
            web_search(reason="research", query=query, max_results=limit)
        )
        data = payload.get("data", {})
        findings = data.get("findings", [])
        results_file = data.get("results_file")
        if results_file:
            # The model-facing payload is a bounded preview; the full list
            # lives in the persisted JSONL file.
            findings = [
                json.loads(line)
                for line in Path(results_file).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
    except Exception as exc:
        logger.debug(f"research web search failed: {exc}")
        return []
    return [
        Source(
            url=str(item.get("url", "")),
            title=str(item.get("title", "")),
            text=str(item.get("content", "")),
            source_type="web",
        )
        for item in findings
        if item.get("url")
    ]


async def _academic_for(
    query: str, limit: int, client: httpx.AsyncClient | None = None
) -> list[Source]:
    try:
        if client is None:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(15.0, connect=5.0),
                headers={"User-Agent": "aria-ai/1.0 (research)"},
                follow_redirects=True,
            ) as own_client:
                data = await academic_results(own_client, query, max_results=limit)
        else:
            data = await academic_results(client, query, max_results=limit)
        results = data.get("results", [])
    except Exception as exc:
        logger.debug(f"research academic search failed: {exc}")
        return []
    return [
        Source(
            url=str(item.get("url", "")),
            title=str(item.get("title", "")),
            abstract=str(item.get("abstract", "")),
            source_type=str(item.get("source", "academic")),
            year=item.get("year"),
            authors=[str(a) for a in item.get("authors", [])],
            venue=str(item.get("venue", "")),
            pdf_url=str(item.get("pdf_url", "")),
            doi=item.get("doi"),
            citations=item.get("citations"),
        )
        for item in results
        if item.get("url")
    ]


async def _knowledge_for(query: str, limit: int) -> list[Source]:
    try:
        from aria.server.knowledge_hub import KnowledgeHubIndexer

        hits = await KnowledgeHubIndexer().query(query, limit)
    except Exception as exc:
        logger.debug(f"research knowledge search failed: {exc}")
        return []
    return [
        Source(
            url=f"knowledge:{hit.get('source', 'document')}",
            title=str(hit.get("source", "Knowledge document")),
            text=str(hit.get("text", "")),
            source_type="knowledge",
            fetch_ok=True,
        )
        for hit in hits
    ]


def _rank_and_dedupe(sources: list[Source], limit: int) -> list[Source]:
    order = {
        "knowledge": 0,
        "arxiv": 1,
        "pubmed": 1,
        "semantic_scholar": 1,
        "web": 2,
    }
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    unique: list[Source] = []
    for source in sorted(sources, key=lambda s: order.get(s.source_type, 3)):
        if not source.url and not source.title:
            continue
        if source.source_type in {"arxiv", "pubmed", "semantic_scholar"} and not (
            source.readable_text() or source.pdf_url
        ):
            # A failed metadata/abstract fetch (e.g. PubMed 429) must not
            # crowd usable web sources out of the source budget.
            continue
        title = re.sub(r"\s+", " ", source.title).strip().lower()
        if source.url:
            key = _canonical_url(source.url)
            if key in seen_urls:
                continue
            seen_urls.add(key)
        else:
            if title and title in seen_titles:
                continue
            if title:
                seen_titles.add(title)
        unique.append(source)
        if len(unique) >= limit:
            break
    return unique


async def gather(
    question: str,
    subquestions: list[str],
    *,
    max_sources: int,
    include_academic: bool = True,
    include_knowledge: bool = True,
) -> list[Source]:
    """Search web, scholarly APIs, and the knowledge hub for *subquestions*."""
    queries = [question, *subquestions]
    sources: list[Source] = []
    phases = []
    if include_knowledge:
        phases.append(asyncio.gather(*[_knowledge_for(q, 3) for q in queries[:3]]))
    if include_academic:

        async def _academic_phase() -> list[list[Source]]:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(15.0, connect=5.0),
                headers={"User-Agent": "aria-ai/1.0 (research)"},
                follow_redirects=True,
            ) as client:
                return await asyncio.gather(
                    *[_academic_for(q, 3, client) for q in queries[:3]]
                )

        phases.append(_academic_phase())
    phases.append(
        asyncio.gather(
            *[asyncio.to_thread(_web_search_sync, q, 4) for q in queries[:4]]
        )
    )
    # The three retrieval phases are independent; overlap them instead of
    # paying knowledge + academic + web latency back to back.
    for group in await asyncio.gather(*phases):
        for items in group:
            sources.extend(items)

    ranked = _rank_and_dedupe(sources, max_sources)
    semaphore = asyncio.Semaphore(4)

    async def _fetch(source: Source) -> Source:
        async with semaphore:
            return await fetch_source(source)

    return await asyncio.gather(*[_fetch(source) for source in ranked])

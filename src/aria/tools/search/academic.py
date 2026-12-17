"""Academic source connectors for research.

Normalises arXiv, PubMed, and Semantic Scholar results into one shape so
the research pipeline and the agent can mix web and scholarly sources.
Every connector degrades to an empty list on network/API failure; a single
unavailable source must never fail a research run.
"""

from __future__ import annotations

import asyncio
import re
import xml.etree.ElementTree as ET
from contextlib import suppress
from typing import Any

import httpx
from loguru import logger

from aria.tools import Reason, err, ok
from aria.tools._output import persist_items
from aria.tools.decorators import log_tool_call

_ATOM = "{http://www.w3.org/2005/Atom}"
_ARXIV = "{http://arxiv.org/schemas/atom}"
_USER_AGENT = "aria-ai/1.0 (academic search)"
_TIMEOUT = httpx.Timeout(15.0, connect=5.0)
_MAX_ABSTRACT_CHARS = 1200

_SOURCES = ("arxiv", "pubmed", "semantic_scholar")


def _clean(text: str | None) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _truncate(text: str | None, limit: int = _MAX_ABSTRACT_CHARS) -> str:
    text = _clean(text)
    if len(text) > limit:
        return text[: limit - 1].rstrip() + "…"
    return text


async def _get_json(client: httpx.AsyncClient, url: str, **kwargs: Any) -> Any:
    response = await client.get(url, **kwargs)
    if response.status_code == 429:
        await asyncio.sleep(2)
        response = await client.get(url, **kwargs)
    response.raise_for_status()
    return response.json()


async def search_arxiv(
    client: httpx.AsyncClient, query: str, max_results: int
) -> list[dict[str, Any]]:
    """Search arXiv's Atom API."""
    response = await client.get(
        "https://export.arxiv.org/api/query",
        params={
            "search_query": f'all:"{query}"',
            "start": 0,
            "max_results": max_results,
            "sortBy": "relevance",
        },
    )
    response.raise_for_status()
    root = ET.fromstring(response.text)
    findings: list[dict[str, Any]] = []
    for entry in root.findall(f"{_ATOM}entry"):
        url = _clean(entry.findtext(f"{_ATOM}id"))
        if not url:
            continue
        authors = [
            _clean(author.findtext(f"{_ATOM}name"))
            for author in entry.findall(f"{_ATOM}author")
        ]
        published = _clean(entry.findtext(f"{_ATOM}published"))
        pdf_url = ""
        if "/abs/" in url:
            pdf_url = url.replace("/abs/", "/pdf/")
            if not pdf_url.endswith(".pdf"):
                pdf_url += ".pdf"
        findings.append(
            {
                "title": _clean(entry.findtext(f"{_ATOM}title")),
                "url": url,
                "pdf_url": pdf_url,
                "doi": _clean(entry.findtext(f"{_ARXIV}doi")) or None,
                "abstract": _truncate(entry.findtext(f"{_ATOM}summary")),
                "source": "arxiv",
                "year": published[:4] or None,
                "authors": [a for a in authors if a],
                "venue": "arXiv",
                "citations": None,
            }
        )
    return findings


async def search_pubmed(
    client: httpx.AsyncClient, query: str, max_results: int
) -> list[dict[str, Any]]:
    """Search PubMed via E-utilities (esearch + esummary)."""
    search = await _get_json(
        client,
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        params={
            "db": "pubmed",
            "term": query,
            "retmode": "json",
            "retmax": max_results,
        },
    )
    ids = search.get("esearchresult", {}).get("idlist", []) if search else []
    if not ids:
        return []
    summary = await _get_json(
        client,
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
        params={"db": "pubmed", "id": ",".join(ids), "retmode": "json"},
    )
    result = (summary or {}).get("result", {})
    abstracts: dict[str, str] = {}
    try:
        fetched = await client.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            params={
                "db": "pubmed",
                "id": ",".join(ids),
                "retmode": "xml",
                "rettype": "abstract",
            },
        )
        fetched.raise_for_status()
        root = ET.fromstring(fetched.text)
        for article in root.findall(".//PubmedArticle"):
            pmid = _clean(article.findtext(".//PMID"))
            parts = [
                _clean(node.text)
                for node in article.findall(".//Abstract/AbstractText")
                if _clean(node.text)
            ]
            if pmid and parts:
                abstracts[pmid] = " ".join(parts)
    except Exception as exc:
        logger.debug(f"pubmed abstract fetch failed: {exc}")
    findings: list[dict[str, Any]] = []
    for pmid in ids:
        item = result.get(pmid) or {}
        if not item:
            continue
        doi = next(
            (
                _clean(article_id.get("value"))
                for article_id in item.get("articleids", [])
                if isinstance(article_id, dict) and article_id.get("idtype") == "doi"
            ),
            "",
        )
        findings.append(
            {
                "title": _clean(item.get("title")),
                "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                "pdf_url": "",
                "doi": doi or None,
                "abstract": _truncate(abstracts.get(pmid)),
                "source": "pubmed",
                "year": _clean(item.get("pubdate"))[:4] or None,
                "authors": [
                    _clean(author.get("name"))
                    for author in item.get("authors", [])
                    if isinstance(author, dict)
                ],
                "venue": _clean(item.get("fulljournalname"))
                or _clean(item.get("source")),
                "citations": None,
            }
        )
    return findings


async def search_semantic_scholar(
    client: httpx.AsyncClient, query: str, max_results: int
) -> list[dict[str, Any]]:
    """Search Semantic Scholar's graph API (no key required, rate-limited)."""
    headers: dict[str, str] = {}
    from aria.config.api import Research

    if Research.semantic_scholar_api_key:
        headers["x-api-key"] = Research.semantic_scholar_api_key
    data = await _get_json(
        client,
        "https://api.semanticscholar.org/graph/v1/paper/search",
        params={
            "query": query,
            "limit": max_results,
            "fields": (
                "title,abstract,url,year,authors,venue,citationCount,"
                "externalIds,openAccessPdf"
            ),
        },
        headers=headers or None,
    )
    findings: list[dict[str, Any]] = []
    for item in (data or {}).get("data", []):
        url = item.get("url")
        if not url and item.get("paperId"):
            url = f"https://www.semanticscholar.org/paper/{item['paperId']}"
        if not url:
            continue
        open_pdf = item.get("openAccessPdf") or {}
        external = item.get("externalIds") or {}
        findings.append(
            {
                "title": _clean(item.get("title")),
                "url": url,
                "pdf_url": _clean(open_pdf.get("url"))
                if isinstance(open_pdf, dict)
                else "",
                "doi": _clean(external.get("DOI")) if external else None,
                "abstract": _truncate(item.get("abstract")),
                "source": "semantic_scholar",
                "year": str(item["year"]) if item.get("year") else None,
                "authors": [
                    _clean(author.get("name"))
                    for author in item.get("authors", [])
                    if isinstance(author, dict)
                ],
                "venue": _clean(item.get("venue")),
                "citations": item.get("citationCount"),
            }
        )
    return findings


async def _run_source(
    client: httpx.AsyncClient, source: str, query: str, max_results: int
) -> list[dict[str, Any]]:
    if source == "arxiv":
        return await search_arxiv(client, query, max_results)
    if source == "pubmed":
        return await search_pubmed(client, query, max_results)
    if source == "semantic_scholar":
        return await search_semantic_scholar(client, query, max_results)
    return []


def _parse_sources(sources: str | list[str] | None) -> list[str]:
    if not sources:
        # Semantic Scholar rate-limits shared IPs hard without a key; keep it
        # opt-in (explicit sources= or SEMANTIC_SCHOLAR_API_KEY) so the default
        # research path stays reliable.
        from aria.config.api import Research

        default = ["arxiv", "pubmed"]
        if Research.semantic_scholar_api_key:
            default.append("semantic_scholar")
        return default
    if isinstance(sources, str):
        requested = [s.strip().lower() for s in sources.split(",") if s.strip()]
    else:
        requested = [str(s).strip().lower() for s in sources if str(s).strip()]
    return [source for source in requested if source in _SOURCES]


async def academic_results(
    client: httpx.AsyncClient,
    query: str,
    sources: str | list[str] | None = None,
    max_results: int = 5,
) -> dict[str, Any]:
    """Run the scholarly connectors with a caller-provided HTTP client."""
    requested = _parse_sources(sources)
    if not requested:
        raise ValueError(f"No valid sources: choose from {', '.join(_SOURCES)}")
    per_source = max(1, min(int(max_results), 10))
    errors: dict[str, str] = {}
    results: list[dict[str, Any]] = []
    tasks = {
        source: asyncio.create_task(_run_source(client, source, query, per_source))
        for source in requested
    }
    try:
        for source, task in tasks.items():
            try:
                results.extend(await task)
            except Exception as exc:
                logger.warning(f"academic search: {source} failed: {exc}")
                errors[source] = str(exc)
    finally:
        # Outer cancellation must not leave the remaining probes running
        # (and their exceptions unretrieved) as orphan tasks.
        for task in tasks.values():
            if not task.done():
                task.cancel()
        for task in tasks.values():
            with suppress(asyncio.CancelledError, Exception):
                await task

    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for item in results:
        key = (item.get("url") or item.get("title") or "").lower()
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(item)
    unique = unique[: max(1, int(max_results) * len(requested))]
    return {
        "query": query,
        "count": len(unique),
        "sources_used": requested,
        "errors": errors,
        "results": unique,
    }


@log_tool_call
async def academic_search(
    reason: Reason,
    query: str,
    sources: str | list[str] | None = None,
    max_results: int = 5,
) -> str:
    """Search arXiv, PubMed, and Semantic Scholar for scholarly sources.

    Use when the question needs papers, preprints, or clinical literature
    rather than general web pages.

    Args:
        reason: Required. Brief explanation of why you need scholarly sources.
        query: Keywords; the exact phrase is quoted on every source.
        sources: Restrict to specific sources ("arxiv", "pubmed",
            "semantic_scholar"); defaults to arXiv + PubMed, plus
            Semantic Scholar when its API key is configured.
        max_results: Maximum results per source (default 5).

    Returns:
        JSON with ``results`` (title, url, source, authors, year, venue,
        abstract) and ``sources_used``/``errors``. Errors use stable codes
        (``missing_query``, ``unknown_source``, ``all_sources_failed``).
    """
    if not query.strip():
        return err(
            tool="academic_search",
            reason=reason,
            code="missing_query",
            message="query cannot be empty",
            how_to_fix="Pass a non-empty keywords query.",
        )
    requested = _parse_sources(sources)
    if not requested:
        return err(
            tool="academic_search",
            reason=reason,
            code="unknown_source",
            message=f"No valid sources. Choose from: {', '.join(_SOURCES)}",
        )
    async with httpx.AsyncClient(
        timeout=_TIMEOUT,
        headers={"User-Agent": _USER_AGENT},
        follow_redirects=True,
    ) as client:
        data = await academic_results(client, query, sources, max_results)
    results = data.get("results", [])
    errors = data.get("errors", {})
    if errors and set(errors) >= set(data.get("sources_used", [])) and not results:
        # Every requested source failed: a success envelope with an empty
        # result list would read as a legitimate "no papers found".
        return err(
            tool="academic_search",
            reason=reason,
            code="all_sources_failed",
            message=f"All scholarly sources failed: {errors}",
            how_to_fix=(
                "Retry later, or restrict 'sources' to the provider that is up."
            ),
        )
    preview, results_file, shortened = persist_items(
        "academic_search", "results", results, wide_preview=True
    )
    data["results"] = preview
    data["total_count"] = len(results)
    data["preview_count"] = len(preview)
    data["preview_truncated"] = shortened
    if results_file:
        data["results_file"] = results_file
        data["hint"] = (
            "The full result set is in results_file (JSONL); read it with "
            "read_file (offset/length)."
        )
    return ok(tool="academic_search", reason=reason, data=data)

"""Web search tool: Tavily API (when configured) with webserp fallback.

webserp is a CLI metasearch engine that queries Google, DuckDuckGo, Brave,
Yahoo, Mojeek, Startpage, and Presearch in parallel with browser
impersonation (curl_cffi). It is invoked as a subprocess and its JSON
output is normalised into the standard tool response format.

Scraping engines can be rate-limited or served anti-bot challenge pages
while still returning HTTP 200. When ``TAVILY_API_KEY`` is set, the tool
calls the Tavily Search API first and falls back to webserp, so search
does not depend on scraping alone.

Stability: each provider that fails is put in a short cooldown so the
agent's next search uses the other provider (or fails fast with a clear
"unavailable" instruction) instead of hanging on the blocked one again.
Successful results are cached briefly by ``(query, max_results)`` so a
repeat or retried query is answered instantly.
"""

from __future__ import annotations

import json
import subprocess
import threading
import time
from collections.abc import Sequence
from typing import Any

import httpx
from loguru import logger

from aria.config.api import Search as SearchConfig
from aria.tools import (
    Reason,
    err,
    get_function_name,
    tool_success_response,
)
from aria.tools._output import persist_items
from aria.tools.decorators import log_tool_call

_DEFAULT_TIMEOUT_SECONDS = 30.0
_MAX_RESULTS_DEFAULT = 20
_CACHE_MAX_ENTRIES = 64

_TAVILY_URL = "https://api.tavily.com/search"
_TAVILY_TIMEOUT = httpx.Timeout(15.0, connect=5.0)

# webserp 0.1.x default engine set. webserp reports only engines that raised
# in ``unresponsive_engines``; an engine that "succeeds" with an anti-bot
# challenge page contributes zero results and looks identical to a genuinely
# empty search. Listing those engines makes the failure diagnosable.
_WEBSERP_ENGINES = (
    "google",
    "duckduckgo",
    "brave",
    "yahoo",
    "mojeek",
    "startpage",
    "presearch",
)

_UNSEARCHABLE_HOW_TO_FIX = (
    "Search providers are blocking, rate-limiting, or failing. Do NOT retry "
    "search immediately; continue with another source (browser visit on a "
    "known URL) or tell the user web search is unavailable right now."
)

# Provider name -> (monotonic failure time, reason). Guarded by _state_lock.
_cooldowns: dict[str, tuple[float, str]] = {}
# (normalized query, max_results) -> (monotonic stored time, findings).
_cache: dict[tuple[str, int], tuple[float, list[dict[str, Any]]]] = {}
_state_lock = threading.Lock()


def _now() -> float:
    """Monotonic clock (indirection so tests can control cooldown/cache time)."""
    return time.monotonic()


def _reset_state() -> None:
    """Clear cooldowns and cached results (tests only)."""
    with _state_lock:
        _cooldowns.clear()
        _cache.clear()


def _cooldown_reason(provider: str) -> str | None:
    """Return why *provider* is cooling down, or None if it may be called."""
    ttl = SearchConfig.cooldown_seconds
    if ttl <= 0:
        return None
    now = _now()
    with _state_lock:
        entry = _cooldowns.get(provider)
        if entry is None:
            return None
        failed_at, reason = entry
        if now - failed_at >= ttl:
            del _cooldowns[provider]
            return None
        return reason


def _record_failure(provider: str, reason: str) -> None:
    with _state_lock:
        _cooldowns[provider] = (_now(), reason)


def _record_success(provider: str) -> None:
    with _state_lock:
        _cooldowns.pop(provider, None)


def _cache_key(query: str, max_results: int) -> tuple[str, int]:
    return (" ".join(query.lower().split()), max_results)


def _cached_findings(query: str, max_results: int) -> list[dict[str, Any]] | None:
    ttl = SearchConfig.cache_ttl_seconds
    if ttl <= 0:
        return None
    key = _cache_key(query, max_results)
    with _state_lock:
        entry = _cache.get(key)
        if entry is None:
            return None
        stored_at, findings = entry
        if _now() - stored_at >= ttl:
            del _cache[key]
            return None
        return findings


def _cache_findings(
    query: str, max_results: int, findings: list[dict[str, Any]]
) -> None:
    if SearchConfig.cache_ttl_seconds <= 0:
        return
    key = _cache_key(query, max_results)
    with _state_lock:
        if len(_cache) >= _CACHE_MAX_ENTRIES:
            oldest = min(_cache, key=lambda k: _cache[k][0])
            del _cache[oldest]
        _cache[key] = (_now(), findings)


@log_tool_call
def web_search(
    reason: Reason,
    query: str,
    max_results: int = _MAX_RESULTS_DEFAULT,
) -> str:
    """Search the web via Tavily (if configured) or webserp and return JSON.

    Args:
        reason: Required. Brief explanation of why you are searching.
        query: Search query text.
        max_results: Maximum results to return (default: 20, max 20).

    Returns:
        JSON with `count` and `findings` (url, title, content, engine).
        Zero-hit searches succeed with `count: 0` and a `hint` telling the
        agent to simplify and retry; provider failures return an error.
    """
    if not query:
        return err(
            tool=get_function_name(),
            reason=reason,
            code="missing_query",
            message="query cannot be empty",
            how_to_fix="Pass a non-empty search query.",
        )
    if max_results < 1:
        return err(
            tool=get_function_name(),
            reason=reason,
            code="invalid_max_results",
            message="max_results must be positive",
            how_to_fix="Pass max_results >= 1.",
        )
    max_results = min(max_results, 20)

    cached = _cached_findings(query, max_results)
    if cached is not None:
        logger.info("web_search served from cache")
        return _findings_response(cached, reason, query, max_results, cached=True)

    notes: list[str] = []
    attempted_any = False
    failed_any = False

    if SearchConfig.tavily_api_key:
        cooldown = _cooldown_reason("tavily")
        if cooldown is not None:
            notes.append(f"Tavily skipped while cooling down after: {cooldown}")
        else:
            attempted_any = True
            try:
                findings = _search_tavily(query=query, max_results=max_results)
            except Exception as exc:
                detail = _describe_http_error(exc)
                _record_failure("tavily", detail)
                failed_any = True
                notes.append(f"Tavily failed: {detail}")
                logger.warning(f"Tavily search failed: {detail}")
            else:
                _record_success("tavily")
                if findings:
                    return _search_success(findings, reason, query, max_results)
                notes.append("Tavily returned no results")
                logger.info("Tavily returned no results; falling back to webserp")

    cooldown = _cooldown_reason("webserp")
    if cooldown is not None:
        notes.append(f"webserp skipped while cooling down after: {cooldown}")
    else:
        attempted_any = True
        try:
            output = _run_webserp(query=query, max_results=max_results)
            findings, failed_engines, empty_engines = _parse_output(output)
        except Exception as exc:
            detail = str(exc)
            _record_failure("webserp", detail)
            failed_any = True
            notes.append(f"webserp failed: {detail}")
            logger.exception("webserp search failed")
            findings, failed_engines, empty_engines = [], [], []
        if findings:
            _record_success("webserp")
            return _search_success(findings, reason, query, max_results)
        if failed_engines:
            detail = "failing engines: " + "; ".join(failed_engines)
            _record_failure("webserp", detail)
            failed_any = True
            notes.append(detail)
        if empty_engines:
            notes.append("engines that returned nothing: " + ", ".join(empty_engines))

    if failed_any or not attempted_any:
        code = "search_engines_failed" if failed_any else "search_unavailable"
        return err(
            tool=get_function_name(),
            reason=reason,
            code=code,
            message="Search returned no results; " + "; ".join(notes),
            how_to_fix=_UNSEARCHABLE_HOW_TO_FIX,
            recoverable=False,
        )

    data: dict[str, Any] = {
        "count": 0,
        "findings": [],
        "params": {"query": query, "max_results": max_results},
        "hint": (
            "Search ran but returned no matches. Simplify the query (drop "
            "dates and site: filters) and retry once; an empty search does "
            "not mean web access is unavailable. If several engines return "
            "nothing for a normal query, they may be blocking or "
            "rate-limiting automated requests — wait a minute before retrying."
        ),
    }
    return tool_success_response(get_function_name(), reason, data)


def _search_success(
    findings: list[dict[str, Any]], reason: str, query: str, max_results: int
) -> str:
    _cache_findings(query, max_results, findings)
    return _findings_response(findings, reason, query, max_results)


# Inline findings are pointers: title, URL, and a short snippet. The full
# page comes from fetching/visiting the URL, so carrying Tavily's ~1-2k
# content per result inline only wastes context and pushes the whole set
# into a persisted file (forcing an extra read_file turn for every search).
_FINDING_SNIPPET_CHARS = 320


def _trim_finding_content(
    findings: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], bool]:
    """Return findings with ``content`` capped to a short snippet."""
    trimmed: list[dict[str, Any]] = []
    truncated = False
    for finding in findings:
        item = dict(finding)
        content = item.get("content")
        if isinstance(content, str) and len(content) > _FINDING_SNIPPET_CHARS:
            item["content"] = content[:_FINDING_SNIPPET_CHARS].rstrip() + "…"
            truncated = True
        trimmed.append(item)
    return trimmed, truncated


def _findings_response(
    findings: list[dict[str, Any]],
    reason: str,
    query: str,
    max_results: int,
    *,
    cached: bool = False,
) -> str:
    """Wrap search findings in the standard response, persisting large sets."""
    trimmed, content_truncated = _trim_finding_content(findings)
    data: dict[str, Any] = {
        "count": len(trimmed),
        "findings": trimmed,
        "params": {"query": query, "max_results": max_results},
    }
    if cached:
        data["cached"] = True
    preview, results_file, shortened = persist_items(
        get_function_name(), "results", trimmed
    )
    data["findings"] = preview
    data["preview_count"] = len(preview)
    data["preview_truncated"] = shortened
    if results_file:
        data["results_file"] = results_file
        data["hint"] = (
            "The full result set is in results_file (JSONL); read it with "
            "read_file (offset/length)."
        )
    elif content_truncated:
        data["hint"] = (
            "Content is capped at a short snippet; use ax web fetch or "
            "browser visit on a result URL for the full page."
        )
    return tool_success_response(get_function_name(), reason, data)


def _search_tavily(*, query: str, max_results: int) -> list[dict[str, Any]]:
    """Query the Tavily Search API and normalise results to findings."""
    response = httpx.post(
        _TAVILY_URL,
        headers={"Authorization": f"Bearer {SearchConfig.tavily_api_key}"},
        json={
            "query": query,
            "max_results": max_results,
            "search_depth": "basic",
        },
        timeout=_TAVILY_TIMEOUT,
    )
    response.raise_for_status()
    payload = response.json()
    raw_results = payload.get("results")
    if not isinstance(raw_results, list):
        raise ValueError("Tavily response missing 'results' list")
    findings: list[dict[str, Any]] = []
    for raw in raw_results:
        if not isinstance(raw, dict):
            continue
        url = raw.get("url")
        title = raw.get("title")
        if not url or not title:
            continue
        finding: dict[str, Any] = {
            "url": url,
            "title": title,
            "engine": "tavily",
        }
        if raw.get("content"):
            finding["content"] = raw["content"]
        findings.append(finding)
    return findings


def _describe_http_error(exc: Exception) -> str:
    """Short human description for a failed provider HTTP call."""
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code}"
    return str(exc) or type(exc).__name__


def _run_webserp(*, query: str, max_results: int) -> str:
    """Invoke the webserp CLI and return stdout as a string."""
    cmd = ["webserp", query, "--max-results", str(max_results)]
    logger.debug(f"Running webserp: {' '.join(cmd)}")
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=_DEFAULT_TIMEOUT_SECONDS,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"webserp exited with code {result.returncode}: "
            f"{result.stderr.strip() or 'unknown error'}"
        )
    return result.stdout


def _parse_output(
    output: str,
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Parse webserp's stdout JSON into findings, failed, and empty engines."""
    try:
        data = json.loads(output)
    except json.JSONDecodeError as exc:
        raise ValueError(f"webserp returned invalid JSON: {exc}") from exc

    raw_results = data.get("results")
    if not isinstance(raw_results, list):
        raise ValueError("webserp output missing 'results' list")

    findings: list[dict[str, Any]] = []
    responded: set[str] = set()
    for raw in raw_results:
        if not isinstance(raw, dict):
            continue
        if raw.get("engine"):
            responded.add(str(raw["engine"]))
        finding = _build_finding(raw)
        if finding is not None:
            findings.append(finding)

    failed: list[str] = []
    failed_names: set[str] = set()
    raw_failed = data.get("unresponsive_engines")
    if isinstance(raw_failed, list):
        for entry in raw_failed:
            if isinstance(entry, list) and len(entry) >= 2:
                failed.append(f"{entry[0]}: {entry[1]}")
                failed_names.add(str(entry[0]))
            elif entry:
                failed.append(str(entry))
                failed_names.add(str(entry))

    empty = [
        name
        for name in _WEBSERP_ENGINES
        if name not in failed_names and name not in responded
    ]
    return findings, failed, empty


def _build_finding(raw: dict[str, Any]) -> dict[str, Any] | None:
    """Build a normalised finding from a raw webserp result."""
    url = raw.get("url")
    title = raw.get("title")
    if not url or not title:
        return None

    finding: dict[str, Any] = {"url": url, "title": title}
    if raw.get("content"):
        finding["content"] = raw["content"]
    if raw.get("engine"):
        finding["engine"] = raw["engine"]
    return finding

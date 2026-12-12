"""Webserp-backed web search tool.

webserp is a CLI metasearch engine that queries Google, DuckDuckGo, Brave,
Yahoo, Mojeek, Startpage, and Presearch in parallel with browser
impersonation (curl_cffi). It is invoked as a subprocess and its JSON
output is normalised into the standard tool response format.
"""

import json
import subprocess
from typing import Any

from loguru import logger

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


@log_tool_call
def web_search(
    reason: Reason,
    query: str,
    max_results: int = _MAX_RESULTS_DEFAULT,
) -> str:
    """Search the web via webserp and return structured JSON results.

    Args:
        reason: Required. Brief explanation of why you are searching.
        query: Search query text.
        max_results: Maximum results to return (default: 20, max 20).

    Returns:
        JSON with `count` and `findings` (url, title, content, engine).
        Zero-hit searches succeed with `count: 0` and a `hint` telling the
        agent to simplify and retry; engine failures return an error.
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

    try:
        output = _run_webserp(query=query, max_results=max_results)
        findings, failed_engines = _parse_output(output)
    except Exception as exc:
        logger.exception("webserp search failed")
        return err(
            tool=get_function_name(),
            reason=reason,
            code="search_failed",
            message=str(exc),
            how_to_fix="Retry, or try a simpler query.",
        )

    if not findings and failed_engines:
        return err(
            tool=get_function_name(),
            reason=reason,
            code="search_engines_failed",
            message=(
                "Search returned no results; failing engines: "
                + "; ".join(failed_engines)
            ),
            how_to_fix=(
                "Retry once; if it persists, open a known site with browser "
                "visit or ask the user for a URL."
            ),
        )

    data: dict[str, Any] = {
        "count": len(findings),
        "findings": findings,
        "params": {"query": query, "max_results": max_results},
    }
    if not findings:
        data["hint"] = (
            "Search ran but returned no matches. Simplify the query (drop "
            "dates and site: filters) and retry once; an empty search does "
            "not mean web access is unavailable."
        )
        return tool_success_response(get_function_name(), reason, data)

    preview, results_file, shortened = persist_items(
        get_function_name(), "results", findings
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
    return tool_success_response(get_function_name(), reason, data)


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


def _parse_output(output: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse webserp's stdout JSON into findings and failed engines."""
    try:
        data = json.loads(output)
    except json.JSONDecodeError as exc:
        raise ValueError(f"webserp returned invalid JSON: {exc}") from exc

    raw_results = data.get("results")
    if not isinstance(raw_results, list):
        raise ValueError("webserp output missing 'results' list")

    findings: list[dict[str, Any]] = []
    for raw in raw_results:
        if not isinstance(raw, dict):
            continue
        finding = _build_finding(raw)
        if finding is not None:
            findings.append(finding)

    failed: list[str] = []
    raw_failed = data.get("unresponsive_engines")
    if isinstance(raw_failed, list):
        for entry in raw_failed:
            if isinstance(entry, list) and len(entry) >= 2:
                failed.append(f"{entry[0]}: {entry[1]}")
            elif entry:
                failed.append(str(entry))
    return findings, failed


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

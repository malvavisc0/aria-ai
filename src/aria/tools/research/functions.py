"""Research tool family (ax family 'research')."""

from __future__ import annotations

import asyncio
import re
import time

from aria.config.api import Research
from aria.tools import Reason, err, ok
from aria.tools.decorators import log_tool_call

_TOOL = "research"


@log_tool_call
async def research_run(
    reason: Reason,
    question: str,
    max_sources: int | None = None,
    depth: int | None = None,
) -> str:
    """Run a deep-research pass and write a cited report to the workspace.

    Plans sub-questions, searches the web, arXiv/PubMed/Semantic Scholar,
    and the knowledge hub, extracts claim/quote evidence, verifies quotes,
    and writes a Markdown report plus an evidence JSON bundle.
    """
    from aria.tools.research.pipeline import run_research

    if not question or not question.strip():
        return err(
            tool=_TOOL,
            reason=reason,
            code="missing_question",
            message="question cannot be empty",
        )
    from aria.tools.identity import get_current_user

    sources = Research.max_sources if max_sources is None else int(max_sources)
    rounds = Research.depth if depth is None else int(depth)
    try:
        result = await asyncio.wait_for(
            run_research(
                question.strip(),
                max_sources=sources,
                depth=rounds,
                owner=get_current_user() or "local",
                deadline=time.monotonic() + Research.timeout,
            ),
            timeout=Research.timeout,
        )
    except TimeoutError:
        return err(
            tool=_TOOL,
            reason=reason,
            code="research_timeout",
            message=f"Research exceeded {Research.timeout:.0f}s.",
            how_to_fix=(
                "Retry with fewer sources (max_sources=3) or depth=1, or "
                "use web search directly for a quick answer."
            ),
        )
    except Exception as exc:
        return err(
            tool=_TOOL,
            reason=reason,
            code="research_failed",
            message=str(exc),
            how_to_fix="Retry, or use web search/academic search directly.",
        )
    payload = result.as_dict()
    match = re.search(
        r"##\s*Bottom line\s*\n+(.+?)(?:\n#|\Z)", result.report, re.DOTALL | re.I
    )
    payload["bottom_line"] = (
        re.sub(r"\s+", " ", match.group(1)).strip()[:600]
        if match
        else result.report.strip()[:600]
    )
    payload["note"] = (
        "The full report and evidence bundle are in the workspace. Read the "
        "report with read_file before answering if you need more detail."
    )
    return ok(tool=_TOOL, reason=reason, data=payload)

"""Research tool family (ax family 'research')."""

from __future__ import annotations

import asyncio
import re
import time

from aria.config.services import Research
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


def _schedule_user() -> str:
    from aria.tools.identity import get_current_user

    return get_current_user() or "local"


@log_tool_call
def research_schedule_add(
    reason: Reason,
    name: str,
    question: str,
    interval_minutes: int | None = None,
) -> str:
    """Create a recurring research brief (minimum interval 15 minutes)."""
    from aria.config.services import Research
    from aria.tools.research.scheduler import add_schedule

    if not question or not question.strip():
        return err(
            tool=_TOOL,
            reason=reason,
            code="missing_question",
            message="question cannot be empty",
        )
    interval = (
        Research.schedule_interval_minutes
        if interval_minutes is None
        else int(interval_minutes)
    )
    try:
        schedule = add_schedule(_schedule_user(), name, question, interval)
    except ValueError as exc:
        return err(
            tool=_TOOL,
            reason=reason,
            code="schedule_limit",
            message=str(exc),
            how_to_fix="Remove an old schedule with ax research schedule_remove.",
        )
    return ok(
        tool=_TOOL,
        reason=reason,
        data={
            "action": "schedule_add",
            "schedule": schedule,
            "note": (
                "Schedules run while the Aria API server or an interactive "
                "TUI/REPL is running."
            ),
        },
    )


@log_tool_call
def research_schedule_list(reason: Reason) -> str:
    """List recurring research briefs for the current user."""
    from aria.tools.research.scheduler import list_schedules

    schedules = list_schedules(_schedule_user())
    return ok(
        tool=_TOOL,
        reason=reason,
        data={
            "action": "schedule_list",
            "count": len(schedules),
            "schedules": schedules,
        },
    )


@log_tool_call
def research_schedule_remove(reason: Reason, schedule_id: str) -> str:
    """Delete a recurring research brief by id."""
    from aria.tools.research.scheduler import remove_schedule

    removed = remove_schedule(schedule_id, _schedule_user())
    if not removed:
        return err(
            tool=_TOOL,
            reason=reason,
            code="schedule_not_found",
            message=f"No schedule with id {schedule_id}",
            how_to_fix="Call research schedule_list to get valid ids.",
        )
    return ok(
        tool=_TOOL,
        reason=reason,
        data={"action": "schedule_remove", "schedule_id": schedule_id},
    )


@log_tool_call
def research_schedule_pause(reason: Reason, schedule_id: str) -> str:
    """Pause a recurring research brief."""
    from aria.tools.research.scheduler import set_enabled

    changed = set_enabled(schedule_id, False, _schedule_user())
    if not changed:
        return err(
            tool=_TOOL,
            reason=reason,
            code="schedule_not_found",
            message=f"No schedule with id {schedule_id}",
        )
    return ok(
        tool=_TOOL,
        reason=reason,
        data={"action": "schedule_pause", "schedule_id": schedule_id},
    )


@log_tool_call
def research_schedule_resume(reason: Reason, schedule_id: str) -> str:
    """Resume a paused recurring research brief."""
    from aria.tools.research.scheduler import set_enabled

    changed = set_enabled(schedule_id, True, _schedule_user())
    if not changed:
        return err(
            tool=_TOOL,
            reason=reason,
            code="schedule_not_found",
            message=f"No schedule with id {schedule_id}",
        )
    return ok(
        tool=_TOOL,
        reason=reason,
        data={"action": "schedule_resume", "schedule_id": schedule_id},
    )

"""
Functional interface for reasoning tools.

This module provides standalone functions that wrap ReasoningSession methods
for use with LLM agent frameworks that expect function tools.

Each agent has ONE active reasoning session at a time, automatically managed
by the framework. This eliminates the need for agents to track session_id
parameters, solving the memory management problem inherent in LLM agents.
"""

import uuid
from typing import Any

from loguru import logger
from pydantic import BaseModel, Field

from aria.tools import Reason, err, ok, utc_timestamp
from aria.tools.decorators import log_tool_call
from aria.tools.identity import effective_agent_id

from . import registry
from .session import ReasoningSession

_DEFAULT_AGENT_ID = "aria"


# ---------------------------------------------------------------------------
# Explicit schema exposed to the LLM (mirrors ShellToolSchema pattern).
# ---------------------------------------------------------------------------


class ReasoningSchema(BaseModel):
    """Minimal schema exposed to the LLM for the reasoning tool.

    Advanced parameters (cognitive_mode, reasoning_type, evidence,
    confidence, on_step) are accepted by the function but hidden from
    the LLM to keep the tool description compact and approachable.
    """

    reason: str = Field(
        description=(
            "Required. Brief explanation of why you are calling this tool "
            "(e.g. 'Analyze tradeoffs between approach A and B')."
        )
    )
    action: str = Field(
        description=(
            "Action: 'start' (begin session), 'step' (add analysis — "
            "provide in 'content'), 'end' (close session). Also available: "
            "'summary', 'evaluate', 'reflect'."
        )
    )
    content: str | None = Field(
        default=None,
        description=(
            "Analysis text. Required for 'step' and 'reflect' actions. "
            "Include your reasoning, evidence, and tradeoffs here."
        ),
    )


def _ok(
    *,
    tool: str,
    reason: str,
    agent_id: str,
    session_id: str | None,
    data: dict[str, Any],
) -> str:
    """Build the module's success envelope via the shared ``ok`` helper."""
    return ok(
        tool=tool,
        reason=reason,
        data=data,
        agent_id=agent_id,
        session_id=session_id,
    )


def _err(
    *,
    tool: str,
    reason: str,
    agent_id: str,
    session_id: str | None,
    code: str,
    message: str,
    how_to_fix: str | None = None,
    recoverable: bool = False,
) -> str:
    """Build the module's error envelope via the shared ``err`` helper."""
    return err(
        tool=tool,
        reason=reason,
        code=code,
        message=message,
        how_to_fix=how_to_fix,
        recoverable=recoverable,
        agent_id=agent_id,
        session_id=session_id,
    )


def _get_session(session_id: str, agent_id: str) -> ReasoningSession:
    """Get session from cache or load from database.

    Args:
        session_id: Session identifier
        agent_id: Agent identifier for multi-agent isolation

    Returns:
        ReasoningSession instance for the given ID

    Raises:
        ValueError: If the session does not exist
    """
    return registry.get_session(session_id, agent_id)


@log_tool_call
def reasoning(
    reason: Reason,
    action: str,
    content: str | None = None,
    cognitive_mode: str | None = None,
    reasoning_type: str | None = None,
    evidence: list[str] | None = None,
    confidence: float | None = None,
    on_step: int | None = None,
    agent_id: str | None = None,
) -> str:
    """Structured reasoning: start → step → reflect → evaluate → end.

    Use when a decision has >2 viable approaches with tradeoffs, when
    diagnosing a non-obvious failure, or when synthesizing multiple
    sources. Skip for straightforward tasks — your internal reasoning
    suffices.

    Actions: start, step, reflect, evaluate, summary, end.

    Returns:
        JSON string with action result and session status.
    """
    if action is None:
        return _err(
            tool="reasoning",
            reason=reason,
            agent_id=effective_agent_id(_DEFAULT_AGENT_ID),
            session_id=None,
            code="MISSING_ACTION",
            message="The 'action' parameter is required.",
            how_to_fix=(
                "Provide the 'action' parameter: "
                "start, step, reflect, evaluate, summary, end"
            ),
            recoverable=True,
        )

    action = action.lower().strip()
    agent_id = effective_agent_id(_DEFAULT_AGENT_ID) if agent_id is None else agent_id

    try:
        if action == "start":
            result = _action_start(reason, agent_id)
        elif action == "step":
            result = _action_step(
                reason,
                agent_id,
                content,
                cognitive_mode,
                reasoning_type,
                evidence,
                confidence,
            )
        elif action == "reflect":
            result = _action_reflect(reason, agent_id, content, on_step)
        elif action == "evaluate":
            result = _action_evaluate(reason, agent_id)
        elif action == "summary":
            result = _action_summary(reason, agent_id)
        elif action == "end":
            result = _action_end(reason, agent_id)
        else:
            result = _err(
                tool="reasoning",
                reason=reason,
                agent_id=agent_id,
                session_id=None,
                code="INVALID_ACTION",
                message=(
                    f"Unknown action '{action}'. Valid actions: "
                    "start, step, reflect, evaluate, summary, end"
                ),
                how_to_fix=(
                    "Use one of the valid actions: "
                    "start, step, reflect, evaluate, summary, end"
                ),
                recoverable=True,
            )
    except Exception as exc:
        # Expected persistence failures (locked/corrupt store) never raise
        # out of the tool; the agent gets a structured, retryable error.
        logger.exception(f"reasoning action '{action}' failed")
        result = _err(
            tool="reasoning",
            reason=reason,
            agent_id=agent_id,
            session_id=None,
            code="INTERNAL_ERROR",
            message=str(exc),
            how_to_fix="Retry the action; the reasoning store may be temporarily unavailable.",
            recoverable=True,
        )

    return result


def _action_start(reason: str, agent_id: str) -> str:
    """Start a new reasoning session."""
    session_id = f"{agent_id}_session_{uuid.uuid4().hex[:12]}"

    # Create the new session first so a creation failure never loses the
    # active one; then retire every other active session for this agent in
    # one statement so concurrent `start` calls converge on one survivor.
    session = ReasoningSession(session_id=session_id, agent_id=agent_id)
    session.set_database(registry.get_db())
    session.persist_metadata()

    retired = registry.get_db().delete_other_sessions(agent_id, session_id)
    if retired:
        logger.info(
            f"Replaced {retired} active session(s) with {session_id} "
            f"for agent '{agent_id}'"
        )

    logger.success(f"Started reasoning session for agent '{agent_id}'")
    now = utc_timestamp()
    session.persist_tool_event(
        tool_name="reasoning",
        reason=reason,
        timestamp=now,
        payload={"action": "start"},
    )
    return _ok(
        tool="reasoning",
        reason=reason,
        agent_id=agent_id,
        session_id=session_id,
        data={
            "message": "Reasoning session started successfully",
            "action": "start",
        },
    )


def _action_step(
    reason: str,
    agent_id: str,
    content: str | None,
    cognitive_mode: str | None,
    reasoning_type: str | None,
    evidence: list[str] | None,
    confidence: float | None,
) -> str:
    """Add a reasoning step."""
    if content is None:
        return _err(
            tool="reasoning",
            reason=reason,
            agent_id=agent_id,
            session_id=None,
            code="MISSING_CONTENT",
            message="The 'content' parameter is required for 'step' action.",
            how_to_fix="Provide the 'content' parameter with your reasoning.",
            recoverable=True,
        )

    session_id = registry.get_active_session_id(agent_id)
    if session_id is None:
        return _err(
            tool="reasoning",
            reason=reason,
            agent_id=agent_id,
            session_id=None,
            code="NO_ACTIVE_SESSION",
            message=f"No active reasoning session for agent '{agent_id}'.",
            how_to_fix="Call reasoning with action='start' first.",
            recoverable=True,
        )

    try:
        session = _get_session(session_id, agent_id)
        step = session.add_step(
            reason=reason,
            content=content,
            cognitive_mode=cognitive_mode or "analysis",
            reasoning_type=reasoning_type or "deductive",
            evidence=evidence,
            confidence=confidence if confidence is not None else 0.65,
        )
        return _ok(
            tool="reasoning",
            reason=reason,
            agent_id=agent_id,
            session_id=session_id,
            data={**step, "action": "step"},
        )
    except ValueError as exc:
        logger.warning(f"reasoning step rejected input: {exc}")
        return _err(
            tool="reasoning",
            reason=reason,
            agent_id=agent_id,
            session_id=session_id,
            code="INVALID_INPUT",
            message=str(exc),
            how_to_fix="Check the confidence/evidence values and retry.",
        )
    except Exception as exc:
        logger.exception("reasoning step failed")
        return _err(
            tool="reasoning",
            reason=reason,
            agent_id=agent_id,
            session_id=session_id,
            code="INTERNAL_ERROR",
            message=str(exc),
        )


def _action_reflect(
    reason: str,
    agent_id: str,
    content: str | None,
    on_step: int | None,
) -> str:
    """Add a reflection."""
    if content is None:
        return _err(
            tool="reasoning",
            reason=reason,
            agent_id=agent_id,
            session_id=None,
            code="MISSING_CONTENT",
            message=("The 'content' parameter is required for 'reflect' action."),
            how_to_fix="Provide the 'content' parameter with your reflection.",
            recoverable=True,
        )

    session_id = registry.get_active_session_id(agent_id)
    if session_id is None:
        return _err(
            tool="reasoning",
            reason=reason,
            agent_id=agent_id,
            session_id=None,
            code="NO_ACTIVE_SESSION",
            message=f"No active reasoning session for agent '{agent_id}'.",
            how_to_fix="Call reasoning with action='start' first.",
            recoverable=True,
        )

    try:
        session = _get_session(session_id, agent_id)
        refl = session.add_reflection(
            reason=reason,
            reflection=content,
            on_step=on_step,
        )
        return _ok(
            tool="reasoning",
            reason=reason,
            agent_id=agent_id,
            session_id=session_id,
            data={**refl, "action": "reflect"},
        )
    except ValueError as exc:
        logger.warning(f"reasoning reflect rejected input: {exc}")
        return _err(
            tool="reasoning",
            reason=reason,
            agent_id=agent_id,
            session_id=session_id,
            code="INVALID_INPUT",
            message=str(exc),
            how_to_fix="Pass on_step as a valid previous step number, or omit it.",
        )
    except Exception as exc:
        logger.exception("reasoning reflect failed")
        return _err(
            tool="reasoning",
            reason=reason,
            agent_id=agent_id,
            session_id=session_id,
            code="INTERNAL_ERROR",
            message=str(exc),
        )


def _action_evaluate(reason: str, agent_id: str) -> str:
    """Evaluate reasoning quality."""
    session_id = registry.get_active_session_id(agent_id)
    if session_id is None:
        return _err(
            tool="reasoning",
            reason=reason,
            agent_id=agent_id,
            session_id=None,
            code="NO_ACTIVE_SESSION",
            message=f"No active reasoning session for agent '{agent_id}'.",
            how_to_fix="Call reasoning with action='start' first.",
        )

    try:
        session = _get_session(session_id, agent_id)
        evaluation = session.evaluate(reason=reason)
        return _ok(
            tool="reasoning",
            reason=reason,
            agent_id=agent_id,
            session_id=session_id,
            data={**evaluation, "action": "evaluate"},
        )
    except Exception as exc:
        logger.exception("reasoning evaluate failed")
        return _err(
            tool="reasoning",
            reason=reason,
            agent_id=agent_id,
            session_id=session_id,
            code="INTERNAL_ERROR",
            message=str(exc),
        )


def _action_summary(reason: str, agent_id: str) -> str:
    """Get session summary."""
    session_id = registry.get_active_session_id(agent_id)
    if session_id is None:
        return _err(
            tool="reasoning",
            reason=reason,
            agent_id=agent_id,
            session_id=None,
            code="NO_ACTIVE_SESSION",
            message=f"No active reasoning session for agent '{agent_id}'.",
            how_to_fix="Call reasoning with action='start' first.",
        )

    try:
        session = _get_session(session_id, agent_id)
        summary = session.summary(reason=reason)
        return _ok(
            tool="reasoning",
            reason=reason,
            agent_id=agent_id,
            session_id=session_id,
            data={**summary, "action": "summary"},
        )
    except Exception as exc:
        logger.exception("reasoning summary failed")
        return _err(
            tool="reasoning",
            reason=reason,
            agent_id=agent_id,
            session_id=session_id,
            code="INTERNAL_ERROR",
            message=str(exc),
        )


def _action_end(reason: str, agent_id: str) -> str:
    """End the reasoning session."""
    session_id = registry.get_active_session_id(agent_id)
    if session_id is None:
        return _err(
            tool="reasoning",
            reason=reason,
            agent_id=agent_id,
            session_id=None,
            code="NO_ACTIVE_SESSION",
            message=f"No active reasoning session for agent '{agent_id}'.",
        )

    now = utc_timestamp()
    try:
        # If we can still resolve the session, emit an audit event.
        session = registry.get_session(session_id, agent_id)
        session.persist_tool_event(
            tool_name="reasoning",
            reason=reason,
            timestamp=now,
            payload={"action": "end"},
        )
    except Exception:
        # Ending should still succeed even if session can't be loaded.
        logger.debug(f"Could not persist reasoning end tool event for {session_id}")

    # Mark inactive in persistence store
    registry.get_db().delete_session(session_id, agent_id)

    logger.info(f"Ended reasoning session for agent '{agent_id}'")
    return _ok(
        tool="reasoning",
        reason=reason,
        agent_id=agent_id,
        session_id=session_id,
        data={
            "message": "Reasoning session ended successfully",
            "action": "end",
        },
    )


__all__ = [
    "reasoning",
]

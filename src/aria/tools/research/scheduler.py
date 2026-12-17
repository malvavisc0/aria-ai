"""Scheduled research briefs.

Schedules live in the shared tools SQLite database. The API server owns the
background loop; ``ax research schedule_*`` manages entries from any
frontend. A failed run still advances its next-run time to avoid retry
storms, and records the error on the row.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from loguru import logger
from sqlalchemy import Boolean, DateTime, Integer, String, Text, func, select, update
from sqlalchemy.orm import Mapped, mapped_column

from aria.config.api import Research
from aria.tools.database import get_tools_database
from aria.tools.models import Base

_MIN_INTERVAL_MINUTES = 15
_MAX_INTERVAL_MINUTES = 60 * 24 * 30
_LOOP_SECONDS = 60.0


def _utcnow() -> datetime:
    """Naive UTC, matching what SQLite returns for DateTime columns."""
    return datetime.now(UTC).replace(tzinfo=None)


class ResearchScheduleModel(Base):
    """One recurring research question."""

    __tablename__ = "research_schedules"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    interval_minutes: Mapped[int] = mapped_column(Integer, nullable=False, default=1440)
    next_run_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)
    last_run_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    last_report_path: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=_utcnow
    )


def _session():
    get_tools_database().create_tables()
    return get_tools_database().get_session()


def _clamp_interval(minutes: int) -> int:
    return max(_MIN_INTERVAL_MINUTES, min(int(minutes), _MAX_INTERVAL_MINUTES))


def _entry(row: ResearchScheduleModel) -> dict[str, Any]:
    return {
        "id": row.id,
        "user_id": row.user_id,
        "name": row.name,
        "question": row.question,
        "interval_minutes": row.interval_minutes,
        "next_run_at": row.next_run_at.isoformat() + "Z",
        "last_run_at": (row.last_run_at.isoformat() + "Z" if row.last_run_at else None),
        "last_report_path": row.last_report_path,
        "last_error": row.last_error,
        "enabled": row.enabled,
    }


def add_schedule(
    user_id: str,
    name: str,
    question: str,
    interval_minutes: int = Research.schedule_interval_minutes,
) -> dict[str, Any]:
    """Create a recurring research schedule and return it."""
    interval = _clamp_interval(interval_minutes)
    now = _utcnow()
    with _session() as session:
        count = session.execute(
            select(func.count())
            .select_from(ResearchScheduleModel)
            .where(ResearchScheduleModel.user_id == user_id)
        ).scalar_one()
        if count >= Research.max_schedules:
            raise ValueError(
                f"Schedule limit reached ({Research.max_schedules} per user)."
            )
    row = ResearchScheduleModel(
        id=uuid.uuid4().hex,
        user_id=user_id,
        name=name.strip()[:200] or question.strip()[:60],
        question=question.strip(),
        interval_minutes=interval,
        next_run_at=now + timedelta(minutes=interval),
        enabled=True,
        created_at=now,
    )
    with _session() as session:
        session.add(row)
        session.commit()
    return _entry(row)


def list_schedules(user_id: str | None = None) -> list[dict[str, Any]]:
    """List schedules by next-run time (soonest first), optionally scoped to one user."""
    with _session() as session:
        stmt = select(ResearchScheduleModel)
        if user_id is not None:
            stmt = stmt.where(ResearchScheduleModel.user_id == user_id)
        stmt = stmt.order_by(ResearchScheduleModel.next_run_at.asc())
        rows = session.execute(stmt).scalars().all()
    return [_entry(row) for row in rows]


def remove_schedule(schedule_id: str, user_id: str | None = None) -> bool:
    """Delete a schedule by id, optionally scoped to its owner."""
    with _session() as session:
        stmt = select(ResearchScheduleModel).where(
            ResearchScheduleModel.id == schedule_id
        )
        if user_id is not None:
            stmt = stmt.where(ResearchScheduleModel.user_id == user_id)
        row = session.execute(stmt).scalar_one_or_none()
        if row is None:
            return False
        session.delete(row)
        session.commit()
    return True


def set_enabled(schedule_id: str, enabled: bool, user_id: str | None = None) -> bool:
    """Pause or resume a schedule."""
    with _session() as session:
        stmt = select(ResearchScheduleModel).where(
            ResearchScheduleModel.id == schedule_id
        )
        if user_id is not None:
            stmt = stmt.where(ResearchScheduleModel.user_id == user_id)
        row = session.execute(stmt).scalar_one_or_none()
        if row is None:
            return False
        row.enabled = enabled
        if enabled:
            row.next_run_at = _utcnow() + timedelta(minutes=row.interval_minutes)
        session.commit()
    return True


def _claim_due_schedules(now: datetime | None = None) -> list[dict[str, Any]]:
    """Atomically claim up to three due schedules.

    Advancing ``next_run_at`` inside the claim is what prevents the API
    server and a second frontend process from running the same schedule
    concurrently: the conditional UPDATE succeeds for exactly one claimant.
    """
    current = now or _utcnow()
    claimed: list[dict[str, Any]] = []
    with _session() as session:
        stmt = (
            select(ResearchScheduleModel)
            .where(
                ResearchScheduleModel.enabled.is_(True),
                ResearchScheduleModel.next_run_at <= current,
            )
            .order_by(ResearchScheduleModel.next_run_at.asc())
            .limit(3)
        )
        rows = session.execute(stmt).scalars().all()
        for row in rows:
            result = session.execute(
                update(ResearchScheduleModel)
                .where(
                    ResearchScheduleModel.id == row.id,
                    ResearchScheduleModel.next_run_at <= current,
                )
                .values(next_run_at=current + timedelta(minutes=row.interval_minutes))
            )
            if getattr(result, "rowcount", 0) == 1:
                claimed.append(_entry(row))
        session.commit()
    return claimed


def due_schedules(now: datetime | None = None) -> list[dict[str, Any]]:
    """Return enabled schedules whose next-run time has passed (read-only)."""
    current = now or _utcnow()
    with _session() as session:
        stmt = (
            select(ResearchScheduleModel)
            .where(
                ResearchScheduleModel.enabled.is_(True),
                ResearchScheduleModel.next_run_at <= current,
            )
            .order_by(ResearchScheduleModel.next_run_at.asc())
            .limit(3)
        )
        rows = session.execute(stmt).scalars().all()
    return [_entry(row) for row in rows]


def mark_run(
    schedule_id: str,
    *,
    report_path: str | None,
    error: str | None = None,
) -> None:
    """Record a completed attempt (last run time, report, and error)."""
    now = _utcnow()
    with _session() as session:
        row = session.get(ResearchScheduleModel, schedule_id)
        if row is None:
            return
        row.last_run_at = now
        if report_path is not None:
            row.last_report_path = report_path
        row.last_error = error
        session.commit()


async def run_due_schedules() -> int:
    """Execute every due schedule once; return how many ran."""
    # Lazy: the research pipeline is heavy and only due runs need it.
    from aria.tools.research.pipeline import run_research

    due = await asyncio.to_thread(_claim_due_schedules)
    for item in due:
        try:
            result = await asyncio.wait_for(
                run_research(
                    item["question"],
                    max_sources=Research.max_sources,
                    depth=Research.depth,
                    owner=item["user_id"],
                ),
                timeout=Research.timeout,
            )
            await asyncio.to_thread(
                mark_run, item["id"], report_path=str(result.report_path)
            )
            logger.info(
                f"Scheduled research '{item['name']}' wrote {result.report_path}"
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.opt(exception=True).warning(
                f"Scheduled research '{item['name']}' failed"
            )
            await asyncio.to_thread(
                mark_run, item["id"], report_path=None, error=str(exc)
            )
    return len(due)


async def schedule_loop() -> None:
    """Check due schedules every minute until cancelled."""
    logger.info("Research scheduler started")
    while True:
        await asyncio.sleep(_LOOP_SECONDS)
        try:
            await run_due_schedules()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(f"Research scheduler loop failed: {exc}")

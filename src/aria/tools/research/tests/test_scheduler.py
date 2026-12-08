"""Tests for scheduled research persistence and due selection."""

from __future__ import annotations

from datetime import timedelta

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from aria.tools.models import Base
from aria.tools.research import scheduler as sched


@pytest.fixture()
def schedule_db(monkeypatch, tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'schedules.db'}")
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    monkeypatch.setattr(sched, "_session", lambda: session_factory())
    return engine


def test_clamp_interval():
    assert sched._clamp_interval(1) == 15
    assert sched._clamp_interval(60) == 60
    assert sched._clamp_interval(99999999) == 60 * 24 * 30


def test_add_list_due_remove(schedule_db, monkeypatch):
    now = sched._utcnow()
    monkeypatch.setattr(sched, "_utcnow", lambda: now)

    added = sched.add_schedule("alice", "Daily AI", "What changed in AI?", 60)
    assert added["user_id"] == "alice"
    assert added["enabled"] is True
    assert added["interval_minutes"] == 60
    assert added["next_run_at"].endswith("Z")

    listed = sched.list_schedules("alice")
    assert len(listed) == 1
    assert listed[0]["id"] == added["id"]
    assert sched.list_schedules("bob") == []

    assert sched.due_schedules(now) == []
    later = now + timedelta(hours=2)
    due = sched.due_schedules(later)
    assert len(due) == 1
    assert due[0]["id"] == added["id"]

    claimed = sched._claim_due_schedules(later)
    assert len(claimed) == 1
    assert sched._claim_due_schedules(later) == []

    monkeypatch.setattr(sched, "_utcnow", lambda: later)
    sched.mark_run(added["id"], report_path="/tmp/report.md")
    updated = sched.list_schedules("alice")[0]
    assert updated["last_report_path"] == "/tmp/report.md"
    assert updated["next_run_at"] == (later + timedelta(hours=1)).isoformat() + "Z"

    assert sched.remove_schedule(added["id"], "bob") is False
    assert sched.remove_schedule(added["id"], "alice") is True
    assert sched.list_schedules("alice") == []


def test_pause_resume_advances_next_run(schedule_db, monkeypatch):
    now = sched._utcnow()
    monkeypatch.setattr(sched, "_utcnow", lambda: now)
    added = sched.add_schedule("alice", "Weekly", "What is new?", 1440)

    assert sched.set_enabled(added["id"], False, "alice") is True
    assert sched.list_schedules("alice")[0]["enabled"] is False
    assert sched.due_schedules(now + timedelta(days=30)) == []

    later = now + timedelta(days=1)
    monkeypatch.setattr(sched, "_utcnow", lambda: later)
    assert sched.set_enabled(added["id"], True, "alice") is True
    resumed = sched.list_schedules("alice")[0]
    assert resumed["enabled"] is True
    assert resumed["next_run_at"] > later.isoformat()


@pytest.mark.asyncio
async def test_run_due_schedules_marks_success_and_failure(monkeypatch):
    from types import SimpleNamespace

    calls = []
    marked = []

    async def fake_run(question, **kwargs):
        calls.append((question, kwargs.get("owner")))
        if "fail" in question:
            raise RuntimeError("boom")
        return SimpleNamespace(report_path="/tmp/ok.md")

    monkeypatch.setattr(
        sched,
        "_claim_due_schedules",
        lambda: [
            {
                "id": "1",
                "user_id": "alice",
                "name": "ok",
                "question": "ok question",
            },
            {
                "id": "2",
                "user_id": "alice",
                "name": "fail",
                "question": "fail question",
            },
        ],
    )
    monkeypatch.setattr(
        sched,
        "mark_run",
        lambda sid, report_path=None, error=None: marked.append(
            (sid, report_path, error)
        ),
    )
    monkeypatch.setattr("aria.tools.research.pipeline.run_research", fake_run)

    count = await sched.run_due_schedules()
    assert count == 2
    assert calls == [("ok question", "alice"), ("fail question", "alice")]
    assert marked[0] == ("1", "/tmp/ok.md", None)
    assert marked[1][0] == "2"
    assert marked[1][1] is None
    assert "boom" in marked[1][2]


def test_schedule_cap(schedule_db, monkeypatch):
    monkeypatch.setattr(sched.Research, "max_schedules", 1)
    sched.add_schedule("alice", "one", "question one", 60)
    with pytest.raises(ValueError):
        sched.add_schedule("alice", "two", "question two", 60)

"""The capability snapshot reflects known state, not advertised features."""

from __future__ import annotations

from pathlib import Path

import pytest

from aria.config.folders import Bin, Data
from aria.config.pdf import Pdf
from aria.config.services import KnowledgeHub, Lightpanda, Vllm, Voice
from aria.core import capabilities
from aria.core.capabilities import Status, snapshot_capabilities
from aria.core.engine import ConversationEngine
from aria.core.mcp import McpServerConfig, save_servers
from aria.core.state import _state
from aria.llm import get_agent_workflow, get_chat_llm
from aria.tools.ax.dispatcher import registered_families


@pytest.fixture
def runtime(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setattr(Data, "path", tmp_path)
    monkeypatch.setattr(Bin, "path", tmp_path)
    monkeypatch.setattr(Vllm, "remote", False)
    monkeypatch.setattr(Vllm, "vision_enabled", False)
    monkeypatch.setattr(KnowledgeHub, "enabled", False)
    monkeypatch.setattr(Voice, "enabled", False)
    monkeypatch.setattr(Pdf, "backend", "auto")
    monkeypatch.setattr(capabilities, "get_browser_manager", lambda: None)
    monkeypatch.setattr(capabilities, "get_whisper_manager", lambda: None)
    monkeypatch.setattr(capabilities.shutil, "which", lambda _command: None)
    monkeypatch.setattr(Lightpanda, "is_available", lambda: False)
    monkeypatch.setattr(_state, "llm", None)
    monkeypatch.setattr(_state, "agents_workflow", None)
    monkeypatch.setattr(_state, "embeddings", None)
    monkeypatch.setattr(_state, "vector_db", None)
    return tmp_path


async def test_snapshot_reads_actual_tool_set_and_dependency_states(
    runtime: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm = get_chat_llm("http://127.0.0.1:1")
    monkeypatch.setattr(llm, "model", "qwen-test")
    monkeypatch.setattr(_state, "agents_workflow", get_agent_workflow(llm))
    monkeypatch.setattr(_state, "llm", llm)
    monkeypatch.setattr(Vllm, "remote", True)
    monkeypatch.setattr(Vllm, "vision_enabled", True)
    monkeypatch.setattr(KnowledgeHub, "enabled", True)
    monkeypatch.setattr(
        capabilities.shutil,
        "which",
        lambda command: command if command == "webserp" else None,
    )
    monkeypatch.setattr(capabilities, "find_spec", lambda _name: object())
    monkeypatch.setattr(Lightpanda, "is_available", lambda: True)
    save_servers(
        [
            McpServerConfig(
                "Papers [remote]",
                "stdio",
                command="do-not-run",
                env={"TOKEN": "secret-value"},
            )
        ],
        runtime / "mcp.json",
    )

    groups = await snapshot_capabilities(ConversationEngine())
    rows = {row.name: row for group in groups.values() for row in group}

    assert rows["Chat model"].status is Status.LOADED
    assert rows["Chat model"].detail == "Remote / qwen-test"
    assert rows["Vision"].status is Status.ENABLED
    assert "hasn't been checked" in rows["Vision"].detail
    assert rows["Knowledge hub"].status is Status.UNAVAILABLE
    assert rows["Web search"].status is Status.AVAILABLE
    assert rows["Browser"].status is Status.UNAVAILABLE
    assert "isn't running" in rows["Browser"].detail
    assert rows["PDF conversion"].status is Status.AVAILABLE
    assert "MarkItDown" in rows["PDF conversion"].detail
    assert rows["Image OCR"].status is Status.UNAVAILABLE
    assert rows["Audio transcription"].status is Status.DISABLED
    assert {"ax", "read_file"} <= set(rows["Direct tools"].detail.split(", "))
    assert rows["Tool families"].status is Status.REGISTERED
    assert rows["Tool families"].detail == ", ".join(registered_families())
    assert rows["Papers [remote]"].status is Status.NOT_CHECKED
    assert "secret-value" not in repr(groups) and "do-not-run" not in repr(groups)
    assert "worker" not in rows["Tool families"].detail
    assert "Background jobs" not in groups  # Listed only once a job exists.


async def test_snapshot_lists_background_jobs_running_first(
    runtime: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aria.core.jobs import Job

    jobs = [
        Job("crawl-arxiv", "python crawl.py", True, None, "/logs/crawl-arxiv.log"),
        Job("convert-batch", "docling convert", False, None, ""),
    ]
    monkeypatch.setattr(capabilities, "list_jobs", lambda: jobs)
    groups = await snapshot_capabilities(ConversationEngine())
    running, exited = groups["Background jobs"]
    assert (running.name, running.status) == ("crawl-arxiv", Status.RUNNING)
    assert "/logs/crawl-arxiv.log" in running.detail
    assert (exited.status, exited.detail) == (Status.EXITED, "docling convert")


async def test_snapshot_reports_missing_workflow_and_unreadable_mcp_config(
    runtime: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (runtime / "mcp.json").write_text(
        '{"servers": [{"name": "bad", "env": "invalid"}]}', encoding="utf-8"
    )

    def unexpected_check(_name: str) -> None:
        pytest.fail("Checked tool dependencies without a loaded dispatcher")

    monkeypatch.setattr(capabilities.shutil, "which", unexpected_check)
    engine = ConversationEngine()
    groups = await snapshot_capabilities(engine)
    assert all(row.status is Status.UNAVAILABLE for row in groups["Research and files"])
    assert groups["Runtime"][0].status is Status.UNAVAILABLE
    assert groups["Runtime"][1].status is Status.DISABLED
    assert groups["Agent tools"][0].status is Status.UNAVAILABLE
    assert groups["MCP integrations"][0].status is Status.UNAVAILABLE
    assert await engine._mcp() is None
    (runtime / "mcp.json").unlink()
    assert await engine.mcp_status() is None  # Preserve this session's startup result.

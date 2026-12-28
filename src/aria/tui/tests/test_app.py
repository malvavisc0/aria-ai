"""Behavior tests for the Aria notebook."""

from __future__ import annotations

import asyncio
import io
import sys
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Literal

import pytest
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool
from textual.color import Color
from textual.command import CommandPalette
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.theme import Theme
from textual.widgets import (
    Button,
    Input,
    Label,
    ListView,
    Markdown,
    OptionList,
    Static,
)

from aria import __version__
from aria.core.capabilities import Capability, Status
from aria.core.engine import ConversationEngine
from aria.core.events import (
    AnswerDelta,
    Artifact,
    ArtifactCreated,
    ThinkingDelta,
    ThreadRenamed,
    ToolCallFinished,
    ToolCallStarted,
    TurnEvent,
    TurnFailed,
    TurnFinished,
    TurnRequest,
)
from aria.core.jobs import Job
from aria.core.render import sources_footer
from aria.core.state import get_state
from aria.core.store.store import (
    ConversationRecord,
    ConversationStore,
    UserRecord,
)
from aria.llm.health import EndpointStatus
from aria.tui.app import (
    ActivityPulse,
    AriaTUI,
    PromptArea,
    RetryButton,
    _ensure_utf8_rendering,
)
from aria.tui.capabilities import CapabilitiesScreen
from aria.tui.overlays import HelpScreen, ThemePicker
from aria.tui.theme import (
    DEFAULT_THEME,
    THEME_CHOICES,
    THEMES,
)
from aria.tui.transcript import EvidenceScreen, NotebookTable, TurnAnswer


@pytest.fixture(autouse=True)
def _knowledge_hub_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """Most TUI tests exercise flows with the knowledge hub enabled."""
    from aria.config.api import KnowledgeHub

    monkeypatch.setattr(KnowledgeHub, "enabled", True)


def _fixtures() -> tuple[
    ConversationStore, UserRecord, ConversationRecord, ConversationEngine
]:
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    store = ConversationStore(engine=engine)
    store.initialize()
    user = store.create_user("local")
    conversation = store.create_conversation(user.id, title="Test")
    return store, user, conversation, ConversationEngine(store)


async def test_tui_mounts_core_widgets() -> None:
    store, user, conversation, engine = _fixtures()
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        prompt = app.query_one("#prompt", PromptArea)
        assert prompt.has_focus
        assert not app.query_one("#session-jobs-section").display
        assert not str(
            app.query_one("#status", Static).content
        )  # Idle: the row is reserved.
        assert "@path" in str(prompt.placeholder)
        assert "^J Evidence" not in str(app.query_one("#hints", Static).content)
        assert not app.query_one("#sidebar").display
        mark = app.query_one("#brand-mark", Label)
        version = app.query_one("#app-version", Label)
        assert not mark.display and not version.display
        reading = app.query_one("#reading").region
        assert reading.width == 74
        hints = app.query_one("#hints", Static)
        assert app.size.height - hints.region.bottom == 1  # one blank row below

        await pilot.press("ctrl+b")
        assert app.query_one("#sidebar").display
        assert app.query_one(ListView).has_focus
        assert app.query_one("#reading").region == reading
        await pilot.press("escape")
        assert not app.query_one("#sidebar").display
        assert prompt.has_focus

        await pilot.resize_terminal(212, 49)
        sidebar = app.query_one("#sidebar")
        assert sidebar.display
        wordmark = app.query_one("#wordmark", Label)
        assert mark.display and mark.region.size == (3, 1)
        assert mark.region.right + 1 == wordmark.region.x
        assert mark.region.y == wordmark.region.y == version.region.y
        assert version.display and str(version.content) == f"v{__version__}"
        assert version.region.right < app.query_one("#thread-title").region.x
        reading = app.query_one("#reading").region
        assert reading.x == 3
        assert sidebar.region.x - reading.right == 3
        chat = app.query_one("#chat").region
        composer = app.query_one("#composer").region
        assert chat.x == composer.x and chat.width == composer.width
        assert (
            app.query_one("#transcript").region.y
            == app.query_one("#masthead").region.bottom
        )
        assert app.query_one("#welcome-title").region.y == chat.y + 1

        await pilot.click("#starter-0")
        assert prompt.value == "Research this and cite the key claims: "
        assert prompt.cursor_position == len(prompt.value)
        assert not list(app.query(TurnAnswer))

        await pilot.press("ctrl+k")
        assert isinstance(app.screen, CommandPalette)


@pytest.mark.parametrize("size", [(52, 20), (80, 24), (160, 45)])
async def test_capabilities_opens_and_scrolls_without_losing_draft(
    size: tuple[int, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    store, user, conversation, engine = _fixtures()

    async def snapshot(
        expected_engine: ConversationEngine,
    ) -> dict[str, list[Capability]]:
        assert expected_engine is engine
        return {
            "Runtime": [
                Capability("Chat model", Status.LOADED, "Endpoint / qwen-test")
            ],
            "MCP integrations": [
                Capability(
                    f"Integration [{i}]",
                    Status.NOT_CHECKED,
                    "Connection is attempted on the first turn.",
                )
                for i in range(32)
            ],
        }

    monkeypatch.setattr("aria.tui.capabilities.snapshot_capabilities", snapshot)
    app = AriaTUI(engine, store, user, conversation, model="qwen-test")
    async with app.run_test(size=size) as pilot:
        prompt = app.query_one("#prompt", PromptArea)
        prompt.value = "A draft to keep"
        if size[0] < 100:
            assert await pilot.click("#model")
        else:
            await pilot.press("ctrl+k")
            assert isinstance(app.screen, CommandPalette)
            app.screen.query_one(Input).value = "Capabilities"
            await pilot.pause()
            await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert isinstance(app.screen, CapabilitiesScreen)
        caption = app.screen.query_one("#capabilities-caption", Label)
        assert str(caption.content).startswith(f"Aria v{__version__}")
        listing = app.screen.query_one(VerticalScroll)
        assert listing.has_focus and listing.max_scroll_y > 0
        assert "Integration [0]" in [
            str(label.content)
            for label in listing.query(Label).filter(".capability-name")
        ]
        assert listing.region.right <= size[0] and listing.region.bottom < size[1]
        heading = listing.query_one(".capability-heading")
        detail = listing.query_one(".capability-detail")
        if size[0] < 74:
            assert detail.region.y == heading.region.bottom
        else:
            assert detail.region.y == heading.region.y
        await pilot.press("end")
        await pilot.wait_for_animation()
        assert listing.is_vertical_scroll_end
        if size[0] < 100:
            await pilot.press("escape")
        else:
            assert await pilot.click("#close-capabilities")
        assert not isinstance(app.screen, CapabilitiesScreen)
        assert prompt.value == "A draft to keep"


async def test_drawer_switches_to_history_and_restores_evidence(tmp_path: Path) -> None:
    store, user, current, engine = _fixtures()
    target = store.create_conversation(user.id, title="Battery survey [pilot]")
    store.append_message(target.id, "user", "How are the pilots going?")
    url = "https://example.org/pilots"
    other_url = "https://example.org/roadmap"
    brief = f"A [pilot report]({url}) and <{other_url}>.\n\n`{url}` is a literal URL."
    message = store.append_message(
        target.id, "assistant", brief + sources_footer(["Pilot report", "Roadmap"])
    )
    store.add_tool_run(message.id, tool_id="search", name="search", label="Find pilots")
    store.add_artifact(message.id, kind="citation", name="Pilot report", url=url)
    store.add_artifact(message.id, kind="citation", name="Roadmap", url=other_url)
    brief_path = str(tmp_path / "brief.md")
    store.add_artifact(message.id, kind="text", name="brief.md", path=brief_path)
    app = AriaTUI(engine, store, user, current)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.press("ctrl+b", "up", "enter")
        assert app.conversation.id == target.id
        assert not app.query_one("#sidebar").display
        assert str(app.query_one("#thread-title", Label).content) == target.title
        answer = app.query_one(TurnAnswer)
        assert answer.answer.source == brief
        assert answer.activity.collapsed and answer.activity.title == "1 step"
        # The answer comes first; the disclosure sits below it.
        assert answer.activity.region.y >= answer.answer.region.bottom
        assert "2 sources · brief.md" in str(answer.query_one(Button).label)
        svg = app.export_screenshot(simplify=True)
        assert "pilot&#160;report&#160;[1]" in svg
        assert "[2]" in svg and "Sources:" not in svg
        assert url in svg  # Inline code was not turned into a numbered link.

        await pilot.press("ctrl+o")
        assert not answer.activity.collapsed
        await pilot.press("ctrl+o")
        assert answer.activity.collapsed
        assert "Find pilots" in str(answer.query_one(".activity-step", Static).content)
        await pilot.press("ctrl+j")
        assert answer.activity.collapsed
        assert isinstance(app.screen, EvidenceScreen)
        options = app.screen.query_one(OptionList)
        assert "example.org" in str(options.get_option("0").prompt)
        artifact = str(options.get_option("2").prompt)
        assert "brief.md" in artifact and "md" in artifact and "text" not in artifact
        await pilot.press("down", "down", "c")
        assert app.clipboard == brief_path
        await pilot.press("enter")
        assert "no longer available" in str(
            app.screen.query_one("#evidence-address", Static).content
        )
        await pilot.press("escape")
        assert app.query_one("#prompt", PromptArea).has_focus

        paragraph = answer.answer.query_one("MarkdownParagraph")
        citation = (25, 0)  # The [2] reference.
        normal = paragraph.get_style_at(*citation)
        assert await pilot.hover(paragraph, offset=citation)
        await pilot.pause()
        hovered = paragraph.get_style_at(*citation)
        assert hovered.underline and hovered.color != normal.color
        assert hovered.bgcolor == paragraph.get_style_at(0, 0).bgcolor
        await pilot.click(paragraph, offset=citation)
        assert isinstance(app.screen, EvidenceScreen)
        highlighted = app.screen.query_one(OptionList).highlighted_option
        assert highlighted is not None and highlighted.id == "1"


async def test_table_keeps_dates_intact_and_reflows_prose_on_resize() -> None:
    store, user, conversation, engine = _fixtures()
    milestone = (
        "Pilot qualification begins with results from full-sized cells and yield "
        "measurements from multiple production lots."
    )
    store.append_message(
        conversation.id,
        "assistant",
        f"| Date | Milestone |\n| --- | --- |\n| Nov 18 | {milestone} |\n\n"
        "| Site | Status |\n| --- | --- |\n| 東京支店 | Ready |",
    )
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        table, compact = app.query(NotebookTable)
        date, prose = table.query(".row1.cell")
        assert date.content_region.width == len("Nov 18")
        assert prose.region.height > 1
        assert table.max_scroll_x == 0
        assert "Nov&#160;18" in app.export_screenshot(simplify=True)
        assert compact.query_one(".row1.cell").content_region.width == 8
        compact_width = compact.query_one("MarkdownTableContent").region.width
        assert 0 < compact_width < compact.region.width

        await pilot.resize_terminal(210, 40)
        assert date.content_region.width == len("Nov 18")
        assert prose.region.height == 1
        assert compact.query_one("MarkdownTableContent").region.width == compact_width


async def test_streamed_table_reserves_space_for_longer_dates_as_rows_arrive() -> None:
    store, user, conversation, engine = _fixtures()
    store.append_message(conversation.id, "assistant", "A report in progress.")
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        markdown = app.query_one(Markdown)
        await markdown.update("")
        await markdown.append(
            "| Date | Milestone |\n| --- | --- |\n| May | Started |\n"
        )
        await pilot.pause()
        table = markdown.query_one(NotebookTable)
        assert table.query_one(".row1.cell").content_region.width == len("Date")

        await markdown.append("| Nov 18 | Finished |\n")
        await pilot.pause()
        assert markdown.query_one(NotebookTable) is table
        assert table.query_one(".row2.cell").content_region.width == len("Nov 18")
        assert "Nov&#160;18" in app.export_screenshot(simplify=True)


async def test_wide_tables_scroll_without_widening_the_transcript() -> None:
    store, user, conversation, engine = _fixtures()
    headers = [
        "Measurement",
        "Source",
        "Materials",
        "Process",
        "Yield",
        "Limitations",
    ] * 2
    table = "| " + " | ".join(headers) + " |\n"
    table += "| " + " | ".join("---" for _ in headers) + " |\n"
    table += "| " + " | ".join("Recorded result" for _ in headers) + " |\n"
    store.append_message(conversation.id, "assistant", table)
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        widget = app.query_one(NotebookTable)
        assert widget.max_scroll_x > 0
        assert app.query_one("#chat", VerticalScroll).max_scroll_x == 0
        widget.focus()
        await pilot.press("right")
        await pilot.wait_for_animation()
        assert widget.scroll_x > 0


async def test_live_and_saved_exchanges_share_one_timestamp_and_skip_empty_activity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, user, conversation, engine = _fixtures()
    store.append_message(conversation.id, "assistant", "A note on its own.")
    store.append_message(conversation.id, "user", "Hello")
    store.append_message(
        conversation.id, "assistant", "Hi!", metadata={"has_thinking": True}
    )
    thinking = asyncio.Event()
    finish = asyncio.Event()

    async def fake_turn(request: TurnRequest) -> AsyncGenerator[TurnEvent, None]:
        yield ThinkingDelta("Internal reasoning")
        thinking.set()
        await finish.wait()
        yield AnswerDelta("You're welcome.")
        yield TurnFinished(request.thread_id, "result", "You're welcome.")

    monkeypatch.setattr(engine, "run_turn", fake_turn)
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        note, saved = app.query(TurnAnswer)
        assert note.query_one(".timestamp")
        assert len(app.query(".timestamp")) == 2
        assert not saved.query(".timestamp")
        assert not saved.activity.display

        app.query_one("#prompt", PromptArea).value = "Thanks"
        await pilot.press("enter")
        await asyncio.wait_for(thinking.wait(), timeout=3)
        live = app.query(TurnAnswer).last()
        assert live.activity.display
        assert len(app.query(".timestamp")) == 3
        assert not live.query(".timestamp")
        task = app._turn_task
        assert task is not None
        finish.set()
        await asyncio.wait_for(task, timeout=3)
        await pilot.pause()

        assert not live.activity.display
        prompts = app.query(".user-message")
        assert live.region.y == prompts.last().region.bottom
        assert prompts.last().region.y > saved.region.bottom


async def test_turn_finishes_while_inspecting_an_earlier_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, user, conversation, engine = _fixtures()
    first = store.append_message(conversation.id, "assistant", "Earlier answer")
    store.add_artifact(first.id, kind="text", name="prior.md", path="/tmp/prior.md")
    streaming = asyncio.Event()
    finish = asyncio.Event()
    url = "https://example.com/report"

    async def fake_turn(request: TurnRequest) -> AsyncGenerator[TurnEvent, None]:
        yield ThinkingDelta("Internal thinking never shown verbatim")
        yield ToolCallStarted("report", "search", "Find the report", {})
        yield ToolCallFinished("report", "Done")
        yield AnswerDelta("Partial answer")
        streaming.set()
        await finish.wait()
        yield ArtifactCreated(Artifact("citation", "Reports", url=url))
        yield TurnFinished(
            request.thread_id,
            "result",
            f"Final [report]({url})." + sources_footer(["Reports"]),
        )
        yield ThreadRenamed(request.thread_id, "New title")

    monkeypatch.setattr(engine, "run_turn", fake_turn)
    app = AriaTUI(engine, store, user, conversation)
    async with app.run_test(size=(160, 45)) as pilot:
        prompt = app.query_one("#prompt", PromptArea)
        prompt.value = "Find the report"
        await pilot.click("#send")
        await asyncio.wait_for(streaming.wait(), timeout=3)
        answer = list(app.query(TurnAnswer))[-1]
        await answer.flush()
        assert answer.answer.source == "Partial answer"
        assert not answer.activity.collapsed
        assert answer.activity.title.startswith("Working")
        assert answer.activity.region.y >= answer.answer.region.bottom
        assert "Internal thinking" not in app.export_screenshot()
        await pilot.press("ctrl+j")
        assert isinstance(app.screen, EvidenceScreen)
        turn_task = app._turn_task
        assert turn_task is not None
        finish.set()
        await asyncio.wait_for(turn_task, timeout=3)
        assert isinstance(app.screen, EvidenceScreen)
        await pilot.press("escape")
        assert not answer.activity.collapsed and answer.activity.title.startswith(
            "1 step · "
        )
        assert answer.answer.source == f"Final [report]({url})."
        assert str(app.query_one("#thread-title", Label).content) == "New title"
        assert prompt.has_focus
        hints = str(app.query_one("#hints", Static).content)
        assert "^J Evidence" in hints and "^O Activity" in hints
        assert "^T Theme" in hints and "? Help" in hints
        assert "^C Cancel" not in hints
        assert "Send" in str(app.query_one("#send", Button).label)


async def test_cancel_keeps_partial_answer_and_draft(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, user, conversation, engine = _fixtures()
    streaming = asyncio.Event()

    async def fake_turn(_: TurnRequest) -> AsyncGenerator[TurnEvent, None]:
        yield AnswerDelta("Partial answer")
        streaming.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(engine, "run_turn", fake_turn)
    app = AriaTUI(engine, store, user, conversation)
    async with app.run_test() as pilot:
        prompt = app.query_one("#prompt", PromptArea)
        prompt.value = "Start"
        await pilot.press("enter")
        await asyncio.wait_for(streaming.wait(), timeout=3)
        prompt.value = "Follow-up draft"
        await pilot.press("enter")
        assert prompt.value == "Follow-up draft"
        turn_task = app._turn_task
        assert turn_task is not None
        await pilot.press("ctrl+c")
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(turn_task, timeout=3)
        assert app.query_one(Markdown).source == "Partial answer"
        assert "Turn cancelled" in str(app.query_one(".event", Static).content)
        assert prompt.value == "Follow-up draft"
        # The cancelled notice offers no retry button, and `r` must agree.
        assert app._last_failed is None
        assert app.check_action("retry_turn", ()) is False


async def test_submit_during_turn_steers_running_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aria.core.steering import (
        SteeringInbox,
        register_active_inbox,
        unregister_active_inbox,
    )

    store, user, conversation, engine = _fixtures()
    streaming = asyncio.Event()

    async def fake_turn(_: TurnRequest) -> AsyncGenerator[TurnEvent, None]:
        yield AnswerDelta("Partial answer")
        streaming.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(engine, "run_turn", fake_turn)
    inbox = SteeringInbox()
    register_active_inbox(conversation.id, inbox)
    try:
        app = AriaTUI(engine, store, user, conversation)
        async with app.run_test() as pilot:
            prompt = app.query_one("#prompt", PromptArea)
            prompt.value = "Start"
            await pilot.press("enter")
            await asyncio.wait_for(streaming.wait(), timeout=3)
            prompt.value = "Also check the logs"
            await pilot.press("enter")
            await pilot.pause()
            assert prompt.value == ""
            assert inbox.drain() == ["Also check the logs"]
    finally:
        unregister_active_inbox(conversation.id, inbox)


async def test_turn_failed_event_renders_error_notice_and_keeps_partial_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, user, conversation, engine = _fixtures()
    streaming = asyncio.Event()
    release = asyncio.Event()

    async def fake_turn(request: TurnRequest) -> AsyncGenerator[TurnEvent, None]:
        yield AnswerDelta("Partial answer")
        streaming.set()
        await release.wait()
        yield TurnFailed(request.thread_id, request.text, "model overloaded")

    monkeypatch.setattr(engine, "run_turn", fake_turn)
    app = AriaTUI(engine, store, user, conversation)
    async with app.run_test() as pilot:
        prompt = app.query_one("#prompt", PromptArea)
        prompt.value = "Summarize the pilot results"
        await pilot.press("enter")
        await asyncio.wait_for(streaming.wait(), timeout=3)
        turn_task = app._turn_task
        assert turn_task is not None
        release.set()
        await asyncio.wait_for(turn_task, timeout=3)
        await pilot.pause()

        notice = app.query_one(".event.error", Static)
        notice_text = str(notice.content)
        assert "Turn failed" in notice_text
        assert "model overloaded" in notice_text
        assert "Partial answer kept" in notice_text
        assert app.query_one(Markdown).source == "Partial answer"
        status = app.query_one("#status", Static)
        assert "Turn failed" in str(status.content)
        assert status.has_class("-error")
        pulse = app.query_one(ActivityPulse)
        assert not pulse.content and pulse.auto_refresh is None
        assert not app._turn_active


async def test_engine_exception_renders_error_notice_and_keeps_partial_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, user, conversation, engine = _fixtures()
    streaming = asyncio.Event()
    release = asyncio.Event()

    async def fake_turn(request: TurnRequest) -> AsyncGenerator[TurnEvent, None]:
        yield AnswerDelta("Partial answer")
        streaming.set()
        await release.wait()
        raise RuntimeError("engine exploded")

    monkeypatch.setattr(engine, "run_turn", fake_turn)
    app = AriaTUI(engine, store, user, conversation)
    async with app.run_test() as pilot:
        prompt = app.query_one("#prompt", PromptArea)
        prompt.value = "Summarize the pilot results"
        await pilot.press("enter")
        await asyncio.wait_for(streaming.wait(), timeout=3)
        turn_task = app._turn_task
        assert turn_task is not None
        release.set()
        await asyncio.wait_for(turn_task, timeout=3)
        await pilot.pause()

        notice = app.query_one(".event.error", Static)
        notice_text = str(notice.content)
        assert "Turn failed" in notice_text
        assert "engine exploded" in notice_text
        assert "Partial answer kept" in notice_text
        assert app.query_one(Markdown).source == "Partial answer"
        status = app.query_one("#status", Static)
        assert "Turn failed" in str(status.content)
        assert status.has_class("-error")
        assert not app._turn_active


async def test_turn_finish_shows_decode_speed() -> None:
    store, user, conversation, engine = _fixtures()

    async def fake_turn(request: TurnRequest) -> AsyncGenerator[TurnEvent, None]:
        yield AnswerDelta("Done.")
        yield TurnFinished(
            request.thread_id,
            "assistant",
            "Done.",
            metadata={
                "prompt_tokens": 1200,
                "completion_tokens": 80,
                "generation_seconds": 2.0,
            },
        )

    engine.run_turn = fake_turn  # type: ignore[method-assign]
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        app.query_one("#prompt", PromptArea).value = "hello"
        await pilot.press("enter")
        await pilot.pause()
        if app._turn_task is not None:
            await app._turn_task
        await pilot.pause()

        speed = app.query_one("#session-speed", Label)
        assert speed.display
        assert "40 tok/s" in str(speed.content).replace("\u200c", "")
        assert "80 tokens over 2.0s" in str(speed.tooltip)


async def test_resumed_thread_shows_saved_decode_speed() -> None:
    store, user, conversation, engine = _fixtures()
    store.append_message(conversation.id, "user", "hello")
    store.append_message(
        conversation.id,
        "assistant",
        "Done.",
        metadata={
            "prompt_tokens": 1200,
            "completion_tokens": 100,
            "generation_seconds": 4.0,
        },
    )
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        speed = app.query_one("#session-speed", Label)
        assert speed.display
        assert "25 tok/s" in str(speed.content).replace("\u200c", "")


async def test_tool_rendering_error_is_contained_and_shown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, user, conversation, engine = _fixtures()

    async def fake_turn(request: TurnRequest) -> AsyncGenerator[TurnEvent, None]:
        yield ToolCallStarted("shell-1", "shell", "Run the shell command", {})
        yield ToolCallFinished("shell-1", "failed", is_error=True)
        yield TurnFinished(request.thread_id, "result", "unreachable")

    async def explode(*args: object, **kwargs: object) -> None:
        raise RuntimeError("tool render exploded")

    monkeypatch.setattr(engine, "run_turn", fake_turn)
    monkeypatch.setattr(TurnAnswer, "finish_step", explode)
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        app.query_one("#prompt", PromptArea).value = "Run the tool"
        await pilot.press("enter")
        await pilot.pause()
        if app._turn_task is not None:
            await app._turn_task
        await pilot.pause()

        assert not app._turn_active
        assert app.is_running
        notice = app.query_one(".event.error", Static)
        assert "tool render exploded" in str(notice.content)


async def test_transcript_load_failure_does_not_break_tui(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, user, conversation, engine = _fixtures()
    app = AriaTUI(engine, store, user, conversation)

    async def explode() -> bool:
        raise RuntimeError("stored tool data is malformed")

    monkeypatch.setattr(app, "_add_history", explode)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        assert app.is_running
        assert "Could not load this thread" in str(
            app.query_one("#status", Static).content
        )


async def test_background_job_read_failure_does_not_break_tui(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, user, conversation, engine = _fixtures()

    def explode() -> list[Job]:
        raise RuntimeError("process registry unreadable")

    monkeypatch.setattr("aria.tui.app.list_jobs", explode)
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        assert app.is_running
        assert await app._refresh_jobs() == []


async def test_del_twice_deletes_selected_thread() -> None:
    store, user, conversation, engine = _fixtures()
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test():
        list_view = app.query_one("#threads", ListView)
        list_view.index = 0
        await app.action_delete_thread()
        # First press only arms the confirmation.
        assert store.get_conversation(conversation.id) is not None
        await app.action_delete_thread()
        assert store.get_conversation(conversation.id) is None
        # Deleting the open thread starts a fresh one.
        assert app.conversation.id != conversation.id


async def test_del_arms_again_when_selection_changes() -> None:
    store, user, conversation, engine = _fixtures()
    other = store.create_conversation(user.id, title="Other")
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test():
        list_view = app.query_one("#threads", ListView)
        list_view.index = 0
        await app.action_delete_thread()
        list_view.index = 1
        await app.action_delete_thread()
        # Second press targeted a different thread — re-arms instead of deleting.
        assert store.get_conversation(conversation.id) is not None
        assert store.get_conversation(other.id) is not None


_LONG_ANSWER = (
    "A couple of ground rules I hold to: I won't install software or run anything "
    "needing elevated privileges without you doing it yourself, and I won't invent "
    "facts. If I claim something about your files or the outside world, it's "
    "because I checked."
)


@pytest.mark.parametrize("size", [(80, 24), (210, 48)])
async def test_short_thread_reads_from_the_top_with_a_comfortable_measure(
    size: tuple[int, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    store, user, conversation, engine = _fixtures()

    async def fake_turn(request: TurnRequest) -> AsyncGenerator[TurnEvent, None]:
        yield AnswerDelta(_LONG_ANSWER)
        yield TurnFinished(
            request.thread_id, "m", _LONG_ANSWER, metadata={"prompt_tokens": 6100}
        )

    monkeypatch.setattr(engine, "run_turn", fake_turn)
    app = AriaTUI(engine, store, user, conversation, model="qwen-test")
    async with app.run_test(size=size) as pilot:
        app.query_one("#prompt", PromptArea).value = "Who are you?"
        await pilot.press("enter")
        if (task := app._turn_task) is not None:
            await asyncio.wait_for(task, timeout=3)
        await pilot.pause()

        chat = app.query_one("#chat")
        prompt = app.query_one(".user-message")
        # Short threads start under the masthead instead of sinking to the bottom.
        assert prompt.region.y <= chat.region.y + 1
        # The right-aligned bubble carries its time at the top; no "You" heading.
        timestamp = prompt.query_one(".timestamp")
        assert timestamp.region.y == prompt.region.y
        assert timestamp.styles.text_align == "right"
        assert "You" not in [str(label.content) for label in prompt.query(Label)]
        row = app.query_one(".user-row")
        assert prompt.region.right >= row.region.right - 2
        assert prompt.region.width <= 72
        rail = prompt.query_one(".user-rail", Static)
        assert rail.styles.background == Color.parse(app.current_theme.secondary)
        assert rail.region.height == prompt.region.height
        # Answers have no "◆ Aria" row above them when a prompt precedes them.
        answer = app.query_one(TurnAnswer)
        assert not answer.query_one(".turn-heading").display
        # Prose wraps at a readable width even on a wide terminal.
        paragraph = answer.answer.query_one("MarkdownParagraph")
        assert paragraph.region.width <= 80
        # Idle again: no status text and the finished answer stays readable.
        assert not str(app.query_one("#status", Static).content)
        assert _LONG_ANSWER in answer.answer.source


async def test_opening_a_thread_starts_at_the_latest_message() -> None:
    store, user, first, engine = _fixtures()
    second = store.create_conversation(user.id, title="Second thread")
    for conversation in (first, second):
        for index in range(12):
            store.append_message(conversation.id, "user", f"Question {index}")
            store.append_message(conversation.id, "assistant", "Answer.\n\n" * 8)
    app = AriaTUI(engine, store, user, first)

    async with app.run_test(size=(80, 24)) as pilot:
        chat = app.query_one("#chat", VerticalScroll)
        await pilot.pause()
        assert chat.max_scroll_y > 0
        assert chat.is_vertical_scroll_end

        await pilot.press("ctrl+b", "up", "enter")
        await pilot.pause()
        assert app.conversation.id == second.id
        assert chat.max_scroll_y > 0
        assert chat.is_vertical_scroll_end


async def test_session_panel_shows_model_context_tools_and_attention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, user, conversation, engine = _fixtures()
    store.append_message(conversation.id, "user", "Earlier")
    store.append_message(
        conversation.id,
        "assistant",
        "Earlier answer",
        metadata={"prompt_tokens": 65536},
    )

    async def snapshot(_: ConversationEngine) -> dict[str, list[Capability]]:
        return {
            "Runtime": [
                Capability("Chat model", Status.LOADED, "Endpoint / qwen-test"),
                Capability("Vision", Status.DISABLED, "Image input is off."),
                Capability("Knowledge hub", Status.ENABLED, "Retrieval is enabled."),
            ],
            "Research and files": [
                Capability("Web search", Status.AVAILABLE, "webserp is on PATH."),
                Capability("Browser", Status.UNAVAILABLE, "Browser isn't running."),
                Capability("Office and HTML", Status.AVAILABLE, "MarkItDown."),
                Capability("PDF conversion", Status.AVAILABLE, "MarkItDown."),
                Capability("Image OCR", Status.AVAILABLE, "Granite-Docling."),
            ],
            "MCP integrations": [
                Capability("github", Status.NOT_CHECKED, "Checked on the first turn.")
            ],
        }

    monkeypatch.setattr("aria.tui.app.snapshot_capabilities", snapshot)
    monkeypatch.setattr("aria.config.api.Llm.chat_context_size", 131072)
    app = AriaTUI(engine, store, user, conversation, model="qwen-test")
    async with app.run_test(size=(210, 48)) as pilot:
        await app.workers.wait_for_complete()
        await pilot.pause()
        rows = [str(label.content) for label in app.query(Label).filter(".session-row")]
        text = "\n".join(rows)
        assert "◈ 64k/128k  █████░░░░░ 50%" in text.replace("\u200c", "")
        assert "▲ Browser" in text and "not running" in text
        assert "Web search" not in text
        more = app.query_one(".session-more", Label)
        assert "4 tools ready" in str(more.content)
        masthead = str(app.query_one("#model", Button).label)
        assert "qwen-test" in masthead and "▲" not in masthead
        sidebar = app.query_one("#sidebar").region
        threads = app.query_one("#threads").region
        assert app.query_one("#session").region.y < threads.y < sidebar.bottom


async def test_session_panel_prefers_served_context_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, user, conversation, engine = _fixtures()
    store.append_message(
        conversation.id,
        "assistant",
        "Earlier answer",
        metadata={"prompt_tokens": 16384},
    )

    async def snapshot(_: ConversationEngine) -> dict[str, list[Capability]]:
        return {}

    monkeypatch.setattr("aria.tui.app.snapshot_capabilities", snapshot)
    monkeypatch.setattr("aria.config.api.Llm.chat_context_size", 131072)
    monkeypatch.setattr(get_state(), "context_window", 32768)
    app = AriaTUI(engine, store, user, conversation, model="qwen-test")
    async with app.run_test(size=(210, 48)) as pilot:
        await app.workers.wait_for_complete()
        await pilot.pause()
        rows = [str(label.content) for label in app.query(Label).filter(".session-row")]
        text = "\n".join(rows)
        assert "◈ 16k/32k  █████░░░░░ 50%" in text.replace("\u200c", "")


async def test_finished_background_job_is_announced_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, user, conversation, engine = _fixtures()
    running = [Job("crawl-arxiv", "python crawl.py", True, None, "")]
    done = [Job("crawl-arxiv", "python crawl.py", False, None, "")]
    states = iter([running, running, done, done])
    monkeypatch.setattr("aria.tui.app.list_jobs", lambda: next(states))
    app = AriaTUI(engine, store, user, conversation)
    async with app.run_test(size=(210, 48)) as pilot:
        await pilot.pause()
        assert app.query_one("#session-jobs-section").display
        assert "◐ crawl-arxiv" in str(
            app.query_one("#session-jobs .session-row", Label).content
        )
        await app._refresh_jobs()
        await app._refresh_jobs()
        await app._refresh_jobs()
        await pilot.pause()
        messages = [n.message for n in app._notifications]
        assert messages == [
            "“crawl-arxiv” finished. Ask Aria to read its output when you need it."
        ]
        assert "✓ crawl-arxiv · done" in str(
            app.query_one("#session-jobs .session-row", Label).content
        )


async def test_jobs_command_reports_when_nothing_runs() -> None:
    store, user, conversation, engine = _fixtures()
    app = AriaTUI(engine, store, user, conversation)
    async with app.run_test(size=(80, 24)) as pilot:
        app.query_one("#prompt", PromptArea).value = "/jobs"
        await pilot.press("enter")
        status = app.query_one("#status", Static)
        assert "No background jobs" in str(status.content)


async def test_new_reply_cue_appears_only_when_scrolled_away(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, user, conversation, engine = _fixtures()
    for index in range(12):
        store.append_message(conversation.id, "user", f"Question {index}")
        store.append_message(conversation.id, "assistant", "Answer.\n\n" * 3)
    streaming = asyncio.Event()
    more = asyncio.Event()
    observed = asyncio.Event()

    async def fake_turn(request: TurnRequest) -> AsyncGenerator[TurnEvent, None]:
        yield AnswerDelta("First words")
        streaming.set()
        await more.wait()
        yield AnswerDelta(" and more words")
        # Hold the turn open: the cue must be observable while it streams.
        await observed.wait()
        yield TurnFinished(request.thread_id, "m", "First words and more words")

    monkeypatch.setattr(engine, "run_turn", fake_turn)
    app = AriaTUI(engine, store, user, conversation)
    async with app.run_test(size=(80, 24)) as pilot:
        app.query_one("#prompt", PromptArea).value = "Another one"
        await pilot.press("enter")
        await asyncio.wait_for(streaming.wait(), timeout=3)
        cue = app.query_one("#new-reply", Button)
        assert not cue.display
        assert app.query(TurnAnswer).last().started_writing
        chat = app.query_one("#chat", VerticalScroll)
        chat.release_anchor()
        chat.scroll_home(animate=False)
        await pilot.pause()
        more.set()
        task = app._turn_task
        assert task is not None
        for _ in range(50):
            if cue.display:
                break
            await pilot.pause()
        # Scrolled away mid-answer, the cue is offered — while still streaming.
        assert app.query(TurnAnswer).last().started_writing
        assert cue.display
        observed.set()
        await asyncio.wait_for(task, timeout=3)
        await pilot.pause()
        assert not cue.display


@pytest.mark.parametrize(
    "theme", [THEMES[DEFAULT_THEME], THEMES["aria-paper"]], ids=lambda t: t.name
)
async def test_narrow_terminal_keeps_title_hints_and_placeholder(theme: Theme) -> None:
    store, user, _, engine = _fixtures()
    long_title = "A very long thread title that still leaves room for the prompt"
    conversation = store.create_conversation(user.id, title=long_title)
    app = AriaTUI(engine, store, user, conversation)
    app.theme = theme.name

    async with app.run_test(size=(52, 20)) as pilot:
        await pilot.pause()
        prompt = app.query_one("#prompt", PromptArea)
        assert prompt.placeholder == "Ask anything…"
        assert not app.query_one("#wordmark").display
        assert not app.query_one("#mast-divider").display
        assert app.query_one("#model").display
        assert app.query_one("#thread-title").region.width >= 10
        hints = str(app.query_one("#hints", Static).content)
        assert "^K Commands" in hints and "^B Threads" in hints
        assert "? Help" in hints
        assert "^N New" not in hints and "^J Evidence" not in hints
        assert "^T Theme" not in hints
        assert app.query_one("#hints").region.right <= 52
        assert app.query_one("#hints").region.bottom == 20
        chat = app.query_one("#chat").region
        assert chat.height == 13
        assert app.query_one("#status").region.height == 1
        assert app.query_one("#send").region.height == 1 and prompt.has_focus


@pytest.mark.parametrize("theme", THEMES.values(), ids=lambda t: t.name)
def test_notebook_palette_contrast(theme: Theme) -> None:
    colors = theme.to_color_system().generate()

    def luminance(token: str) -> float:
        rgb = (channel / 255 for channel in Color.parse(colors[token]).rgb)
        linear = (
            x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in rgb
        )
        return sum(
            weight * value
            for weight, value in zip((0.2126, 0.7152, 0.0722), linear, strict=True)
        )

    for surface in ("background", "panel", "surface"):
        for foreground, minimum in (
            ("foreground", 4.5),
            ("text-muted", 4.5),
            ("primary", 4.5),
            ("success", 4.5),
            ("warning", 4.5),
            ("error", 4.5),
            ("border-blurred", 3.0),
        ):
            low, high = sorted((luminance(surface), luminance(foreground)))
            assert (high + 0.05) / (low + 0.05) >= minimum, (foreground, surface)


def test_theme_choices_match_the_registry() -> None:
    choices = {name for name, _, _ in THEME_CHOICES if name != "system"}
    assert choices == set(THEMES)
    assert DEFAULT_THEME in THEMES


async def test_theme_picker_previews_restores_and_applies() -> None:
    store, user, conversation, engine = _fixtures()
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        assert app.theme == DEFAULT_THEME

        app.action_choose_theme()
        await pilot.pause()
        assert isinstance(app.screen, ThemePicker)
        options = app.screen.query_one("#theme-options", OptionList)
        assert options.option_count == len(THEMES) + 1

        await pilot.press("down")
        await pilot.pause()
        assert app.theme == "aria-paper"

        await pilot.press("escape")
        await pilot.pause()
        assert not isinstance(app.screen, ThemePicker)
        assert app.theme == DEFAULT_THEME

        app.action_choose_theme()
        await pilot.pause()
        await pilot.press("down", "enter")
        await pilot.pause()
        assert not isinstance(app.screen, ThemePicker)
        assert app.theme == "aria-paper"


async def test_question_mark_on_empty_prompt_opens_help() -> None:
    store, user, conversation, engine = _fixtures()
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.press("question_mark")
        await pilot.pause()
        assert isinstance(app.screen, HelpScreen)


async def test_question_mark_in_draft_is_typed_literally() -> None:
    store, user, conversation, engine = _fixtures()
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        prompt = app.query_one("#prompt", PromptArea)
        prompt.value = "ready"
        prompt.cursor_position = len(prompt.text)
        await pilot.press("question_mark")
        await pilot.pause()
        assert app.screen is not HelpScreen
        assert prompt.text == "ready?"


async def test_speed_row_is_reserved_before_the_first_turn() -> None:
    store, user, conversation, engine = _fixtures()
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(210, 48)) as pilot:
        await pilot.pause()
        speed = app.query_one("#session-speed", Label)
        assert speed.display
        assert "—" in str(speed.content)


async def test_disabled_knowledge_hub_hides_f3_and_knowledge_commands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aria.config.api import KnowledgeHub
    from aria.tui.knowledge import KnowledgeScreen

    monkeypatch.setattr(KnowledgeHub, "enabled", False)
    store, user, conversation, engine = _fixtures()
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(220, 48)) as pilot:
        await pilot.pause()
        assert "F3" not in str(app._hints_content())
        titles = [command.title for command in app.get_system_commands(app.screen)]
        assert "Knowledge" not in titles
        assert "Knowledge for next turn" not in titles
        await pilot.press("f3")
        await pilot.pause()
        assert not isinstance(app.screen, KnowledgeScreen)
        assert "Knowledge hub is disabled" in str(
            app.query_one("#status", Static).content
        )
        await pilot.press("f1")
        await pilot.pause()
        help_keys = [
            str(label.content) for label in app.screen.query(Label).filter(".help-key")
        ]
        assert "F3" not in help_keys


async def test_command_palette_hides_absent_evidence_and_activity() -> None:
    store, user, conversation, engine = _fixtures()
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        titles = [command.title for command in app.get_system_commands(app.screen)]
        assert "Evidence" not in titles
        assert "Activity" not in titles
        assert "Enhance prompt" not in titles


async def test_help_overlay_lists_keys_and_restores_focus() -> None:
    store, user, conversation, engine = _fixtures()
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(52, 20)) as pilot:
        await pilot.pause()
        await pilot.press("f1")
        await pilot.pause()
        assert isinstance(app.screen, HelpScreen)
        keys = [
            str(label.content)
            for label in app.screen.query(Label)
            if label.has_class("help-key")
        ]
        assert "^T" in keys and "^J" in keys and "^E" in keys
        assert "Shift+Enter" not in keys
        assert app.screen.query_one("#help-dialog").region.width <= app.size.width
        await pilot.press("escape")
        await pilot.pause()
        assert app.query_one("#prompt", PromptArea).has_focus


async def test_prompt_focuses_with_placeholder() -> None:
    store, user, conversation, engine = _fixtures()
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)):
        prompt = app.query_one("#prompt", PromptArea)
        assert prompt.has_focus
        assert prompt.text == ""
        assert prompt.placeholder
        assert prompt.has_class("-empty")


@pytest.mark.parametrize("animation_level", ["full", "none"])
async def test_activity_pulse_follows_the_live_turn_without_moving_the_chat(
    animation_level: Literal["full", "none"], monkeypatch: pytest.MonkeyPatch
) -> None:
    store, user, conversation, engine = _fixtures()
    phases = [(asyncio.Event(), asyncio.Event()) for _ in range(4)]

    async def fake_turn(request: TurnRequest) -> AsyncGenerator[TurnEvent, None]:
        events = (
            None,
            ThinkingDelta("Private reasoning"),
            ToolCallStarted("reference", "search", "Checking the references", {}),
            AnswerDelta("Found a reference."),
        )
        for event, (ready, advance) in zip(events, phases, strict=True):
            if event is not None:
                yield event
            ready.set()
            await advance.wait()
        yield TurnFinished(request.thread_id, "result", "Found a reference.")

    monkeypatch.setattr(engine, "run_turn", fake_turn)
    app = AriaTUI(engine, store, user, conversation)
    app.animation_level = animation_level

    async with app.run_test(size=(52, 20)) as pilot:
        pulse = app.query_one(ActivityPulse)
        status = app.query_one("#status", Static)
        fixed = [
            app.query_one(f"#{name}")
            for name in ("chat", "composer", "turn-status", "send")
        ]
        regions = [widget.region for widget in fixed]
        assert not pulse.content and pulse.auto_refresh is None
        app.query_one("#prompt", PromptArea).value = "Find a reference"
        await pilot.press("enter")
        task = app._turn_task
        assert task is not None

        for phase, (ready, advance) in zip(
            ("Starting turn", "Thinking", "Checking the references", "Writing"),
            phases,
            strict=True,
        ):
            await asyncio.wait_for(ready.wait(), timeout=3)
            await pilot.pause()
            assert str(status.content).startswith(phase)
            assert len(str(pulse.content)) == 1
            assert pulse.region.right < status.region.x
            assert (pulse.auto_refresh is not None) == (animation_level == "full")
            assert [widget.region for widget in fixed] == regions
            if phase == "Thinking":
                initial = pulse.content
                if animation_level == "full":
                    async with asyncio.timeout(2):
                        while pulse.content == initial:
                            await pilot.pause(0.05)
                else:
                    await pilot.pause(0.2)
                    assert pulse.content == initial
            advance.set()

        await asyncio.wait_for(task, timeout=3)
        await pilot.pause()
        assert not pulse.content and pulse.auto_refresh is None
        assert not status.content
        assert [widget.region for widget in fixed] == regions


async def test_send_button_becomes_stop_and_cancels_the_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, user, conversation, engine = _fixtures()
    streaming = asyncio.Event()

    async def fake_turn(_: TurnRequest) -> AsyncGenerator[TurnEvent, None]:
        yield AnswerDelta("Partial answer")
        streaming.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(engine, "run_turn", fake_turn)
    app = AriaTUI(engine, store, user, conversation)
    async with app.run_test(size=(80, 24)) as pilot:
        send = app.query_one("#send", Button)
        assert "Send" in str(send.label)
        app.query_one("#prompt", PromptArea).value = "Start"
        await pilot.press("enter")
        await asyncio.wait_for(streaming.wait(), timeout=3)
        assert "Stop" in str(send.label)
        assert "stop" in str(send.tooltip or "").lower()
        assert "^C Cancel" in str(app.query_one("#hints", Static).content)
        task = app._turn_task
        assert task is not None
        await pilot.click("#send")
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=3)
        await pilot.pause()
        assert "Send" in str(send.label)
        pulse = app.query_one(ActivityPulse)
        assert not pulse.content and pulse.auto_refresh is None


async def test_hints_offer_evidence_and_activity_only_when_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, user, conversation, engine = _fixtures()
    app = AriaTUI(engine, store, user, conversation)
    url = "https://example.com/report"
    mid_turn = asyncio.Event()
    release = asyncio.Event()

    async def fake_turn(request: TurnRequest) -> AsyncGenerator[TurnEvent, None]:
        yield ToolCallStarted("report", "search", "Find the report", {})
        yield ToolCallFinished("report", "Done")
        yield ArtifactCreated(Artifact("citation", "Reports", url=url))
        mid_turn.set()
        await release.wait()
        yield TurnFinished(
            request.thread_id,
            "result",
            f"Final [report]({url})." + sources_footer(["Reports"]),
        )

    monkeypatch.setattr(engine, "run_turn", fake_turn)
    async with app.run_test(size=(160, 45)) as pilot:
        hints = str(app.query_one("#hints", Static).content)
        assert "^J Evidence" not in hints and "^O Activity" not in hints
        app.query_one("#prompt", PromptArea).value = "Find the report"
        await pilot.press("enter")
        await asyncio.wait_for(mid_turn.wait(), timeout=3)
        hints = str(app.query_one("#hints", Static).content)
        assert "^J Evidence" not in hints
        assert "^O Activity" in hints
        release.set()
        if (task := app._turn_task) is not None:
            await asyncio.wait_for(task, timeout=3)
        await pilot.pause()
        hints = str(app.query_one("#hints", Static).content)
        assert "^J Evidence" in hints and "^O Activity" in hints
        assert "^T Theme" in hints and "? Help" in hints


async def test_hints_expand_after_resize() -> None:
    store, user, conversation, engine = _fixtures()
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        hints = str(app.query_one("#hints", Static).content)
        assert "^K Commands" in hints and "^B Threads" in hints
        assert "^T Theme" not in hints

        await pilot.resize_terminal(160, 45)
        await pilot.pause()
        app._finish_hint_refresh()
        await pilot.pause()
        hints = str(app.query_one("#hints", Static).content)
        assert "^N New" in hints and "^T Theme" in hints and "? Help" in hints


async def test_capability_snapshot_failure_is_contained(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, user, conversation, engine = _fixtures()

    async def explode(_: ConversationEngine) -> dict[str, list[Capability]]:
        raise RuntimeError("capability probe exploded")

    monkeypatch.setattr("aria.tui.capabilities.snapshot_capabilities", explode)
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        app.action_capabilities()
        await pilot.pause()
        await app.workers.wait_for_complete()
        await pilot.pause()
        dialog = app.screen.query_one("#capabilities-dialog")
        assert "Could not read capabilities" in str(
            dialog.query_one(".capability-detail", Label).content
        )
        assert app.is_running


async def test_capability_dialog_sizes_to_its_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, user, conversation, engine = _fixtures()

    async def snapshot(_: ConversationEngine) -> dict[str, list[Capability]]:
        return {
            "Runtime": [
                Capability("Chat model", Status.LOADED, "Endpoint / qwen-test"),
                Capability("Vision", Status.DISABLED, "Image input is off."),
            ]
        }

    monkeypatch.setattr("aria.tui.capabilities.snapshot_capabilities", snapshot)
    monkeypatch.setattr("aria.tui.app.snapshot_capabilities", snapshot)
    app = AriaTUI(engine, store, user, conversation, model="qwen-test")
    async with app.run_test(size=(140, 40)) as pilot:
        assert await pilot.click("#model")
        await app.workers.wait_for_complete()
        await pilot.pause()
        dialog = app.screen.query_one("#capabilities-dialog")
        assert 8 <= dialog.region.height <= 12


async def test_long_thread_titles_wrap_in_the_sidebar() -> None:
    store, user, conversation, engine = _fixtures()
    title = "Solid-state battery pilot line yield and cost review"
    store.create_conversation(user.id, title=title)
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(210, 48)) as pilot:
        await pilot.pause()
        label = next(
            item
            for item in app.query(Label).filter(".thread-name")
            if str(item.content) == title
        )
        assert label.region.height >= 2


def test_markdown_keeps_the_space_after_bold_text() -> None:
    answer = TurnAnswer(AriaTUI._turn_heading(), live=True)
    tokens = answer._parser().parse("**Bottom line:** pilot production")
    texts = [
        token.content for token in (tokens[1].children or []) if token.type == "text"
    ]
    assert any(content.startswith("\u200c pilot") for content in texts)


def test_citation_marker_uses_a_no_break_space() -> None:
    answer = TurnAnswer(AriaTUI._turn_heading(), live=True)
    answer.artifacts.append(
        Artifact("citation", "Report", url="https://example.com/report")
    )
    tokens = answer._parser().parse("See [the report](https://example.com/report).")
    texts = [
        token.content for token in (tokens[1].children or []) if token.type == "text"
    ]
    assert any(content.startswith("\u00a0[1]") for content in texts)


def test_markdown_keeps_units_with_their_values() -> None:
    answer = TurnAnswer(AriaTUI._turn_heading(), live=True)
    tokens = answer._parser().parse("**400–500 Wh/kg** in lab cells")
    texts = [
        token.content for token in (tokens[1].children or []) if token.type == "text"
    ]
    assert any("400–500\u00a0Wh/kg" in content for content in texts)


async def test_numeric_table_columns_align_right() -> None:
    store, user, conversation, engine = _fixtures()
    table = (
        "| Metric | Lab | Pilot |\n"
        "| --- | --- | --- |\n"
        "| Energy | 400–500 Wh/kg | < 800 |\n"
        "| Life | 1,000+ | 300–350 Wh/kg |\n"
    )
    store.append_message(conversation.id, "assistant", table)
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        widget = app.query_one(NotebookTable)
        cells = list(widget.query(".row1.cell"))
        assert cells[0].styles.text_align != "right"
        assert cells[1].styles.text_align == "right"
        assert cells[2].styles.text_align == "right"
        headers = list(widget.query(".header"))
        assert headers[1].styles.text_align == "right"
        assert headers[2].styles.text_align == "right"


async def test_model_label_keeps_the_model_name_at_every_width() -> None:
    store, user, conversation, engine = _fixtures()
    app = AriaTUI(engine, store, user, conversation, model="qwen-test")

    async with app.run_test(size=(140, 40)) as pilot:
        label = app.query_one("#model", Button)
        assert "qwen-test" in str(label.label)
        await pilot.resize_terminal(60, 20)
        await pilot.pause()
        assert "qwen-test" in str(label.label)
        assert "▾" in str(label.label)
        await pilot.resize_terminal(140, 40)
        await pilot.pause()
        assert "qwen-test" in str(label.label)


async def test_streamed_numeric_table_aligns_new_rows() -> None:
    store, user, conversation, engine = _fixtures()
    store.append_message(conversation.id, "assistant", "A report in progress.")
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        markdown = app.query_one(Markdown)
        await markdown.update("")
        await markdown.append("| Metric | Lab |\n| --- | --- |\n| Energy | 400–500 |\n")
        await pilot.pause()
        table = markdown.query_one(NotebookTable)
        first_row = list(table.query(".row1.cell"))
        assert first_row[1].styles.text_align == "right"
        await markdown.append("| Life | 1,000+ |\n")
        await pilot.pause()
        second_row = list(table.query(".row2.cell"))
        assert second_row[1].styles.text_align == "right"


async def test_knowledge_screen_lists_and_adds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aria.tui.knowledge import KnowledgeScreen

    async def fake_list() -> list[dict[str, object]]:
        return [
            {
                "path": "guide.pdf",
                "size": 10,
                "state": "indexed",
                "reason": None,
            }
        ]

    async def fake_add(path: str) -> dict[str, object]:
        assert path == "/tmp/report.pdf"
        return {"added": "report.pdf", "reindex": {"indexed": 2}}

    monkeypatch.setattr("aria.tui.knowledge.list_documents", fake_list)
    monkeypatch.setattr("aria.tui.knowledge.add_document", fake_add)
    store, user, conversation, engine = _fixtures()
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await pilot.press("f3")
        await pilot.pause()
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert isinstance(app.screen, KnowledgeScreen)
        summary = app.screen.query_one("#knowledge-summary", Label)
        assert "1 doc" in str(summary.content)
        assert "guide.pdf" in str(
            app.screen.query_one("#knowledge-list", OptionList).get_option_at_index(0)
        )

        path_input = app.screen.query_one("#knowledge-path", Input)
        path_input.value = "/tmp/report.pdf"
        path_input.focus()
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()

        status = app.screen.query_one("#knowledge-status", Label)
        assert "2 chunks indexed" in str(status.content)
        assert path_input.value == ""


async def test_command_palette_has_knowledge_and_unique_keys() -> None:
    store, user, conversation, engine = _fixtures()
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        titles = [command.title for command in app.get_system_commands(app.screen)]
        assert "Knowledge" in titles
        assert "Keyboard shortcuts" in titles
        assert len(titles) == len(set(titles))


async def test_knowledge_toggle_grounds_next_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, user, conversation, engine = _fixtures()
    captured: dict[str, object] = {}

    async def fake_turn(request: TurnRequest) -> AsyncGenerator[TurnEvent, None]:
        captured["command"] = request.command
        yield AnswerDelta("Done.")
        yield TurnFinished(request.thread_id, "assistant", "Done.")

    engine.run_turn = fake_turn  # type: ignore[method-assign]
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        app.action_toggle_knowledge()
        assert app._knowledge_next_turn is True

        app.query_one("#prompt", PromptArea).value = "hello"
        await pilot.press("enter")
        await pilot.pause()
        if app._turn_task is not None:
            await app._turn_task
        await pilot.pause()

        assert captured["command"] == "knowledge"
        assert app._knowledge_next_turn is False

        await app._handle_command("/knowledge off")


async def test_rename_thread_updates_title_and_sidebar() -> None:
    from aria.tui.overlays import RenameThreadScreen

    store, user, conversation, engine = _fixtures()
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+r")
        await pilot.pause()
        assert isinstance(app.screen, RenameThreadScreen)

        field = app.screen.query_one("#rename-input", Input)
        field.value = "Battery Review"
        await pilot.press("enter")
        await pilot.pause()
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert app.conversation.title == "Battery Review"
        assert str(app.query_one("#thread-title", Label).content) == "Battery Review"
        renamed = store.get_conversation(conversation.id)
        assert renamed is not None
        assert renamed.title == "Battery Review"
        assert app._turn_task is None


async def test_rename_rejects_empty_title() -> None:
    from aria.tui.overlays import RenameThreadScreen

    store, user, conversation, engine = _fixtures()
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+r")
        await pilot.pause()
        assert isinstance(app.screen, RenameThreadScreen)

        app.screen.query_one("#rename-input", Input).value = "   "
        await pilot.press("enter")
        await pilot.pause()

        assert isinstance(app.screen, RenameThreadScreen)
        assert app.screen.query_one("#rename-error", Label).display
        assert app.conversation.title == conversation.title

        await pilot.press("escape")
        await pilot.pause()
        assert app.screen is app._notebook


async def test_memory_screen_lists_and_deletes_entries(test_tools_db) -> None:
    from aria.tools.memory.database import get_database
    from aria.tui.memory import MemoryScreen

    get_database().store(
        "memory-entry-1",
        "aria",
        "preference:citation-style",
        "Prefers APA citations.",
        ["auto"],
    )
    store, user, conversation, engine = _fixtures()
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.press("f4")
        await pilot.pause()
        assert isinstance(app.screen, MemoryScreen)
        options = app.screen.query_one("#knowledge-list", OptionList)
        assert options.option_count == 1
        await app.workers.wait_for_complete()

        # Delete is a two-step confirm: the first click arms, the second
        # removes the entry and refreshes the list.
        await pilot.click("#knowledge-remove")
        await pilot.pause()
        assert app.screen._pending_delete is not None
        app.screen.query_one("#knowledge-remove", Button).press()
        await pilot.pause()
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert options.option_count == 0
        assert get_database().list_entries("aria") == []
        await pilot.press("escape")
        await pilot.pause()
        assert not isinstance(app.screen, MemoryScreen)


class TestUtf8Rendering:
    """Locale repair for the Textual render stream."""

    def test_switches_non_utf8_stream(self, monkeypatch: pytest.MonkeyPatch) -> None:
        stream = io.TextIOWrapper(io.BytesIO(), encoding="latin-1")
        monkeypatch.setattr(sys, "__stderr__", stream)
        assert _ensure_utf8_rendering() is True
        assert stream.encoding == "utf-8"

    def test_keeps_utf8_stream(self, monkeypatch: pytest.MonkeyPatch) -> None:
        stream = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
        monkeypatch.setattr(sys, "__stderr__", stream)
        assert _ensure_utf8_rendering() is False
        assert stream.encoding == "utf-8"

    def test_ignores_streams_without_reconfigure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(sys, "__stderr__", io.StringIO())
        assert _ensure_utf8_rendering() is False

    async def test_locale_hint_notifies_on_mount(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store, user, conversation, engine = _fixtures()
        app = AriaTUI(engine, store, user, conversation, locale_hint=True)
        notified: list[str] = []

        def fake_notify(message: str, **kwargs: object) -> None:
            notified.append(message)

        monkeypatch.setattr(app, "notify", fake_notify)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
        assert notified and "UTF-8" in notified[0]


async def test_enhance_button_rewrites_draft(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_enhance(
        text: str, command: str | None
    ) -> tuple[str, dict[str, bool]]:
        return text.upper(), {"prompt_enhanced": True}

    monkeypatch.setattr("aria.tui.app.enhance_prompt", fake_enhance)
    store, user, conversation, engine = _fixtures()
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        prompt = app.query_one("#prompt", PromptArea)
        prompt.value = "draft prompt"
        await pilot.click("#enhance")
        await pilot.pause()
        assert prompt.text == "DRAFT PROMPT"
        assert prompt.has_focus
        assert not app.query_one("#enhance", Button).disabled


async def test_enhance_unchanged_result_keeps_draft(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_enhance(
        text: str, command: str | None
    ) -> tuple[str, dict[str, bool]]:
        return text, {}

    monkeypatch.setattr("aria.tui.app.enhance_prompt", fake_enhance)
    store, user, conversation, engine = _fixtures()
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        prompt = app.query_one("#prompt", PromptArea)
        prompt.value = "draft prompt"
        await pilot.click("#enhance")
        await pilot.pause()
        assert prompt.text == "draft prompt"
        assert "unchanged" in str(app.query_one("#status", Static).content)


async def test_multiline_prompt_inserts_newline() -> None:
    store, user, conversation, engine = _fixtures()
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        prompt = app.query_one("#prompt", PromptArea)
        prompt.value = "first"
        await pilot.press("alt+enter")
        await pilot.pause()
        assert "\n" in prompt.text


async def test_ctrl_e_enhances_focused_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_enhance(
        text: str, command: str | None
    ) -> tuple[str, dict[str, bool]]:
        return text.upper(), {"prompt_enhanced": True}

    monkeypatch.setattr("aria.tui.app.enhance_prompt", fake_enhance)
    store, user, conversation, engine = _fixtures()
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        prompt = app.query_one("#prompt", PromptArea)
        prompt.value = "draft"
        await pilot.press("ctrl+e")
        await pilot.pause()
        assert prompt.text == "DRAFT"


async def test_enhance_error_keeps_draft_and_reports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_enhance(
        text: str, command: str | None
    ) -> tuple[str, dict[str, bool]]:
        raise RuntimeError("enhancer model down")

    monkeypatch.setattr("aria.tui.app.enhance_prompt", fake_enhance)
    store, user, conversation, engine = _fixtures()
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        prompt = app.query_one("#prompt", PromptArea)
        prompt.value = "draft prompt"
        await pilot.click("#enhance")
        await pilot.pause()
        assert prompt.text == "draft prompt"
        assert "Enhancement failed" in str(app.query_one("#status", Static).content)
        assert not app.query_one("#enhance", Button).disabled


async def test_next_turn_toggles_compose() -> None:
    store, user, conversation, engine = _fixtures()
    captured: dict[str, object] = {}

    async def fake_turn(request: TurnRequest) -> AsyncGenerator[TurnEvent, None]:
        captured["command"] = request.command
        yield AnswerDelta("Done.")
        yield TurnFinished(request.thread_id, "assistant", "Done.")

    engine.run_turn = fake_turn  # type: ignore[method-assign]
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        app.action_toggle_knowledge()
        app.action_toggle_enhance()
        app.query_one("#prompt", PromptArea).value = "hello"
        await pilot.press("enter")
        await pilot.pause()
        if app._turn_task is not None:
            await app._turn_task
        await pilot.pause()

        assert captured["command"] == "knowledge,enhance"
        assert app._knowledge_next_turn is False
        assert app._enhance_next_turn is False


async def test_research_turn_still_applies_toggles() -> None:
    store, user, conversation, engine = _fixtures()
    captured: dict[str, object] = {}

    async def fake_turn(request: TurnRequest) -> AsyncGenerator[TurnEvent, None]:
        captured["command"] = request.command
        yield AnswerDelta("Done.")
        yield TurnFinished(request.thread_id, "assistant", "Done.")

    engine.run_turn = fake_turn  # type: ignore[method-assign]
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        app.action_toggle_knowledge()
        await app._handle_command("/research battery yield")
        await pilot.pause()
        if app._turn_task is not None:
            await app._turn_task
        await pilot.pause()

        assert captured["command"] == "research,knowledge"
        assert app._knowledge_next_turn is False


async def test_rename_dialog_prefills_auto_generated_title(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, user, conversation, engine = _fixtures()
    streaming = asyncio.Event()
    finish = asyncio.Event()

    async def fake_turn(request: TurnRequest) -> AsyncGenerator[TurnEvent, None]:
        yield AnswerDelta("Done.")
        streaming.set()
        await finish.wait()
        yield TurnFinished(request.thread_id, "assistant", "Done.")
        yield ThreadRenamed(request.thread_id, "Battery Yield Review")

    monkeypatch.setattr(engine, "run_turn", fake_turn)
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        prompt = app.query_one("#prompt", PromptArea)
        prompt.value = "How does the yield behave?"
        await pilot.press("enter")
        await asyncio.wait_for(streaming.wait(), timeout=3)
        finish.set()
        if app._turn_task is not None:
            await asyncio.wait_for(app._turn_task, timeout=3)
        await pilot.pause()

        assert app.conversation.title == "Battery Yield Review"
        app.action_rename_thread()
        await pilot.pause()
        dialog = app.screen.query_one("#rename-input", Input)
        assert dialog.value == "Battery Yield Review"


async def _wait_for_endpoint_row(app: AriaTUI, pilot) -> Label:
    """Wait for the mount-time probe worker to paint the session row."""
    row = app.query_one("#session-endpoint", Label)
    for _ in range(50):
        if str(row.content):
            return row
        await pilot.pause()
    return row


async def test_endpoint_row_shows_reachable_on_mount() -> None:
    store, user, conversation, engine = _fixtures()
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        row = await _wait_for_endpoint_row(app, pilot)
        assert row.display is True
        assert "endpoint" in str(row.content)


async def test_endpoint_row_and_status_report_unreachable_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_probe(*_args: object, **_kwargs: object) -> EndpointStatus:
        return EndpointStatus(
            url="http://test/v1", reachable=False, detail="connection refused"
        )

    monkeypatch.setattr("aria.tui.app.check_endpoint", fake_probe)
    store, user, conversation, engine = _fixtures()
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        row = await _wait_for_endpoint_row(app, pilot)
        assert row.display is True
        assert "✗" in str(row.content)
        assert "not reachable" in str(app.query_one("#status", Static).content)
        assert app._ui_state == "error"


async def test_inconclusive_probe_is_not_reported_as_an_outage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_probe(*_args: object, **_kwargs: object) -> EndpointStatus:
        return EndpointStatus(url="http://test/v1", reachable=None, detail="timed out")

    monkeypatch.setattr("aria.tui.app.check_endpoint", fake_probe)
    store, user, conversation, engine = _fixtures()
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        row = await _wait_for_endpoint_row(app, pilot)
        assert "?" in str(row.content)
        assert not str(app.query_one("#status", Static).content)


async def test_rejected_credentials_are_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_probe(*_args: object, **_kwargs: object) -> EndpointStatus:
        return EndpointStatus(
            url="http://test/v1",
            reachable=True,
            detail="HTTP 401 (unauthorized)",
            authorized=False,
        )

    monkeypatch.setattr("aria.tui.app.check_endpoint", fake_probe)
    store, user, conversation, engine = _fixtures()
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        row = await _wait_for_endpoint_row(app, pilot)
        assert "!" in str(row.content)
        assert "rejected the API key" in str(app.query_one("#status", Static).content)


async def test_completed_turn_clears_a_stale_endpoint_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_probe(*_args: object, **_kwargs: object) -> EndpointStatus:
        return EndpointStatus(
            url="http://test/v1", reachable=False, detail="connection refused"
        )

    monkeypatch.setattr("aria.tui.app.check_endpoint", fake_probe)
    store, user, conversation, engine = _fixtures()
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        row = await _wait_for_endpoint_row(app, pilot)
        assert "✗" in str(row.content)

        # Turn completion clears the error status before flipping the row.
        app._set_status()
        app._mark_endpoint_usable()

        assert "✓" in str(row.content)
        assert not app.query_one("#status", Static).has_class("-error")


async def test_empty_prompt_disables_actions_and_hides_the_cursor() -> None:
    store, user, conversation, engine = _fixtures()
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        prompt = app.query_one("#prompt", PromptArea)
        send = app.query_one("#send", Button)
        enhance = app.query_one("#enhance", Button)

        assert prompt.has_class("-empty")
        assert send.disabled
        assert enhance.disabled

        prompt.value = "A real question"
        await pilot.pause()
        assert not prompt.has_class("-empty")
        assert not send.disabled
        assert not enhance.disabled

        prompt.clear()
        await pilot.pause()
        assert prompt.has_class("-empty")
        assert send.disabled


async def test_ctrl_c_when_idle_explains_how_to_quit() -> None:
    store, user, conversation, engine = _fixtures()
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.press("ctrl+c")
        assert "Nothing is running" in str(app.query_one("#status", Static).content)
        assert "Ctrl+Q" in str(app.query_one("#status", Static).content)


async def test_failed_turn_offers_retry_and_reruns_the_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, user, conversation, engine = _fixtures()
    calls = 0

    async def fake_turn(request: TurnRequest) -> AsyncGenerator[TurnEvent, None]:
        nonlocal calls
        calls += 1
        if calls == 1:
            yield AnswerDelta("Partial answer")
            yield TurnFailed(request.thread_id, request.text, "model overloaded")
            return
        yield TurnFinished(request.thread_id, "m", "Recovered answer")

    monkeypatch.setattr(engine, "run_turn", fake_turn)
    app = AriaTUI(engine, store, user, conversation)
    async with app.run_test(size=(80, 24)) as pilot:
        app.query_one("#prompt", PromptArea).value = "Try once"
        await pilot.press("enter")
        for _ in range(50):
            if app.query(".retry-button"):
                break
            await pilot.pause()

        retry = app.query_one(".retry-button", Button)
        assert retry.display
        retry.press()
        for _ in range(100):
            if calls == 2 and not app._turn_active:
                break
            await pilot.pause()

        assert calls == 2
        assert app._last_failed is None
        assert len(app.query(".user-message")) == 2


async def test_each_retry_button_reruns_its_own_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, user, conversation, engine = _fixtures()
    seen: list[str] = []

    async def fake_turn(request: TurnRequest) -> AsyncGenerator[TurnEvent, None]:
        seen.append(request.text)
        yield TurnFailed(request.thread_id, request.text, "model overloaded")

    monkeypatch.setattr(engine, "run_turn", fake_turn)
    app = AriaTUI(engine, store, user, conversation)
    async with app.run_test(size=(80, 24)) as pilot:
        app.query_one("#prompt", PromptArea).value = "First question"
        await pilot.press("enter")
        for _ in range(50):
            if app.query(".retry-button"):
                break
            await pilot.pause()
        app.query_one("#prompt", PromptArea).value = "Second question"
        await pilot.press("enter")
        for _ in range(50):
            if len(app.query(".retry-button")) == 2:
                break
            await pilot.pause()

        buttons = list(app.query(RetryButton))
        assert len(buttons) == 2
        buttons[0].press()
        for _ in range(50):
            if len(seen) == 3:
                break
            await pilot.pause()

        assert seen == ["First question", "Second question", "First question"]


async def test_retry_keeps_the_armed_turn_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, user, conversation, engine = _fixtures()
    commands: list[str | None] = []

    async def fake_turn(request: TurnRequest) -> AsyncGenerator[TurnEvent, None]:
        commands.append(request.command)
        if len(commands) == 1:
            yield TurnFailed(request.thread_id, request.text, "model overloaded")
            return
        yield TurnFinished(request.thread_id, "m", "Recovered")

    monkeypatch.setattr(engine, "run_turn", fake_turn)
    app = AriaTUI(engine, store, user, conversation)
    async with app.run_test(size=(80, 24)) as pilot:
        app.action_toggle_knowledge()
        app.query_one("#prompt", PromptArea).value = "Ground this"
        await pilot.press("enter")
        for _ in range(50):
            if app.query(".retry-button"):
                break
            await pilot.pause()
        assert commands == ["knowledge"]

        app.query_one(".retry-button", RetryButton).press()
        for _ in range(50):
            if len(commands) == 2 and not app._turn_active:
                break
            await pilot.pause()
        assert commands == ["knowledge", "knowledge"]
        assert app._last_failed is None


async def test_resumed_thread_falls_back_to_older_speed_metadata() -> None:
    store, user, conversation, engine = _fixtures()
    store.append_message(conversation.id, "user", "hello")
    store.append_message(
        conversation.id,
        "assistant",
        "Done.",
        metadata={
            "prompt_tokens": 1200,
            "completion_tokens": 100,
            "generation_seconds": 4.0,
        },
    )
    store.append_message(conversation.id, "user", "again")
    store.append_message(
        conversation.id,
        "assistant",
        "Sorry, the turn failed.",
        metadata={"error": "model overloaded", "prompt_tokens": 50},
    )
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        speed = app.query_one("#session-speed", Label)
        assert speed.display
        assert "25 tok/s" in str(speed.content).replace("\u200c", "")


async def test_mode_chips_stay_visible_while_armed() -> None:
    store, user, conversation, engine = _fixtures()
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        row = app.query_one("#mode-chips", Horizontal)
        assert not row.display

        app.action_toggle_knowledge()
        await pilot.pause()
        assert row.display
        assert app.query_one("#chip-knowledge", Button).display
        assert not app.query_one("#chip-enhance", Button).display

        app.action_toggle_enhance()
        await pilot.pause()
        assert app.query_one("#chip-enhance", Button).display

        app.action_toggle_knowledge()
        await pilot.pause()
        assert row.display
        assert not app.query_one("#chip-knowledge", Button).display

        app.action_toggle_enhance()
        await pilot.pause()
        assert not row.display


async def test_history_starts_on_the_latest_page_and_loads_earlier() -> None:
    store, user, conversation, engine = _fixtures()
    for index in range(10):
        store.append_message(conversation.id, "user", f"Question {index}")
        store.append_message(conversation.id, "assistant", f"Answer {index}.")
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        chat = app.query_one("#chat", VerticalScroll)
        await pilot.pause()

        # 20 messages, page size 8: the latest four turns are rendered.
        assert len(app.query(TurnAnswer)) == 4
        button = app.query_one("#load-earlier", Button)
        assert "12 earlier messages" in str(button.label)

        chat.scroll_home(animate=False)
        await pilot.pause()
        await pilot.click("#load-earlier")
        await pilot.pause()

        assert len(app.query(TurnAnswer)) == 8
        assert "4 earlier messages" in str(app.query_one("#load-earlier", Button).label)


async def test_streamed_table_is_buffered_then_rendered_once() -> None:
    store, user, conversation, engine = _fixtures()
    app = AriaTUI(engine, store, user, conversation)
    body = "| A | B |\n| --- | --- |\n| 1 | 2 |\n\nAfter the table."

    async with app.run_test(size=(80, 24)) as pilot:
        transcript = app.query_one("#transcript", Vertical)
        answer = TurnAnswer(AriaTUI._turn_heading(), live=True)
        await transcript.mount(answer)

        for index in range(0, len(body), 4):
            answer.buffer(body[index : index + 4])
        # The table block is held until its blank-line terminator arrives.
        assert answer.answer.source == ""
        await answer.flush_all()
        await pilot.pause()

        assert answer.answer.source == body
        assert answer.answer.query("MarkdownTable")


async def test_streamed_deltas_are_appended_in_one_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, user, conversation, engine = _fixtures()
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        transcript = app.query_one("#transcript", Vertical)
        answer = TurnAnswer(AriaTUI._turn_heading(), live=True)
        await transcript.mount(answer)
        appends: list[str] = []
        original = answer.answer.append

        async def counted(markdown: str) -> None:
            appends.append(markdown)
            await original(markdown)

        monkeypatch.setattr(answer.answer, "append", counted)
        for _ in range(100):
            answer.buffer("token ")
        await answer.flush()
        await pilot.pause()

        assert len(appends) == 1
        assert answer.answer.source.count("token") == 100


async def test_finish_answer_skips_an_identical_streamed_render(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, user, conversation, engine = _fixtures()
    app = AriaTUI(engine, store, user, conversation)

    async with app.run_test(size=(80, 24)) as pilot:
        transcript = app.query_one("#transcript", Vertical)
        answer = TurnAnswer(AriaTUI._turn_heading(), live=True)
        await transcript.mount(answer)
        answer.buffer("Hello")
        answer.buffer(" world")
        await answer.flush_all()

        updates = 0
        original = answer.answer.update

        async def counted(markdown: str) -> None:
            nonlocal updates
            updates += 1
            await original(markdown)

        monkeypatch.setattr(answer.answer, "update", counted)
        await answer.finish_answer("Hello world")
        await pilot.pause()

        assert updates == 0
        assert answer.answer.source == "Hello world"


async def test_model_tooltip_names_the_model_at_any_width() -> None:
    store, user, conversation, engine = _fixtures()
    app = AriaTUI(engine, store, user, conversation, model="qwen-test")

    async with app.run_test(size=(52, 20)):
        button = app.query_one("#model", Button)
        assert button.tooltip is not None
        tooltip = str(button.tooltip)
        assert "qwen-test" in tooltip
        assert "capabilities" in tooltip


async def test_turn_streams_a_table_without_per_row_renders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, user, conversation, engine = _fixtures()
    table = "| A | B |\n| --- | --- |\n| 1 | 2 |\n| 3 | 4 |\n\nDone."

    async def fake_turn(request: TurnRequest) -> AsyncGenerator[TurnEvent, None]:
        for index in range(0, len(table), 4):
            yield AnswerDelta(table[index : index + 4])
        yield TurnFinished(request.thread_id, "m", table)

    monkeypatch.setattr(engine, "run_turn", fake_turn)
    app = AriaTUI(engine, store, user, conversation)
    async with app.run_test(size=(80, 24)) as pilot:
        app.query_one("#prompt", PromptArea).value = "Show a table"
        await pilot.press("enter")
        for _ in range(100):
            if not app._turn_active and app.query(TurnAnswer):
                break
            await pilot.pause()

        answer = app.query(TurnAnswer).last()
        assert answer.answer.source == table
        assert answer.answer.query("MarkdownTable")
        assert not str(app.query_one("#status", Static).content)

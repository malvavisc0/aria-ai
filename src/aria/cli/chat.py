"""Plain CLI chat and one-shot commands for Aria.

``aria ask`` runs one turn and exits; ``aria chat`` is an interactive
Rich/prompt_toolkit REPL. Both consume the same ``TurnEvent`` stream.
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Coroutine
from dataclasses import asdict
from typing import Any

import typer
from prompt_toolkit import PromptSession
from prompt_toolkit.history import FileHistory
from prompt_toolkit.patch_stdout import patch_stdout
from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table

from aria.config.folders import Data
from aria.core.attachments import process_attachments
from aria.core.engine import ConversationEngine
from aria.core.events import (
    AnswerDelta,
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
from aria.core.lifecycle import StartupError, shutdown, startup
from aria.core.state import get_state
from aria.core.store.store import (
    ConversationRecord,
    ConversationStore,
    LegacyDatabaseError,
    UserRecord,
)

console = Console()
status_console = Console(stderr=True)
error_console = Console(stderr=True, style="bold red")


def _startup_progress(message: str) -> None:
    """Show startup phases on stderr without disturbing piped output."""
    if sys.stderr.isatty():
        status_console.print(f"  {message}", style="dim", highlight=False, markup=False)


def _emit_json(event: TurnEvent) -> None:
    """Write one NDJSON line to stdout — machine output, so plain print."""
    data = {**asdict(event), "event": type(event).__name__}
    print(json.dumps(data, default=str), flush=True)


class _Renderer:
    """Render ``TurnEvent`` values to a Rich console or NDJSON."""

    def __init__(
        self,
        *,
        json_mode: bool = False,
        show_thinking: bool = False,
        no_stream: bool = False,
        show_thread: bool = False,
    ) -> None:
        self.json_mode = json_mode
        self.show_thinking = show_thinking
        self.no_stream = no_stream
        self.show_thread = show_thread
        self.answer_started = False
        self.thinking_started = False
        self.tool_line_open = False
        self.failed = False

    def handle(self, event: TurnEvent) -> None:
        if self.json_mode:
            _emit_json(event)
            if isinstance(event, TurnFailed):
                self.failed = True
            return

        if isinstance(event, ThinkingDelta):
            if self.show_thinking:
                status_console.print(
                    event.text, end="", style="dim", markup=False, highlight=False
                )
            elif not self.thinking_started:
                status_console.print("[dim]thinking…[/dim]")
            self.thinking_started = True
            return

        if isinstance(event, AnswerDelta):
            if self.no_stream:
                return
            if not self.answer_started:
                if self.thinking_started or self.tool_line_open:
                    status_console.print()
                self.answer_started = True
            console.print(
                event.text, end="", markup=False, highlight=False, soft_wrap=True
            )
            return

        if isinstance(event, ToolCallStarted):
            if self.answer_started:
                console.print()
                self.answer_started = False
            if self.thinking_started or self.tool_line_open:
                status_console.print()
            status_console.print(f"[dim]· {event.label or event.name}[/dim]", end="")
            self.tool_line_open = True
            return

        if isinstance(event, ToolCallFinished):
            if event.is_error:
                status_console.print(" [red]✗[/red]")
            else:
                status_console.print(" [green]✓[/green]")
            self.tool_line_open = False
            return

        if isinstance(event, ArtifactCreated):
            artifact = event.artifact
            detail = artifact.path or artifact.url or ""
            status_console.print(f"[cyan]◆[/cyan] {artifact.name} [dim]{detail}[/dim]")
            return

        if isinstance(event, ThreadRenamed):
            status_console.print(f"[dim]thread: {event.title}[/dim]")
            return

        if isinstance(event, TurnFinished):
            if self.answer_started:
                console.print()
            if self.no_stream:
                console.print(Markdown(event.answer_text))
            elif "**Sources:**" in event.answer_text:
                # The engine appends the footer last; rsplit so a
                # model-generated "**Sources:**" mid-answer is not mistaken
                # for the real one.
                sources = event.answer_text.rsplit("**Sources:**", 1)[1].strip()
                status_console.print(f"[dim]Sources: {sources}[/dim]")
            if self.show_thread:
                status_console.print(f"[dim]thread: {event.thread_id}[/dim]")
            if event.tools_called:
                status_console.print(
                    f"[dim]{len(event.tools_called)} tool step(s) completed[/dim]"
                )
            return

        if isinstance(event, TurnFailed):
            self.failed = True
            if self.answer_started:
                console.print()
            error_console.print(f"✗ Turn failed: {event.error}")
            if not event.cancelled:
                error_console.print(
                    "[dim]Your partial answer was saved to the thread.[/dim]"
                )


def _resolve_conversation(
    store: ConversationStore,
    user: UserRecord,
    *,
    thread_id: str | None,
    continue_: bool,
) -> ConversationRecord:
    if thread_id:
        conversation = store.get_conversation(thread_id)
        # Enforce ownership exactly like the HTTP API does: a --user that
        # does not own the thread must not read or append to it.
        if conversation is None or (
            conversation.user_id is not None and conversation.user_id != user.id
        ):
            raise typer.BadParameter(f"Thread not found: {thread_id}")
        return conversation
    if continue_:
        existing = store.list_conversations(user.id, limit=1)
        if existing:
            return existing[0]
    return store.create_conversation(user.id)


async def _run_engine(
    engine: ConversationEngine,
    request: TurnRequest,
    renderer: _Renderer,
) -> None:
    async for event in engine.run_turn(request):
        renderer.handle(event)


def _run_async(coro: Coroutine[Any, Any, None]) -> None:
    """Run *coro* to completion, mapping fatal errors to CLI exit codes."""
    try:
        asyncio.run(coro)
    except (StartupError, LegacyDatabaseError) as exc:
        error_console.print(str(exc))
        raise typer.Exit(1) from exc
    except KeyboardInterrupt:
        raise typer.Exit(130) from None


def ask(
    question: str = typer.Argument(..., help="Question or task for Aria"),
    file: list[str] = typer.Option(
        [], "--file", "-f", help="Attach a file (repeatable)"
    ),
    thread: str | None = typer.Option(
        None, "--thread", "-t", help="Resume an existing thread id"
    ),
    user: str = typer.Option("local", "--user", help="Local user identifier"),
    json_output: bool = typer.Option(
        False, "--json", help="Emit one NDJSON event per line"
    ),
    no_stream: bool = typer.Option(
        False, "--no-stream", help="Print only the final markdown answer"
    ),
    knowledge: bool = typer.Option(
        False, "--knowledge", help="Ground the answer in the knowledge hub"
    ),
    enhance: bool = typer.Option(
        False, "--enhance", help="Enhance the prompt before running"
    ),
    show_thinking: bool = typer.Option(
        False, "--show-thinking", help="Stream the model's thinking"
    ),
) -> None:
    """Run one turn and exit."""

    async def _main() -> None:
        await startup(console_logs=False, progress=_startup_progress)
        engine: ConversationEngine | None = None
        try:
            store = get_state().store
            assert store is not None
            engine = ConversationEngine(store)
            user_record = await asyncio.to_thread(store.get_or_create_user, user)
            conversation = await asyncio.to_thread(
                _resolve_conversation,
                store,
                user_record,
                thread_id=thread,
                continue_=False,
            )
            processed, images = await asyncio.to_thread(
                process_attachments, tuple(file), conversation.id
            )
            modes = [
                mode
                for mode, on in (("knowledge", knowledge), ("enhance", enhance))
                if on
            ]
            request = TurnRequest(
                thread_id=conversation.id,
                user_id=user_record.identifier,
                text=question,
                command=",".join(modes) or None,
                attachment_paths=tuple(processed),
                image_data=tuple(images),
            )
            renderer = _Renderer(
                json_mode=json_output,
                show_thinking=show_thinking,
                no_stream=no_stream,
                show_thread=True,
            )
            await _run_engine(engine, request, renderer)
        finally:
            # Setup failures (bad --thread, unreadable attachment) must
            # still tear the runtime down, not leak runtime services and the store.
            if engine is not None:
                await engine.close()
            await shutdown()
        if renderer.failed:
            raise typer.Exit(1)

    _run_async(_main())


def _print_thread_list(store: ConversationStore, user: UserRecord) -> None:
    conversations = store.list_conversations(user.id, limit=30)
    if not conversations:
        console.print("[dim]No threads yet — /new starts one.[/dim]")
        return
    table = Table(title="Threads", show_lines=False)
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Title")
    table.add_column("Updated", style="dim")
    for conversation in conversations:
        # Full id: /resume needs the exact key, so a truncated display
        # would force the user to re-list threads to recover it.
        table.add_row(conversation.id, conversation.title, conversation.updated_at)
    console.print(table)


def _print_jobs() -> None:
    from aria.core.jobs import elapsed, list_jobs

    jobs = list_jobs()
    if not jobs:
        console.print("[dim]No background jobs running.[/dim]")
        return
    for job in jobs:
        state = "[cyan]running[/cyan]" if job.running else "[dim]exited[/dim]"
        console.print(
            f"{state} [bold]{job.name}[/bold] {elapsed(job)} [dim]{job.command}[/dim]"
        )


def _chat_help() -> None:
    console.print(
        "[bold]Commands[/bold]\n"
        "  /new                start a new thread\n"
        "  /resume <id>        switch to a thread (full id from /threads)\n"
        "  /threads            list threads\n"
        "  /attach <path>      attach a file to the next turn\n"
        "  /knowledge          ground the next turn in the knowledge hub\n"
        "  /enhance            enhance the next prompt\n"
        "  /research <query>   run the deep-research pipeline\n"
        "  /jobs               list background jobs\n"
        "  /quit               exit\n"
        "  /help               show this help"
    )


async def _chat_loop(
    *,
    initial_thread: str | None,
    continue_: bool,
    user_id: str,
    show_thinking: bool,
) -> None:
    await startup(console_logs=False, progress=_startup_progress, start_background=True)
    engine: ConversationEngine | None = None
    try:
        store = get_state().store
        assert store is not None
        engine = ConversationEngine(store)
        user = await asyncio.to_thread(store.get_or_create_user, user_id)
        conversation = await asyncio.to_thread(
            _resolve_conversation,
            store,
            user,
            thread_id=initial_thread,
            continue_=continue_,
        )

        # Lazy: version import stays off the module-import critical path.
        from aria import __version__

        console.print(
            f"[bold]Aria[/bold] {__version__} · [dim]thread {conversation.id[:8]} · "
            f"{conversation.title}[/dim]"
        )
        messages = await asyncio.to_thread(store.get_messages, conversation.id)
        for message in messages:
            if not message.content:
                continue
            console.print(
                f"\n[bold]{'You' if message.role == 'user' else 'Aria'}[/bold]"
            )
            console.print(Markdown(message.content))
        if messages:
            console.print()
        console.print("[dim]Type /help for commands.[/dim]")

        history_path = Data.path / "history"
        history_path.parent.mkdir(parents=True, exist_ok=True)
        session = PromptSession(history=FileHistory(str(history_path)))
        attachments: list[str] = []
        knowledge_next = False
        enhance_next = False
        research_next = False
        turn_task: asyncio.Task[None] | None = None

        try:
            while True:
                try:
                    # Ctrl+C at the prompt cancels a running turn (or interrupts
                    # the wait); a second consecutive Ctrl+C exits the REPL.
                    # patch_stdout keeps streamed output on a running turn from
                    # corrupting the active prompt line.
                    with patch_stdout():
                        line = await session.prompt_async("you> ")
                except EOFError:
                    break
                except KeyboardInterrupt:
                    if turn_task is not None and not turn_task.done():
                        turn_task.cancel()
                        # The done callback reports real failures; here only
                        # wait for shutdown.
                        await asyncio.gather(turn_task, return_exceptions=True)
                        status_console.print("[dim]turn cancelled[/dim]")
                        continue
                    break
                text = line.strip()
                if not text:
                    continue

                if turn_task is not None and not turn_task.done():
                    if text.startswith("/"):
                        status_console.print(
                            "[dim]A turn is running; wait for it or press Ctrl+C. "
                            "Type a message to steer it.[/dim]"
                        )
                        continue
                    if engine.steer(conversation.id, text):
                        status_console.print(
                            "[dim]sent · steering the current turn[/dim]"
                        )
                    else:
                        status_console.print(
                            "[red]could not steer the running turn[/red]"
                        )
                    continue

                if turn_task is not None and turn_task.done():
                    turn_task = None

                if text.startswith("/"):
                    command, _, arg = text.partition(" ")
                    command = command.lower()
                    arg = arg.strip()
                    if command in {"/quit", "/exit"}:
                        break
                    if command == "/help":
                        _chat_help()
                        continue
                    if command == "/new":
                        conversation = await asyncio.to_thread(
                            store.create_conversation, user.id
                        )
                        console.print(
                            f"[dim]started new thread {conversation.id[:8]} · "
                            "untitled[/dim]"
                        )
                        continue
                    if command == "/threads":
                        await asyncio.to_thread(_print_thread_list, store, user)
                        continue
                    if command == "/resume":
                        if not arg:
                            console.print("[red]usage: /resume <thread id>[/red]")
                            continue
                        found = await asyncio.to_thread(store.get_conversation, arg)
                        if found is None or (
                            found.user_id is not None and found.user_id != user.id
                        ):
                            console.print(f"[red]thread not found: {arg}[/red]")
                            continue
                        conversation = found
                        console.print(
                            f"[dim]thread {conversation.id} · {conversation.title}[/dim]"
                        )
                        continue
                    if command == "/attach":
                        if not arg:
                            console.print("[red]usage: /attach <path>[/red]")
                            continue
                        attachments.append(arg)
                        console.print(f"[dim]attached {arg} to the next turn[/dim]")
                        continue
                    if command == "/knowledge":
                        knowledge_next = True
                        console.print(
                            "[dim]knowledge hub grounding enabled for the next turn[/dim]"
                        )
                        continue
                    if command == "/enhance":
                        enhance_next = True
                        console.print(
                            "[dim]prompt enhancement enabled for the next turn[/dim]"
                        )
                        continue
                    if command == "/jobs":
                        await asyncio.to_thread(_print_jobs)
                        continue
                    if command == "/research":
                        if not arg:
                            console.print("[red]usage: /research <question>[/red]")
                            continue
                        text = arg
                        research_next = True
                    else:
                        console.print(f"[red]unknown command: {command}[/red]")
                        continue

                processed, images = await asyncio.to_thread(
                    process_attachments, tuple(attachments), conversation.id
                )
                # Turn modes compose: research, knowledge, and enhancement can
                # all apply to one turn; none is silently dropped.
                modes = [
                    mode
                    for mode, on in (
                        ("research", research_next),
                        ("knowledge", knowledge_next),
                        ("enhance", enhance_next),
                    )
                    if on
                ]
                research_next = False
                knowledge_next = False
                enhance_next = False
                request = TurnRequest(
                    thread_id=conversation.id,
                    user_id=user.identifier,
                    text=text,
                    command=",".join(modes) or None,
                    attachment_paths=tuple(processed),
                    image_data=tuple(images),
                )
                attachments.clear()
                renderer = _Renderer(show_thinking=show_thinking)
                turn_task = asyncio.ensure_future(
                    _run_engine(engine, request, renderer)
                )
                turn_task.add_done_callback(_report_turn_failure)
        finally:
            if turn_task is not None and not turn_task.done():
                turn_task.cancel()
                await asyncio.gather(turn_task, return_exceptions=True)
    finally:
        # Setup failures (bad --thread, user lookup) must still tear the
        # runtime down, not leak runtime services and the store.
        if engine is not None:
            await engine.close()
        await shutdown()


def _report_turn_failure(task: asyncio.Task[None]) -> None:
    """Surface a background REPL turn failure without crashing the prompt."""
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        status_console.print(f"[red]turn failed: {exc}[/red]")


async def _tui_loop(
    *,
    initial_thread: str | None,
    continue_: bool,
    user_id: str,
) -> None:
    # Lazy: cli→tui is the sanctioned adapter launch path (see the
    # dependency-direction carve-out in docs/coding-standards.md §5).
    from aria.tui import run_tui

    await startup(console_logs=False, progress=_startup_progress, start_background=True)
    engine: ConversationEngine | None = None
    try:
        store = get_state().store
        assert store is not None
        engine = ConversationEngine(store)
        user = await asyncio.to_thread(store.get_or_create_user, user_id)
        conversation = await asyncio.to_thread(
            _resolve_conversation,
            store,
            user,
            thread_id=initial_thread,
            continue_=continue_,
        )
        await run_tui(engine, store, user, conversation)
    finally:
        # Setup failures (bad --thread, user lookup) must still tear the
        # runtime down, not leak runtime services and the store.
        if engine is not None:
            await engine.close()
        await shutdown()


def chat(
    thread: str | None = typer.Option(
        None, "--thread", "-t", help="Resume an existing thread id"
    ),
    continue_: bool = typer.Option(
        False, "--continue", "-c", help="Resume the most recent thread"
    ),
    user: str = typer.Option("local", "--user", help="Local user identifier"),
    plain: bool = typer.Option(
        False, "--plain", help="Use the inline Rich REPL instead of the TUI"
    ),
    show_thinking: bool = typer.Option(
        False, "--show-thinking", help="Stream the model's thinking (plain mode)"
    ),
) -> None:
    """Start an interactive chat session."""
    if plain or not sys.stdout.isatty():
        _run_async(
            _chat_loop(
                initial_thread=thread,
                continue_=continue_,
                user_id=user,
                show_thinking=show_thinking,
            )
        )
        return
    _run_async(
        _tui_loop(
            initial_thread=thread,
            continue_=continue_,
            user_id=user,
        )
    )

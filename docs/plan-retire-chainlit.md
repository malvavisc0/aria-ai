# Plan: Retire Chainlit and Make Aria CLI/TUI-First

**Status:** Proposal
**Date:** 2026-12-02 (fact-checked against the codebase and upstream on the same date)
**Target release:** v0.5.0 (breaking; current version is 0.4.3)
**Supersedes:** the retired Chainlit web UI (formerly documented in `docs/message-pipeline.md` and `docs/web-ui-initialization.md`)
**Design companion:** TUI mockups and interaction design in `docs/tui-mockups.md`

> **Update 2026-12-03 — workers removed.** The worker system this plan carries forward (`ax worker`, `aria.supervision`, `core/workers.py`, `WorkerUpdate`, the TUI Tasks panel, `/tasks`, and the planner/scratchpad tools only workers used) has been deleted. Long-running work is now a background job started with `ax processes start`: it returns immediately, survives the turn and Aria exiting, and shows in the TUI session panel. Worker references below are historical.

---

## 0. Executive Summary

Chainlit — the framework behind Aria's chat UI — has been archived upstream and will never receive another fix. Aria's only conversational surface today is that web UI: the `aria` and `ax` commands are scriptable but not chatty, and the desktop app is just a launcher for the web server. This plan replaces the browser UI with a first-class terminal experience (a full-screen Textual TUI plus a plain REPL), deletes Chainlit and the PySide6 desktop GUI, and starts over with a clean conversation database.

Aria is a general-purpose assistant — research, reports, code review, experiments — not a coding agent. The TUI is designed answer-first, with evidence and artifacts visible, not diff-first. Code is one kind of material, not the frame.

In plain terms, for each audience:

- **End users** get `aria chat` (a terminal assistant) and `aria ask` (one-shot questions). The browser goes away; an optional headless API stays for Docker/remote setups. Chat history from the old version is **not** carried over — the new version refuses to start on an old database and tells you how to reset. Audio is a file-in/file-out affair through tools (transcribe a recording, read a summary aloud) — there is no microphone mode.
- **Operators** keep `aria server` (now managing an API process instead of Chainlit), Docker support, and the vLLM/browser/voice lifecycle. `aria-gui` is removed.
- **Developers** get a UI-agnostic engine (`aria.core`) that emits a typed event stream; the TUI, the plain CLI, and the API are all thin consumers of the same events. The agent loop, tools, `ax` dispatcher, memory, and workers are untouched.

The shortest safe path is: **extract the core → ship plain `aria chat`/`aria ask` → start from a fresh database → delete Chainlit and PySide6 → add the Textual TUI as the flagship UX.**

### Terminology

This plan uses **thread** for one persisted conversation, consistently everywhere: CLI `aria threads`, API `/v1/threads`, event field `thread_id`, database table `threads`. The component that executes one user turn is the **engine** (`ConversationEngine`). "Web UI" always means the Chainlit app being retired.

### Non-goals

- Rewriting the agent loop, tool registry, `ax` dispatcher, memory/vector store, or worker system. They are already UI-agnostic and stay.
- Adopting LangGraph, CrewAI, or another agent framework.
- Building a React/Next.js frontend.
- Forking or vendoring Chainlit.
- A coding-agent UI: no repo map, diff-first review, patch staging, or embedded terminal. A diff can be an artifact; code review is one workflow among many, not the product identity.
- A microphone mode (push-to-talk, live voice chat) in the TUI. Audio enters and leaves as files via the `ax voice` tools instead.
- Removing `aria server` entirely; Docker and remote GPU use need a long-running process.

---

## 1. Decision Summary

| Decision | Choice |
|----------|--------|
| Chainlit | **Retire.** The upstream repository was archived on 2026-10-15. `uv.lock` resolves `chainlit==2.12.0`, the final release (published 2026-08-25); Phase 0 pins that version explicitly in `pyproject.toml`. |
| Primary interface | **Interactive CLI/TUI**: **Textual** for the full-screen TUI, **Rich + prompt_toolkit** for the plain REPL and one-shot commands. |
| Command layer | Keep **Typer** for `aria` and `ax`; no new CLI framework. |
| Native desktop GUI | **Remove the PySide6 GUI** (`aria-gui`, the `[gui]` extra, `src/aria/gui/`). It is a management shell around the web UI and duplicates the CLI. |
| Built-in web UI | **Do not rebuild one in v0.5.** Keep an optional headless API (`aria serve`) for Docker/remote use. If a browser UI is ever required again, use **NiceGUI** (built-in) or **Open WebUI** (external). |
| Persistence | Replace the Chainlit-shaped SQLite data layer with a native thread store. **No migration, no backward compatibility:** the new release starts from a fresh database. |
| Architecture | Extract a UI-agnostic `aria.core` engine that emits a typed event stream; every frontend (TUI, plain CLI, API) consumes the same events. |

---

## 2. Why Retire Chainlit Now

1. **Upstream is archived.** The GitHub repository banner reads "This repository was archived by the owner on Oct 15, 2026. It is now read-only." The [project-status page](https://docs.chainlit.io/get-started/project-status) states that no active maintenance, bug fixes, security updates, or support are provided. `chainlit==2.12.0` (2026-08-25) is the last release and there will be no successor.

2. **It is the only place a conversation can happen.** `aria` and `ax` are command-oriented; users who want a chat must run `aria server start` and open a browser. The desktop GUI only launches and manages that server.

3. **It is a large, security-sensitive dependency.** Chainlit pulls in FastAPI, Starlette, Uvicorn, python-socketio, python-multipart, PyJWT, `mcp`, `aiofiles`, `literalai`, and more (23 direct dependencies in `uv.lock`). An archived framework will never patch those integration points again.

4. **It owns the data model.** The `users`/`threads`/`steps`/`elements`/`feedbacks` tables (`src/aria/db/models.py`) and the `StepDict`/`ThreadDict`/`ElementDict` types are Chainlit contracts. Keeping them after removing Chainlit would preserve the worst of the coupling.

5. **The rewrite cost only grows.** The web layer is ~4.2k lines of source, ~4.1k lines of tests, and ~0.9k lines of Chainlit-specific DB code. Every new feature wired through `cl.Message`, `cl.Step`, or `cl.user_session` makes the eventual rewrite bigger.

---

## 3. What Chainlit Actually Does in Aria (Code Inventory)

Counts below were verified against the working tree on 2026-12-02.

### 3.1 Volume

| Area | Files | Lines | Notes |
|------|-------|-------|-------|
| `src/aria/web/` + `web_ui.py` + `helpers/ui.py` | 22 | ~4,233 | Chat pipeline, rendering, lifecycle, audio, MCP bridge calls |
| `src/aria/web/tests/` | 16 | ~4,060 | Heavily mock Chainlit types (includes one helper module) |
| `src/aria/db/` Chainlit-specific | 3 | ~936 | `layer.py` (537), `local_storage_client.py` (201), `models.py` (198) |
| `src/aria/gui/` | 30 | ~5,489 | PySide6 management GUI; ~1,191 lines of generated UI code (`gui/ui/*.py`) |
| Files importing `chainlit` | 29 | 52 import lines | 20 production files, 9 test files |

### 3.2 Feature / module map

| Concern | Current location | Chainlit coupling | Target |
|---------|------------------|-------------------|--------|
| Entrypoint / hook registration | `src/aria/web_ui.py` | `@cl.on_app_startup`, `@cl.on_message`, `@cl.data_layer`, `@cl.password_auth_callback`, `@cl.on_chat_*`, `@cl.on_audio_*`, `@cl.set_starters` | Delete. `aria.core` runtime + TUI/API entrypoints. |
| App state | `src/aria/web/state.py` | None (plain Pydantic), but lives under `web/` | Move to `aria/core/state.py`; keep the same required fields. |
| Startup / shutdown | `src/aria/web/lifecycle.py` | Imports `chainlit.config.FILES_DIRECTORY` (`:138`); starts vLLM, embeddings, DB, browser, voice, knowledge hub | Move to `aria/core/lifecycle.py`; drop the Chainlit files dir; keep the ordering. |
| Storage route | `src/aria/web/startup_infra.py` | `from chainlit.server import app` (`:27`) and inserts a `/storage/...` route into its Starlette router (`:55`) | Optional API route; CLI/TUI use local paths directly. |
| Auth | `src/aria/web/hooks.py::auth_callback_handler` | `cl.User` | Core `UserStore.authenticate`; API uses bearer/session; CLI uses a local user. |
| Data layer | `src/aria/db/layer.py`, `local_storage_client.py`, `models.py` | `SQLAlchemyDataLayer`, `StepDict`, `ThreadDict`, `ElementDict`, `PersistedUser` | Native `ThreadStore` + `ArtifactStore`; fresh schema, no compatibility layer. |
| Thread lifecycle | `src/aria/web/hooks.py` (`on_chat_start/end/resume`) | `cl.user_session`, `cl.context.session.thread_id`, `cl.context.emitter` | Engine session state; TUI thread sidebar. |
| Message pipeline | `src/aria/web/message_pipeline.py` | `cl.Message`, `cl.ErrorMessage`, `cl.user_session` | `ConversationEngine.run_turn()` yielding events. |
| Prompt building | `src/aria/web/prompt_builder.py` | `cl.Message`, `message.command`, `message.elements` | `core/prompt.py` accepting a `TurnRequest` with `command`, `attachment_paths`, `image_data`. |
| Streaming | `src/aria/web/streaming.py` | `cl.Step`, `cl.Message.stream_token` | `core/streaming.py` emitting `ThinkingDelta`, `AnswerDelta`, `ToolCallStarted/Finished`. |
| Rendering / artifacts | `src/aria/web/rendering.py` | `cl.Image`, `cl.Pdf`, `cl.Text`, `cl.File` | `core/render.py` returning `Artifact` records (path/URL/mime/name/display). |
| Citations | `src/aria/web/citations.py` | `cl.Pdf`, `cl.Text` | `core/citations.py` returning `Citation` records; frontends render. |
| Attachments | `src/aria/web/attachments.py` | `cl.Message.elements` | `core/attachments.py` accepting paths/bytes; TUI `/attach` and `aria ask --file`. |
| History / memory | `src/aria/web/session.py`, `history.py` | `ThreadDict`, `cl.user_session` | `core/memory.py`, `core/history.py` over native messages. |
| Thread titling | `src/aria/web/thread_titler.py` | `cl.context.emitter.emit("first_interaction")` | `core/title.py` persists and emits `ThreadRenamed`. |
| Worker supervision | `src/aria/web/tasklist.py`, `supervisor.py` | `cl.TaskList`, `cl.Task`, `cl.user_session` | `core/workers.py` over existing `aria.supervision`; TUI Tasks panel (workers internally). |
| Voice | Mic capture in `src/aria/web/hooks.py` (`on_audio_*`, `process_audio`, `audioop` RMS); agent tool `ax voice transcribe` in `src/aria/tools/voice/functions.py` | Mic path: `cl.InputAudioChunk`, `cl.Audio`, `cl.user_session`. The tool only needs the whisper manager. | **Delete the mic path** with the web UI. Keep and extend the tool family: `ax voice transcribe` (audio → text) plus new `ax voice synthesize` (text → audio artifact), served by the existing `aria.server.voice` managers (`WhisperCppManager`, `KokoroManager`) started from `aria.core.lifecycle`. |
| MCP | `src/aria/tools/mcp_bridge/__init__.py` | `chainlit.session.McpSession`, `cl.context.session.mcp_sessions` | New session-scoped `McpRegistry` (contextvar); config in `~/.aria/mcp.json`. |
| Starters / commands | `src/aria/web/starters.py`, `web/hooks.py` | `cl.Starter`, `cl.context.emitter.set_commands` | TUI slash-command palette + use-case starters (Research, Report, Review, Experiment). |
| Chainlit config/assets | `src/aria/.chainlit/config.toml`, `chainlit.md`, `public/` | Chainlit config, custom CSS, avatars | Delete config/welcome; keep brand assets under `assets/`. |
| Init / bootstrap | `src/aria/initializer.py`, `bootstrap/__init__.py`, `server/manager.py` | Copies `.chainlit/`, rewrites `config.toml`, sets `CHAINLIT_APP_ROOT` | Remove; `ARIA_HOME` only; no UI config file. |
| Server manager | `src/aria/server/manager.py` | `chainlit run --host ... web_ui.py` (`:374`), `CHAINLIT_APP_ROOT` (`:430`, `:469`) | Launch `aria serve` / API process instead. |
| GUI | `src/aria/gui/` | PySide6; launches the Chainlit server | Delete. |
| Test hack | `conftest.py` | Patches `inspect.unwrap` for Chainlit's lazy `__getattr__` + PySide6 | Delete once both are gone. |

Five web modules are already Chainlit-free and move nearly as-is (only their imports and docs change): `state.py`, `history.py`, `logging_setup.py`, `tracing.py`, and `vllm_lifecycle.py`. (`history.py` also needs its `aria.web.state` import retargeted.)

### 3.3 Transitive dependencies that must be made explicit

Chainlit currently supplies several packages that Aria uses directly. When Chainlit goes, these must be handled explicitly:

- `mcp` — imported by `src/aria/tools/mcp_bridge/__init__.py`. Add `mcp` to `[project].dependencies`.
- `aiofiles` — used by the Chainlit data layer and local storage client. If artifact storage remains async, add it directly; otherwise replace with `asyncio.to_thread`.
- `fastapi` / `uvicorn` / `starlette` — only needed if `aria serve` is retained.
- `python-multipart` — only needed if the API accepts multipart uploads.
- `pyjwt` — only needed if API auth uses JWTs.

A note on `audioop`: its only user is the mic-capture path in `src/aria/web/hooks.py` (RMS silence detection), which is deleted along with Chainlit. `audioop` is stdlib on Python 3.12 but was removed in 3.13 (PEP 594), and `audioop-lts` — mentioned in a comment there — is not declared anywhere today. Deleting the mic path removes the problem entirely: the `ax voice` tools talk to the whisper/kokoro HTTP servers and never touch `audioop`.

---

## 4. Parity Requirements

What the replacement must keep working, in priority order:

| # | Capability | Priority | Notes |
|---|------------|----------|-------|
| 1 | Streaming assistant answers | P0 | Token-level streaming, cancellation, partial-answer persistence. |
| 2 | Thinking + activity timeline | P0 | Collapsible thinking, step name/label/input/output, interleaved order, late results correlated by `tool_id`. |
| 3 | Thread persistence, resume, edit | P0 | Survive restart; resume memory from stored history; edit re-runs from the edited turn. |
| 4 | Prompt enhancement (`Enhance`) | P1 | Existing `PromptEnhancerAgent`; failure falls back to the original prompt. |
| 5 | Knowledge grounding (`Knowledge`) | P1 | Existing `KnowledgeHubIndexer`; inject untrusted excerpts. |
| 6 | File/image attachments | P1 | Copy into `<workspace>/uploads`; vision descriptions when enabled. |
| 7 | Citations + local artifacts | P1 | Server-side URL fetch with SSRF guard; show text/PDF/image/file. |
| 8 | MCP servers (stdio + remote) | P1 | Must work in CLI/TUI, not only inside a Chainlit session. |
| 9 | Worker spawn + live supervision | P1 | Existing `watch_worker` stream; TUI task list; `ax worker watch`. |
| 10 | Audio in / audio out as tools | P2 | `ax voice transcribe` (audio file → text) already exists; add `ax voice synthesize` (text → audio artifact). No microphone mode. Do not block retirement. |
| 11 | Multi-user / auth | P2 | CLI is local-first; keep `users` for API/web if retained. |
| 12 | Remote / browser access | P2 | Optional `aria serve`; no built-in UI in v1. |
| 13 | Starters / recipes + slash commands | P3 | Nice-to-have in TUI: Research, Report, Review, Experiment starter prompts. |

---

## 5. Alternatives Evaluated

### 5.1 CLI / TUI stack

| Option | Fit | Pros | Cons |
|--------|-----|------|------|
| **Typer + Rich + prompt_toolkit** | **High for plain CLI/REPL** | Typer and Rich are already in the dependency tree; prompt_toolkit is a small, mature addition; fast; scriptable; works over SSH; excellent Markdown/tables/syntax rendering; easy tests with `CliRunner` | No full-screen layout; manual widget composition |
| **Textual** | **High for full TUI** | Active project (v8.x as of late 2026); async-first; CSS layout; rich widgets; streaming Markdown via `Markdown.append` (since v4, "The Streaming Release"); testable with `Pilot`; can run in a browser via Textual Web | New dependency; terminal-only UX; full-screen apps need a plain fallback |
| urwid | Medium | Lightweight; mature | Older API; smaller ecosystem; sync-oriented |
| Go Bubble Tea / Rust Ratatui | Low | Fast single binaries | Would require rewriting the Python agent core or a split-process protocol; large scope |
| Clone an existing agent CLI (aider/gptme/Open Interpreter) | Low | Proven UX ideas | Not a library; adopting one means adopting its agent loop, tools, and model assumptions |

**Recommendation: a layered stack.**

- **Typer** for `aria` and `ax` command parsing (already used).
- **Rich + prompt_toolkit** for `aria ask` (one-shot) and `aria chat --plain` (inline REPL). This is the automation/SSH path.
- **Textual** for `aria chat` (the default interactive experience when stdout is a TTY). This is the flagship UX: streaming Markdown, an activity/thinking timeline, a thread sidebar, a live Tasks panel, and keybindings.
- No third-party "agent CLI framework"; the agent loop already exists in `aria.llm` / `aria.agents`.

Why Textual over a pure REPL: Aria's value is not just the answer — it is the visible thinking/activity/task timeline. Textual gives us widgets, focus management, CSS, and async streaming without building a browser frontend. Textual's `Pilot` also makes TUI tests deterministic, which matters because the current web layer carries ~4k lines of UI tests.

### 5.2 Web / GUI replacement

| Option | Fit | Pros | Cons |
|--------|-----|------|------|
| **Remove the web UI entirely** | **Best for v1** | Smallest surface; local-first; no auth/multi-user/security burden; fastest retirement | No browser access; Docker becomes API-only unless `aria serve` is kept |
| **FastAPI + SSE/AG-UI, no bundled frontend** | **Best optional path** | Reuses the core event stream; standard protocol; any future client; Docker/remote works | Protocol + API work; no UI until a client is built |
| NiceGUI | Medium | Python-only; chat components; FastAPI integration; much less work than React | Multi-user state, auth, and long-running task handling must be built; another framework to maintain |
| Open WebUI (external) | Medium | Mature UI, auth, multi-user, active; supports OpenAI-compatible backends | Needs an OpenAI-compatible adapter; loses Aria's activity-step timeline and custom commands unless encoded in message content |
| LibreChat (external) | Medium | Mature, multi-provider | Same adapter/parity issue; heavier deployment |
| Streamlit / Gradio | Low | Fast prototypes | Rerun model fights stateful chat; weak persistence; poor custom agent UX |
| Fork/vendor Chainlit | Low | No immediate rewrite | Archived upstream; security and maintenance burden; you own the fork |

**Recommendation:**

1. **Remove the PySide6 GUI.** Once the web UI is gone it has no reason to exist. The CLI already covers server, users, models, settings, logs, and preflight; the TUI covers chat.
2. **Do not ship a built-in web UI in v0.5.** Make the CLI/TUI the product. This keeps the retirement scope bounded.
3. **Keep an optional headless API** (`aria serve`) for Docker and remote GPU boxes:
   - `GET /health`
   - `POST /v1/threads`, `GET /v1/threads`, `DELETE /v1/threads/{id}`
   - `POST /v1/threads/{id}/messages` → SSE event stream
   - Optional `POST /v1/chat/completions` OpenAI-compatible adapter for Open WebUI/LibreChat.
4. **If a browser UI becomes a hard requirement later**, prefer **NiceGUI** for a built-in UI (shares the Python core) or **Open WebUI** for an external one (zero UI code, reduced parity). Do not fork Chainlit.

---

## 6. Target Architecture

### 6.1 Layering

```mermaid
flowchart TB
    subgraph Clients
        TUI[Textual TUI<br/>aria chat]
        REPL[Plain REPL + one-shot<br/>aria chat --plain / aria ask]
        API[Optional FastAPI<br/>aria serve]
        EXT[Optional external UI<br/>Open WebUI / NiceGUI]
    end

    subgraph Core[aria.core]
        ENGINE[ConversationEngine<br/>run_turn / resume / edit]
        EVENTS[Typed event stream]
        PROMPT[Prompt builder]
        STREAM[Agent stream adapter]
        RENDER[Artifacts + citations]
        STORE[ThreadStore<br/>SQLite]
        MEMORY[Memory + history]
        MCP[McpRegistry<br/>session-scoped]
        WORKERS[Worker supervision]
    end

    subgraph Existing[Existing core]
        LLM[aria.llm / agents]
        TOOLS[aria.tools / ax]
        SUP[aria.supervision]
        SRV[aria.server<br/>vLLM / browser / voice]
        CFG[aria.config]
    end

    TUI --> ENGINE
    REPL --> ENGINE
    API --> ENGINE
    EXT --> API
    ENGINE --> EVENTS
    ENGINE --> PROMPT
    ENGINE --> STREAM
    ENGINE --> RENDER
    ENGINE --> STORE
    ENGINE --> MEMORY
    ENGINE --> MCP
    ENGINE --> WORKERS
    STREAM --> LLM
    PROMPT --> TOOLS
    WORKERS --> SUP
    ENGINE --> SRV
    ENGINE --> CFG
```

The rule this picture encodes: **the engine never imports a UI library.** It emits data; frontends render it.

### 6.2 Proposed package layout

```
src/aria/
├── core/
│   ├── __init__.py
│   ├── state.py          # Runtime state (moved from web/state.py)
│   ├── lifecycle.py      # Startup/shutdown for CLI, TUI, and API
│   ├── engine.py         # ConversationEngine: run_turn/resume/edit
│   ├── events.py         # TurnEvent dataclasses
│   ├── prompt.py         # Prompt building (enhance/files/images/MCP/knowledge)
│   ├── streaming.py      # Agent event -> TurnEvent translation
│   ├── render.py         # Answer text -> artifacts + citations
│   ├── citations.py      # SSRF-guarded URL fetch
│   ├── attachments.py    # File/image handling (no UI types)
│   ├── history.py        # Sanitize/trim/restore chat history
│   ├── memory.py         # BackgroundFlushMemory wiring
│   ├── title.py          # Thread title generation
│   ├── workers.py        # Worker supervision event stream
│   ├── mcp.py            # Session-scoped MCP registry
│   └── store/
│       ├── models.py     # Native SQLAlchemy models (incl. User)
│       ├── auth.py       # Password hashing (moved from aria/db/auth.py)
│       └── store.py      # ThreadStore protocol + SQLite impl
├── tui/
│   ├── app.py
│   ├── recipes.py        # Use-case starter prompts (research/report/review/experiment)
│   ├── widgets/
│   │   ├── chat.py
│   │   ├── timeline.py
│   │   ├── threads.py
│   │   ├── workers.py
│   │   └── status.py
│   └── __init__.py
├── cli/
│   ├── chat.py           # aria chat (TUI default, --plain REPL)
│   ├── ask.py            # aria ask (one-shot, --json, --stream)
│   ├── threads.py        # aria threads list/show/export/delete
│   └── ...               # existing commands stay
├── api/                  # optional
│   ├── server.py         # FastAPI app + SSE
│   ├── openai.py         # Optional OpenAI-compatible adapter
│   └── auth.py
├── web/                  # DELETED
├── gui/                  # DELETED
└── ...
```

### 6.3 Event contract

The engine must not know about Textual, Rich, or FastAPI. It emits frozen dataclasses:

```python
from dataclasses import dataclass, field

@dataclass(frozen=True)
class TurnRequest:
    thread_id: str
    user_id: str
    text: str
    command: str | None = None          # "knowledge" | "enhance"
    attachment_paths: tuple[str, ...] = ()
    image_data: tuple[ImageInput, ...] = ()
    is_edit: bool = False

@dataclass(frozen=True)
class TurnStarted:
    thread_id: str
    user_message_id: str
    assistant_message_id: str

@dataclass(frozen=True)
class ThinkingDelta:
    text: str

@dataclass(frozen=True)
class AnswerDelta:
    text: str

@dataclass(frozen=True)
class ToolCallStarted:
    tool_id: str
    name: str
    label: str
    arguments: dict[str, Any] = field(hash=False)

@dataclass(frozen=True)
class ToolCallFinished:
    tool_id: str
    output: str | dict[str, Any] = field(hash=False)
    is_error: bool

@dataclass(frozen=True)
class ArtifactCreated:
    artifact: Artifact   # local path or fetched citation

@dataclass(frozen=True)
class WorkerUpdate:
    view: WorkerView    # existing aria.supervision.snapshot.WorkerView

@dataclass(frozen=True)
class ThreadRenamed:
    thread_id: str
    title: str

@dataclass(frozen=True)
class TurnFinished:
    answer_text: str
    tools_called: tuple[str, ...]   # tuple, not list: keeps the event hashable
    has_thinking: bool
    metadata: dict[str, Any] = field(hash=False)   # excluded from hash

@dataclass(frozen=True)
class TurnFailed:
    error: str
    user_message: str
```

Hashability note: only immutable fields participate in `hash()`; dict payloads are
excluded with `field(hash=False)`. If an event payload gains another mutable field,
mark it the same way. Events are streamed rather than used as dict keys, so this is
defensive, not a hard requirement.

Engine API:

```python
class ConversationEngine:
    async def run_turn(self, request: TurnRequest) -> AsyncIterator[TurnEvent]: ...
    async def resume(self, thread_id: str) -> ThreadState: ...
    async def edit_and_rerun(
        self, thread_id: str, message_id: str, new_text: str
    ) -> AsyncIterator[TurnEvent]: ...
    async def delete(self, thread_id: str) -> None: ...
```

This replaces `on_message_handler` + `stream_agent_response`. The logic currently in `message_pipeline.py` (state gate, workflow init, stream/finalize, fail turn) maps onto the engine one-to-one; the only change is that UI effects become yielded events.

### 6.4 Native persistence schema

Fresh schema, no compatibility layer, no migration from the Chainlit tables. Define `User` in `aria/core/store/models.py` alongside the tables below, and move `aria/db/auth.py` (password hashing) next to it.

```
threads
  id TEXT PK
  user_id TEXT FK users.id
  title TEXT
  created_at TEXT
  updated_at TEXT
  metadata TEXT (JSON)

messages
  id TEXT PK
  thread_id TEXT FK threads.id ON DELETE CASCADE
  role TEXT            -- user | assistant
  content TEXT
  created_at TEXT
  metadata TEXT (JSON) -- processed, tools_called, has_thinking, error, ...

tool_runs
  id TEXT PK
  message_id TEXT FK messages.id ON DELETE CASCADE
  tool_id TEXT
  name TEXT
  label TEXT
  arguments TEXT (JSON)
  output TEXT
  is_error INTEGER
  created_at TEXT

artifacts
  id TEXT PK
  message_id TEXT FK messages.id ON DELETE CASCADE
  kind TEXT            -- image | pdf | text | file | citation
  name TEXT
  path TEXT            -- local storage path (preferred)
  url TEXT             -- remote citation URL
  mime TEXT
  size INTEGER
  created_at TEXT

feedback
  id TEXT PK
  message_id TEXT FK messages.id ON DELETE CASCADE
  value INTEGER
  comment TEXT
  created_at TEXT
```

(Plus a fresh `users` table; `aria users add` re-creates accounts after the clean break.)

Clean-break rules:

- Table names are new where they would collide or carry Chainlit semantics (`messages`, `tool_runs`, `artifacts`, `feedback`). The `threads` and `users` names are reused because they are the honest names — which is exactly why the legacy guard must **not** key on them.
- On startup, detect a legacy database by the Chainlit-only tables `steps`, `elements`, or `feedbacks`. If any exists in `aria.db`, abort with a clear message: delete `~/.aria/db/aria.db` and `~/.aria/db/chromadb/` (or use a fresh `ARIA_HOME`) before running the new version.
- Do not read, rename, or map legacy rows. Do not ship a migration command.

### 6.5 MCP session registry

Today `resolve_session()` only works inside a Chainlit request because it reads `cl.context.session.mcp_sessions`. Replace it with a session-scoped registry:

```python
# aria/core/mcp.py
_current: ContextVar[McpRegistry | None] = ContextVar("aria_mcp_registry", default=None)

class McpRegistry:
    async def connect_all(self, config: McpConfig) -> None: ...
    async def connect(self, name: str) -> None: ...
    async def disconnect(self, name: str) -> None: ...
    def connected_names(self) -> list[str]: ...
    def session(self, name: str) -> ClientSession | None: ...
    async def list_tools(self, name: str) -> list[ToolInfo]: ...
    async def call_tool(self, name: str, tool: str, args: dict) -> CallToolResult: ...
```

- The engine creates/enters a registry for each turn (or per thread) and sets the contextvar.
- `aria.tools.mcp_bridge` reads the registry instead of Chainlit.
- `aria mcp add/remove/list` writes `~/.aria/mcp.json` instead of `$ARIA_HOME/.chainlit/config.toml` (where it lives today, see `src/aria/cli/mcp.py`).
- Stdio and remote (`sse` / `streamable-http`) servers both work in CLI/TUI.
- Worker processes do not inherit MCP sessions; they use the `ax mcp` path only when explicitly configured. Document this.

### 6.6 Runtime lifecycle

`aria/core/lifecycle.py` is `web/lifecycle.py` minus Chainlit. The current startup order (verified in `on_app_startup_handler`) carries over unchanged:

1. Critical infra: logging, database, storage sweep.
2. Embeddings load (concurrent with vLLM).
3. vLLM local start/adopt or remote probe.
4. Chat LLM client.
5. Vector DB + orphan collection cleanup.
6. Agent workflow + prompt enhancer.
7. Browser, voice, knowledge hub.
8. Mark startup complete.

The CLI/TUI runs this in-process (`aria chat` bootstraps once), or the API server owns it (`aria serve`). A `Runtime` object exposes `is_ready`, `run_turn`, `shutdown`, and the underlying managers. Reuse the existing `aria.server.lifecycle` helpers (`ensure_endpoint_reachable`, `wait_for_web_health`, `stop_server`); only the web-process-specific pieces change.

### 6.7 CLI/TUI UX

```text
aria ask "Summarize this PDF" --file report.pdf --json
aria chat                     # TUI when TTY; --plain for inline REPL
aria chat --continue          # resume most recent thread
aria chat --thread <id>
aria threads list
aria threads show <id>
aria threads export <id> --format md
ax worker watch <id>          # new `watch` in the existing ax worker family
aria serve --host 127.0.0.1 --port 9876
```

`ax worker` remains the agent-facing worker family (today: `spawn`, `list`, `status`, `logs`, `cancel`, `clean` — `watch` is added); an optional `aria worker` alias can expose the same commands to humans if we want every human command under one binary.

**TUI layout**

The full set of screen mockups — welcome, streaming turn, collapsed turn, threads/tasks, palette, artifacts/sources, audio, errors, plain REPL, one-shot, research brief, report draft, code review, experiment log — lives in **`docs/tui-mockups.md`**, along with the assistant-first positioning, inspiration survey (Claude/ChatGPT, Perplexity, NotebookLM, Notion AI, Crush, Claude Code, opencode, Codex CLI, Textual gallery), and the Textual widget mapping. The short version:

```
╭─ ARIA ─ model · endpoint · thread title ─────────────────────────────╮
│                                                                      │
│  You   research solid-state batteries                                │
│                                                                      │
│  Aria                                                                │
│    ▸ Thinking · 12s                                                  │
│    ✓ web search "solid-state battery 2026"      1.2s                 │
│    ✓ fetch nature.com/…/sst-review-2026         3.4s                 │
│                                                                      │
│    ## Solid-state batteries in 2026                                  │
│    Energy density has reached **400–500 Wh/kg** …                    │
│    ▌                                                                 │
│                                                                      │
├ Threads ────────────────┬ Tasks ─────────────────────────────────────┤
│ ▸ Today                 │ worker_ab12  Running 2/4                   │
│   • Solid-state …       │   ✓ web_search                             │
│   • Rust async …        │   ● analyze                                │
├─────────────────────────┴────────────────────────────────────────────┤
│ > /research /report /review /experiment /attach /tasks /quit         │
╰──────────────────────────────────────────────────────────────────────╯
```

**TUI widgets**

- Chat log with streaming Markdown (Textual's `Markdown.append`).
- Activity rows (thinking + steps), collapsed by default once a turn finishes; `Ctrl+O` expands. One line per step; no nested boxes around the answer.
- Thread sidebar (new/resume/rename/delete/export).
- Tasks panel driven by `watch_worker` (UI label "Tasks"; internal name worker).
- Artifacts/Sources panel with tabs; `o` opens, `c` copies, `e` exports. Audio artifacts are rows (name · duration · path) and open in the OS player — the TUI never requires audio playback.
- Composer with slash-command completion and `@path` file completion.
- Use-case starters/recipes: `/research`, `/report`, `/review`, `/experiment` (starter prompts, no engine changes).
- Status bar: model, endpoint health, token/context usage, MCP servers.
- Keybindings: `Ctrl+C` cancels the current turn (not exit), `Ctrl+Q` quits, `Ctrl+N` new thread, `Ctrl+K` command palette, `Ctrl+W` Tasks, `Ctrl+J` artifacts/sources.
- No emoji as primary iconography; a small text glyph set (`▸ ✓ ✗ ◌ ◆ ♪`).

**Plain REPL**

- Rich Markdown rendering; activity rows as dim one-liners; citations at the end.
- `prompt_toolkit` history at `~/.aria/history`.
- Slash commands: `/new`, `/resume`, `/attach`, `/knowledge`, `/enhance`, `/tasks`, `/quit`, plus the recipes `/research`, `/report`, `/review`, `/experiment` and optional audio sugar like `/transcript <file>` (see `docs/tui-mockups.md` M5/M7). Recipes are starter prompts, not new engine features.
- `Ctrl+C` cancels the turn; a second `Ctrl+C` exits.

**One-shot**

- `aria ask` streams to stdout by default; `--json` emits NDJSON events or a final JSON object; `--no-stream` waits and prints only the answer.
- Exit codes: 0 success, 1 model/tool error, 2 usage error.

### 6.8 Optional API

If `aria serve` is retained (recommended):

- FastAPI + Uvicorn, no Chainlit.
- `GET /health` → 200 when the runtime is ready.
- `POST /v1/threads` / `GET /v1/threads` / `DELETE /v1/threads/{id}`.
- `POST /v1/threads/{id}/messages` → `text/event-stream` of the same `TurnEvent` union (AG-UI-compatible names are a plus).
- `POST /v1/chat/completions` (optional) → OpenAI-compatible adapter for Open WebUI/LibreChat. Tool-step detail is collapsed into the message stream; Aria's own history is keyed by an `X-Aria-Thread` header or the request's `user` field. Document this.
- Auth: bearer token from `ARIA_API_TOKEN`; optional password login for multi-user. CLI/TUI local use does not need auth.

### 6.9 Audio as tools (no microphone mode)

Audio is **file-in / file-out**, exposed as tools in the existing `ax voice` dispatcher family (`src/aria/tools/voice/`). The TUI has no mic capture, no push-to-talk, and no live STT stream — the mic plumbing in `web/hooks.py` (`on_audio_*`, `process_audio`, the `audioop` RMS silence detector) dies with Chainlit.

| Tool | Status | Behavior |
|------|--------|----------|
| `ax voice transcribe` | exists today | Audio file → text via the running whisper.cpp server (`WhisperCppManager.transcribe`). `.wav` read raw; other formats converted in-memory with ffmpeg. Transcripts over 2 000 chars persist to `workspace/transcripts/` and the agent reads them with `read_file`. |
| `ax voice synthesize` | **new** | Text → WAV via the kokoro TTS server (`KokoroManager.synthesize`), saved under `workspace/audio/`, surfaced in the timeline as an `ArtifactCreated` event and in the artifacts panel. |

Rules that keep this sane:

- The answer text is always produced **before** any TTS call; a synthesis failure never loses the answer.
- Both managers start from `aria.core.lifecycle` (the existing "voice" startup step) instead of from the web UI; `aria voice download` / `aria voice status` remain the setup commands.
- When a manager is down, the tools return a structured error with a fix hint — `stt_unavailable` for `transcribe` (already exists), `tts_unavailable` for `synthesize` (new, same shape).
- The user's side of audio is ordinary file attachment (`@meeting.mp3`, `aria ask --file`); the agent decides whether to transcribe.

---

## 7. Implementation Plan

### Phase 0 — Freeze and guardrails (0.5 day)

- Pin `chainlit==2.12.0` explicitly in `pyproject.toml` (today it is unpinned there; only `uv.lock` fixes it).
- Add a `SECURITY.md` / README note: Chainlit is archived; do not add new Chainlit imports.
- Add a CI check that fails if `chainlit` is imported outside the allowlisted legacy files. This prevents the legacy surface from growing during the transition.
- Capture a baseline: `uv run pytest`, `uv run ruff check src/`, coverage, and a snapshot of the current SQLite schema.

**Exit criteria:** CI guard in place; baseline green.

### Phase 1 — Extract the UI-agnostic core (4–6 days)

Create `aria/core/` and port, in this order:

1. `state.py` ← `web/state.py` (no Chainlit); retarget `aria/server/knowledge_hub.py`'s lazy `aria.web.state` imports (a current architecture violation).
2. `lifecycle.py` ← `web/lifecycle.py` + `web/startup_infra.py` (remove `FILES_DIRECTORY`, the storage route, the Chainlit-specific logging filter). `logging_setup.py`, `tracing.py`, `vllm_lifecycle.py` move alongside it as-is.
3. `events.py` (new) + `engine.py` (new).
4. `prompt.py` ← `web/prompt_builder.py` (accept `TurnRequest`, not `cl.Message`).
5. `history.py` ← `web/history.py` (Chainlit-free already; retarget its `aria.web.state` import and operate on native messages).
6. `memory.py` ← `web/session.py` memory parts.
7. `streaming.py` ← `web/streaming.py` (emit events, not `cl.Step`).
8. `render.py` + `citations.py` ← `web/rendering.py` + `web/citations.py` (return `Artifact`/`Citation`).
9. `attachments.py` ← `web/attachments.py` (paths/bytes, no `cl.Message`).
10. `title.py` ← `web/thread_titler.py`.
11. `workers.py` ← `web/supervisor.py` + `web/tasklist.py` (use `aria.supervision`).
12. `mcp.py` (new registry; update `tools/mcp_bridge`).

**Key design rule:** `aria.core` must not import `chainlit`, `textual`, `rich`, `typer`, or `fastapi`. Enforce it with a test (extend `src/aria/supervision/tests/test_decoupling.py`, which already does exactly this for the supervision package).

**Tests to port first (highest value):**

- `web/tests/test_streaming.py` → event ordering, tool correlation, late results, fallback.
- `web/tests/test_message_pipeline_*.py` (`_streaming`, `_edit`, `_errors`) → state gate, init, errors, edit, partial answers.
- `web/tests/test_session.py` → history sanitize/trim/restore.
- `web/tests/test_rendering.py` → path/URL extraction, citation naming/capping.
- `web/tests/test_prompt_builder.py` → enhancement, files, images, MCP, knowledge.
- `web/tests/test_supervisor.py` + `test_tasklist.py` → worker lifecycle and status mapping.

**Exit criteria:** the engine can run a full turn in a test against a fake `AgentWorkflow` and emit the expected event sequence; no Chainlit imports in `aria.core`.

### Phase 2 — Native persistence (1–2 days)

- Add `aria/core/store/models.py` with the fresh schema in §6.4; move `User` and `aria/db/auth.py` there.
- Implement `SqliteThreadStore` (sync engine + `asyncio.to_thread`, or aiosqlite — pick one and keep it consistent).
- Add the legacy-schema guard: on startup, detect the Chainlit-only tables (`steps`, `elements`, `feedbacks`) and abort with a clear "delete the old database" message. Do not migrate.
- Update `aria users` commands to use the new store.
- Rewrite `src/aria/cli/storage.py`'s orphan sweep to query `artifacts` instead of `elements`.
- Add `aria threads list/show/export/delete`.

**Tests:** fresh DB creation, cascade deletes, artifact path resolution, edit/retry metadata, legacy-schema rejection.

**Exit criteria:** a fresh DB works; a legacy DB is rejected with an actionable message; no migration code exists.

### Phase 3 — CLI and TUI (5–8 days; MVP plain CLI is 2–3)

**MVP first (unblocks retirement):**

- `aria ask` one-shot with streaming, `--json`, `--file`.
- `aria chat --plain` REPL with slash commands and history.
- `aria threads` commands.
- `ax worker watch` (plain output).
- Audio tools (see §6.9): reword `ax voice transcribe`'s "requires the web UI" guidance, and add `ax voice synthesize` (Kokoro TTS → `workspace/audio/*.wav` artifact). Non-blocking for retirement.
- Wire the runtime bootstrap: `aria chat` starts the core lifecycle once, then runs turns.

**Then the TUI:**

- Textual app with chat log, streaming Markdown, activity timeline, input, status bar.
- Thread sidebar, Tasks panel, artifacts/sources panel.
- Slash-command palette, use-case recipes (Research, Report, Review, Experiment — static starter prompts in `aria/tui/recipes.py`), and `@path` completion.
- Cancellation and graceful shutdown.
- `aria chat` chooses the TUI when `sys.stdout.isatty()`; `--plain` forces the REPL.

The notebook pass now uses a full-width conversation pane, a compact Threads drawer,
folded tool activity, and a per-answer evidence inspector restored from history.
See the [implemented layout and shortcuts](tui-mockups.md#shipped-notebook-layout).

**Tests:** `CliRunner` for commands; Textual `Pilot` for the TUI; golden transcripts for event rendering; no network.

**Exit criteria:** a user can complete a full research task, attach a file, resume a thread, and watch a task without a browser.

### Phase 4 — Replace the web server (2–4 days)

- Add `aria/api/server.py` (FastAPI) with `/health`, thread CRUD, and the SSE message stream.
- Change `ServerManager._build_command()` (`src/aria/server/manager.py:354`) from `chainlit run ... web_ui.py` to `python -m aria.api.server` (or `aria serve`).
- Remove `CHAINLIT_APP_ROOT` (`manager.py:430`, `:469`) and `FILES_DIRECTORY` handling.
- Keep `aria server run/start/stop/status` behavior and the `/health` wait.
- Keep `stop_server()`'s vLLM/browser/voice cleanup unchanged.
- Optional: the OpenAI-compatible `/v1/chat/completions` adapter and Open WebUI documentation.
- If the API were *not* retained, `aria server` would go away and Docker would run a headless command. This is **not recommended** — Docker needs a long-running process.

**Tests:** health endpoint, SSE event order, auth, server start/stop, Docker smoke test.

**Exit criteria:** `aria server start` brings up a non-Chainlit process; `/health` is 200; Docker still works.

### Phase 5 — Delete Chainlit and PySide6 (2–3 days)

Delete:

- `src/aria/web/` (entire package)
- `src/aria/web_ui.py`
- `src/aria/helpers/ui.py`
- `src/aria/.chainlit/`
- `src/aria/chainlit.md`
- Chainlit-specific `public/` assets (keep `logo_*`, `favicon.png`, `theme.json` if useful under `assets/`)
- `src/aria/gui/` (entire package)
- `src/aria/db/layer.py`, `local_storage_client.py`, and the Chainlit-specific `Thread`/`Step`/`Element`/`Feedback` models. `User` + `auth.py` move to `aria/core/store/`, and `serialization.py`'s JSON helpers move with the new store if still used. Tests: `test_auth_integration.py` moves with `auth.py`; `test_json_helpers.py` only if the JSON helpers move (it currently imports them via `aria.db.layer`); delete `test_sqlite_data_layer.py`, `test_storage_integration.py`, `test_local_storage_client.py`, and `test_models.py`.
- Chainlit tests under `src/aria/web/tests/`
- The mic-capture path in `web/hooks.py` (`on_audio_*`, `process_audio`, the `audioop` RMS silence detector): **do not port it.** Audio is tools-only (§6.9); this also removes the `audioop`/`audioop-lts` problem.
- The `inspect.unwrap` hack in `conftest.py`
- The `aria-gui` entry point and `[project.optional-dependencies].gui` in `pyproject.toml`
- `chainlit` from `[project].dependencies`
- Chainlit references in `pyproject.toml` package-data, ruff/vulture comments, `src/aria/cli/extras.py`, `.gitignore` (line `.chainlit/`), Dockerfiles, docs
- Entry points in `src/aria/__init__.py` and `src/aria/ax_cli/__init__.py`: drop `CHAINLIT_APP_ROOT` and the `setup_chainlit_config()` call
- `aria/db/__init__.py` exports and `src/aria/cli/storage.py` references to the old data layer/`elements` table
- Stale docstrings/comments that say "Chainlit" (e.g. `aria/config/folders.py::Storage`, `aria/server/__init__.py`, `aria/server/lifecycle.py`, `aria/server/vllm.py`, `aria/tools/models.py`, `aria/preflight/`)

Add direct dependencies:

- `mcp` (required by `tools/mcp_bridge`)
- `textual` (TUI)
- `prompt_toolkit` (plain REPL)
- `rich` (imported directly by the CLI; today it is guaranteed only via Typer)
- `fastapi` + `uvicorn` (only if `aria serve` is kept)
- `aiofiles` (only if artifact storage remains async)

Remove Chainlit-specific bootstrap/config:

- `initializer.setup_chainlit_config`, `_copy_chainlit_config`, `_copy_chainlit_translations`, `_copy_chainlit_welcome`
- `bootstrap.run_init`'s config.toml sync
- `server/manager.sync_chainlit_features` / `sync_chainlit_audio_feature`
- `bootstrap/features` docs/tests for config.toml
- `cli/init._bootstrap_aria_home` Chainlit call
- `cli/mcp` config path (switch to `~/.aria/mcp.json`)
- Preflight: `CHAINLIT_AUTH_SECRET` is in `REQUIRED_ENV_VARS` in `src/aria/preflight/checks_basic.py` — rename it to `ARIA_AUTH_SECRET` there

**Exit criteria:** `rg -i chainlit src pyproject.toml uv.lock Dockerfile* docker-compose.yml README.md docs` returns only this plan; `uv sync` succeeds without Chainlit.

### Phase 6 — Docs and release (1–2 days)

- Rewrite `docs/message-pipeline.md` → `docs/conversation-engine.md`.
- Rewrite `docs/web-ui-initialization.md` → `docs/runtime-initialization.md`.
- Update `docs/startup-guide.md`, `docs/release-and-deployment.md`, `docs/deploy-raspberry-pi.md`, `docs/vision-and-documents.md`, `docs/worker-tasklist-supervision.md`.
- Delete/archive `docs/custom-data-layer-documentation.md`.
- Update `docs/tools-inventory.md`: the `ax voice` family gains `synthesize`; drop the "requires web UI running" caveat from `transcribe`; note that audio is file-in/file-out with no mic mode.
- Refresh `docs/tui-mockups.md` if the implementation deviates from the mockups.
- Update `README.md` (features table, quick start, CLI commands; remove the GUI section and Chainlit references).
- Update `src/aria/.env.example` and `docs/env/.env.*.example`: rename `CHAINLIT_AUTH_SECRET` → `ARIA_AUTH_SECRET` outright. No fallback.
- Update the project landing page (`page/index.html`) and `screenshot.png`: they currently advertise "Web UI via Chainlit" and a PySide6 desktop app (`page/index.html:858`, `:899`). Replace the screenshot with the TUI and update the copy.
- Update Docker labels/comments/examples: "web UI" → "API".
- Add a short breaking-change note (README or release notes): delete `~/.aria/db/aria.db` and `~/.aria/db/chromadb/`, run `aria init`, re-add users with `aria users add`, then run `aria chat`.
- Release notes: breaking changes, removed commands (`aria-gui`), fresh database required, new TUI.

**Exit criteria:** a user can delete the old DB (or use a fresh `ARIA_HOME`), run `aria init`, add a user, and run `aria chat`; no stale Chainlit references remain.

---

## 8. Testing Strategy

| Layer | Tests |
|-------|-------|
| Core engine | Fake `AgentWorkflow` emitting `AgentStream`/`ToolCall`/`ToolCallResult`/`AgentOutput`; assert event order, tool correlation, partial answers, cancellation, error routing. |
| Prompt/history | Port the existing prompt-builder, history, session tests with native message types. |
| Rendering/citations | Port path/URL extraction tests; keep the SSRF guard tests unchanged (they are UI-agnostic already). |
| Store | Fresh DB; resume; edit; delete; cascade deletes; legacy-schema rejection. |
| Audio tools | Port `src/aria/tools/voice/tests/` for `transcribe` (fake whisper manager); add `synthesize` tests against a fake Kokoro manager; assert "answer text first, TTS second" ordering. |
| CLI | `typer.testing.CliRunner` for `ask`, `chat --plain`, `threads`, `worker`. |
| TUI | Textual `Pilot` for streaming, keybindings, cancellation, thread switch. |
| API (if kept) | FastAPI `TestClient` for `/health`, thread CRUD, SSE order. |
| Architecture | A test that `aria.core` imports no UI/Chainlit packages; extend `supervision/tests/test_decoupling.py`. |
| Packaging | `uv sync` in a clean venv; `rg chainlit` gate; Docker build + `/health` smoke. |

**Acceptance for retirement:**

- `aria ask "hello"` works against local and remote endpoints.
- `aria chat` streams answers, shows activity, resumes a thread, and accepts a file.
- A fresh DB works; a legacy Chainlit DB is rejected with a clear message.
- `aria server start` starts a non-Chainlit process; `/health` is 200.
- `uv.lock` contains no `chainlit`.
- `aria-gui` and PySide6 are gone.
- CI is green; coverage on `aria.core` is at least the current `aria.web` coverage.

---

## 9. Risks and Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| Behavior drift in streaming/tool correlation | Users lose the timeline | Port `test_streaming.py` first; keep `tool_id` correlation and late-result semantics; golden event tests. |
| Legacy DB present at first run | Startup failure / confusion | Detect Chainlit-only tables (`steps`/`elements`/`feedbacks`) and abort with a clear "delete the old database" message; document the clean-break steps in the release notes. |
| MCP breaks because it was Chainlit-only | CLI/TUI cannot use MCP | New `McpRegistry` in Phase 1; add an integration test with a fake stdio server. |
| Audio tools depend on the whisper/kokoro servers | `ax voice` fails at runtime | Start both managers from `aria.core.lifecycle` (already the "voice" startup step); keep `aria voice download`/`status` for setup; tools return structured `stt_unavailable`/`tts_unavailable` errors (the latter new, same shape) with fix hints; TTS runs only after the answer text is persisted. |
| Docker has no UI | Deployment regression | Keep `aria serve` + `/health`; document Open WebUI as the browser option. |
| TUI scope creep | Retirement slips | Ship plain `aria chat` first; the TUI is a separate milestone. |
| PySide6 removal breaks tests | CI failures | Remove the `inspect.unwrap` hack with PySide6; delete GUI tests; update `pyproject` extras. |
| `mcp`/`aiofiles` were transitive | Missing dependency at runtime | Add them explicitly in Phase 5; run `uv sync` in a clean venv. |
| Archived Chainlit vulnerabilities during transition | Security exposure | Pin 2.12.0, do not expose the web UI publicly, ship the removal release quickly. |

---

## 10. Rollout and Rollback

**Rollout (clean break)**

1. Ship **v0.5.0** directly: new CLI/TUI, fresh database schema, Chainlit and PySide6 removed.
2. The release notes state the breaking change and the one-time upgrade step: delete `~/.aria/db/aria.db` and `~/.aria/db/chromadb/` (or use a fresh `ARIA_HOME`), then re-run `aria init` and `aria users add`.
3. No deprecation release and no migration command. The old version remains available from PyPI/Git tags for anyone who needs it.

**Rollback**

- The old release remains installable from PyPI/Git tags.
- The new version does not read the old schema; rolling back requires the old version and its old database. Users who want a rollback path should back up `aria.db` before upgrading, even though the new version will not use it.
- Because legacy detection keys on Chainlit-only tables, the new and old databases do not need to coexist or be renamed.

---

## 11. Open Decisions

| # | Decision | Recommended default |
|---|----------|---------------------|
| 1 | Is remote/multi-user web access a hard requirement? | **No for v0.5.** Local-first CLI/TUI; optional API for Docker/remote. |
| 2 | Keep `aria server` as a headless API? | **Yes**, minimal FastAPI + `/health` + SSE; no bundled UI. |
| 3 | Audio in v0.5? | **Yes, as tools** (P2, non-blocking): `ax voice transcribe` (exists) + `ax voice synthesize` (new). No microphone mode. `aria voice download`/`status` stay the setup commands. |
| 4 | Preserve existing chat history? | **No.** Clean break; users start with a fresh database. |
| 5 | Remove the PySide6 GUI immediately? | **Yes**, in the same release. It depends on the web UI and duplicates the CLI. |
| 6 | Browser UI replacement? | **None in v0.5.** If required later: NiceGUI (built-in) or Open WebUI (external). |
| 7 | Rename `CHAINLIT_AUTH_SECRET`? | **Yes** → `ARIA_AUTH_SECRET` outright; no fallback. |
| 8 | Package name for the new engine? | `aria.core` (provisional; `aria.engine` is the alternative). |

---

## 12. Effort Summary

| Phase | Estimate | Can run in parallel with |
|-------|----------|--------------------------|
| 0 — Freeze/guardrails | 0.5 day | — |
| 1 — Core extraction | 4–6 days | Phase 2 schema design |
| 2 — Native store | 1–2 days | Phase 1 |
| 3 — CLI (plain) | 2–3 days | Phase 1/2 |
| 3 — Audio tools (`ax voice synthesize`) | 0.5–1 day | Phase 3/4 |
| 3 — TUI | 3–5 days | Phase 4 |
| 4 — API/server replacement | 2–4 days | Phase 3 TUI |
| 5 — Delete Chainlit/PySide6 | 2–3 days | Phase 4 |
| 6 — Docs/release | 1–2 days | Phase 5 |

**Total:** ~15–28 engineering days for one developer; **3–4 weeks** with parallel work. The **minimum viable retirement** (Phases 0, 1, 2, plain CLI, 4, 5) is ~12–19 days; the Textual TUI and the audio tools can follow in the same release or the next one.

**Expected reduction:** ~4.2k lines of web source, ~4.1k lines of web tests, ~0.9k lines of Chainlit DB code, ~5.5k lines of GUI, and the Chainlit dependency tree (23 direct dependencies, 20+ transitive packages) removed.

---

## 13. Appendix A: Command Surface

### Current

```bash
aria init
aria server run|start|stop|status
aria users ...
aria models ...
aria vllm ...
aria voice download|status
aria lightpanda ...
aria mcp add|list|remove
aria config ...
aria system ...
aria tools ...
aria storage ...
aria docling ...
aria-gui
ax web|memory|knowledge|dev|worker|processes|check
ax worker spawn|list|status|logs|cancel|clean
```

### Target

```bash
aria init
aria ask "..." [--json] [--stream] [--file PATH]
aria chat [--plain] [--continue] [--thread ID]
aria threads list|show|export|delete
aria serve [--host HOST] [--port PORT]        # optional headless API
aria server run|start|stop|status             # manages the API process
aria users|models|vllm|voice|lightpanda|mcp|config|system|tools|storage|docling ...
ax ...                                        # unchanged agent-facing CLI
# ax dispatcher family `voice`: `transcribe` (exists) + `synthesize` (new) — see §6.9
ax worker ...                                 # existing family + new `watch`
# TUI slash commands: /research /report /review /experiment (recipes)
#                    /attach /knowledge /enhance /new /resume /tasks /quit
```

Removed: `aria-gui`, `aria server`'s Chainlit process, `.chainlit/config.toml`, `chainlit.md`, `CHAINLIT_APP_ROOT`, `CHAINLIT_AUTH_SECRET` (renamed to `ARIA_AUTH_SECRET` outright). The new release requires a fresh database; there is no migration command.

---

## 14. Appendix B: References

- TUI mockups and interaction design (this repo): `docs/tui-mockups.md`
- Coding standards and enforcement (this repo): `docs/coding-standards.md`
- Chainlit repository (archived 2026-10-15): <https://github.com/Chainlit/chainlit>
- Chainlit project status: <https://docs.chainlit.io/get-started/project-status>
- Textual: <https://textual.textualize.io/> and <https://github.com/Textualize/textual>
- Rich: <https://rich.readthedocs.io/>
- prompt_toolkit: <https://python-prompt-toolkit.readthedocs.io/>
- AG-UI protocol: <https://docs.ag-ui.com/introduction>
- NiceGUI: <https://nicegui.io/>
- Open WebUI OpenAI-compatible connections: <https://docs.openwebui.com/getting-started/quick-start/connect-a-provider/starting-with-openai-compatible>
- TUI design references surveyed in the mockups doc: Crush (<https://github.com/charmbracelet/crush>), opencode (<https://opencode.ai>), Textual widget gallery (<https://textual.textualize.io/widget_gallery>)

---

## 15. Appendix C: Review Log (2026-12-02)

This plan was fact-checked against the working tree and upstream sources. Corrections made:

1. **Import inventory** — was "22 files / 32 import lines"; actually **29 files with 52 direct `chainlit` imports** (20 production, 9 test).
2. **Web test file count** — was 17; actually **16** (~4,060 lines is correct).
3. **Pinning claim** — the decision table said "Aria pins the final release"; `pyproject.toml` leaves `chainlit` unpinned and only `uv.lock` resolves 2.12.0. Phase 0 is where the explicit pin happens.
4. **Preflight** — the plan said no preflight check references Chainlit "today"; `CHAINLIT_AUTH_SECRET` is in `REQUIRED_ENV_VARS` in `src/aria/preflight/checks_basic.py` and must be renamed there.
5. **`aria voice transcribe`** — this *human CLI* command does not exist (`aria voice` has only `download` and `status`). Note that an *agent-facing* tool `ax voice transcribe` does exist (`src/aria/tools/voice/functions.py`, whisper-manager based) but currently requires the web UI's whisper server. Corrected in the risk table and open decisions.
6. **Command surface appendix** — the current list omitted `aria voice`, `aria tools`, `aria storage`, `aria docling`, and the existing `ax worker` subcommands.
7. **`audioop-lts`** — was described as "already required"; it is not declared anywhere. Only a comment in `web/hooks.py` mentions it. The design update below later resolved this fully: the mic path (the only `audioop` user) is deleted, so no `audioop-lts` dependency is needed.
8. **Thread vs conversation naming** — the old schema sketch used `conversations`/`conversation_id` while events, CLI, and API say `thread_id` / `aria threads` / `/v1/threads`. Standardized on **thread** everywhere.
9. **Legacy-DB detection** — with a `threads` table in the new schema, detection cannot key on `threads` (the name exists in both schemas). It now keys on the Chainlit-only tables `steps`/`elements`/`feedbacks`.
10. **Frozen dataclasses** — `TurnFinished.tools_called` was a `list[str]`; changed to `tuple[str, ...]`. Dict payloads (`ToolCallStarted.arguments`, `ToolCallFinished.output`, `TurnFinished.metadata`) are excluded from hashing with `field(hash=False)`, so frozen events remain hashable.
11. **Entry-point paths** — " `aria/__init__.py` and `ax_cli/__init__.py`" corrected to `src/aria/__init__.py` and `src/aria/ax_cli/__init__.py`.
12. **Textual wording** — "streaming Markdown (v4)" clarified to "via `Markdown.append` (since v4)"; current Textual is v8.x.
13. **`web/startup_infra.py`** — the import is `from chainlit.server import app` (wording corrected).
14. **Missing inventory items** — `logging_setup.py`, `tracing.py`, and `vllm_lifecycle.py` were absent from the module map; added (they move as-is). `state.py` and `history.py` were already in the map but were not listed among the Chainlit-free modules.
15. **`aria/db/auth.py` fate** — clarified: moves to `aria/core/store/auth.py` alongside the `User` model.

Verified as accurate and unchanged: all line counts (4,233 / 4,060 / 936 / 5,489 / 1,191); `chainlit==2.12.0` released 2026-08-25 and the repo archived 2026-10-15; the project-status wording; Chainlit's transitive dependency list; the file/line references (`web/lifecycle.py:138`, `startup_infra.py:27`/`:55`, `server/manager.py:374`/`:430`); the `conftest.py` `inspect.unwrap` hack; the bootstrap function names (`setup_chainlit_config`, `_copy_chainlit_*`, `sync_chainlit_features`, `_bootstrap_aria_home`); class names (`PromptEnhancerAgent`, `KnowledgeHubIndexer`, `BackgroundFlushMemory`, `WorkerView`, `SQLAlchemyDataLayer`); `aria mcp`/`aria users`/`ax worker` subcommands; docs and landing-page claims; and every reference URL (all return HTTP 200).

**Design update (2026-12-02):** microphone mode (push-to-talk, live voice chat) was dropped entirely. Audio is now modeled as **tools** — `ax voice transcribe` (file → text, exists) and `ax voice synthesize` (text → audio artifact, new) — which retires the `audioop`/`audioop-lts` problem with the mic path (§6.9). Full TUI screen mockups and the inspiration survey were added in `docs/tui-mockups.md`.

**Design direction (2026-12-02):** Aria is positioned as a general-purpose assistant, not a coding agent. The TUI mockups were revised around the four primary workflows — research, reports, code review, and experiments — with an answer-first layout, first-class Sources/Artifacts panels, use-case recipes, a Tasks panel, no emoji as primary iconography, and a calm visual language. Code review is a workflow with findings, not a diff viewer. See `docs/tui-mockups.md`.

**Final review pass (2026-12-02):** re-checked both documents against the code and fixed: (a) "Four web modules" listed five; (b) the obsolete `TurnRequest.voice` field (left over from the mic design); (c) `tts_unavailable` described as existing — only `stt_unavailable`/`path_error`/`ffmpeg_missing`/`conversion_failed` exist today, `tts_unavailable` is new; (d) `history.py` was double-listed in Phase 1 (move-as-is *and* port) and its `aria.web.state` import was unmentioned; (e) the "keep auth/serialization tests" claim — `test_json_helpers.py` imports helpers via `aria.db.layer` and survives only if the JSON helpers move; (f) an `^Z undo` keybinding in the mockups with no corresponding engine API. Verified fresh: `watch_worker` (`supervision/watch.py`), `ensure_endpoint_reachable`/`wait_for_web_health`/`stop_server` (`server/lifecycle.py`), `_build_command` at `manager.py:354`, `resolve_session` in `mcp_bridge`, `read_file` in `tools/files`, `create_memory`/`BackgroundFlushMemory` in `web/session.py`, and the ax dispatcher `voice` family (`dispatcher.py:218`, `transcribe` only).

**Follow-up fixes (2026-12-02):** (a) dict-bearing event fields (`ToolCallStarted.arguments`, `ToolCallFinished.output`, `TurnFinished.metadata`) are excluded from hashing with `field(hash=False)`, making the hashability claim true; (b) `Ctrl+R` is documented as contextual (regenerate in the chat, refresh in the focused Tasks panel) and `Ctrl+X` is added to the keybinding table.

**Standards audit (2026-12-02):** added `docs/coding-standards.md`; removed unused black/flake8/isort dev dependencies and the stale isort config; aligned VS Code with Ruff; added `basedpyright` and `vulture` to CI/release lint; added the `gui` pytest marker and marked the Qt tests; made `uv run pytest` skip the Qt tree when PySide6 is absent; and flagged `aria/server/knowledge_hub.py`'s lazy `aria.web.state` import for removal in Phase 1.

---

## 15. Implementation Status (2026-12-02)

Implemented:

- `aria.core`: typed event stream, runtime state/context, native store (fresh schema + legacy-DB guard), lifecycle, prompt/streaming/render/citations, memory/history, thread titling, and worker helpers.
- `aria.tui`: Textual shell with streaming answers, thread sidebar, Tasks panel, activity/status line, slash commands, `@path` attachments, and cancellation.
- `aria.cli`: `aria ask`, `aria chat` (TUI by default; `--plain` REPL), `aria threads list/show/export/delete`, and `aria users` on the native store.
- `aria.api`: FastAPI + SSE service (`aria server`), with thread CRUD, bearer-token auth, and the same `TurnEvent` stream as the TUI.
- Chainlit, PySide6, `aria.web`, `aria.gui`, and the legacy data layer are **deleted**; `aria init` creates the native schema and uses `ARIA_AUTH_SECRET`.
- MCP configuration moved to `$ARIA_HOME/mcp.json`; storage sweeps now use the `artifacts` table.
- Verification: `ruff check`/`format` clean, `basedpyright` 0 errors, `vulture` clean, **1270 tests passed**.

Still to do:

- Live MCP client connections (the bridge reports configured servers with `connected: false`).
- `ax voice synthesize` and the audio artifact flow (deferred past v0.5.0 — non-blocking per §4 parity item 10).
- `ax worker watch` (deferred past v0.5.0; the TUI Tasks panel covers live supervision).
- Final docs/screenshot pass (the landing page and README now describe the TUI/API; `docs/startup-guide.md` is rewritten).

**Implementation deviations (2026-12-03), accepted:**

- The native store names its table and types `conversations`/`ConversationStore`/`ConversationRecord` rather than the `threads`/`ThreadStore` proposed in §6.4. User-facing naming stays "thread" everywhere (CLI `aria threads`, event field `thread_id`, `ThreadRenamed`); only the persistence layer says "conversation". This keeps the term honest for future non-chat conversations without churn in the event contract.
- Phase 3's `ax voice synthesize` and `ax worker watch` are deferred (noted above) rather than blocking the retirement release.
- §12 known-exceptions is updated: `aria/db/` is fully removed and password hashing lives at `aria/core/store/auth.py`.

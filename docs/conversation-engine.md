# Conversation Engine

`aria.core.engine.ConversationEngine` is the single turn pipeline behind the
TUI, plain REPL, one-shot CLI, and API. It owns prompt construction, memory,
the agent workflow, streaming, persistence, artifacts, and citations; it emits
typed events and never imports a UI framework.

## Turn flow

```
TurnRequest
  ├─ resolve/create conversation + user
  ├─ append user message
  ├─ build prompt (enhance / files / images / knowledge)
  ├─ restore or reuse memory
  ├─ workflow.run(user_msg, memory, max_iterations)
  │    ├─ ThinkingDelta
  │    ├─ ToolCallStarted / ToolCallFinished
  │    ├─ Steered (mid-turn user message drained into the next step)
  │    └─ AnswerDelta
  ├─ extract artifacts + fetch citations
  ├─ persist assistant message, tool runs, artifacts
  └─ TurnFinished / TurnFailed
```

`TurnRequest` carries `thread_id`, `user_id`, `text`, an optional command
(modes like `enhance`, `knowledge`, or `research`; comma-composed when
combined), attachment paths, and image data. The engine
persists the user message before the turn and the assistant message after it;
partial answers are preserved on failure or cancellation.

## Steering

While a turn is running, a frontend can queue a mid-turn user message with
`engine.steer(thread_id, text)` (TUI: just type and submit; REPL: type at the
prompt; API: `POST /v1/threads/{id}/messages` with `steer: true`, which
returns `202`). The inbox is registered per thread, and the workflow drains
it before each LLM step so the agent sees the new message and can change
course without cancelling the turn. Steered user messages are persisted after
the turn's first user message and surfaced as `Steered` events.

Only one turn runs per thread at a time (process-wide, like the steering
registry). A concurrent `POST /v1/threads/{id}/messages` without
`steer: true` returns `409 turn_in_progress`; `engine.run_turn` raises
`TurnInProgressError` for any other caller.

## Prompt-cache friendly prompt construction

The model sees `[*step_input, *scratchpad]`. The step input (system prompt,
history, memory) is stable within a turn and across turns, so a server with
prefix caching reuses it. Progress hints (`[State]`) and the context-pressure
warning therefore go to the end of the scratchpad, after the tool results:
placing a changing block between the stable history and the scratchpad would
invalidate the cached prefix for every tool result on each step (measured against
a prefix-caching engine: 0 cached tokens vs ~2-5k with the block at the end). Steered user
messages are appended to the scratchpad for the same reason. Changing any
part of the system prompt or tool schemas changes the shared prefix for all
turns, so keep them deterministic.

## Tool guards

Identical tool calls and repeats of a non-recoverable error are stopped at
the workflow level: the model receives a structured error result
(`repeated_tool_call` / `non_recoverable_repeat`) as tool feedback instead of
the whole turn failing. Five consecutive failed tool calls still stop the
turn deterministically; `invalid_args` (a correction the model can make from
the error message) and `host_unreachable` (a memoized dead host) do not count
toward that cap. When the cap trips, the engine asks the model once for a
short closing answer built from the recorded tool results (no tools, thinking
disabled); if that call fails the turn fails normally (`TurnFailed`), nothing
is invented. Dead hosts (DNS failure, no route, TLS certificate/hostname
mismatch) are remembered process-wide for 10 minutes so `web fetch`,
`download`, and `browser visit` fail fast (`host_unreachable`,
`recoverable: false`) instead of repeating a full timeout. Each tool keeps its
own inline budget (tool output
above ~4 000 characters is persisted with a small preview; `read_file` chunks
at 8 000 chars, max 2 000 per line), and the workflow has an 8 000-character
backstop that persists any remaining oversized output to a file with a short
head/tail preview. These budgets assume a 64K-token served window and scale
down with the actual served context (floor 0.25x) so a GPU-clamped window
keeps results proportionate. The context-pressure warning counts both history
and the turn's tool scratchpad.

## Events

Events live in `aria/core/events.py`:

- `TurnStarted`
- `ThinkingDelta`
- `AnswerDelta`
- `ToolCallStarted` / `ToolCallFinished`
- `Steered`
- `ArtifactCreated`
- `ThreadRenamed`
- `TurnFinished` / `TurnFailed`

Frontends render these directly. The Textual TUI streams activity below the
answer, keeps it expanded while running, and folds it when a saved turn is
restored (`Ctrl+O` toggles it); the plain REPL prints dim one-liners; the API
streams them as SSE.

## Persistence

`aria.core.store.store.ConversationStore` owns a fresh SQLite schema:

- `users`
- `conversations`
- `messages`
- `tool_runs`
- `artifacts`

There is no migration from the Chainlit schema. Startup refuses to run when the
legacy `steps`/`elements`/`feedbacks` tables are present and tells the user to
delete the old database.

## Runtime

`aria.core.lifecycle.startup()` initializes logging/tracing, the native store,
embeddings, the chat LLM endpoint, ChromaDB, the agent workflow, and the optional
browser/knowledge services. `shutdown()` drains memory, stops services,
and disposes the store. Both the API lifespan and the CLI call these functions.

## Frontends

- `aria chat` — Textual TUI (default when stdout is a TTY)
- `aria chat --plain` — Rich/prompt_toolkit REPL
- `aria ask` — one-shot, `--json` NDJSON
- `aria.api.server` — FastAPI + SSE (`aria server`)

Standards: [`docs/coding-standards.md`](coding-standards.md).

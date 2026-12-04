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
  │    └─ AnswerDelta
  ├─ extract artifacts + fetch citations
  ├─ persist assistant message, tool runs, artifacts
  └─ TurnFinished / TurnFailed
```

`TurnRequest` carries `thread_id`, `user_id`, `text`, an optional command
(`enhance` or `knowledge`), attachment paths, and image data. The engine
persists the user message before the turn and the assistant message after it;
partial answers are preserved on failure or cancellation.

## Events

Events live in `aria/core/events.py`:

- `TurnStarted`
- `ThinkingDelta`
- `AnswerDelta`
- `ToolCallStarted` / `ToolCallFinished`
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
- `feedback`

There is no migration from the Chainlit schema. Startup refuses to run when the
legacy `steps`/`elements`/`feedbacks` tables are present and tells the user to
delete the old database. See `docs/plan-retire-chainlit.md` §5.4.

## Runtime

`aria.core.lifecycle.startup()` initializes logging/tracing, the native store,
embeddings, vLLM, the chat LLM, ChromaDB, the agent workflow, and the optional
browser/voice/knowledge services. `shutdown()` drains memory, stops services,
and disposes the store. Both the API lifespan and the CLI call these functions.

## Frontends

- `aria chat` — Textual TUI (default when stdout is a TTY)
- `aria chat --plain` — Rich/prompt_toolkit REPL
- `aria ask` — one-shot, `--json` NDJSON
- `aria.api.server` — FastAPI + SSE (`aria server`)

Design: [`docs/tui-mockups.md`](tui-mockups.md). Standards:
[`docs/coding-standards.md`](coding-standards.md).

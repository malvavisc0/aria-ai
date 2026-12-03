# Aria Coding Standards

**Status:** Active
**Audited:** 2026-12-02
**Scope:** all Python under `src/aria/`, tests, repo tooling, and documentation.
**Sources of truth:** `pyproject.toml`, `.pre-commit-config.yaml`, `.github/workflows/ci.yml`, and this document. If they disagree, fix the config or this document in the same change.

The baseline on 2026-12-02 is green:

- `uv run ruff check src/` — clean
- `uv run ruff format --check src/` — clean
- `uv run basedpyright` — 0 errors
- `uv run vulture src/aria` — clean
- `uv run pytest -m "not voice"` — the CI suite


---

## 1. Toolchain and Commands

- Python **3.12+** (`.python-version`). Use modern syntax: `X | None`, `list[str]`, `match` where it reads better.
- Use **uv** for dependency management and command execution. Commit `uv.lock` with dependency changes.
- Install the full development environment with:

```bash
uv sync --group dev
```

- Run the standard checks before opening a PR:

```bash
uv run ruff check src/
uv run ruff format --check src/
uv run basedpyright
uv run vulture src/aria
uv run pytest -m "not voice"
```

- Heavy voice tests are marked `voice` and excluded from CI.
- Pre-commit runs Ruff (`--fix` and format). Do not bypass it with `--no-verify`.

---

## 2. Formatting and Linting

**Ruff is the single formatter and linter.** Black, isort, and flake8 are not used; do not add them back.

| Setting | Value |
|---------|-------|
| Line length | 88 |
| Quotes | double |
| Import sorting | Ruff `I` (isort-compatible) |
| Enforced rules | `E`, `F`, `I`, `W` |
| Ignored | `E501` (the formatter owns wrapping; long URLs/strings are allowed) |

Rules:

- Run `uv run ruff format src/` rather than formatting by hand.
- Keep imports sorted by Ruff; do not hand-order them.
- `# noqa` must name the code and give a reason:
  ```python
  log_file = open(log_path, "a")  # noqa: WPS515 — kept open for subprocess lifetime
  ```
  Never use a blanket `# noqa`.
- **Ratchet:** enable `B`, `UP`, `SIM`, and `RUF` for `aria.core`, `aria.tui`, and `aria.api` in a follow-up once the baseline is clean. Do not add new violations in those packages.

---

## 3. Type Checking

`basedpyright` runs in `standard` mode over `src/aria`. It is part of CI.

Rules for **new code** (`aria.core`, `aria.tui`, `aria.api`, new tools, new public APIs):

- Annotate every parameter and return value, including `-> None`.
- Use `from __future__ import annotations` at the top of new modules.
- Prefer concrete types and `Protocol`/`TypedDict` over `Any`. `Any` is acceptable only at an untrusted boundary (JSON, third-party SDK), and should be narrowed immediately.
- Use `collections.abc` types (`Sequence`, `Mapping`, `AsyncIterator`) for inputs; concrete types (`list`, `dict`) for outputs.
- Frozen dataclasses for engine events; Pydantic models for config and tool schemas.
- If an event carries a dict and must stay hashable, exclude it from hashing:
  ```python
  metadata: dict[str, Any] = field(hash=False)
  ```
- `# type: ignore[code]` requires a reason and the narrowest possible code. Prefer a cast or a Protocol.
- Do not add untyped public functions to legacy code. If you touch one, annotate it.

---

## 4. Docstrings and Comments

- Every production module starts with a one-line docstring explaining its responsibility.
- Public classes and functions get Google-style docstrings. Include `Args`, `Returns`, and `Raises` when they are not obvious.
- Tool functions document the `reason` parameter and the structured result shape (see `src/aria/tools/voice/functions.py`).
- Comments explain **why**, not what. Do not narrate code.
- Do not leave commented-out code, stale references to removed modules, or TODO/FIXME markers without an owner and a removal plan.
- Tests get a module docstring when the behavior is not obvious from the test names. Test names describe behavior (`test_..._returns_error_when_...`).

---

## 5. Naming and Structure

- `snake_case` for modules, functions, and variables; `PascalCase` for classes; `UPPER_CASE` for module constants.
- Prefer small, cohesive modules. A module should have one reason to change.
- Keep the package responsibilities clear:

| Package | Responsibility |
|---------|----------------|
| `aria.core` | UI-agnostic runtime, conversation engine, events, store |
| `aria.tui` | Textual frontend (consumes `aria.core`) |
| `aria.cli` | Typer management commands and plain REPL |
| `aria.api` | Optional FastAPI/SSE service |
| `aria.tools` | Agent tools and `ax` dispatcher |
| `aria.server` | vLLM, browser, voice, process lifecycle |
| `aria.config` | Environment-driven configuration |

### Dependency direction

- `aria.core` must **not** import `textual`, `rich`, `typer`, `fastapi`, `aria.cli`, `aria.tui`, or `aria.api`.
- `aria.server` must not import `aria.cli`, `aria.tui`, or `aria.api`; it is infrastructure used by them.
- `aria.tools` must not import UI packages.
- `aria.cli`, `aria.tui`, and `aria.api` are adapters; they may import `aria.core`, `aria.config`, `aria.server`, `aria.tools`, and `aria.supervision` (the worker-snapshot core the Tasks panel and `/tasks` read).
- Two deliberate cross-adapter exceptions: `aria.cli.chat` lazily imports `aria.tui` (the `aria chat` launcher must pick the TUI at runtime), and adapters may import `aria.supervision` directly. Frontends never import each other's widgets or internals.
- Lazy imports are allowed only to break a cycle or defer an optional dependency. Add a one-line comment explaining why.
- Enforce the core rule with a test (extend `src/aria/supervision/tests/test_decoupling.py`).

---

## 6. Async and Concurrency

- Use `async def` for I/O. Never block the event loop.
- Wrap blocking file, CPU, or DB work in `asyncio.to_thread(...)`.
- Use `asyncio.sleep(...)` in async code. `time.sleep(...)` is allowed only in synchronous helpers and process-polling code, never inside `async def`.
- Every network, subprocess, and model call gets a timeout.
- Handle cancellation: re-raise `asyncio.CancelledError` after cleanup. Do not swallow it.
- Track background tasks; cancel them on shutdown. Do not create fire-and-forget tasks without a reference.
- Use `contextvars` for per-turn context (MCP registry, execution identity), not globals.
- Preserve partial answers on cancellation or failure; mark the turn `failed`/`cancelled` explicitly.

---

## 7. Error Handling

- **Tool functions** return structured JSON via `ok(...)`/`err(...)` from `aria.tools`; they do not raise for expected failures. Every error includes a stable `code`, a human `message`, and `how_to_fix` when actionable.
- **Core/engine** raises typed exceptions; adapters translate them:
  - CLI → `typer.Exit`/Rich error panel
  - API → HTTP status + error body
  - TUI → `TurnFailed` event
- Catch specific exceptions. No bare `except:` and no silent `except Exception: pass`.
- When translating, preserve the cause: `raise NewError(...) from exc` (Ruff `B904`).
- Log with context (`logger.bind(thread_id=..., tool=...)`), then either recover or re-raise.
- Do not use exceptions for normal control flow.

---

## 8. Logging and Output

- Use **loguru** (`from loguru import logger`) for application, runtime, and tool logs.
- Use the standard `logging` module only in library-adjacent modules that integrate with a library. Do not mix both in new code.
- Configure sinks once in the runtime lifecycle. Do not call `logger.add` from feature modules.
- Tool calls use `@log_tool_call`; keep the `tool_call` binding so sinks can filter precisely.
- Never log secrets, tokens, passwords, API keys, full file contents, or raw prompts at `INFO`. Truncate payloads and prefer `DEBUG`.
- No `print()` in `aria.core`, `aria.tools`, or `aria.server`. CLI/TUI render through Rich/Textual; standalone scripts may print to stderr.

---

## 9. Security

- Secrets come from the environment/`.env`; never commit them or log them. The shared secret is `ARIA_AUTH_SECRET`.
- URL fetching goes through the SSRF guard in `aria/core/citations.py` and always uses an explicit timeout.
- File tools validate absolute paths, containment, size, and type; reject path traversal.
- `subprocess` uses a list of arguments and explicit `check`/error handling. `shell=True` is allowed **only** in the explicit shell tool (`aria.tools.shell`), never with unsanitized user input.
- Do not `eval`/`exec` user input. The config loader's `exec` is restricted to trusted local config files.
- Use parameterized SQL. Never build SQL with f-strings.
- Depend on direct packages only. If code imports a package, declare it in `pyproject.toml`; do not rely on a transitive dependency (`mcp`, `aiofiles`, and `rich` are the current examples).

---

## 10. Testing

- Use **pytest**. `asyncio_mode = "auto"`; async tests are plain `async def test_...`.
- Tests live under `src/aria/**/tests/` and are named `test_*.py`.
- Mark heavy suites:
  - `@pytest.mark.voice` for whisper/kokoro tests
- CI runs `uv run pytest -m "not voice"`.
- No real network, no real subprocesses, no `sleep` in tests. Use fakes, `monkeypatch`, `tmp_path`, and `unittest.mock` at the boundary.
- One behavior per test; arrange–act–assert; assert on structured values, not log strings.
- Cover the failure paths: cancellation, timeout, empty result, tool error, legacy-DB guard.
- New core code needs tests for event ordering, tool correlation, store CRUD, and migration-free startup.
- Coverage is reported by `pytest-cov`; do not lower it. New modules should not be merged without tests.

---

## 11. Documentation and Release

- Update `README.md` and the relevant `docs/` file with behavior changes.
- Bump `__version__` in `src/aria/__init__.py`; the release workflow validates the tag against it.
- Commit messages: imperative, concise, one logical change per commit (e.g. `add native thread store`, `remove legacy server launch`). Mention tests/docs when they are the point.
- PR checklist:
  - [ ] `ruff check` and `ruff format --check`
  - [ ] `basedpyright`
  - [ ] `vulture`
  - [ ] `pytest -m "not voice"`
  - [ ] docs updated
  - [ ] no secrets or debug prints

---

## 12. Known Exceptions (2026-12-02)

The Chainlit web UI, PySide6 desktop GUI, and their data layer have been
removed. The remaining deliberate exceptions are small:

| Item | Status | Deadline |
|------|--------|----------|
| `aria/config/folders.py::Storage` | Legacy worker/tool file storage | Keep while worker outputs use it |
| Untyped helpers in older CLI/config modules | Baseline debt | Do not add new ones; new packages are fully typed |
| Existing `# noqa` / `# type: ignore` | Each has a reason | Keep the reason when touching |

The `aria/db/` package is gone: password hashing moved to
`aria/core/store/auth.py` next to the store models, per the retirement plan.

## 13. Enforcement and Ratchet

- **Pre-commit:** Ruff fix + format.
- **CI:** Ruff check, Ruff format check, basedpyright, vulture, pytest (`not voice`).
- **Review:** dependency direction, annotations for new code, tests/docs, no new legacy imports.
- **Ratchet after v0.5:** delete the legacy exceptions, enable `B`/`UP`/`SIM`/`RUF` for the new packages, and consider `reportUnnecessaryTypeIgnoreComment` in basedpyright.
- If a rule is wrong, change the rule and this document in the same PR; do not silently ignore it.

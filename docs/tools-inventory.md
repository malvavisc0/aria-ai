# Aria Tools Inventory

> **Not the source of truth.** [`tools-inventory-review.md`](tools-inventory-review.md) is the authoritative inventory: what tools exist, what they cost per turn, usage evidence, and keep/remove decisions. This file is a mirror maintained for API-level detail (signatures, return shapes). Where the two disagree, the review document wins.

A comprehensive guide to all tools available in the `src/aria/tools` package. Each tool returns JSON-formatted responses. Tools are organized into **categories** managed by a centralized registry, plus a unified `ax` dispatcher that routes to domain tools (web, browser, memory, knowledge, research, HTTP, python, processes, documents, mcp).

## Output Size and Persistence

Tools never drop data to fit the model's context, and no single tool result
returns tens of thousands of characters inline (a local 4B model may have a
small window). Small results are returned inline; when a result set exceeds
~4 KB, the complete output is written to disk and the response carries:

- `results_file`/`tree_file`/`content_file`/`stdout_file` — path to the full output.
- a bounded preview in the normal result field (`matches`, `findings`, `tree`, `entries`, …):
  at most 2 KB / 10 items by default; knowledge, memory, and academic search
  allow a 4 KB preview so 2–3 items are visible inline.
- `preview_count`/`preview_truncated` (or `truncated` when the caller's own
  `max_results` limit stopped the search).
- a `hint` telling the agent to continue with
  `read_file(offset=..., length=...)`.

Large search results are persisted as JSON Lines (one item per line) so
`read_file` can navigate them line by line. `read_file` is chunked to at most
8,000 characters per call (lines longer than 2,000 chars are truncated with a
notice) and returns `has_more`, `next_offset`, and `chars_returned`; the file
on disk is the complete artifact. As a last-resort backstop, the workflow
persists any other tool output above 8,000 characters to a file with a short
head/tail preview.

All of these figures are upper bounds for a 64K-token served context window.
They scale down with the actual served window (floor 0.25x) via
`aria.core.budget` — for example on a GPU-clamped 16K window a `read_file`
chunk is 2,000 chars and the persist threshold is 1,000 chars.

## Docstring Convention

All tool function docstrings follow an LLM-friendly format designed to help the LLM make good tool-selection decisions. Each docstring includes:

- **One-line summary** — what the tool does.
- **When to use** — positive signals (use when) and negative signals (do NOT use when) with cross-references to alternative tools.
- **Why** — the tool's purpose in the ecosystem and what problem it solves.
- **Args** — parameter descriptions (with `reason` noted as for logging/auditing).
- **Returns** — response structure.
- **Important** — gotchas, constraints, and tips.

The model does **not** read these docstrings. The registry (`aria.tools.registry.DESCRIPTIONS`) gives each direct tool a short, plain description, and the `ax` tool uses `build_ax_description()` (`aria.tools.ax.dispatcher`), which lists every enabled family and the arguments of the most-used commands. Without an explicit description, LlamaIndex would prepend the Python signature to the docstring, which costs tokens and teaches nothing the JSON schema doesn't already say. `src/aria/tools/tests/test_tool_schemas.py` keeps the descriptions short and signature-free.

---

## Table of Contents

1. [Core Infrastructure](#1-core-infrastructure)
2. [Tool Registry](#2-tool-registry)
3. [Browser Tools](#3-browser-tools)
4. [Python Tools](#4-python-tools)
5. [File Operations](#5-file-operations)
6. [HTTP Tools](#6-http-tools)
7. [Memory Tools](#7-memory-tools)
8. [Process Tools (background jobs)](#8-process-tools-background-jobs)
9. [Web Tools](#9-web-tools)
10. [Shell Tools](#10-shell-tools)
11. [ax Dispatcher](#11-ax-dispatcher)

---

## 1. Core Infrastructure

**Package:** `aria.tools`

### Overview

Shared utilities, decorators, constants, error handling, and retry mechanisms used across all tool modules.

### Constants (`aria.tools.constants`)

| Constant | Value | Description |
|----------|-------|-------------|
| `BASE_DIR` | `Path` | Base directory for file operations (defaults to `Data.path`, overridable via `ARIA_TOOLS_DATA_FOLDER`) |
| `DOWNLOADS_DIR` | `BASE_DIR / "downloads"` | Directory for downloads |
| `MAX_FILE_SIZE` | `5 * 1024 * 1024` | Maximum file size for processing (5 MB) |
| `DEFAULT_TIMEOUT` | `30` | Default timeout for operations (env: `ARIA_DEFAULT_TIMEOUT`) |
| `MAX_TIMEOUT` | `600` | Maximum timeout limit (env: `ARIA_MAX_TIMEOUT`) |
| `NETWORK_TIMEOUT` | `10` | Network request timeout (seconds) |

### Decorators (`aria.tools.decorators`)

#### `log_tool_call(func)`

Logs tool calls with reason parameter. Extracts reason from the first argument. Auto-detects sync/async.

```python
@log_tool_call
def my_tool(reason: str, ...) -> str:
    ...
```

### Utilities (`aria.tools.utils`)

| Function | Description |
|----------|-------------|
| `utc_timestamp() -> str` | Generate UTC ISO 8601 timestamp |
| `safe_json(data, *, default, indent, ensure_ascii) -> str` | Safe JSON serialization with fallback to `str()` |
| `tool_response(tool, reason, data=None, exc=None, **context) -> str` | Auto-selects success/error response |
| `tool_success_response(tool, reason, data, **context) -> str` | Standardized success JSON |
| `tool_error_response(tool, reason, exc, **context) -> str` | Standardized error JSON |
| `get_function_name(depth=1) -> str` | Get calling function name |

**Success response structure:**
```json
{
  "status": "success",
  "tool": "tool_name",
  "reason": "why this was called",
  "timestamp": "2024-01-01T12:00:00Z",
  "data": { }
}
```

**Error response structure:**
```json
{
  "status": "error",
  "tool": "tool_name",
  "reason": "why this was called",
  "timestamp": "2024-01-01T12:00:00Z",
  "error": {
    "code": "ERROR_CODE",
    "message": "Human-readable message",
    "type": "ExceptionClassName",
    "recoverable": false,
    "how_to_fix": "Recovery guidance"
  }
}
```

> **Status invariant:** Any failed call reports `status: "error"` — either
> from a raised exception (`tool_error_response`, top-level `error` block)
> or from a structured failure returned as `tool_response(...,
> data={"error": ...})` (the error stays inside `data`). A response whose
> `status` is `"success"` never carries an `error` key, so the agent can
> branch on `status` alone.

### Error Handling (`aria.tools.errors`)

`ToolError` -- base exception for all tool operations:

| Attribute | Type | Default | Description |
|-----------|------|---------|-------------|
| `code` | `str` | `"INTERNAL_ERROR"` | Machine-readable error code |
| `recoverable` | `bool` | `False` | Whether the agent can retry |
| `how_to_fix` | `str` | `"An unexpected error occurred."` | Recovery guidance |

---

## 2. Tool Registry

**Module:** `aria.tools.registry`

### Overview

Centralized, categorized tool loading. Agents load tools by category through the registry. Tools are wrapped as `llama_index.core.tools.FunctionTool` instances.

### Categories

The chat agent loads exactly six tools from three categories:

| Category | Constant | Tools |
|----------|----------|-------|
| **CORE_LITE** | `"core_lite"` | `shell` |
| **FILES_LITE** | `"files_lite"` | `read_file`, `write_file`, `edit_file`, `search_files` |
| **AX** | `"ax"` | The unified `ax` dispatcher |

`ALL_CATEGORIES` = `[CORE_LITE, FILES_LITE, AX]`.

> Domain tools (web, browser, knowledge, research, HTTP, python, processes, documents, mcp) are **not** separate categories — they are all routed through the single `ax` dispatcher.

### API

#### `get_tools(categories=None) -> List[FunctionTool]`

Load tools by category. `None` loads `ALL_CATEGORIES`. Deduplicates by name so the same tool is never registered twice.

```python
from aria.tools.registry import AX, CORE_LITE, FILES_LITE, get_tools

tools = get_tools([CORE_LITE, FILES_LITE, AX])  # what the Aria agent loads
```

Each category has a private loader that lazily imports the tool modules and wraps them with `FunctionTool.from_defaults()`, passing the model-facing description from `DESCRIPTIONS` (or `build_ax_description()`).

---

## 3. Browser Tools

**Package:** `aria.tools.browser` -- **Routed via:** `ax` (family `browser`: `visit`, `click`, `screenshot`, `close`) -- **Requires:** Browser (`aria browser download`)

Browser automation using the self-contained Obscura headless browser with Playwright CDP. Supports rendering, screenshots, and stealth mode (default on). Browser starts automatically with the Aria server. Every request, redirect, and subresource is routed through the SSRF guard; non-public addresses are aborted.

### `visit_url(reason, url)` -- async

Visit a URL and get rendered page content. The page stays open so you can interact with it via `browser_click`.

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `reason` | `str` | Yes | Why you are visiting this URL |
| `url` | `str` | Yes | The URL to navigate to |

**Returns:** JSON with URL, title, persisted content metadata (`content_file`, `content_preview`, `content_size`).

### `browser_click(reason, selector)` -- async

Click an element by CSS selector on the currently open page.

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `reason` | `str` | Yes | Why you are clicking |
| `selector` | `str` | Yes | CSS selector (e.g., `button.accept`, `a[href="/next"]`, `#submit-button`) |

**Returns:** JSON with updated page content metadata.

### `browser_screenshot(reason, full_page=True)` -- async

Capture the current page as a PNG under the workspace browser directory, for the user to open (the model cannot view the image).

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `reason` | `str` | Yes | -- | Why you are taking the screenshot |
| `full_page` | `bool` | No | `True` | Full scrollable page or viewport only |

**Returns:** JSON with `screenshot_file`, `url`, `title`, `content_type`, `size_bytes`, and `full_page`.

### `browser_close(reason)` -- async

Close the current browser page (navigates to `about:blank`; the browser itself stays running).

```python
await browser_click("Accepting cookies", "button.accept")
await browser_screenshot("Capturing the results table")
await browser_click("Going to next page", "a.next-page")
```

---

## 4. Python Tools

**Package:** `aria.tools.development` -- **Routed via:** `ax` (family `python`, command `run`)

Consolidates `check_python_syntax`, `check_python_file_syntax`, `execute_python_code`, `execute_python_file` into one tool.

### `python(reason, code?, file?, args?, timeout=30, check_only=False)`

Execute or validate Python code. Provide **exactly one** of `code` or `file`.

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `reason` | `str` | Yes | -- | Why you're running this |
| `code` | `str` | One of code/file | `None` | Python code string |
| `file` | `str` | One of code/file | `None` | Path to Python file |
| `args` | `List[str]` | No | `None` | CLI arguments for `sys.argv` |
| `timeout` | `int` | No | `30` | Max seconds (capped at `MAX_TIMEOUT`, default 600, env: `ARIA_MAX_TIMEOUT`) |
| `check_only` | `bool` | No | `False` | Validate syntax only |

**Returns (check_only):** `{ "valid": true, "message": "Syntax is valid" }`

**Returns (execution):** `{ "success": true, "stdout_file": "/path/to/output.txt", "exit_code": 0 }`

Fields `stdout_file` and `stderr_file` are present only when the corresponding
output is non-empty. Use `read_file` on the returned paths to inspect output.

```python
python("Testing algorithm", code="print(sum(range(10)))")
python("Running tests", file="test_suite.py", args=["--verbose"])
python("Validating module", file="module.py", check_only=True)
```

---

## 5. File Operations

**Package:** `aria.tools.files` -- **Category:** `FILES_LITE`

| Module | Tools |
|--------|-------|
| `unified_read` | `read_file`, `search_files` |
| `write_operations` | `write_file`, `edit_file` |

All paths resolved relative to `BASE_DIR` with security validation.

### `read_file(reason, file_name, offset=0, length=0, max_lines=200)`

Read file contents with optional chunking.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `reason` | `str` | -- | Why you're reading |
| `file_name` | `str` | -- | Path relative to `BASE_DIR` |
| `offset` | `int` | `0` | 0-indexed starting line |
| `length` | `int` | `0` | Lines to read (0 = all) |
| `max_lines` | `int` | `200` | Max lines per read (capped at 200) |

- `offset=0, length=0`: Full file (subject to `max_lines` and the 8,000-char
  chunk budget)
- Otherwise: Chunked read with `has_more`, `next_offset`
- Lines longer than 2,000 chars are truncated with a notice

**Returns:** JSON with `file_name`, `lines[]`, `offset`, `lines_returned`,
`chars_returned`, `total_lines`, `has_more`, `next_offset`, `mode`, `hint`.

### `search_files(reason, pattern="", mode="name", file_pattern="**/*", recursive=True, max_results=500, max_depth=3, context_lines=2, path=".")`

Find files by name (`mode="name"`, regex; empty pattern lists every file),
search content (`mode="content"`, regex), or show a folder tree
(`mode="tree"`, depth-limited by `max_depth`).

The full result set is never truncated. Large result sets are written to
`results_file` (JSONL) or `tree_file` (JSON), and the response contains a
bounded `matches`/`tree` preview plus `preview_truncated` and a navigation
hint. `truncated: true` means the caller's `max_results` limit stopped the
search; raise it for a complete list.

- `mode="content"` match snippets are a ~600-char window around the hit
  (ellipses when cut) with context lines capped at 200 chars, so one
  minified/generated line cannot blow the response.
- `mode="tree"` previews are bounded by depth, children per directory, and a
  2,500-char size budget.

**Returns:** JSON with `matches[]`, `count`, or `tree`, plus totals, preview
metadata, and the persisted file path when one was written.

### `write_file(reason, file_name, contents, mode="overwrite")`

Write or append. Auto-creates parent dirs. Atomic writes with backup.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `reason` | `str` | -- | Why you're writing |
| `file_name` | `str` | -- | Absolute path |
| `contents` | `str` | -- | Content to write |
| `mode` | `"overwrite"` \| `"append"` | `"overwrite"` | `"overwrite"` or `"append"` |

**Returns (overwrite):** `bytes_written`, `lines_written`, `created`, `backup_created`
**Returns (append):** `bytes_appended`, `new_total_lines`, `new_file_size`

### `edit_file(reason, file_name, offset, length=0, new_lines?)`

Insert, replace, or delete lines. Always creates backup.

| `length` | `new_lines` | Operation |
|----------|-------------|-----------|
| `0` | provided | **Insert** at offset |
| `> 0` | provided | **Replace** lines |
| `> 0` | `None` | **Delete** lines |

**Returns:** `operation`, `offset`, `length`, `lines_affected`, `old_total_lines`, `new_total_lines`, `backup_created`.

```python
edit_file("Adding import", "module.py", offset=2, new_lines=["import os"])
edit_file("Updating fn", "module.py", offset=2, length=3, new_lines=["def new():"])
edit_file("Removing code", "module.py", offset=2, length=3)
```

---

## 6. HTTP Tools

**Package:** `aria.tools.http` -- **Routed via:** `ax` (family `http`, command `request`)

### `http_request(reason, method, url, headers?, body?, timeout?)`

General-purpose HTTP requests via `httpx` with validated redirect following.
Every URL, including each redirect hop, passes the SSRF guard: loopback,
private, link-local, and cloud-metadata addresses are rejected with
`url_not_public`. Response bodies are persisted under the tool output
directory and pruned after 7 days.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `reason` | `str` | -- | Why you're requesting |
| `method` | `str` | -- | `GET`, `POST`, `PUT`, `DELETE`, `PATCH`, `HEAD`, `OPTIONS` |
| `url` | `str` | -- | URL to request |
| `headers` | `Dict[str, str]` | `None` | Request headers |
| `body` | `str` | `None` | Request body |
| `timeout` | `int` | `30` | Timeout seconds (capped at `MAX_TIMEOUT`, default 600, env: `ARIA_MAX_TIMEOUT`) |

**Returns:** `status_code`, `headers`, `url`, `body_file`, `body_size`, `content_type`. The body is persisted to disk and returned as a file path. Never raises -- returns error data on failure.

```python
http_request("Fetching data", "GET", "https://api.example.com/users")
http_request(
    "Creating user",
    "POST",
    "https://api.example.com/users",
    headers={"Content-Type": "application/json"},
    body='{"name": "Alice"}',
)
```

---

## 7. Memory Tools

**Package:** `aria.tools.memory` -- **Routed via:** `ax` (family `memory`, `inject_action` enabled)

Persistent key-value store across conversations. SQLite-backed. This is the
long-term memory store (entries survive restarts and conversation
boundaries). Notes that only matter within the current task belong in the
conversation or a workspace file.

> **Renamed family.** This store used to be exposed under the `ax knowledge`
> family. The `knowledge` family now serves a **different** purpose — see
> the Knowledge Hub section below.

### `memory(reason, action, key?, value?, tags?, entry_id?, query?, max_results=10, agent_id?)`

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `reason` | `str` | -- | Why you're using the store |
| `action` | `str` | -- | `store`, `recall`, `search`, `list`, `update`, `delete` |
| `key` | `str` | `None` | Entry key (for `store`/`recall`) |
| `value` | `str` | `None` | Value (for `store`/`update`) |
| `tags` | `List[str]` | `None` | Tags for categorization (multiple tags AND together) |
| `entry_id` | `str` | `None` | UUID (for `update`/`delete`) |
| `query` | `str` | `None` | Search query |
| `max_results` | `int` | `10` | Max results |
| `agent_id` | `str` | per-user | Resolved per requesting user; do not provide |

> **Scoping:** in multi-user deployments every user's turns resolve
> `agent_id` to a per-user namespace (`aria::<user>`), so memories are
> never shared across accounts. Single-user CLI/TUI sessions keep the
> plain `aria` namespace.

| Action | Required | Returns |
|--------|----------|---------|
| `store` | `key`, `value` | `entry_id`, `key`, message |
| `recall` | `key` | `found`, entry data |
| `search` | `query` | `results_count`, `results[]` |
| `list` | -- | `count`, `entries[]` |
| `update` | `entry_id`, `value` | `entry_id`, message |
| `delete` | `entry_id` | `entry_id`, message |

> `action` is injected automatically by the `ax` dispatcher from the
> `command` argument (do not pass it in `args`).

```python
ax(
    reason="Save preference",
    family="memory",
    command="store",
    args={"key": "lang", "value": "Python", "tags": ["prefs"]},
)
ax(reason="Check preference", family="memory", command="recall", args={"key": "lang"})
ax(reason="Search memory", family="memory", command="search", args={"query": "Python"})
```

### Knowledge Hub (`ax knowledge`) -- on-demand document indexing

**Routed via:** `ax` (family `knowledge`) -- **Requires:** `KnowledgeHub.enabled` (`ARIA_KNOWLEDGE_ENABLED=true`)

A separate, optional subsystem that indexes a configured documents directory
into the vector store for grounded answers. It is **not** the key-value
memory store. Three commands:

| Command | Description |
|---------|-------------|
| `status` | Report indexing state (counts, indexed/skipped files) |
| `search` | Retrieve chunks for a query (agent-autonomous grounding) |
| `reindex` | Re-scan the configured directory and index new/changed documents |

The background reindex also runs automatically at startup when enabled.
Reranking uses an in-process FastEmbed ONNX cross-encoder on CPU (no server or
VRAM); it is enabled by default and can be disabled with
`ARIA_KNOWLEDGE_RERANK_ENABLED=false`.
`ARIA_KNOWLEDGE_WATCH=true` polls for changed files.

### Research tools (`ax` research family)

| Command | Description |
|---------|-------------|
| `run` | Plan sub-questions, search web + academic + knowledge, fetch open-access full text when available, extract claim/quote evidence, verify quotes, audit cited sentences, measure sub-question coverage, and write a cited report + evidence JSON to `workspace/reports/` |
| `schedule_add` | Create a recurring brief (name, question, interval_minutes) |
| `schedule_list` | List schedules and their last report path |
| `schedule_remove` / `schedule_pause` / `schedule_resume` | Manage schedules |

Scheduled briefs run while the API server or an interactive TUI/REPL is running.

---

## 8. Process Tools (background jobs)

**Package:** `aria.tools.process` -- **Routed via:** `ax` (family `processes`)

Aria's only background-job mechanism. `start` returns immediately with the job's `name` and PID; the process runs in its own session, so it keeps going after the turn ends and after Aria exits. State is persisted to `~/.aria/processes.json`; stdout/stderr go to log files under `~/.aria/logs/processes/`. Without `working_dir`, jobs start in the Aria workspace, the same default as `shell` and the file tools. Default concurrency limit is 10 (configurable via `ARIA_MAX_PROCESSES`).

The agent reports the job's name and ends its turn instead of polling. The TUI session panel lists running jobs (`◐ name · 7m`), announces when one finishes, and `/jobs` in the REPL lists them. A job that died is shown as exited, because liveness is checked by PID.

### `process(reason, action, name?, command?, args?, timeout?, working_dir?, env?, signal_name?)`

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `reason` | `str` | -- | Why |
| `action` | `str` | -- | `start`, `stop`, `status`, `logs`, `list`, `restart`, `signal` |
| `name` | `str` | `None` | Unique process name (letters, digits, `.`, `_`, `-`) |
| `command` | `str` | `None` | Executable name or path (for `start`) |
| `args` | `List[str]` | `None` | Arguments (passed as an argv list, never via a shell) |
| `timeout` | `int` | `None` | Positive timeout in seconds |
| `working_dir` | `str` | `None` | Working directory |
| `env` | `Dict[str, str]` | `None` | Additional environment variables |
| `signal_name` | `str` | `None` | Signal name for `signal` (e.g. `SIGTERM`, `SIGKILL`) |

| Action | Required | Returns |
|--------|----------|---------|
| `start` | `name`, `command` | `name`, `pid`, message |
| `stop` | `name` | `name`, message |
| `status` | `name` | `name`, `pid`, `status`, `return_code` |
| `logs` | `name` | `stdout`, `stderr` (tails), `stdout_file`, `stderr_file` (full logs) |
| `list` | -- | `processes[]` |
| `restart` | `name` | `name`, `pid`, message |
| `signal` | `name`, `signal_name` | `name`, message |

> `action` is injected automatically by the `ax` dispatcher (do not pass it in `args`).
>
> `logs` returns the last 2 KB of each stream plus the full
> `stdout_file`/`stderr_file` paths; read those with
> `read_file(offset=..., length=...)` for the complete log.

**Security:** Blocklist includes `shutdown`, `reboot`, `halt`, `poweroff`, `mkfs`, `dd`, `shred`, `wipe` (matched by binary name). Commands always run as an argv list with `shell=False`; for pipes or redirects invoke an explicit shell, e.g. `command="bash", args=["-c", "..."]`.

```python
process(
    "Starting server",
    action="start",
    name="devserver",
    command="python",
    args=["-m", "http.server", "8080"],
)
process("Checking", action="status", name="devserver")
process("Reading logs", action="logs", name="devserver")
process("Stopping", action="stop", name="devserver")
```

---

## 9. Web Tools

**Package:** `aria.tools.search` -- **Routed via:** `ax` (family `web`)

### `web_search(reason, query, max_results=20)`

Searches the web using Tavily when `TAVILY_API_KEY` is set, falling back to webserp — a metasearch CLI that queries Google, DuckDuckGo, Brave, Yahoo, Mojeek, Startpage, and Presearch in parallel with browser impersonation. No API keys required for the webserp path, though scraping engines can be rate-limited or served anti-bot challenge pages.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `reason` | `str` | -- | Why |
| `query` | `str` | -- | Search query |
| `max_results` | `int` | `20` | Max results (capped at 20) |

**Returns:** `findings[]` with `url`, `title`, `content` (a ~320-char snippet), and `engine` per result. Large result sets add `results_file` (JSONL) and a preview count; read the file for the rest. Returns URLs, not page content -- use `visit_url` or `download` to fetch full pages. A failed provider is skipped for a cooldown (60 s) and identical successful queries are cached (300 s).

### `download(reason, url, output="auto", custom_headers?, max_size?, convert_to_markdown=False)`

Download files (PDFs, images, archives, HTML, etc.) to disk. Every redirect
hop is checked by the SSRF guard; loopback and private addresses are rejected
with `url_not_public`.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `reason` | `str` | -- | Why |
| `url` | `str` | -- | Direct URL |
| `output` | `str` | `"auto"` | `auto`, `markdown`, `text`, `binary` |
| `custom_headers` | `Dict[str, str]` | `None` | HTTP headers |
| `max_size` | `int` | `None` | Max bytes (default and cap: 5 MB) |
| `convert_to_markdown` | `bool` | `False` | Convert HTML to markdown |

**Returns:** `file_path`, `metadata` (mime_type, size_bytes), optionally a markdown version.

### YouTube Transcription -- routed via `ax web youtube`

**Function:** `get_youtube_video_transcription` -- downloads YouTube captions to disk.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `reason` | `str` | -- | Why you need this transcript |
| `url` | `str` | -- | Full YouTube video URL |
| `languages` | `List[str]` | `None` | Preferred languages in order (e.g. `["en", "es"]`). Default: English |

**Returns:** `file_path`, `metadata` (with `video_id`, `transcript_segments`, `estimated_duration`).

> Persistence-first: writes to disk, returns file metadata (not content).

---

## 10. Shell Tools

**Package:** `aria.tools.shell` -- **Category:** `CORE_LITE`

Execute shell commands with timeout handling, output capture, and security constraints. `shell` blocks the turn until the commands exit; anything that should outlive the turn belongs in `ax processes start` (never `&` or `nohup`).

### `shell(reason, commands, stop_on_error=True, timeout?, working_dir?, env?)`

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `reason` | `str` | -- | Why |
| `commands` | `str`, `List[str]`, `Dict`, or `List[Dict]` | -- | Command(s) to execute |
| `stop_on_error` | `bool` | `True` | Stop batch on failure |
| `timeout` | `int` | `30` | Default timeout (capped at `MAX_TIMEOUT`, default 600, env: `ARIA_MAX_TIMEOUT`) |
| `working_dir` | `str` | `BASE_DIR` | Default working directory |
| `env` | `Dict[str, str]` | `None` | Additional environment variables |

**Input formats:**

| Format | Example |
|--------|---------|
| Single string | `"git status"` |
| List of strings | `["git pull", "pip install -r reqs"]` |
| Single dict | `{"command": "git status"}` |
| List of dicts | `[{"command": "git pull"}, {"command": "pytest"}]` |

**Command dict fields:**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `command` | `str` | Yes | Full command string (supports pipes, redirects, chaining) |
| `timeout` | `int` | No | Per-command timeout |
| `working_dir` | `str` | No | Per-command directory |
| `env` | `Dict[str, str]` | No | Per-command environment variables |
| `continue_on_error` | `bool` | No | Continue batch on failure |

**Response format:**

Single commands return a standard envelope whose `data` holds the result:

```json
{
  "status": "success",
  "tool": "shell",
  "reason": "Echo hello",
  "timestamp": "2026-01-01T12:00:00Z",
  "data": {
    "command": "echo hello",
    "return_code": 0,
    "execution_time": 0.001,
    "stdout_file": "/path/to/shell_output/20260101_120000_stdout_a1b2c3d4.txt",
    "stdout_head_tail": "hello"
  }
}
```

Fields `stdout_file`/`stderr_file` and `stdout_head_tail`/`stderr_head_tail`
are present only when the corresponding output is non-empty. Use `read_file`
on the returned paths to inspect full output.

Batch commands (2+) return a **results array** under `data`:

```json
{
  "status": "success",
  "data": {
    "results": [
      {"command": "echo hello", "return_code": 0, "stdout_file": "/path/.../stdout_*.txt", "stdout_head_tail": "hello", "execution_time": 0.001},
      {"command": "echo world", "return_code": 0, "stdout_file": "/path/.../stdout_*.txt", "stdout_head_tail": "world", "execution_time": 0.001}
    ],
    "execution_time": 0.002,
    "stopped_early": false
  }
}
```

Blocked commands return `status: "error"` with the `COMMAND_BLOCKED` code and
a `how_to_fix` telling the agent to hand the user a copy-paste command.
Timeouts return `status: "error"` with code `command_timeout`; partial output
stays available through the `stdout_file`/`stderr_file` context paths. Batch
responses set `timed_out: true` and a `hint` when any command times out.

```python
shell("Git status", commands="git status")
shell(
    "Building",
    commands=[
        "git pull",
        "pip install -r requirements.txt",
        "python -m pytest",
    ],
)
```

---

## 11. ax Dispatcher

**Module:** `aria.tools.ax` -- **Category:** `AX`

Unified dispatcher that routes `family`/`command` pairs to native Python functions. Replaces shell-based `ax <family> <command>` calls with direct function dispatch -- same structured JSON responses, zero subprocess overhead. Use `family="help"` to list families, and `family="help"`, `command="lookup"` with `args={"topic": "<family>"}` to fetch a family's detailed on-demand reference.

### `ax(reason, family, command, args?)`

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `reason` | `str` | Yes | Why you are calling this |
| `family` | `str` | Yes | Command family (see table below) |
| `command` | `str` | Yes | Subcommand within the family. Use `"help"` to list available commands |
| `args` | `Dict[str, Any]` | No | Keyword arguments for the target function (excluding `reason`) |

> `reason` is always required and passed by the caller. For families with `inject_action` enabled (`memory`, `processes`, `documents`), `action` is set automatically from `command` -- do not pass it in `args`. Unknown args are not passed to the target; the response carries a `warning` naming the ignored args and the accepted ones, so the model can correct the next call. A wrong-argument `TypeError` becomes an `invalid_args` error with an `accepted_args` list. Mistook family names are recovered too: `family="youtube"` (and the tool name `get_youtube_video_transcription`) route to `web youtube`, and when such an alias drops the model's `command`, the `warning` explains the reroute and names the recovery call.

### Command Matrix

| Family | Commands | Description |
|--------|----------|-------------|
| `web` | `search`, `academic`, `fetch`, `youtube` | Web/scholarly search, content download, YouTube transcripts |
| `browser` | `visit`, `click`, `screenshot`, `close` | Render pages, click elements, capture screenshots, close the page |
| `memory` | `store`, `recall`, `search`, `list`, `update`, `delete` | Persistent key-value memory across sessions (SQLite-backed) |
| `knowledge` | `status`, `search`, `reindex` | Knowledge hub retrieval/indexing (requires `ARIA_KNOWLEDGE_ENABLED`) |
| `research` | `run`, `schedule_add`, `schedule_list`, `schedule_remove`, `schedule_pause`, `schedule_resume` | Deep research reports and recurring briefs |
| `http` | `request` | REST API calls (GET/POST/PUT/DELETE/PATCH). Responses persisted to disk |
| `python` | `run` | Execute Python code or file in a sandboxed subprocess |
| `processes` | `start`, `stop`, `status`, `logs`, `list`, `restart`, `signal` | Manage background processes (dev servers, build watchers, pipelines) |
| `documents` | `convert`, `extract`, `status` | Convert office/PDF/HTML to markdown; OCR images to text; check the Granite-Docling converter |
| `mcp` | `list`, `call` | Discover and invoke Model Context Protocol servers |
| `help` | *(any)*, `lookup` | List families/commands; `lookup` fetches a family's detailed reference |

MCP servers are configured in `~/.aria/mcp.json`; live client sessions are wired in the MCP milestone.
Named servers (including stdio) are configured with `aria mcp add`
(see the README CLI reference); users can also paste SSE/streamable-http
URLs directly when `features.mcp.user_servers.enabled` is on.

### Web command arguments

| Command | Required | Optional |
|---------|----------|----------|
| `search` | `query` | `max_results` |
| `academic` | `query` | `sources`, `max_results` |
| `fetch` | `url` | `output`, `convert_to_markdown`, `custom_headers`, `max_size` |
| `youtube` | `url` | `languages` |

### Browser command arguments

| Command | Required | Optional |
|---------|----------|----------|
| `visit` | `url` | -- |
| `click` | `selector` | -- |
| `screenshot` | -- | `full_page` |
| `close` | -- | -- |

### Examples

```python
# Web search
ax(
    reason="Find Python tutorials",
    family="web",
    command="search",
    args={"query": "python asyncio tutorial"},
)

# Visit a page (renders JS)
ax(
    reason="Reading docs",
    family="browser",
    command="visit",
    args={"url": "https://example.com"},
)

# Memory store
ax(
    reason="Save preference",
    family="memory",
    command="store",
    args={"key": "lang", "value": "Python", "tags": ["prefs"]},
)

# Background job: returns at once; report the name and end the turn
ax(
    reason="Long crawl the user asked to run in the background",
    family="processes",
    command="start",
    args={
        "name": "crawl-arxiv",
        "command": "python",
        "args": ["crawl.py", "--out", "results.jsonl"],
    },
)

# Help
ax(reason="List web commands", family="web", command="help")
ax(
    reason="Detailed web reference",
    family="help",
    command="lookup",
    args={"topic": "web"},
)
```

### Error Handling

| Error Code | Meaning |
|------------|---------|
| `missing_reason` | The `reason` argument was not provided. |
| `missing_required_args` | `family` and/or `command` missing. |
| `unknown_family` | Invalid family name. Lists available families. |
| `unknown_command` | Invalid command for the family. Lists available commands. |
| `import_error` | Could not load the target module. |
| `invalid_args` | Wrong arguments passed to the target function. Includes `accepted_args`. |
| `execution_error` | Runtime error in the target function. |

---

## CLI Access

Web and browser access are available through the `ax` CLI:

| Command | Description |
|---------|-------------|
| `ax web search "query"` | Web search |
| `ax web fetch "url"` | Fetch URL content (auto-detects file vs website) |
| `ax web youtube "url"` | YouTube transcript |
| `ax browser visit "url"` | Visit a page in the browser (stays open for click) |
| `ax browser click "selector"` | Click element on the current page |
| `ax browser screenshot` | Capture the current page as PNG |
| `ax browser close` | Close browser page |
| `ax python run "file"` | Run a Python file |

Academic search (`ax(family="web", command="academic")`) and the research,
documents, http, and mcp families are agent tool calls, not `ax` CLI
subcommands.

---

## Quick Reference

| Task | Tool / ax command |
|------|-------------------|
| Run shell commands | `shell` |
| Read a file | `read_file` |
| Write/create a file | `write_file` |
| Edit lines in a file | `edit_file` |
| List files / search by name or content / show tree | `search_files` |
| Search the web | `ax web search` |
| Visit a website (render JS) | `ax browser visit` |
| Click a web element | `ax browser click` |
| Capture a page screenshot | `ax browser screenshot` |
| Close the browser page | `ax browser close` |
| Download a file | `ax web fetch` |
| Get a YouTube transcript | `ax web youtube` |
| Run Python code | `ax python run` |
| Make HTTP requests | `ax(family="http", command="request")` |
| Run a background job | `ax processes start` |
| Check / stop a background job | `ax processes status` / `logs` / `stop` |
| Persistent memory | `ax memory <action>` |
| Reindex knowledge hub | `aria knowledge reindex` or `ax knowledge reindex` |
| Enable/disable knowledge hub | `aria knowledge enable` / `aria knowledge disable` |
| Convert office/PDF to markdown | `ax(family="documents", command="convert")` |
| OCR an image to text | `ax(family="documents", command="extract")` |
| Check Granite-Docling converter | `aria documents status` or `ax(family="documents", command="status")` |
| List MCP servers | `aria mcp list` or `ax(family="mcp", command="list")` |
| Call an MCP tool | `ax(family="mcp", command="call")` |

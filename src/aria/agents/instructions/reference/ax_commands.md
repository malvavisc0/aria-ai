# `ax` Command Reference

Call `ax` with four top-level JSON fields: `reason` (string), `family` (string), `command` (string), and `args` (a **JSON object**, not a string). Pass function-specific parameters as keys inside `args` — never as top-level fields, and never as a stringified/escaped copy of an object.

**Correct** — `args` is a real nested object, even when its values are large or contain quotes/newlines:
```json
{
  "reason": "Run a Python script that sends a test email",
  "family": "python",
  "command": "run",
  "args": {
    "code": "import smtplib\nprint('hello')",
    "check_only": false
  }
}
```

**Incorrect** — do not encode `args` as a JSON string (the dispatcher spreads `args` into the target function's parameters, so a string value fails):
```json
{"reason": "...", "family": "python", "command": "run", "args": "{\"code\": \"...\", \"check_only\": false}"}
```

`reason` is a **required top-level field** — pass it at the top level, never inside `args`. If you omit it, the call still runs but the response carries a warning; always pass reason. `action` is injected automatically from `command` (do not pass it).

## web

| Command | Required | Optional |
|---------|----------|----------|
| `search` | `query` | `max_results` |
| `academic` | `query` | `sources`, `max_results` |
| `fetch` | `url` (one URL string, not a list) | `output`, `convert_to_markdown`, `custom_headers`, `max_size` |
| `youtube` | `url` | `languages` |

> **Flow:** `search` → `fetch` (static pages, binary downloads) or `browser visit` (JS-heavy HTML pages). If a search returns nothing, simplify the query and drop temporal terms; never retry the same pattern more than twice. `youtube` for transcripts, `http request` for custom API calls.

## browser

| Command | Required | Optional |
|---------|----------|----------|
| `visit` | `url` | — |
| `click` | `selector` | — |
| `screenshot` | — | `full_page` |
| `close` | — | — |

> **Flow:** `visit` (stays open for click) → `click`/`screenshot` as needed → `close` when finished. `screenshot` writes a PNG to the workspace for the user to open.

## memory

| Command | Required | Optional |
|---------|----------|----------|
| `store` | `key`, `value` | `tags` |
| `recall` | `key` | — |
| `search` | `query` | `max_results` |
| `list` | — | `tags`, `max_results` |
| `update` | `entry_id`, `value` | — |
| `delete` | `entry_id` | — |

## knowledge

| Command | Required | Optional |
|---------|----------|----------|
| `status` | — | — |
| `search` | `query` | `top_k` |
| `reindex` | — | `force` |

## research

| Command | Required | Optional |
|---------|----------|----------|
| `run` | `question` | `max_sources`, `depth` |
| `schedule_add` | `name`, `question` | `interval_minutes` |
| `schedule_list` | — | — |
| `schedule_remove` | `schedule_id` | — |
| `schedule_pause` | `schedule_id` | — |
| `schedule_resume` | `schedule_id` | — |

> **Deep research:** `research run` plans sub-questions, searches web + arXiv/PubMed/Semantic Scholar + the knowledge hub, extracts claim/quote evidence, verifies quotes against fetched text, and writes a cited Markdown report plus an evidence JSON bundle to `workspace/reports/`. Read the report with `read_file` before answering. Schedules run while the Aria API server (or interactive TUI/REPL) is running; each run writes a new report and records its path in `schedule_list`.

## http

| Command | Required | Optional |
|---------|----------|----------|
| `request` | `method`, `url` | `headers`, `body`, `timeout` |

## python

| Command | Required | Optional |
|---------|----------|----------|
| `run` | `code` (or `file`) | `args`, `timeout`, `check_only` |

> **Prefer over `shell` for computation** — parsing JSON/XML/CSV, calculations, data transformations. Not for CLI tools, file I/O, or long-running processes.
>
> ```json
> {"reason": "Parse the JSON output", "family": "python", "command": "run", "args": {"code": "import json; print(json.loads('[1,2]'))"}}
> ```

## processes

| Command | Required | Optional |
|---------|----------|----------|
| `start` | `name`, `command` | `args`, `timeout`, `working_dir`, `env` |
| `stop` | `name` | — |
| `status` | `name` | — |
| `logs` | `name` | — |
| `list` | — | — |
| `restart` | `name` | `timeout`, `working_dir`, `env` |
| `signal` | `name`, `signal_name` | — |

> **Background jobs.** `start` returns at once with the process `name` and PID; the process keeps running after your reply and after Aria exits. Pass an executable in `command` plus an argv list in `args` (no shell); for pipes, redirects, or `&&`, invoke a shell explicitly with `command: "bash"` and `args: ["-c", "..."]`. `status` reports `running` or `exited`; `logs` returns the last 2 KB of stdout/stderr. Tell the user the name and how to check it, then stop — never poll `status` or `logs` in a loop.
>
> ```json
> {"reason": "Long crawl the user asked to run in the background", "family": "processes", "command": "start", "args": {"name": "crawl-arxiv", "command": "python", "args": ["crawl.py", "--out", "results.jsonl"], "working_dir": "/home/me/.aria/workspace"}}
> ```

## documents

| Command | Required | Optional |
|---------|----------|----------|
| `convert` | `file_name` | `backend`, `max_pages` |
| `extract` | `file_name` | — |
| `status` | — | — |

> **Convert office/HTML/PDF to markdown with `ax documents convert`** (`file_name` = absolute path). Output is persisted to a `.md` file — read it with `read_file` in chunks afterwards. Already-text files (`.txt`/`.md`/`.json`/`.py`/...) are rejected — use `read_file` directly for those.
>
> **Extract text from image(s) with `ax documents extract`** (`file_name` = absolute path to png/jpg/jpeg/webp/bmp/tif/tiff, or an array of paths — a batch is OCR'd in one pass into one `.md` file; read it with `read_file` afterwards). For text inside PDFs use `convert` (same OCR engine). `.gif` has no OCR path — use the vision summary. No fallback if the docling worker is missing — the error tells the user to install it.

## mcp

| Command | Required | Optional |
|---------|----------|----------|
| `list` | — | `server` |
| `call` | `server`, `tool` | `arguments` |

> **External MCP servers.** `list` with no `server` returns the connected-server index (names + tool count). `list` with `server` returns that server's tools + input schemas (persisted to a file when large — read via `read_file`). `call` invokes a tool with raw-dict `arguments`. If `list` returns "No MCP servers connected", no external service is available — fall back to `web`/`http`/`shell`.
>
> **`call` shape** — `tool` is the exact tool name from `list` (kebab-case). Pass the tool's inputs as a JSON object in `arguments`:
> ```json
> {"reason": "...", "family": "mcp", "command": "call", "args": {"server": "whatsapp", "tool": "groups-list", "arguments": {}}}
> ```
> Use `tool`/`arguments` — not `method`, `name`, or `params`.



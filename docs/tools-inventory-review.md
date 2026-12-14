# Aria Tool Inventory and Review

**Status:** SOURCE OF TRUTH for Aria's model-facing tool inventory. Where `docs/tools-inventory.md`, `README.md`, or the prompt files disagree with this document on what tools exist, what they cost, or what is being kept or removed, this document wins and the other file is stale until synced (see §9).
**Date:** 9 December 2026
**Scope:** `src/aria/tools`, the eight model-facing tools, and the `ax` dispatcher
**Evidence:** runtime logs and SQLite state from 2–9 December 2026, plus static analysis of the codebase (all payload figures recomputed from the registry on 9 December 2026)

> **Update (12 December 2026):** the modular `base/*.md` prompt sections were
> consolidated into `aria.md`. References to `base/tools.md` and
> `base/core.md` below are historical; the live prompt is `aria.md` and the
> live API-level inventory is `docs/tools-inventory.md`.

> **Update (14 December 2026):** the `check` CLIs below ("`aria check extras` /
> `ax check extras`") are gone with the family — the diagnostics now live at
> `ax doctor preflight|instructions|extras`. The live `ax` inventory is
> 10 families / 37 commands (`docs/tools-inventory.md` §11).

## 0. Implementation record (9 December 2026)

All recommendations below were implemented on 9 December 2026. Final measured state:

| Measure | Before | After |
|---|---:|---:|
| Model-facing tools | 8 | 6 (`ax`, `shell`, `read_file`, `write_file`, `edit_file`, `search_files`) |
| `ax` families / commands | 12 / 48 | 9 / 37 |
| Tool payload (all families advertised) | 10,258 chars | 8,038 chars |
| Resident system prompt | 1,597 words / 10,469 chars | 1,416 words / 9,173 chars |
| Payload test cap | 10,500 | 8,500 |
| Python removed | — | 4,991 lines (imdb 1,314; reasoning 2,085; finance 1,077 incl. tests; weather 270; `cli/tools.py` 69) |
| Dependencies removed | — | `imdbinfo`, `yfinance` |

Landed changes, in the order they were executed:

1. **`AxSchema.family` is now a `Literal` enum** built from the enabled family set plus `help` (`build_ax_schema` in `dispatcher.py`). Malformed family names are rejected while the request is parsed instead of after a dispatch round-trip. The prose family list is gone — the enum carries it.
2. **`AX_DESCRIPTION` is now `build_ax_description(families)`** (default: `enabled_families()`). `knowledge` is hidden while the hub is disabled and `mcp` while no servers are configured; dispatch still routes both. Lines are ordered most-used first.
3. **IMDb removed** — package, factories, `_DISPATCH` entry, `streaming.py` label branch, fixtures, `imdbinfo` dep.
4. **Finance removed** — package + tests, factories, dispatch entry, labels, `yfinance` dep, `test_dispatcher.py` help fixture (now uses `memory`).
5. **Weather removed** — `web` family trimmed to 7 commands; `aria web weather` CLI dropped; youtube kept.
6. **`check extras` dropped from `ax`** — the `check` family is gone; `aria check extras` / `ax check extras` CLIs remain.
7. **`reasoning` removed** — package, registry entries, `aria tools cleanup-sessions` CLI (whole `cli/tools.py`), streaming labels, test pins, prompt references. The five orphaned `reasoning_*` tables were dropped from `~/.aria/db/tools.db`.
8. **`list_files` merged into `search_files`** — `search_files` gained `mode="tree"` and `max_depth`; empty pattern in name mode lists every file. `ListFilesSchema`, `list_files`, and the flat-listing helpers are gone.
9. **Prompt-side dedup (§4.6)** — the `base/tools.md` capability map is now a purpose table (no command/argument lists); `build_ax_description` owns commands and arguments. Resident prompt: 1,597 → 1,416 words.
10. **Research schedule arg detail and web parenthetical hints trimmed** from the per-turn description (full args stay in `help` lookup). Worst-case description is 1,003 chars, under the 1,024-char OpenAI tool limit; `test_tool_schemas.py` enforces it.
11. **Docs synced** — `README.md` (feature rows, family table, CLI claims fixed), `docs/tools-inventory.md` (sections removed/renumbered), `docs/startup-guide.md`, `docs/decision-flow.md`, env examples.

Deviations from the review as written:

- §4.3 said "500 lines" for finance; actual is 592 implementation + 485 test lines.
- §2 called `reasoning` "the largest per-turn token cost"; corrected above — it was the largest *unused* payload (7th of 8 overall).
- The schema cap was recalibrated 10,500 → 8,500 and the prompt budget 1,646 → 1,475 words to lock in the wins.

## Verdict

Yes, the inventory has removable weight. In order of value:

0. **Constrain `ax`'s schema** (no removal) — 18 of 153 `ax` calls in the window were malformed or missing a family (~12%). Making `AxSchema.family` a `Literal` enum and dropping its redundant prose family list turns those wasted round-trips into schema-level rejections. Costs nothing in payload, removes nothing.
1. **IMDb family** (7 commands) — no recorded use, and when an IMDb task appeared the model used `ax web fetch` instead.
2. **Finance family** (3 commands) — no recorded use and a fragile `yfinance` dependency.
3. **`reasoning` direct tool** — no real use. At 959 characters it is not the largest tool (see §2), but it is the largest payload that earns nothing: every larger tool has recorded use or a merge plan. Removing it is a product decision, not just cleanup.
4. **Consolidate `list_files` into `search_files`** — these overlap and together consume 2,806 characters of the per-turn payload.
5. **De-duplicate the prompt-side capability map** — `base/tools.md` re-states the entire family/command matrix every turn (1,743 chars) in parallel with `AX_DESCRIPTION` (1,483 chars). One of the two should shrink to a pointer.

Keeping the dispatcher architecture is the right call. The problem is not `ax`; it is the long tail of families that are advertised every turn but never exercised.

## 1. How this was assessed

Four sources were used:

- `~/.aria/logs/tools.log` — decorated tool calls from the last week (1,178 lines, 153 `ax` calls).
- `~/.aria/logs/debug.log` — 589 tool-start entries across the same window.
- `~/.aria/db/aria.db` (`tool_runs`, 15 rows) and `~/.aria/db/tools.db` (reasoning sessions, memory, knowledge index, research schedules).
- Static inspection: registry payload sizes, `AX_DESCRIPTION`, dispatcher command matrix, test pins, dependencies, and workspace artifacts.

The limitation is important: this is one user over seven days, and logs rotate. Zero use is suggestive, not proof. The conclusions below lean hardest on cases where there is both zero recorded use and a maintenance or dependency cost. The IMDb case is stronger than that: an IMDb task did occur, and the model chose the generic fetch path anyway.

To re-verify the payload figures after any change: load `aria.tools.registry.get_tools()`, and for each tool sum `len(metadata.description) + len(json.dumps(metadata.get_parameters_dict()))`. `pytest src/aria/tools/tests/test_tool_schemas.py` enforces the budget.

## 2. The inventory today

The agent loads **eight model-facing tools** every turn — `ax` plus seven direct tools (this matches the "You have eight tools" line in `base/tools.md` and the pin in `test_tool_schemas.py:117`):

| Tool | Payload (chars) | Notes |
|---|---:|---|
| `ax` | 2,235 | 1,483-char description + 752-char schema |
| `search_files` | 1,597 | Largest non-`ax` payload |
| `shell` | 1,264 | Heavily used |
| `list_files` | 1,209 | Overlaps `search_files(mode="name")` |
| `edit_file` | 1,109 | |
| `read_file` | 1,069 | |
| `reasoning` | 959 | No real use |
| `write_file` | 816 | |
| **Total** | **10,258** | ~2,600 tokens |

Guardrails in `src/aria/tools/tests/test_tool_schemas.py`: direct-tool descriptions ≤ 400 chars (`:156`), the `ax` description ≤ 1,024 (`:169`, the OpenAI tool limit), and the total ≤ **8,500** (`:176-184`).

`ax` fronts 12 families and 48 commands (`src/aria/tools/ax/dispatcher.py:164-236`, the `_DISPATCH` table):

| Family | Commands | Recorded calls (2–9 Dec) |
|---|---|---:|
| `web` | search, academic, fetch, visit, click, close, weather, youtube | 118 |
| `memory` | store, recall, search, list, update, delete | 3 |
| `knowledge` | status, search, reindex | 0 |
| `research` | run, schedule_add, schedule_list, schedule_remove, schedule_pause, schedule_resume | 0 |
| `finance` | stock, company, news | 0 |
| `imdb` | search, movie, person, filmography, episodes, reviews, trivia | 0 |
| `http` | request | 7 |
| `dev` | run | 1 |
| `processes` | start, stop, status, logs, list, restart, signal | 0 |
| `documents` | convert, extract, status | 0 |
| `check` | extras | 2 (1 `extras`, 1 help) |
| `mcp` | list, call | 0 |

(Plus `help` lookup calls — 4 in the window — which are handled outside `_DISPATCH`, and 18 malformed calls.) The dispatcher itself is cheap and well designed; the description is where the long tail is paid for.

## 3. What the logs show

Model-facing tool calls over the review window:

| Tool | Calls |
|---|---:|
| `shell` | 214 |
| `ax` | 153 |
| `read_file` | 79 |
| `write_file` | 6 |
| `edit_file` | 3 |
| `list_files` | 3 |
| `search_files` | 2 |

`download` (60), `web_search` (57), `http_request` (7), `memory` (2), and `python` (3) also appear in the logs, but these are inner functions invoked by `ax`; they are not additional model-facing tools and should not be double-counted.

That leaves **seven of twelve families with no recorded call at all**: `knowledge`, `research`, `finance`, `imdb`, `documents`, `processes`, and `mcp`.

Some of those are still justified:

- `research` produced two reports on 8 December under `~/.aria/workspace/reports/` (the calls were not made through `ax`, but the pipeline works).
- `documents` is the path `read_file` directs the model to for PDFs and office files.
- `processes` is the only safe way to start background work; `shell` explicitly points at it.
- `knowledge` is disabled by default (`ARIA_KNOWLEDGE_ENABLED` off) and has no index state.
- `mcp` is the pending integration milestone.

## 4. Findings and recommendations

### 4.1 Malformed `ax` calls — fix at the schema (high confidence, no removal)

**Evidence.** 18 of 153 `ax` calls in the window were malformed or missing a family (~12%). Each one costs a wasted round-trip before `_validate_ax_inputs` (`dispatcher.py:359`) returns its `available_families` hint and the model retries.

**Recommendation.** In `AxSchema` (`dispatcher.py:82-101`):

- Constrain `family` with `Literal["web", "documents", ...]` built from `registered_families()` so the API layer rejects unknown families before dispatch.
- The `family` field's description (`dispatcher.py:87-92`) currently re-lists all 12 families in prose — redundant with `AX_DESCRIPTION`. Replace the prose with the enum; the `command` description can likewise name the per-family choices or simply point at `help` lookup.

**Savings.** No payload win (enum values replace prose at roughly neutral cost); the win is error rate. Do this first — it is independent of every removal below.

### 4.2 IMDb — remove (high confidence)

**Evidence.** No recorded calls. The one IMDb-related request in the window fetched `https://www.imdb.com/list/ls500056453/` through `ax web fetch` on 6 December; the model never reached for `ax imdb`. The package is 1,314 Python lines (implementation + tests), and `imdbinfo` is a direct dependency in `pyproject.toml`.

**Why remove.** It is the clearest ratio of maintenance and dependency cost to observed value. It also removes seven commands from the dispatcher description, which makes the remaining families easier for a small model to choose between.

**What removal touches (complete list):**

- `src/aria/tools/imdb/` (package and tests).
- The IMDb imports and factories `_imdb_*` in `src/aria/tools/ax/target_factories.py` (`:130-171`).
- The `imdb` entry in `_DISPATCH` (`dispatcher.py:201-208`), the `AX_DESCRIPTION` line (`:75`, 146 chars), and `imdb` in the `AxSchema` family list (`:90`).
- The `if family == "imdb"` label branch in `src/aria/core/streaming.py:144-145` and its fixture in `src/aria/core/tests/test_streaming.py:67`.
- `imdbinfo` in `pyproject.toml:18`, then re-lock `uv.lock`.
- Prompt references: the family row in `src/aria/agents/instructions/base/tools.md:24`, the `## imdb` section in `src/aria/agents/instructions/reference/ax_commands.md:80-90`.
- The `agent` docstrings in `src/aria/agents/aria.py:5,21,64`.
- The registry module docstring mention (`src/aria/tools/registry.py:7`).
- `README.md` (feature row `:29`-adjacent CLI row `:36`, family table `:133`).
- `docs/tools-inventory.md` (§7 IMDb Tools, the command matrix, the use-case table `:909-915`).

There is no TUI, API, or CLI mirror for IMDb, so the blast radius is contained.

**Savings.** 147 characters of dispatcher description (plus ~6 from the AxSchema family list), one dependency, 1,314 lines of code and its tests. The prompt saving is modest; the maintenance saving is not.

### 4.3 Finance — remove unless it is a product goal

**Evidence.** No recorded calls. The feature lives in `src/aria/tools/search/finance.py` (592 lines) with 485 lines of tests (34 tests). It depends on `yfinance`, which is rate-limit-prone and scrapes an API Yahoo changes without notice.

**Recommendation.** Remove it if Aria is not deliberately a finance assistant. The generic alternatives (`ax web search`, `ax(family="http", command="request")`, `ax web fetch`) cover occasional price or news questions without a dedicated dependency. If finance stays, treat it as a documented, best-effort extra rather than a core family.

**What removal touches (complete list):**

- `src/aria/tools/search/finance.py` and `src/aria/tools/search/tests/test_finance.py`; the re-exports in `src/aria/tools/search/__init__.py`.
- The `_finance_*` factories in `target_factories.py:112-127`.
- The `finance` entry in `_DISPATCH` (`dispatcher.py:196-199`), the `AX_DESCRIPTION` line (`:74`), and `finance` in the `AxSchema` family list (`:90`).
- The `("finance", ...)` labels in `src/aria/core/streaming.py:91-93`.
- The `family="finance"` help test in `src/aria/tools/ax/tests/test_dispatcher.py:135-137`.
- `yfinance` in `pyproject.toml:38`, then re-lock `uv.lock`.
- Prompt references: `base/tools.md:23`, `reference/ax_commands.md:72-78`.
- `src/aria/agents/aria.py:5,21,64` docstrings; `registry.py:7` docstring.
- `README.md:29,36,132`; `docs/tools-inventory.md` (finance subsection of §11, command matrix, examples `:815`, use cases `:906-908`).

**Savings.** One dependency, 592 lines of implementation plus 485 lines of tests, and 60 characters of description.

### 4.4 `reasoning` — remove for the largest no-value saving (product decision)

**Evidence.** The database holds one reasoning session with zero steps and a 39 ms lifetime — a start/end smoke test, not real use. There are no recorded calls in the logs.

**Why it is a strong technical cut.** `reasoning` costs 959 characters (~240 tokens) on **every** turn. To be precise about its rank: `list_files` (1,209), `edit_file` (1,109), `read_file` (1,069), `search_files` (1,597), `shell` (1,264), and `ax` (2,235) all cost more, but each of those has recorded use or a merge plan — `reasoning` is the largest single-tool payload that earns nothing. It duplicates a capability current models already have natively, and the prompt itself says to skip it for straightforward tasks (`src/aria/agents/instructions/base/tools.md:9`).

**Why it is not automatic.** It provides persisted reasoning sessions, which may be a deliberate product differentiator. The TUI only displays the tool result; there is no dedicated reasoning panel, so the code removal is contained — but there **is** a CLI mirror: `aria tools cleanup-sessions` (`src/aria/cli/tools.py`) exists solely to prune `ReasoningDatabase` state and is registered in `src/aria/cli/main.py`. If reasoning goes, that command goes with it (or is rewritten against whatever state remains).

**What removal touches (complete list):**

- `src/aria/tools/reasoning/` (1,577 lines of implementation across 5 modules, 658 lines of tests).
- Its registration and description in `src/aria/tools/registry.py:32-37` and `:87-93` (the `CORE_LITE` loader — the category docstring at `:4` too).
- The reasoning schema test and the eight-tool pin in `src/aria/tools/tests/test_tool_schemas.py:76-81,117-127` (and the `reasoning` entries in the description parametrize at `:133-137`).
- `src/aria/tools/tests/test_registry_slim.py:13-15` (`CORE_LITE` pins `{"reasoning", "shell"}`).
- `src/aria/tools/tests/test_contract_verification.py:12-24` (the Issue #12 signature contract) and the reasoning-as-example references in `src/aria/tools/tests/test_identity.py`.
- `src/aria/cli/tools.py` (whole module) and its registration in `src/aria/cli/main.py`.
- The `reasoning` label in `src/aria/core/streaming.py:106` and fixture in `src/aria/core/tests/test_streaming.py:75`; the docstring mention in `src/aria/core/engine.py:152`; the docstring in `src/aria/tools/identity.py:3`.
- Prompt references: `base/tools.md:9`, `base/core.md:15`.
- Drop the reasoning tables from `~/.aria/db/tools.db`.
- `docs/tools-inventory.md` §10 Reasoning Tools.

**Savings.** 959 characters every turn, ~2,235 lines of code and tests, one of the eight tool slots, and one CLI command's reason to exist.

### 4.5 Consolidate `list_files` into `search_files` (structural)

**Evidence.** `list_files` has 3 calls and `search_files` has 2. Their schemas overlap: `search_files(mode="name")` already enumerates files, while `list_files` adds a tree presentation and depth limits.

**Recommendation.** Teach one tool to do both. Either add a `tree`/`format` option to `search_files`, or drop `list_files` and have the prompt call `search_files(mode="name", pattern="**/*")` when it would have listed. This is the best way to regain headroom without losing a capability.

**What a full drop touches:** `ListFilesSchema` and `files/listing.py` in `src/aria/tools/files/`, the `list_files` description and registration in `registry.py:59-62,113`, its schema test and pin entries in `test_tool_schemas.py:108-110,117-127`, `test_registry_slim.py:23`, the label and tool-grouping references in `core/streaming.py:104,150`, the direct-tool list in `base/tools.md:9`, and `docs/tools-inventory.md` §5.

**Savings.** Up to 1,209 characters if `list_files` is removed outright (less if its options are folded into `search_files`, which grows slightly). Combined, the two tools currently cost 2,806 characters (~700 tokens).

### 4.6 De-duplicate the prompt-side capability map (structural)

**Evidence.** The family/command matrix is stated twice every turn: in `AX_DESCRIPTION` (1,483 chars, in the tool payload) and in the `## Capability Map` block of `src/aria/agents/instructions/base/tools.md` (1,743 chars, in the system prompt). A third copy lives in `reference/ax_commands.md` (159 lines), but that one is served on demand via `ax help lookup` (`dispatcher.py:263`) and is fine.

**Recommendation.** Keep the argument-level detail in exactly one place per audience: let `AX_DESCRIPTION` own the command/argument listing (the model reads it exactly when calling `ax`), and shrink the `tools.md` table to the behavioral guidance it uniquely provides (when to prefer `ax` over `shell`, the notes on `processes`, `mcp`, `documents`). Or the reverse. Either direction frees ~1,200–1,700 characters per turn from the system prompt — on top of the 10,500-char tool budget, which does not count prompt text.

**Savings.** Up to ~1,700 chars/turn of system prompt; also removes a drift source (the two copies can disagree, e.g. when a family is added).

### 4.7 Cheap trims and dynamic gating

These do not require deleting code:

- **Gate disabled families out of the description.** `knowledge` is advertised even when `ARIA_KNOWLEDGE_ENABLED` is off, and `mcp` is advertised even with no servers. Omit disabled families from `AX_DESCRIPTION` and the `AxSchema` family list at runtime. (Combined with §4.1's enum, build the enum from the enabled set.)
- **Drop `check extras` from `ax`.** It can be done with `shell` (`ls .venv/bin`, `command -v`) and the CLI mirrors still exist — both `aria check extras` and `ax check extras` (`src/aria/cli/check.py:318`, mounted in `src/aria/ax_cli/app.py`). It had one recorded call. Full touch list if removed: the `check` family in `_DISPATCH` (`:230-232`), the `AX_DESCRIPTION` line (`:77`), `check` in the AxSchema family list, the `_extras` factory in `target_factories.py:190`, the `("check", "extras")` label in `streaming.py:96`, and the `base/tools.md` row plus its mention in the Resolution Order text.
- **Weather and YouTube.** Both commands had zero calls. Weather is trivially replaceable with `http`/`web search`; YouTube is not, and the model's failed `web fetch` attempts on a YouTube URL on 7 December suggest the command is buried rather than useless. Either remove weather, or keep both and shorten the `web` description line (242 chars — the longest line in `AX_DESCRIPTION`; `research` is second at 240). Weather/YouTube removal touches `src/aria/tools/search/weather.py` / `youtube.py`, their `search/__init__.py` exports, the `_weather`/`_youtube` factories, the `web` entries in `_DISPATCH`, the words in the `web` description line, `streaming.py:69-70`, the rows in `ax_commands.md:35-36` and `base/tools.md`, and the CLI mirrors `aria web weather` / `aria web youtube` (`src/aria/cli/web.py:145-170`, mounted in `ax_cli`). YouTube removal also drops `youtube-transcript-api` from `pyproject.toml`.
- **`research` schedule tail.** The five `schedule_*` commands have zero use and occupy most of the 240-char research line. Keep the capability, but the arg detail belongs in `help` lookup, not the per-turn description.

### 4.8 Documentation drift — fix now, independent of any removal

- `README.md:36` claims "CLI Tool Commands | Domain-specific CLI commands for search, finance, IMDb, and more". No finance or IMDb CLI commands exist; `ax_cli` exposes `check`, `processes`, `memory`, `knowledge`, `web`, `dev` only. Correct the row.
- `README.md:29` lists "finance" among web/research highlights; drop it if §4.3 lands (and it reads oddly even before that).

## 5. What not to remove

- **`shell`, `read_file`, `write_file`, `edit_file`** — the working core.
- **`ax` and `http`** — `http` earned its place as the Reddit JSON workaround (7 calls).
- **`browser` (via `web visit/click/screenshot/close`)** — only two visit snapshots exist (3 December), but it is the only path for JavaScript-rendered and anti-bot pages. It is optional at runtime: the self-contained Obscura binary is downloaded separately and the browser tools gain screenshot capture.
- **`documents`** — referenced by `read_file` as the PDF/office conversion path.
- **`processes`** — the only safe background mechanism, and the destination `shell` explicitly points to.
- **`memory`** — auto-memory now runs after turns, but recall/search remain useful and the payload is small.
- **`research`, `knowledge`, `mcp`** — flagship or feature-flagged capabilities; the issue is their always-on advertising, not their existence.
- **`dev run`** — one `ax` call plus internal use; small and useful for sandboxed Python.

## 6. Suggested sequence

| Step | Change | Resulting payload |
|---|---|---:|
| 0 | Today | 10,258 |
| 0b | `AxSchema.family` enum (§4.1) | ~10,258 (unchanged; error rate drops) |
| 1 | Remove IMDb | ~10,110 |
| 2 | Merge/drop `list_files` | ~8,900 |
| 3 | Remove finance | ~8,840 |
| 4 | Remove `reasoning` (if approved) | ~7,880 |

Steps are independent. If only one change is made, do the schema enum (free) and remove IMDb. If the goal is token headroom rather than dependency cleanup, merge `list_files` and `search_files` first. The prompt-side dedup (§4.6) is orthogonal and saves system-prompt tokens the table does not count.

Removal checklist for any family or tool:

1. Confirm real-world usage beyond the local log sample (server telemetry or longer logs).
2. Delete the package/implementation and its tests.
3. Remove the factory imports, `_DISPATCH` entry, `AX_DESCRIPTION` line, and `AxSchema` family mention (dispatcher).
4. Remove labels/fixtures in `src/aria/core/streaming.py` and `src/aria/core/tests/test_streaming.py`.
5. Remove any dependencies from `pyproject.toml` and re-lock `uv.lock`.
6. Update the prompt files (`base/tools.md`, `reference/ax_commands.md`) and any agent docstrings (`src/aria/agents/aria.py`).
7. Update the mirrors per §9 (`README.md`, `docs/tools-inventory.md`, registry docstring).
8. Re-run `pytest src/aria/tools/tests/ src/aria/tools/ax/tests/ src/aria/core/tests/` and `ruff`; recalibrate the 10,500-character cap if the payload deliberately shrinks.

## 7. Document sync map

This document is authoritative; the files below mirror it and must be updated in the same change that alters the inventory here:

| File | What it mirrors |
|---|---|
| `docs/tools-inventory.md` | API reference: signatures, return shapes, command matrix (§13), use-case table |
| `README.md` | Feature table (rows ~23–38), family table (~125–140) |
| `src/aria/agents/instructions/base/tools.md` | Capability Map family table, direct-tool list |
| `src/aria/agents/instructions/reference/ax_commands.md` | Per-family argument reference (served via `ax help lookup`) |
| `src/aria/core/streaming.py` | Per-tool / per-family status labels |
| `src/aria/tools/ax/dispatcher.py` | `AX_DESCRIPTION`, `_DISPATCH`, `AxSchema` — the runtime implementation of this inventory; disagreement with this document is a bug |
| `src/aria/tools/registry.py` | Direct-tool descriptions and module docstring family list |

## Appendix A: incidental finding

`AX_DESCRIPTION` was 1,483 characters at review time. llama-index 0.14.26's `FunctionTool.to_openai_tool()` enforces a 1,024-character description limit (`.venv/lib/python3.12/site-packages/llama_index/core/tools/types.py:91`). The implemented `build_ax_description()` now measures 1,003 chars with every family advertised (949 chars with runtime gating), and the limit is enforced by `test_tool_schemas.py`.

# Aria TUI — Design Direction and Mockups

**Status:** Design companion to `docs/plan-retire-chainlit.md` (§6.7)
**Date:** 2026-12-02
**Implementation update (2026-12-03):** The composer uses a contextual hint bar
instead of `Footer`; activity now streams below the answer; the context gauge is
`◈ 18k/128k  █▏░░░░░░░░ 14%`; the model block compacts to `N fixes`; and the
session panel folds healthy tools behind `N more tools`. Diagrams below predate
that cleanup.

**Update 2026-12-03:** Worker agents were removed. Long work runs as background jobs (`ax processes start`), and the Tasks panel became the **Session panel**: a charge-style context gauge, attention-first capability rows (`●` ready, `○` disabled, `◌` not checked, `▲` needs fixing), healthy tools folded behind **N more tools**, and a **Background** list of jobs. `/tasks` became `/jobs`. M4 and the key map below predate the 2026-12-03 readability pass; see the implementation update above for current details.
**Scope:** The `aria chat` Textual TUI, its plain-REPL fallback, and the audio-as-tools flows. Aria is a general-purpose assistant — research, reports, code review, experiments — not a coding agent. There is **no microphone mode**: audio is an artifact the assistant reads or writes through `ax voice` tools, never a live input stream.

---

## 0. Product Positioning

Aria is the user's assistant, not a coding agent. The four core workflows are:

- **Research** — gather sources, synthesize a brief, cite claims.
- **Reports** — outline, draft, revise, export.
- **Code review** — inspect a change, run checks, report findings by severity.
- **Experiments** — try an idea, run it, record the result.

Code is one kind of material, not the center of the UI. The TUI should feel like a modern AI assistant: calm, answer-first, evidence visible, artifacts easy to open and export, and free of coding-agent chrome (repo maps, diff-first review, patch staging, terminal emulators).

What that means in practice:

- **Calm surfaces.** Neutral background, one accent color, minimal borders, generous spacing.
- **Answer-first.** The streamed answer is the hero. Activity is one line per step until expanded.
- **Evidence is first-class.** Sources and artifacts have their own panel; citations are chips, not footnotes.
- **Useful shortcuts.** Quick actions and recipes for the four workflows; the composer is always visible.
- **No gimmicks.** No emoji as primary iconography; a small set of text glyphs and semantic colors.

### Visual identity

- Wordmark: `ARIA` (letter-spaced) in the header; the product name in prose is "Aria".
- Voice: concise, warm, specific; no filler. Answers end with a clear next step when useful.
- Accent: mint for focus, links, and the current thread; use distinct success, warning, and error colors only for status.
- Surfaces: `base`, `surface`, `overlay`; borders are 1-cell and low-contrast.
- Type: bold for headings and answer section titles; dim for metadata; no all-caps except tiny labels.

### Shipped Notebook Layout

The transcript and composer fill the main pane with small side margins. The
thread title and model appear in the masthead. At fewer than 110 columns, Threads
becomes a `Ctrl+B` drawer that doesn't resize the transcript. Background Tasks
only take space when there is something to track.

The model name opens **Capabilities**, also available from `Ctrl+K`. It shows
the session's model, feature prerequisites, MCP connection states, and loaded
agent tools. Registered tool families aren't a promise that their backends are
available. The inspector reads known state without starting services or
contacting endpoints; reopen it to see changes after a turn.

The timestamp sits on the prompt for each exchange. Completed turns fold tool
steps into one line (`Ctrl+O`); replies with no tool steps skip the summary.
Markdown tables keep short values together and wrap longer cells. Fetched
sources and local artifacts are grouped in an evidence row below the answer.
Inline numbered citations select the corresponding source in the inspector.
Click the evidence row for a specific answer, or use `Ctrl+J` for the nearest visible
evidence row (most recent as a fallback). In the inspector, `Enter` or `O` opens
links and supported document/media files, `C` copies any item's address, and
`Esc` returns to the conversation.
Tool steps and evidence are restored with the thread; durations are only shown
for turns run in the current session.

`Ctrl+K` opens commands and editable Research, Report, Review, and Experiment
starters. The theme selector offers the dark **aria-notebook** and light
**aria-paper** themes. The mockups below also describe planned interactions that
are not yet in the notebook, such as artifact previews and export actions.

---

## 1. Design Principles

1. **The answer is the hero; the evidence is the proof.** Aria's differentiator is visible work — thinking, actions, sources — but it must never bury the answer. Fold activity into one summary line when a turn ends.
2. **Assistant, not agent.** The UI is organized around tasks a person has (research, report, review, experiment), not around code repositories, diffs, or patch staging. Code review is a workflow, not the identity.
3. **One turn, one block.** Prompt, answer, activity, evidence. Activity streams below the answer in execution order, so the eye lands on the answer first and the work remains one level down.
4. **Progressive disclosure.** One line per step (`web search "…" ✓ 1.2s`), expandable to arguments and output. Thinking is a dim summary when done and a scrolling stream while running.
5. **Panes, not windows.** A sidebar (session panel above threads) and an artifacts/sources panel dock around a scrollable chat column. Everything degrades at 80×24 and works over SSH in 256 colors.
6. **Streaming everywhere.** Tokens, thinking, and step status arrive as events and render incrementally; background jobs are polled only while one runs.
7. **Terminal-native conventions.** `Ctrl+C` cancels the turn, `Ctrl+Q` quits, `?`/`Ctrl+K` opens help/palette; mouse is optional.
8. **The plain path is a product.** `aria chat --plain` and `aria ask` share the event stream and remain fully usable on a dumb terminal.

---

## 2. Inspiration Survey

We borrow interaction patterns, not identities. The visual and content model comes from general AI assistants; the timeline mechanics come from coding tools.

| Source | What it does well | What we borrow |
|--------|-------------------|----------------|
| **Claude / ChatGPT** | Answer hierarchy, quiet thinking disclosure, a composer that stays out of the way, artifacts | Answer-first layout, collapsed reasoning, composer with attachments |
| **Perplexity** | Citations are part of the answer, sources are inspectable | Citation chips, a Sources panel, "cited N×" |
| **NotebookLM** | Source-grounded research; documents are first-class | Source cards, brief/report artifacts |
| **Notion AI** | Documents as outputs, export actions | Report preview, export to Markdown/PDF |
| **Crush** (Charmbracelet) | "Focus mode" folds activity after a turn; compact rows; quiet spinner | Collapsed-by-default activity, one-line steps, pane layout |
| **Claude Code** | Inline activity timeline; answer lands last; `Ctrl+C` cancel | Timeline mechanics and cancel semantics |
| **opencode** | Thread/session management; `@path`; model label | Thread sidebar, file references, status bar |
| **Codex CLI** | One binary, scriptable + interactive | `aria ask` / `aria chat` split |
| **Textual widget gallery** | `Markdown`, `Collapsible`, `DataTable`, `ListView`, `OptionList`, `Footer` | Direct widget mapping — no custom rendering stack |

**Not borrowed:** repo maps, diff-first review, patch staging, terminal emulators, coding-agent command names. Code review appears as a workflow with findings and file references, not as a diff viewer.

Streaming Markdown: Textual v4 added `Markdown.append`; later releases (v5–v8) improved highlighting, tables, and selection. Textual is the default TUI stack.

---

## 3. Screen Map

| # | Screen | Opened by |
|---|--------|-----------|
| M1 | Welcome / empty thread | `aria chat`, `aria chat --new` |
| M2 | Active turn (streaming) | sending a prompt |
| M3 | Finished turn (collapsed) | automatic on turn end; `Ctrl+O` toggles |
| M4 | Threads + Tasks panes | always docked; `Ctrl+B` toggles sidebar |
| M5 | Command palette + recipes | `Ctrl+K` |
| M6 | Artifacts & Sources panel | `Ctrl+J`; auto on `ArtifactCreated` |
| M7 | Audio as tools | `@file.mp3` + prompt, or "read this aloud" |
| M8 | Error & cancellation | `Ctrl+C`, step failure, backend loss |
| M9 | Plain REPL | `aria chat --plain`, or stdout is not a TTY |
| M10 | One-shot | `aria ask "…"` |
| M11 | Research brief with sources | `/research …` |
| M12 | Report draft & export | `/report …` |
| M13 | Code review | `/review …` |
| M14 | Experiment log | `/experiment …` |

---

## 4. Textual Widget Mapping

| Mockup region | Textual widget(s) |
|---------------|-------------------|
| Chat column (scrollback) | `VerticalScroll` containing `Markdown` blocks (streamed via `Markdown.append`) |
| Activity rows (thinking, steps) | `Collapsible` (collapsed by default after turn end) wrapping `RichLog` |
| Spinner / running row | `LoadingIndicator` + custom `Label` animation |
| Thread sidebar | `ListView` (grouped "Today / Yesterday / Earlier") |
| Session panel | `Vertical` of one-line `Label`s: model, context meter, capabilities, background jobs (`aria/tui/session.py`) |
| Artifacts/Sources panel | `TabbedContent` with `OptionList` + `Markdown` preview |
| Composer | `Input` growing to `TextArea` on `Alt+Enter`; slash/`@` completion via `OptionList` overlay |
| Palette | `OptionList` overlay (fuzzy-filtered) |
| Status bar / keys | Custom contextual hint bar (Commands, Threads, New; Evidence/Activity only when present) |

---

## 5. Mockups

### M1 — Welcome / empty thread

```
╭─ ARIA ───────────────────────────────────────────────────────────────────────╮
│ ministral-14b · local · mcp: 2 servers                                   ?   │
╰──────────────────────────────────────────────────────────────────────────────╯

  Aria 0.5.0 · thread "Untitled"                           created just now

  What are we working on?

  Quick actions
    /research   gather sources and synthesize a cited brief
    /report     draft, revise, and export a document
    /review     inspect code or a document and report findings
    /experiment try an idea, run it, and record the result

  Or just type. Attach files with @path.

  /attach  add files    /knowledge  ground in docs    /enhance  improve prompt
  /new     new thread   /resume     pick a thread     /jobs     background jobs

╰──────────────────────────────────────────────────────────────────────────────╯
│ > ▌                                                                          │
╰──────────────────────────────────────────────────────────────────────────────╯
  ^C cancel turn  ^N new thread  ^K commands  ^B sidebar  ^J artifacts  ^Q quit
```

### M2 — Active turn (streaming)

```
╭─ ARIA ─ ministral-14b · local · "Solid-state battery survey" ────────────────╮
│                                                                              │
│  You                                                        14:02            │
│  research solid-state batteries — compare energy density, cycle              │
│  life, and 2026 commercialization status                                     │
│                                                                              │
│  Aria                                                       14:02            │
│    ▸ Thinking · 12s                                          hide ^T         │
│      I should search recent literature first, then fetch the two             │
│      most cited 2026 reviews, then compare against Toyota and                │
│      QuantumScape announcements…                                             │
│                                                                              │
│    ✓ web search "solid-state battery 2026 energy density"      1.2s          │
│    ✓ fetch nature.com/…/sst-review-2026                        3.4s          │
│    ◌ web search "QuantumScape QS-350 cycle life"               running       │
│                                                                              │
│    ## Solid-state batteries in 2026                                          │
│    Energy density has reached **400–500 Wh/kg** in lab cells…                │
│    ▌                                                                         │
│                                                                              │
╰──────────────────────────────────────────────────────────────────────────────╯
│ > ▌                                                     working · 3 steps    │
╰──────────────────────────────────────────────────────────────────────────────╯
  ^C cancel  ^T thinking  ^O activity  ^B sidebar  ^J artifacts  ^Q quit
```

Notes: activity rows are one line while running; the spinner is a rotating glyph in the `▸` slot, not braille. Late results correlate by `tool_id` and light up their row when they land. The answer is never wrapped in a second box.

### M3 — Finished turn (collapsed)

```
│                                                                              │
│  You                                                        14:02            │
│  research solid-state batteries                                              │
│                                                                              │
│  ▸ thought for 14s · 3 steps · 2 sources                       expand ^O      │
│                                                                              │
│  Aria                                                        14:03            │
│  ## Solid-state batteries in 2026                                            │
│  Energy density has reached **400–500 Wh/kg** in lab cells. Cycle life is    │
│  the remaining bottleneck: …                                                 │
│                                                                              │
│  ◆ 1 artifact · 2 sources                                      open ^J       │
│                                                                              │
```

When the turn ends, thinking and step rows fold into a single summary line. `Ctrl+O` expands the full activity in place. This is the default because most reads are re-reads.

### M4 — Session panel + threads

```
 A R I A  / Solid-state battery scan        ● qwen3.8-flash · Remote  ▲ 1  ▾
─────────────────────────────────────────────────────────────────────────────
                                                   │  SESSION
  ▌ Where do solid-state batteries stand?   15:36  │
                                                   │  ● qwen3.8-flash
    Bottom line: solid-state cells ship in small   │  ◈ 18k/128k  █▏░░░░░░░░ 14%
    volumes in 2026; yield, not chemistry, now     │
    sets the pace.                                 │  ● Web search
                                                   │  ● Browser
    Key findings                                   │  ● Documents
    • Pilot lines are real. … source               │  ● Image OCR
    • Yield is the bottleneck. … source            │  ● Knowledge
                                                   │  ○ Voice · not installed
                                                   │  ▲ zotero · unavailable
                                                   │
                                                   │  BACKGROUND
                                                   │  ◐ crawl-arxiv · 7m
                                                   │  ───────────────────────
                                                   │  THREADS
 ╭─────────────────────────────────────────────╮   │  ▎ Solid-state battery scan
 │ › Ask Aria…   @path attaches a file  ↵ Send │   │    Q3 report summary
 ╰─────────────────────────────────────────────╯   │
```

The masthead dot shows idle (`●` green), working (`◌`), or error (`●` red); `N fixes` counts capabilities that need fixing, and the button opens the Capabilities screen. Each capability row's tooltip carries the detail and the fix command. Optional add-ons that aren't installed read `○ … not installed` instead of a warning. Background jobs appear only while some exist; the list refreshes every 3 seconds while a job runs, and a toast announces each job that finishes. Thread rows show the auto-generated title (from `core/title.py` → `ThreadRenamed`). On narrow terminals the whole sidebar is the `Ctrl+B` drawer.

### M5 — Command palette + recipes

```
╭─ Commands ─────────────────────────────────────────────── type to filter ────╮
│ > rep_                                                                       │
│                                                                              │
│   /report …          draft, revise, and export a document                    │
│   /research …        gather sources and synthesize a cited brief             │
│   /review …          inspect code or a document and report findings          │
│   /experiment …      try an idea, run it, and record the result              │
│                                                                              │
│   /attach …          add files to the next prompt                            │
│   /transcript …      transcribe an audio file (ax voice)                     │
│   /jobs              list background jobs                                    │
│                                                                              │
│   recent: /enhance /knowledge /new                                           │
╰──────────────────────────────────────────────────────────────────────────────╯
```

Recipes are **starter prompts**, not new engine features. Picking one inserts a well-formed prompt into the composer; the user can edit it before sending.

### M6 — Artifacts & Sources panel

```
╭─ Artifacts · thread "Solid-state battery survey" ────────────── 3 items ──────╮
│  [ Artifacts ]  Sources                                                       │
│                                                                              │
│   ▸ sst-survey.md              text/markdown   14 KB   created 14:03         │
│   ▸ figure-1.png               image/png      220 KB   created 14:03         │
│   ▸ sst-review-2026.md         text/markdown    8 KB   created 14:03         │
│                                                                              │
│   ── preview: sst-survey.md ──────────────────────────────────────────────── │
│   ## Solid-state batteries in 2026                                           │
│   Energy density has reached 400–500 Wh/kg in lab cells…                     │
│                                                                              │
╰──────────────────────────────────────────────────────────────────────────────╯
   o open · c copy path · e export · ↵ preview · tab switch · esc close
```

Sources tab:

```
╭─ Sources · thread "Solid-state battery survey" ──────────────── 4 items ──────╮
│  Artifacts  [ Sources ]                                                       │
│                                                                              │
│   ▸ nature.com       A 2026 review of solid-state electrolytes      cited 2× │
│   ▸ sciencedirect    QuantumScape QS-350 cycle-life data            cited 1× │
│   ▸ toyota.com       Toyota solid-state roadmap                     cited 1× │
│                                                                              │
│   ── preview ─────────────────────────────────────────────────────────────── │
│   "Energy density has reached 400–500 Wh/kg in lab cells…"                   │
│   nature.com/articles/sst-review-2026                                        │
│                                                                              │
╰──────────────────────────────────────────────────────────────────────────────╯
   o open URL · c copy URL · ↵ preview · esc close
```

Citations resolve through the SSRF-guarded fetch in `core/citations.py`; local artifacts live under `<workspace>/uploads` or `workspace/` per `core/attachments.py`.

### M7 — Audio as tools (no mic mode)

Audio enters and leaves a thread as **files and artifacts**, through the `ax voice` tool family. There is no microphone capture, no push-to-talk, no live STT stream in the TUI.

**M7a — Understand audio** (`ax voice transcribe` — exists today; its whisper server is currently started by the web UI's lifecycle, and moves to `aria.core.lifecycle`):

```
│  You                                                        14:11            │
│  @~/audio/meeting.mp3  transcribe this and list the action items             │
│                                                                              │
│  Aria                                                       14:11            │
│    ◌ voice transcribe "meeting.mp3"                            running       │
│        ffmpeg → 16 kHz mono WAV → whisper.cpp                                │
│    ✓ voice transcribe "meeting.mp3"                            22s           │
│        transcript 12,431 chars → workspace/transcripts/meeting_3f2a.txt      │
│    ✓ read_file workspace/transcripts/meeting_3f2a.txt          0.1s          │
│                                                                              │
│    Here are the action items from the meeting: …                             │
│                                                                              │
│  ◆ meeting_3f2a.txt (transcript) · meeting.mp3 (source)          open ^J      │
```

**M7b — Generate audio** (new `ax voice synthesize` tool):

```
│  You                                                        14:20            │
│  read the executive summary aloud so I can play it in the car                │
│                                                                              │
│  Aria                                                       14:20            │
│    ## Executive summary … (text written first, as usual)                     │
│                                                                              │
│    ◌ voice synthesize "Executive summary. Revenue grew…"       running       │
│        kokoro TTS → WAV                                                      │
│    ✓ voice synthesize "Executive summary. Revenue grew…"       4s            │
│        audio 1.8 MB → workspace/audio/summary_9c1e.wav                        │
│                                                                              │
│  ♪ summary_9c1e.wav · 0:58 · voice: af_heart                     open ^J      │
```

The running row updates in place; the two `voice transcribe` / `voice synthesize` lines show before and after.

Interaction rules:

- The **answer text is always produced first**; audio is a follow-up artifact, so a TTS failure never loses the answer.
- The TUI never plays audio itself by default (`o` hands the file to the OS opener). An optional `p` play uses `ffplay`/`afplay` if present — a convenience, not a feature.
- Long transcripts persist to `workspace/transcripts/` (existing threshold: 2 000 chars) and the agent reads them via `read_file`; short ones return inline.
- When the whisper/kokoro servers are not up, the tools return a structured error with a fix hint (`aria voice status`, `aria voice download`) — `stt_unavailable` for `transcribe` (already exists) and `tts_unavailable` for `synthesize` (new, same shape).
- Mic-only plumbing from the web UI (`on_audio_*` hooks, `audioop` RMS silence detection) is deleted with Chainlit and is **not** part of this design.

### M8 — Error & cancellation

```
│  You                                                        14:25            │
│  keep fetching that broken URL until it works                                │
│                                                                              │
│  Aria                                                       14:25            │
│    ✓ fetch https://example.invalid/paper.pdf                   0.3s          │
│      ✗ fetch failed — HTTP 404                                               │
│                                                                              │
│  ✗ Turn failed · upstream: connection reset after 3 retries                  │
│    partial answer preserved · ^R retry · E edit prompt                       │
```

Cancel:

```
│    ◌ web search "…"  ─ ─ cancelled ─ ─                                       │
│  ✗ Turn cancelled · 2 steps stopped · partial answer saved                   │
│    ^R retry · E edit prompt                                                  │
```

`Ctrl+C` during a turn: cancels the turn, keeps partials (`TurnFailed` with `cancelled` semantics). `Ctrl+C` at an empty prompt (REPL): second press exits.

### M9 — Plain REPL (`aria chat --plain`, SSH-safe)

```text
aria chat --plain
Aria 0.5.0 · model ministral-14b · endpoint local · type /help or ? for commands

you> @~/audio/meeting.mp3 summarize the decisions

  · voice transcribe "meeting.mp3" .................... ok (22s)
  · read_file transcripts/meeting_3f2a.txt ............ ok (0.1s)

aria> ## Decisions
      1. Ship the beta on March 3…
      (full markdown rendered by Rich; activity rows are dim one-liners)

  ◆ transcripts/meeting_3f2a.txt

you> /jobs
running crawl-arxiv 7m python crawl.py --out results.jsonl

you> /quit
```

History lives in `~/.aria/history` (prompt_toolkit). Same slash commands as the TUI. Renders with Rich only — no Textual, no alternate screen.

### M10 — One-shot

```text
$ aria ask "transcribe @~/audio/standup.wav and give me the three blockers" --json
{"event":"TurnStarted","thread_id":"th_7c2","user_message_id":"m1","assistant_message_id":"m2"}
{"event":"ToolCallStarted","tool_id":"t1","name":"voice.transcribe","label":"voice transcribe \"standup.wav\""}
{"event":"ToolCallFinished","tool_id":"t1","output":{"file_path":"workspace/transcripts/standup_88ab.txt"},"is_error":false}
{"event":"AnswerDelta","text":"The three blockers are "}
…
{"event":"TurnFinished","answer_text":"The three blockers are …","tools_called":["voice.transcribe"],"has_thinking":false}
$ echo $?
0
```

Exit codes: `0` success, `1` model/tool error, `2` usage error. Without `--json`, Rich streams markdown to stdout; `--no-stream` prints the answer only.

### M11 — Research brief with sources

```
╭─ ARIA ─ ministral-14b · local · "Solid-state battery survey" ────────────────╮
│                                                                              │
│  You                                                        14:02            │
│  /research solid-state battery commercialization in 2026                     │
│                                                                              │
│  Aria                                                       14:02            │
│    ▸ plan · 4 steps                                          hide ^T         │
│      1. find 2026 reviews and manufacturer announcements                     │
│      2. compare energy density, cycle life, and production status            │
│      3. separate lab results from shipping products                          │
│      4. write a cited brief                                                  │
│                                                                              │
│    ✓ web search "solid-state battery 2026 review"              1.4s          │
│    ✓ fetch nature.com/…/sst-review-2026                        3.4s          │
│    ✓ fetch toyota.com/…/solid-state-roadmap                    1.1s          │
│    ✓ write_file reports/sst-2026-brief.md                      0.2s          │
│                                                                              │
│    ## Solid-state batteries in 2026                                          │
│    **Bottom line:** pilot production is real; mass-market cost is not.       │
│                                                                              │
│    1. Energy density: 400–500 Wh/kg in lab cells, 300–350 in pilot lines.    │
│       [nature.com] [sciencedirect]                                           │
│    2. Cycle life: 1,000+ cycles demonstrated, but not at automotive scale.   │
│       [nature.com]                                                           │
│    3. Commercialization: Toyota and QuantumScape target 2027–2028 pilots.    │
│       [toyota.com] [quantumscape.com]                                        │
│                                                                              │
│    **What to watch:** cost per kWh, sulfide electrolyte supply, and          │
│    low-temperature performance.                                              │
│                                                                              │
│  ◆ reports/sst-2026-brief.md · 4 sources                         open ^J      │
╰──────────────────────────────────────────────────────────────────────────────╯
│ > ▌                                                                          │
╰──────────────────────────────────────────────────────────────────────────────╯
```

Notes: citations are inline chips; the Sources tab lists every fetched source; the brief is an artifact ready to export.

### M12 — Report draft & export

```
╭─ ARIA ─ ministral-14b · local · "Q3 competitive landscape" ──────────────────╮
│                                                                              │
│  You                                                        15:10            │
│  /report Q3 competitive landscape from @~/reports/q3/ and the web            │
│                                                                              │
│  Aria                                                       15:10            │
│    ✓ read 6 files from reports/q3/                            0.3s           │
│    ✓ web search "competitor pricing Q3 2026"                  1.7s           │
│    ✓ outline report                                           0.1s           │
│    ✓ write report                                             0.4s           │
│                                                                              │
│    ## Q3 competitive landscape                                               │
│    **Executive summary**                                                     │
│    Pricing pressure increased in the mid-market; two competitors moved       │
│    downmarket, and one launched an enterprise tier.                          │
│                                                                              │
│    ### What changed                                                          │
│    - Competitor A cut entry pricing by 15% …                                 │
│    - Competitor B launched an enterprise plan …                              │
│                                                                              │
│    ### Implications                                                          │
│    …                                                                         │
│                                                                              │
│  ◆ reports/q3-competitive-landscape.md · 6 files · 3 sources     open ^J      │
╰──────────────────────────────────────────────────────────────────────────────╯
│ > ▌                                                                          │
╰──────────────────────────────────────────────────────────────────────────────╯
```

Artifact actions: `o` open, `e` export (Markdown; PDF if `pandoc`/`typst` is available), `c` copy path, `↵` preview. Export is an artifact action, not a separate mode.

### M13 — Code review

```
╭─ ARIA ─ ministral-14b · local · "Review auth changes" ───────────────────────╮
│                                                                              │
│  You                                                        16:02            │
│  /review the auth changes in src/aria/db/auth.py and the new session tests   │
│                                                                              │
│  Aria                                                       16:02            │
│    ✓ read src/aria/db/auth.py                                 0.1s           │
│    ✓ read tests/test_auth_integration.py                      0.1s           │
│    ✓ run pytest tests/test_auth_integration.py                2.8s  passed   │
│                                                                              │
│    ## Review — auth changes                                                  │
│    **Verdict: request changes** · 3 findings                                 │
│                                                                              │
│    ### High                                                                  │
│    - **Token expiry is not checked on refresh** — src/aria/db/auth.py:142   │
│      A refreshed token can outlive the session; add an expiry assertion      │
│      and a regression test.                                                   │
│                                                                              │
│    ### Medium                                                                │
│    - **Password comparison is not constant-time** — src/aria/db/auth.py:88  │
│      Use `hmac.compare_digest` or the existing helper.                       │
│                                                                              │
│    ### Low                                                                   │
│    - **Test name is misleading** — test_auth_integration.py:57               │
│      `test_login_ok` also covers the expired-token path.                     │
│                                                                              │
│    **Next:** fix High + Medium, add the expiry test, re-run the suite.       │
│                                                                              │
│  ◆ review-auth.md · 3 findings                                   open ^J      │
╰──────────────────────────────────────────────────────────────────────────────╯
│ > ▌                                                                          │
╰──────────────────────────────────────────────────────────────────────────────╯
```

Notes: no diff-first review, no patch staging. Findings carry severity, file:line, and a concrete next action. If a diff is useful, it appears as an artifact — not as the primary surface. The review summary is an artifact.

### M14 — Experiment log

```
╭─ ARIA ─ ministral-14b · local · "Embedding model experiment" ────────────────╮
│                                                                              │
│  You                                                        16:40            │
│  /experiment does the new embedding model improve retrieval on our docs?     │
│                                                                              │
│  Aria                                                       16:40            │
│    ▸ plan · 3 steps                                          hide ^T         │
│      1. index the sample set with both models                                │
│      2. compare recall@10 on 40 queries                                      │
│      3. write the experiment log                                             │
│                                                                              │
│    ✓ run benchmark --model old                                 12s  done     │
│    ✓ run benchmark --model new                                 14s  done     │
│    ✓ compare results                                           0.1s          │
│                                                                              │
│    ## Experiment — embedding model comparison                                │
│    **Result: new model wins on recall@10 (0.71 → 0.78).**                    │
│    Latency is 8% higher; indexing cost is unchanged.                         │
│                                                                              │
│    | metric      | old  | new  |                                             │
│    |-------------|------|------|                                             │
│    | recall@10   | 0.71 | 0.78 |                                             │
│    | latency p50 | 42ms | 45ms |                                             │
│                                                                              │
│    **Recommendation:** adopt for retrieval; keep the old model for           │
│    latency-sensitive paths.                                                  │
│                                                                              │
│  ◆ experiments/2026-12-02-embedding.md                           open ^J      │
╰──────────────────────────────────────────────────────────────────────────────╯
│ > ▌                                                                          │
╰──────────────────────────────────────────────────────────────────────────────╯
```

Notes: experiments are first-class work products; the log captures commands, results, and a recommendation. Code is one input, not the frame.

---

## 6. Keybindings (TUI)

| Key | Action |
|-----|--------|
| `Enter` | Send prompt |
| `Alt+Enter` | Newline in input (input grows) |
| `Ctrl+C` | Cancel current turn (at empty prompt: second press quits in `--plain`) |
| `Ctrl+Q` | Quit |
| `Ctrl+N` | New thread |
| `Ctrl+K` | Command palette + recipes |
| `Ctrl+B` | Toggle thread sidebar |
| `Ctrl+J` | Toggle artifacts/sources panel |
| `Ctrl+W` | Show background jobs (session panel) |
| `Ctrl+O` | Expand/collapse current turn's activity |
| `Ctrl+T` | Show/hide thinking blocks |
| `Ctrl+R` | Regenerate last turn |
| `E` (on a user message) | Edit and re-run from that turn |
| `E` (on an artifact row) | Export selected artifact |
| `O` (on an artifact/source row) | Open with OS default |
| `C` (on an artifact/source row) | Copy path/URL |
| `@` / `/` in input | Completion overlay (`@path`, slash commands) |
| `?` | Help overlay |

Contextual list keys: thread sidebar `n` rename, `d` delete (confirm), `e` export.

---

## 7. Style Tokens

### Surfaces and color

| Token | Use | Fallback |
|-------|-----|----------|
| `$base` | app background | terminal default |
| `$surface` | panels, composer | slightly lighter/darker |
| `$border` | 1-cell rules, panel edges | dim gray |
| `$text` | answer text | default |
| `$muted` | metadata, timestamps, activity rows | dim |
| `$accent` | focus, links, current thread | mint |
| `$success` | ✓ success | green/bold |
| `$warning` | running, warnings | yellow/bold |
| `$error` | ✗ errors, cancellations | red/bold |
| `$thinking` | thinking blocks | dim/magenta |

### Typography and chrome

- **Answer headings:** bold, no underline, one blank line before.
- **Metadata:** dim, right-aligned timestamps.
- **Activity:** one line per step; dim name, status glyph, elapsed time right-aligned.
- **Borders:** only around docked panels and the composer; never around the answer.
- **Spacing:** one blank line between turns; the answer comes before the activity disclosure.
- **Icons:** `▸` activity, `✓` done, `✗` error, `◌` running, `●/○` task steps, `◆` artifact, `♪` audio. No emoji.
- **Motion:** one spinner in the active row; no flashing; streaming cursor `▌`.
- **Themes:** dark by default and a light theme, both using the same semantic tokens. Honor `NO_COLOR` by dropping color while keeping bold/dim; never rely on color alone for status.

### Brand

- Wordmark `ARIA` in the header; product name "Aria" in prose.
- Brand assets (`logo_*`, `theme.json`) move from `src/aria/public/` to `src/aria/assets/` and feed the TUI theme and `--plain` banner.
- Voice: concise, warm, specific. Prefer "Here's the short version" over "As an AI…". End with a next step when useful.

---

## 8. Non-Goals for the TUI

- **No microphone / push-to-talk / live voice chat.** Audio is file-in (transcribe) / file-out (synthesize) via `ax voice`.
- **No coding-agent chrome.** No repo map, diff-first review, patch staging, or terminal emulator. A diff can be an artifact; code review is a workflow with findings, not a diff viewer.
- No embedded terminal emulator widget.
- No in-TUI image rendering beyond what the terminal protocol supports (iTerm/Kitty/Sixel inline previews are a later bonus, never required).
- No multi-column split view in v1 (the panes in M4 are docked regions of one layout, not user-resizable splits).

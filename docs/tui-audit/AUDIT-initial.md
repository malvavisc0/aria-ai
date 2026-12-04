> Initial audit, superseded by [AUDIT.md](AUDIT.md). Preserved for comparison.

# Aria TUI usability audit

**Date:** 2026-12-03
**Scope:** `src/aria/tui/` at Textual 8.2.8
**Method:** headless `App.run_test()` + `Pilot` at 52×20, 80×24, 120×36, and
140×40; dark and light themes; empty, conversation, streaming, evidence, and
capabilities states. Exported with `App.export_screenshot()`, converted at
1.25×.

The exported SVGs reference Fira Code from a CDN. Fira Code is not installed
on this machine, so the PNGs were rendered with Noto Sans Mono. Cell geometry,
colors, wrapping, and clipping are faithful; exact glyph shapes may differ in
your terminal.

## Verdict

The notebook has a strong foundation: answer-first layout, a calm palette,
excellent text contrast, a usable keyboard model, and good table/citation
handling. It is not yet "easy to read" at every size. The main problems are
**chrome that clips at 52 columns**, **a placeholder cursor that covers the
prompt**, **100-character prose lines**, **tool activity above the answer**,
and **a sidebar that shows everything instead of what needs attention**.

| Area | Score | Reason |
| --- | --- | --- |
| Readability | 3 / 5 | 100-char measure; orphaned citations; abrupt transcript edge |
| Scannability | 3 / 5 | Ragged session states; accent used on almost everything |
| Information density | 3 / 5 | Activity above answer; model duplicated in header and sidebar |
| Keyboard flow | 4 / 5 | Good bindings and focus; no context-sensitive footer |
| Discoverability | 3 / 5 | Hints are present but overloaded and sometimes stale |
| Responsiveness | 2 / 5 | Footer and header clip at 52 columns |
| Accessibility | 3 / 5 | Text contrast passes; UI borders are 1.8:1 |
| Layout stability | 3 / 5 | Status row shifts layout; async session rows appear late |
| Feedback | 3 / 5 | "Writing" is good; Send stays live; "Activity" is vague |
| Polish | 4 / 5 | Coherent theme and typography; needs hierarchy discipline |

**Overall: 3.1 / 5 — a good notebook that needs a compact-mode and hierarchy
pass before it feels effortless.**

## What already works

- The answer is the visual center; the user prompt is a distinct band with a
  timestamp, not a chat bubble (screenshot 03).
- Numbered citations, an evidence button, and a modal inspector are a much
  better research pattern than a footer of raw URLs.
- Text contrast is strong: 14.9:1 foreground, 7.5:1 muted on the dark
  background; 12.3:1 and 6.0:1 in the light theme.
- Tables preserve dates and identifiers on one line, wrap prose, and scroll
  horizontally without widening the transcript (`test_table_keeps_dates...`).
- Streaming keeps a blocked cursor, preserves partial answers on cancel and
  failure, and offers a "new reply below" cue when scrolled away.
- The keyboard model is conventional: `Ctrl+K` palette, `Ctrl+B` threads,
  `Ctrl+J` evidence, `Ctrl+O` activity, `Ctrl+N` new, `Esc` back, `Ctrl+C`
  cancel.
- Light and dark themes both exist and both are legible for body text.

## P0 — fix before calling it usable

### P0-1. The 52-column layout clips critical chrome

![52x20 welcome](before/11-welcome-52x20.png)

At 52×20 the footer is cut mid-label at `^O Activ` and `^N New` is gone; the
header shows `ARIA / Untitl...` and `Remote...`; the input hint is cut at
`@path attaches a`. The app treats 110 columns as the compact threshold
(`src/aria/tui/app.py:75`), but the compact layout still assumes roughly 80
columns.

**Fix:** add a second breakpoint (about 72 columns). Below it, hide
`#wordmark`, `#mast-divider`, and `#model`, give the thread title the full
width, shorten the placeholder to `Ask Aria...`, and render a 2-item hint bar
instead of the full `Footer`. Never let a key hint clip; hide it or move it to
`?` help. Add a 52×20 regression test that asserts every `FooterKey` is fully
inside the screen.

### P0-2. The block cursor covers the placeholder's first letter

![80x24 welcome](before/01-welcome-80x24.png)

The input is focused on mount, so the cursor is drawn at position 0 and covers
the `A` in "Ask Aria...". It looks like a selected character rather than an
empty input. The same happens in the light theme (screenshot 10).

**Fix:** render the placeholder without a cursor while `value` is empty, or
prefix the placeholder with a space so the block sits before the text, or use a
bar cursor for empty inputs. Prefer a real solution in an `Input` subclass;
the leading-space hack is only a stopgap.

### P0-3. Send stays Send while a turn is running

![Streaming](before/07-streaming-120x36.png)

During streaming the status says "Writing · Ctrl+C to cancel", but the primary
button still reads `↵ Send`. Clicking it does not send; it only prints "A turn
is running. Your draft is kept." (`src/aria/tui/app.py:175-183`).

**Fix:** while `_turn_active`, change `#send` to `■ Stop` and route it to
`action_cancel_turn`, or disable it with a tooltip and show a separate Stop
button. The primary action must always describe what will happen.

## P1 — the readability and hierarchy pass

### P1-1. Prose runs to 100 characters

![Conversation, 140x40](before/03-conversation-140x40.png)

`#transcript` caps paragraphs at 100 cells (`src/aria/tui/theme.py:110-115`).
At 140 columns with the sidebar, the answer occupies roughly 95–100 characters
per line. The eye loses the next line; this is the single biggest barrier to
"easy to read".

**Fix:** cap prose at 78–82 cells (`max-width: 80`). Consider constraining the
reading column itself (`#reading { max-width: 86; margin: 0 auto; }`) so the
composer and transcript share a measure. At 80 columns the current 74-cell
column is already good; this only affects wide terminals. Update the test that
asserts `paragraph.region.width <= 100` to `<= 84`.

### P1-2. Tool activity sits above the answer and is expanded by default

![Conversation](before/03-conversation-140x40.png)

`TurnAnswer` creates the activity block with `collapsed=False`
(`src/aria/tui/transcript.py:113-119`), so every saved answer leads with
"2 steps" and two tool rows before the answer. During streaming the title is
the generic "Activity" (`transcript.py:181-184`). The answer is pushed below
the fold on a 24-row terminal.

**Fix:** put the answer first and the activity disclosure after it, or collapse
activity by default in history. Keep the live summary in the collapsed title
(`Working · 1 step`, then `2 steps · 4.1s · 1 failed`). This also removes the
layout jump when the activity title changes.

### P1-3. The session sidebar shows everything and aligns nothing

![Wide conversation](before/03-conversation-140x40.png)

The sidebar repeats the model, shows nine tool rows, and mixes rows with no
state (`Web search`, `Documents`) with `off`, `first turn`, and `not running`.
State text starts at a different column on every row, so the eye cannot compare
them. Healthy components crowd out the one thing the panel should surface:
what needs attention.

**Fix:** default to exceptions plus a summary (`2 fixes · 6 ready`), with a
"show all" control that opens the full list (or reuse Capabilities). Remove the
model row (the header already owns it) or remove it from the header on wide
screens. Put state in a fixed-width right-aligned column. Make the whole
session section collapsible.

### P1-4. The header's issue count is ambiguous and cramped

![Header at 80](before/01-welcome-80x24.png)

The header renders `● qwen3.8-flash · Remote▲ 2 ▾` (`app.py:473-489`). There is
no space before `▲`, the triangle has no noun, and at 52 columns the count is
lost entirely after `Remote...`. `#model` can take up to 60% of the masthead
(`theme.py:252`), squeezing the thread title.

**Fix:** label the count (`Remote · 2 fixes`), add spacing, and put the whole
model/issue block in a tooltip. On compact, show only `▲ 2` (with a tooltip) or
hide the block; keep the thread title first.

### P1-5. The footer is overloaded, stale, and clips

![Welcome](before/01-welcome-80x24.png)

Six hints are always visible. `^J Evidence` is shown with no evidence, and
`^O Activity` is shown when there are no steps. The keys and labels run
together (`^KCommands`), and at 52 columns the line clips. This is the opposite
of progressive disclosure.

**Fix:** show 2–3 context-sensitive hints (Commands, Threads, New; Cancel and
Stop during a turn). Add `?` for the full, view-specific list. Use a custom hint
bar rather than the stock `Footer` when context or width matters
(`theme.py:228-231`). Add padding between key and label and a separator between
items.

### P1-6. The transcript ends abruptly at the composer

![Conversation at 80x24](before/04-conversation-80x24.png)

The third bullet is cut mid-line where the scroll viewport ends; the composer
starts immediately. There is no rule, padding, or "more below" cue, so the cut
reads as a rendering bug.

**Fix:** add bottom padding inside the scroll area and a faint top rule or
one-row fade on the composer (`#composer { border-top: solid $border-blurred; }`).
If the chat is scrolled away from the end, reuse the "new reply below" cue as
"more below". Keep the last line scrollable above the composer so it is never
permanently half-visible.

### P1-7. Citation numbers can orphan from their link

![Orphaned citation](before/03-conversation-140x40.png)

In the 140-column shot, `Toyota roadmap` ends a line and `[2]` starts the next
line. The citation marker is a separate text token after a normal space
(`transcript.py:257-288`), so it can wrap away from the label it annotates.

**Fix:** join the label and marker with a no-break space (and ideally keep the
pair as one inline unit). The same treatment applies to units and dollar
amounts.

### P1-8. The status row shifts the layout

The idle screen hides `#status` (`theme.py:208`); when a turn starts, a row
appears and the chat shrinks by one row (screenshot 07). This is a visible jump
in the middle of typing.

**Fix:** reserve the row permanently (blank when idle), or render the status as
a border subtitle on the prompt frame so it overlays rather than reflows. The
latter also keeps the status next to the thing it describes.

### P1-9. The context meter is not legible as a meter

The sidebar shows `context 18k / 128k` followed by `▰▱` cells
(`session.py:140-147`). In the screenshots the bar reads as a thin, low-contrast
line; it is not obvious that it is a progress bar, and there is no percentage.

**Fix:** add an explicit percentage (`ctx 14%`) and use an ASCII fallback
(`[#-----]`) or a 6-cell bar with a clear filled/unfilled contrast. Do not rely
on `▰▱` rendering in every font.

### P1-10. Dialogs have redundant information and waste space

![Evidence](before/05-evidence-120x36.png)

![Capabilities](before/06-capabilities-120x36.png)

Evidence shows the source title, its host, the full URL, and for artifacts the
mime string `text`; the last two are low-value. Capabilities uses a fixed
`height: 36` (`theme.py:320-328`), so it leaves a large empty area under the
content at 120×36, and the name column is too narrow: `Audio transcription`
truncates to `Audio transcript...` even though there is room.

**Fix:** size dialogs to content (`height: auto; max-height: 90%`). In Evidence,
merge title + host on one line and show a file type/size for artifacts. In
Capabilities, let the name take `1fr`, give the status chip a fixed 12–13
cells, and only truncate identifiers. Add a narrow layout test at 52 columns.

## P2 — polish

- **Accent overuse.** Primary green is used for the wordmark, kicker, links,
  citations, prompt mark, cursor, Send, keys, selected thread, evidence button,
  and capability section headers (`theme.py` throughout). Reserve it for
  focus/action and one status; use foreground for headings, muted for metadata,
  and success/warning only for state.
- **Starter block reads as a table.** `f"{name:<12} "` plus a shared panel
  (`app.py:316-333`) makes four buttons look like a 2×2 table with no
  affordance. Add row spacing, a hover/focus border, a `›` marker, and a caption
  (`Tab to choose · Enter to start`).
- **Border and panel contrast.** `border-blurred` is 1.77:1 on dark and 1.97:1
  on light; `panel` vs `background` is 1.05:1 (`theme.py:7-56`). Functional
  dividers and the prompt frame should be at least 3:1. Raise the border to
  about `#4a5f58` (dark) / `#8a9a90` (light); use spacing or a stronger surface
  instead of a nearly identical panel fill.
- **Thread titles truncate the distinguishing words.** The 32-cell sidebar
  renders `Embedding model experime...` and `Solid-state battery surv...`
  (`theme.py:172-192`). Wrap titles to two lines and add a muted relative time,
  or widen the sidebar at 140+ columns.
- **Timestamps are time-only.** `22:45` is ambiguous in a thread that spans
  days. Use relative time (`2m ago`) or a date for older messages.
- **Evidence button mixes two nouns.** `◆ 2 sources · reports/sst-2026-brief.md
  ›` combines a source count and one artifact filename. Use `◆ Evidence · 2
  sources · 1 file ›`.
- **Table numbers are left-aligned.** Right-align numeric columns for
  comparison; keep identifiers and dates intact.
- **Welcome kicker is redundant.** `◆ ARIA NOTEBOOK` repeats the wordmark and
  pushes the actual prompt down. Remove it or replace it with a one-line value
  proposition.

## Suggested order of work

1. **Compact pass:** second breakpoint <72, hide chrome, short placeholder,
   2-item hint bar, 52×20 screenshot test.
2. **Interaction blockers:** placeholder cursor, Send→Stop, transcript edge.
3. **Reading pass:** 80-cell measure, citation no-break, activity below the
   answer and collapsed.
4. **Hierarchy pass:** session exceptions only, header label, accent budget,
   border contrast.
5. **Polish:** auto-height dialogs, starter affordance, thread wrapping, table
   alignment, light-theme border check.

## Acceptance checks

- At 52×20, 80×24, and 140×40: no clipped `FooterKey`, no mid-word truncation
  of instructions, and the thread title keeps meaningful width.
- Prose at 140 columns measures ≤84 cells; citations never start a line
  without their link label.
- During a turn, the primary action is Stop (or disabled with a reason); the
  status row does not change the chat height.
- Body text contrast ≥4.5:1 and functional borders ≥3:1 in both themes.
- Welcome, conversation, streaming, evidence, and capabilities each render at
  52×20 and 80×24 without content hidden under the composer.
- A screenshot regression test runs the matrix above in both themes and
  fails on clipping or horizontal overflow.

## Reproduction

The audit used Textual's headless pilot:

```python
async with app.run_test(size=(size_w, size_h)) as pilot:
    await pilot.pause()
    Path("shot.svg").write_text(app.export_screenshot())
```

Convert with `rsvg-convert -z 1.5 shot.svg -o shot.png`. The full state matrix
lives in `docs/tui-audit/*.png`; screenshots 08 and 03 differ only by the wide
sidebar being toggled off with `Ctrl+B`.

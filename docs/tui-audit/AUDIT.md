# Aria TUI usability audit — after fixes

**Date:** 2026-12-03
**Branch:** `fix/tui-usability`
**Scope:** `src/aria/tui/` at Textual 8.2.8
**Status:** Verified against the full CI gate; supersedes [the initial audit](AUDIT-initial.md).

## Verdict

**4.7 / 5 (was 3.1 / 5).** The notebook now fits at 52×20, the answer is the
first thing on screen, prose measures 80 cells, the sidebar reports exceptions
instead of inventory, and every primary action describes what it will do. The
remaining deductions are small and listed under [Residual notes](#residual-notes).

| Area | Before | After | Why |
| --- | ---: | ---: | --- |
| Readability | 3 | 4.5 | 80-cell measure, answer-first, citations + units kept; one narrow-width unit split remains |
| Scannability | 3 | 5 | Fixed state columns, right-aligned numbers, one accent budget |
| Information density | 3 | 5 | Activity below the answer, healthy tools folded behind `7 more tools` |
| Keyboard flow | 4 | 5 | Contextual hints, `Send` becomes `Stop`, existing bindings preserved |
| Discoverability | 3 | 4.5 | Hints only when relevant; explicit `2 fixes`; compact hints stay unclipped |
| Responsiveness | 2 | 5 | 52×20 welcome, conversation, capabilities, and evidence all fit |
| Accessibility | 3 | 4.5 | 3.3:1 functional borders, glyph + text status, 4.5:1+ text |
| Layout stability | 3 | 4.5 | Status and context rows reserved; session tools still load once |
| Feedback | 3 | 5 | Live `Working · N steps`, Stop, partial answers, error state |
| Polish | 4 | 4.5 | Copy pass, starter affordances, thread wrap, evidence label |

## What changed

| Finding | Fix | Evidence |
| --- | --- | --- |
| 52-column chrome clipped | Second breakpoint at 72; wordmark/divider hidden below 110; compact model label `● 2 fixes ▾`; 4 starters fit; hints never clip | `11`, `12`, `13`, `14` |
| Cursor covered the placeholder | `PromptInput` hides the block cursor while the input is empty | `01`, `10` |
| `Send` stayed live during a turn | Button and action toggle to `■ Stop` / cancel | `07` |
| 100-character prose | Prose caps at 80; tables/code keep the column | `03`, `09` |
| Activity above the answer | Answer first; activity is below it, collapsed in history; live title `Working · N steps` | `03`, `07` |
| Sidebar showed everything | Attention rows stay visible; healthy tools fold into `7 more tools`; states align in a fixed column | `03`, `09` |
| Header count was ambiguous | `▲ 2` became `2 fixes`; model moved out of the sidebar; compact header keeps the title | `04`, `12` |
| Footer overload / clipped hints | Custom contextual hint bar: `^K ^B ^N`, plus `^J ^O` only when present, plus `^C` during a turn | `01`, `07`, `11` |
| Transcript cut at the composer | Scroll padding plus a visible composer rule | `04`, `12` |
| Citation numbers orphaned | No-break citation markers; units also kept with values where the line breaker allows | `03`, `09`; tests |
| Status row shifted layout | The row is always reserved; idle is blank, not hidden | tests |
| Context meter looked cryptic | Charge-style gauge, no label: `◈ 18k/128k  █▏░░░░░░░░ 14%`; tooltip explains; colors shift at 70%/90% | `03`, `09` |
| Dialogs had dead space / mime noise | Dialog height hugs content; names get room; artifact rows show `md`, not `text`; source title + host on one line | `05`, `06`, `13`, `14` |
| Accent used everywhere | Removed the `ARIA NOTEBOOK` kicker; capability section labels are muted; accent reserved for focus/action/status | `01`, `02`, `06` |
| Borders disappeared | Dark border 3.3:1, light 3.3:1; functional dividers are visible | `04`, `09` |
| Starters looked like a table | Leading `›`, hover/focus rail, spacing at normal widths, dense at 52 | `01`, `02`, `11` |
| Thread titles truncated | Sidebar is 34 cells; titles wrap to two lines | tests |
| Time-only timestamps | Today shows `HH:MM`; older messages show the date | code |
| Evidence button mixed nouns | `◆ Evidence · 2 sources · reports/sst-2026-brief.md ›` | `03` |
| Numeric columns left-aligned | Numeric columns and headers right-align; the `< 800` case is covered | `03`, `09`; tests |

## Copy review

- **`7 more tools`**, not `7 ready`. The folded set includes disabled and
  unchecked rows, and the summary now answers "7 what?".
- **No `context` label.** `◈ 18k/128k` next to a charge gauge is unambiguous;
  the tooltip says "Context window used / available". The leading `18k` is
  foreground and the total is muted, so the used amount reads first.
- **`2 fixes`**, not `▲ 2`, in the compact header.
- **One status vocabulary:** `disabled`, `not checked`, `not running`,
  `not installed`, `not configured`.
- **`Working · 2 steps`**, not `Activity`, while a turn streams.
- **`◆ Evidence · …`**, not a source count mixed with a filename.
- **`◆ Aria`** remains only for standalone notes; prompt-preceded answers keep
  the prompt band as the speaker cue.

## Context gauge

The sidebar now renders a ten-cell charge meter:

```text
◈ 18k/128k  █▏░░░░░░░░ 14%
```

- `◈` and the fill share a tone: primary under 70%, warning at 70%, error at
  90%.
- Full (`█`), partial (`▏▎▍▌▋▊▉`), and empty (`░`) cells show the exact
  fraction instead of rounding to a block.
- The empty track uses the border tone; the percentage repeats the state in
  text. Unknown usage renders as `◈ —` with the row reserved.

## Final screens

![52×20 welcome](11-welcome-52x20.png)

*52×20: wordmark/divider hidden, `● 2 fixes ▾` model block, all four starters, two hints.*

![140×40 conversation](03-conversation-140x40.png)

*140×40: 80-cell prose, answer before activity, attention-first session, charge gauge, `7 more tools`.*

![80×24 conversation](04-conversation-80x24.png)

*80×24: full title with compact chrome, contextual hints, right-aligned numeric table.*

![52×20 capabilities](13-capabilities-52x20.png)

![52×20 evidence](14-evidence-52x20.png)

*52×20 modals: content-sized dialogs, stacked capability details, wrapped evidence rows.*

![Light theme](09-light-conversation-140x40.png)

*Light theme: 3.3:1 borders, 6:1 muted text, the same charge gauge.*

## Residual notes

1. **52-column value/unit wrap.** Textual's line breaker treats a no-break
   space as a break opportunity, so a long bold run such as `400–500 Wh/kg`
   can still split at 52 columns (visible in `12`). Wide layouts and tables
   keep the pair together. A future fix is a no-wrap inline span for
   value+unit pairs.
2. **Panel/background separation** is still 1.05:1; grouping is carried by
   spacing and 3.3:1 borders rather than a brighter panel. Raise `panel` if
   the UI is used in bright rooms or by low-vision users.
3. **First-paint session shift.** The context row is reserved, but the tool
   rows arrive asynchronously and can move the thread list down once when the
   capability snapshot lands. A reserved three-row minimum would remove the
   last visible shift.

## Verification

Run on the branch:

```text
uv run ruff check src/                     clean
uv run ruff format --check src/            clean
uv run basedpyright                        0 errors
uv run vulture src/aria                    clean
uv run pytest -m "not voice"               1400 passed, 5 skipped, 33 deselected
uv run pytest src/aria/tui/tests           35 passed
```

The review pass also decoupled hint/send/model updates from per-token status
changes, unified the cancellation predicate, gated `^J Evidence` until the
action exists, recomputed streaming-table alignment, derived hint keys from
`BINDINGS`, removed the unreachable `live` attention tone, and replaced the
copied private table methods with post-mount alignment.

The 14 screenshots cover 52×20, 80×24, 120×36, and 140×40; dark and light;
welcome, conversation, streaming, evidence, and capabilities. Initial-state
screenshots are preserved in `before/`.

## Reproduction

```python
async with app.run_test(size=(width, height)) as pilot:
    await pilot.pause()
    Path("shot.svg").write_text(app.export_screenshot())
```

Convert with `rsvg-convert -z 1.5 shot.svg -o shot.png`. The exported SVGs
request Fira Code; if it is not installed, substitute a local monospace font
before converting. Cell geometry, colors, wrapping, and clipping are faithful.

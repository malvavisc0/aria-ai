"""Aria's notebook palette and terminal layout."""

from __future__ import annotations

from textual.theme import Theme

NOTEBOOK_DARK = Theme(
    name="aria-notebook",
    primary="#74dcb0",
    accent="#74dcb0",
    foreground="#e9e8df",
    background="#101518",
    surface="#192125",
    panel="#141b1e",
    success="#9bcca8",
    warning="#e3bb81",
    error="#ffa59b",
    variables={
        "text-muted": "#9aa8a6",
        "border-blurred": "#566d64",
        "block-cursor-background": "#254239",
        "block-cursor-foreground": "#e9e8df",
        "block-hover-background": "#23302e",
        "input-cursor-background": "#74dcb0",
        "input-cursor-foreground": "#101518",
        "scrollbar-background": "#141b1e",
        "scrollbar-background-hover": "#141b1e",
        "scrollbar-background-active": "#141b1e",
    },
)

NOTEBOOK_LIGHT = Theme(
    name="aria-paper",
    primary="#14634d",
    accent="#14634d",
    foreground="#25312c",
    background="#f6f4eb",
    surface="#eaece3",
    panel="#efeee5",
    success="#2e6346",
    warning="#805414",
    error="#9f3932",
    dark=False,
    variables={
        "text-muted": "#526059",
        "border-blurred": "#788a80",
        "block-cursor-background": "#d4e8d9",
        "block-cursor-foreground": "#25312c",
        "block-hover-background": "#e0e8dd",
        "input-cursor-background": "#14634d",
        "input-cursor-foreground": "#f6f4eb",
        "scrollbar-background": "#efeee5",
        "scrollbar-background-hover": "#efeee5",
        "scrollbar-background-active": "#efeee5",
    },
)

NOTEBOOK_CSS = """
Screen {
    background: $background;
    color: $foreground;
    scrollbar-background: $background;
    scrollbar-color: $border-blurred;
    scrollbar-color-hover: $primary;
    scrollbar-color-active: $primary;
}

#masthead {
    height: 3;
    padding: 1 3 0 3;
    border-bottom: solid $border-blurred;
}
Screen.-narrow #masthead { padding: 1 2 0 2; }
Screen.-compact #wordmark, Screen.-compact #mast-divider { display: none; }
#wordmark { width: auto; color: $primary; text-style: bold; }
#mast-divider { width: 3; margin-left: 1; color: $text-muted; content-align: center middle; }
#thread-title { width: 1fr; color: $foreground; }
#thread-title, .thread-name, .activity-step, #status, .session-row {
    text-wrap: nowrap;
    text-overflow: ellipsis;
}

#body { height: 1fr; layers: notebook drawer; }
#main { width: 1fr; padding: 0 3; }
Screen.-narrow #main { padding: 0 2; }
#reading { width: 100%; }
#chat {
    height: 1fr;
    scrollbar-gutter: stable;
    scrollbar-size: 1 1;
}
/* min-height keeps a short thread at the top while the scroll anchor follows replies. */
#transcript { height: auto; min-height: 100%; padding-bottom: 1; }
.message { height: auto; }
.turn-heading { height: 1; }
.role { width: 1fr; text-style: bold; }
.role-aria { color: $primary; }
.timestamp { width: auto; color: $text-muted; margin-left: 2; }
.prompt-text { width: 1fr; height: auto; color: $foreground; }
.user-message {
    height: auto;
    max-width: 104;
    margin-top: 1;
    background: $panel;
    border-left: outer $primary 55%;
    padding: 0 1;
}
.answer-message { padding: 1 1 0 2; margin-bottom: 1; }
/* The prompt band already says who spoke; only standalone notes keep a heading. */
.answer-message > .turn-heading { display: none; }
.answer-message.-standalone > .turn-heading { display: block; margin-bottom: 1; }

/* Prose reads best at 70-80 characters; tables and code keep the full column. */
#transcript MarkdownParagraph,
#transcript MarkdownBulletList,
#transcript MarkdownOrderedList,
#transcript MarkdownBlockQuote,
#transcript MarkdownHeader { max-width: 80; }
#transcript MarkdownBulletList, #transcript MarkdownOrderedList { margin-bottom: 1; }

#transcript Markdown { height: auto; padding: 0; color: $foreground; }
#transcript Markdown > MarkdownBlock:last-child { margin-bottom: 0; }
#transcript MarkdownHeader {
    content-align: left middle;
    color: $foreground;
    background: transparent;
    text-style: bold;
    margin: 1 0 1 0;
}
#transcript Markdown > MarkdownHeader:first-child { margin-top: 0; }
#transcript MarkdownHorizontalRule { border-bottom: solid $border-blurred; }
#transcript MarkdownBlockQuote { border-left: solid $border-blurred; background: $panel; }
#transcript MarkdownFence { background: $surface; color: $foreground; }
#transcript MarkdownBlock, #transcript MarkdownTableCellContents {
    link-color: $primary;
    link-style: underline;
    link-color-hover: $foreground;
    link-background-hover: transparent;
    link-style-hover: underline;
}
#transcript MarkdownTable {
    background: transparent;
    overflow-x: auto;
    scrollbar-size-horizontal: 1;
}
#transcript MarkdownTable:focus { background-tint: $primary 6%; }
#transcript MarkdownTableContent {
    background: $panel;
    keyline: thin $border-blurred;
}
#transcript MarkdownTableContent > .header { color: $foreground; text-style: bold; }
#transcript MarkdownBlock > .code_inline { background: $surface; color: $primary; }

#sidebar {
    width: 34;
    height: 1fr;
    padding: 1 1 0 2;
    border-left: solid $border-blurred;
    background: $panel;
}
#sidebar.-hidden { display: none; }
Screen.-compact #sidebar {
    display: none;
    layer: drawer;
    overlay: screen;
    dock: right;
    max-width: 90%;
}
Screen.-compact #sidebar.-open { display: block; }
#sidebar-heading { height: 1; }
#sidebar-heading > .section { width: 1fr; }
#close-threads { display: none; }
Screen.-compact #close-threads { display: block; }
.section { height: 1; color: $text-muted; text-style: bold; }
#threads {
    background: $panel;
    height: 1fr;
    scrollbar-size: 1 1;
    margin-top: 1;
}
#threads > ListItem {
    height: auto;
    padding-right: 1;
    margin-bottom: 1;
    color: $text-muted;
}
#threads > ListItem.-current { color: $foreground; text-style: bold; }
#threads .turn-heading { height: auto; }
#threads > ListItem.-highlight { background: transparent; }
#threads:focus > ListItem.-highlight {
    background: $block-cursor-background;
    color: $block-cursor-foreground;
}
.thread-name { width: 1fr; height: auto; max-height: 2; text-wrap: wrap; text-overflow: clip; overflow: hidden; }
.thread-marker { width: 2; color: $primary; }
#thread-note { display: none; color: $warning; height: 2; }

#session { height: auto; margin-bottom: 1; padding-bottom: 1; border-bottom: solid $border-blurred; }
#session > .section, #session-jobs-section > .section { margin-bottom: 1; }
#session-tools, #session-jobs { height: auto; }
#session-jobs-section { height: auto; margin-top: 1; display: none; }
.session-row { height: 1; width: 100%; color: $foreground; text-wrap: nowrap; text-overflow: ellipsis; }
.session-row.-off, .session-row.-wait { color: $text-muted; }
.session-row.-fix { color: $warning; }
.session-row.-live { color: $primary; }
#session-context { margin-bottom: 1; }
.session-more { height: auto; margin-top: 1; background: transparent; border: none; padding: 0; }
.session-more > CollapsibleTitle { color: $text-muted; padding: 0; }
.session-more > CollapsibleTitle:focus, .session-more > CollapsibleTitle:hover { color: $primary; }
.session-more > Contents { padding: 0 0 0 2; }
.session-healthy { height: auto; }

#composer { height: auto; margin: 0 1 0 0; border-top: solid $border-blurred; }
#new-reply { display: none; margin: 0 0 0 2; color: $primary; text-style: bold; }
.writing-cursor { height: 1; color: $primary; text-style: blink; }
#status { height: 1; padding: 0 2; color: $text-muted; }
#status.-busy { color: $primary; }
#status.-error { color: $error; }
#prompt-frame {
    height: 3;
    background: $surface;
    border: round $border-blurred;
}
#prompt-frame:focus-within { border: round $primary; }
#prompt-mark { width: 3; content-align: center middle; color: $primary; text-style: bold; }
#prompt, #prompt:focus {
    width: 1fr;
    height: 1;
    padding: 0;
    border: none;
    background: transparent;
    background-tint: transparent;
    color: $foreground;
}
#prompt > .input--placeholder { color: $text-muted; }
#hints { height: 1; margin-top: 1; margin-bottom: 1; padding: 0 1; color: $text-muted; background: $background; }

.quiet-button {
    width: auto;
    min-width: 0;
    height: 1;
    padding: 0;
    border: none;
    background: transparent;
    color: $text-muted;
    text-align: left;
    content-align: left middle;
    text-style: none;
    text-wrap: nowrap;
    text-overflow: ellipsis;
}
.quiet-button:hover, .quiet-button:focus {
    border: none;
    color: $primary;
    background: $block-hover-background;
}
#model { max-width: 60%; margin-left: 2; color: $foreground; }
Screen.-narrow #model { max-width: 50%; margin-left: 1; }
#send { margin: 0 1; color: $primary; text-style: bold; }
#welcome { height: auto; padding: 1 2 0 2; }
Screen.-narrow #welcome { padding: 1 1 0 1; }
Screen.-narrow .starter { margin-bottom: 0; }
#welcome-title { color: $foreground; text-style: bold; }
#welcome-description { color: $text-muted; margin-bottom: 1; }
.starter { width: 100%; padding: 0 1; background: $panel; margin-bottom: 1; border-left: outer transparent; }
.starter:hover, .starter:focus { border-left: outer $primary; }
.starter-group { height: auto; }
.starter-group > .starter { width: 1fr; margin: 0 1 0 0; }
.starter-group.-second { margin-top: 0; }
Screen.-compact .starter-group { layout: vertical; }
Screen.-compact .starter-group.-second { margin-top: 0; }
Screen.-compact .starter-group > .starter { width: 100%; margin: 0 0 1 0; }
Screen.-narrow .starter-group > .starter { margin: 0; }
.event { height: auto; color: $text-muted; }
.event.error { color: $error; }

.activity {
    background: transparent;
    border: none;
    padding: 0;
    height: auto;
    margin-bottom: 1;
}
.activity:focus-within { background-tint: transparent; }
.activity CollapsibleTitle { color: $text-muted; padding: 0; }
.activity CollapsibleTitle:focus, .activity CollapsibleTitle:hover { color: $primary; }
.activity Contents { padding: 0 0 0 3; }
.activity-steps { height: auto; }
.activity-step { height: 1; color: $text-muted; }
.activity-step.-running { color: $warning; }
.activity-step.-error { color: $error; }
.evidence-button {
    max-width: 100%;
    margin-top: 1;
    padding: 0 1;
    color: $primary;
    background: $panel;
}

EvidenceScreen { align: center middle; }
#evidence-dialog {
    width: 72;
    max-width: 94%;
    height: auto;
    max-height: 88%;
    background: $panel;
    border: round $primary;
    padding: 1 2;
}
#evidence-title { margin-bottom: 1; color: $primary; text-style: bold; }
#evidence-list {
    height: auto;
    max-height: 60%;
    background: $panel;
    background-tint: transparent;
    scrollbar-size: 1 1;
}
#evidence-list > .option-list--option-disabled { color: $text-muted; text-style: bold; }
#evidence-address {
    height: 1;
    color: $text-muted;
    text-wrap: nowrap;
    text-overflow: ellipsis;
    margin-top: 1;
}
#evidence-keys { margin-top: 1; color: $text-muted; }

CapabilitiesScreen { align: center middle; background: $background 65%; }
#capabilities-dialog {
    width: 88;
    max-width: 94%;
    height: 20;
    max-height: 90%;
    background: $panel;
    border: round $primary;
    padding: 1 2 0 2;
}
#capabilities-heading { height: 1; }
#capabilities-title { width: 1fr; color: $primary; text-style: bold; }
#capabilities-caption {
    color: $text-muted;
    border-bottom: solid $border-blurred;
    width: 100%;
    height: 2;
}
#capabilities-list {
    height: 1fr;
    padding-right: 1;
    scrollbar-gutter: stable;
    scrollbar-size: 1 1;
    scrollbar-background: $panel;
}
.capability-section { height: 1; margin-top: 1; color: $text-muted; text-style: bold; }
.capability-row { height: auto; }
.capability-heading { width: 40; height: 1; }
.capability-name { width: 1fr; text-style: bold; text-wrap: nowrap; text-overflow: ellipsis; }
.capability-state {
    width: 13;
    padding: 0 1;
    margin-left: 1;
    text-align: center;
    background: $surface;
    color: $text-muted;
}
.capability-state.-loaded, .capability-state.-available, .capability-state.-connected,
.capability-state.-running {
    color: $success;
}
.capability-state.-unavailable { color: $error; }
.capability-state.-not_checked, .capability-state.-checking { color: $warning; }
.capability-detail { width: 1fr; height: auto; color: $text-muted; }
.capability-row > .capability-detail { margin-left: 2; }
CapabilitiesScreen.-narrow .capability-row { layout: vertical; }
CapabilitiesScreen.-narrow .capability-heading { width: 100%; }
CapabilitiesScreen.-narrow .capability-row > .capability-detail { width: 100%; margin-left: 0; margin-bottom: 1; }
"""

"""Aria's notebook palettes, overlay styles, and terminal layout."""

from __future__ import annotations

import os
from dataclasses import dataclass

from textual.theme import Theme


@dataclass(frozen=True, slots=True)
class Palette:
    """One coherent set of surface and semantic tokens."""

    background: str
    panel: str
    surface: str
    foreground: str
    muted: str
    faint: str
    primary: str
    secondary: str
    accent: str
    success: str
    warning: str
    error: str
    border: str
    border_blurred: str
    selection_background: str
    selection_foreground: str
    dark: bool


def _theme(name: str, palette: Palette) -> Theme:
    return Theme(
        name=name,
        primary=palette.primary,
        secondary=palette.secondary,
        accent=palette.accent,
        foreground=palette.foreground,
        background=palette.background,
        surface=palette.surface,
        panel=palette.panel,
        success=palette.success,
        warning=palette.warning,
        error=palette.error,
        dark=palette.dark,
        variables={
            "text-muted": palette.muted,
            "text-disabled": palette.faint,
            "border": palette.border,
            "border-blurred": palette.border_blurred,
            "scrollbar": palette.faint,
            "scrollbar-background": palette.panel,
            "scrollbar-background-hover": palette.panel,
            "scrollbar-background-active": palette.panel,
            "block-cursor-background": palette.selection_background,
            "block-cursor-foreground": palette.selection_foreground,
            "block-hover-background": palette.surface,
        },
    )


_INK = Palette(
    background="#100F0F",
    panel="#1C1B1A",
    surface="#282726",
    foreground="#CECDC3",
    muted="#9A9890",
    faint="#6F6E69",
    primary="#5598D6",
    secondary="#3AA99F",
    accent="#8B7EC8",
    success="#879A39",
    warning="#E07A36",
    error="#ED6A5A",
    border="#7C7A75",
    border_blurred="#6A7468",
    selection_background="#205EA6",
    selection_foreground="#FFFCF0",
    dark=True,
)

_PAPER = Palette(
    background="#FFFCF0",
    panel="#F2F0E5",
    surface="#E6E4D9",
    foreground="#100F0F",
    muted="#66655F",
    faint="#878580",
    primary="#205EA6",
    secondary="#1C6A63",
    accent="#5E409D",
    success="#516408",
    warning="#A3470F",
    error="#AF3029",
    border="#7C7A75",
    border_blurred="#797D77",
    selection_background="#205EA6",
    selection_foreground="#FFFCF0",
    dark=False,
)

_SAGE = Palette(
    background="#151716",
    panel="#1D211D",
    surface="#242922",
    foreground="#E8E8E0",
    muted="#A9B2A6",
    faint="#6A7468",
    primary="#8FD3C7",
    secondary="#D6B87A",
    accent="#C9A9D6",
    success="#A9C47F",
    warning="#E5B567",
    error="#EF9A9A",
    border="#6A7468",
    border_blurred="#6A7468",
    selection_background="#334536",
    selection_foreground="#E8E8E0",
    dark=True,
)

_SAGE_LIGHT = Palette(
    background="#F6F4EB",
    panel="#EFEEE4",
    surface="#E6EADF",
    foreground="#212721",
    muted="#505B50",
    faint="#7D8879",
    primary="#2F6F6A",
    secondary="#7E5F24",
    accent="#6B4F7A",
    success="#566F28",
    warning="#8A5A12",
    error="#9A3B34",
    border="#7D8879",
    border_blurred="#797D77",
    selection_background="#D5E5D1",
    selection_foreground="#212721",
    dark=False,
)

_MONO = Palette(
    background="#101010",
    panel="#171717",
    surface="#222222",
    foreground="#E6E6E6",
    muted="#B0B0B0",
    faint="#707070",
    primary="#E6E6E6",
    secondary="#E6E6E6",
    accent="#E6E6E6",
    success="#E6E6E6",
    warning="#E6E6E6",
    error="#E6E6E6",
    border="#808080",
    border_blurred="#808080",
    selection_background="#333333",
    selection_foreground="#FFFFFF",
    dark=True,
)

_MONO_LIGHT = Palette(
    background="#FAFAFA",
    panel="#F0F0F0",
    surface="#E4E4E4",
    foreground="#101010",
    muted="#5E5E5E",
    faint="#808080",
    primary="#101010",
    secondary="#101010",
    accent="#101010",
    success="#101010",
    warning="#101010",
    error="#101010",
    border="#808080",
    border_blurred="#808080",
    selection_background="#D4D4D4",
    selection_foreground="#101010",
    dark=False,
)


@dataclass(frozen=True, slots=True)
class ThemeSpec:
    """One registered theme plus the labels used by the picker."""

    name: str
    label: str
    description: str
    palette: Palette


DEFAULT_THEME = "aria-ink"

_THEME_SPECS = (
    ThemeSpec("aria-ink", "Aria Ink", "dark, blue", _INK),
    ThemeSpec("aria-paper", "Aria Paper", "light, blue", _PAPER),
    ThemeSpec("aria-sage", "Aria Sage", "dark, teal", _SAGE),
    ThemeSpec("aria-sage-light", "Aria Sage Light", "light, teal", _SAGE_LIGHT),
    ThemeSpec("aria-mono", "Aria Mono", "dark, no color", _MONO),
    ThemeSpec("aria-mono-light", "Aria Mono Light", "light, no color", _MONO_LIGHT),
)

THEMES = {spec.name: _theme(spec.name, spec.palette) for spec in _THEME_SPECS}
THEME_CHOICES = tuple(
    (spec.name, spec.label, spec.description) for spec in _THEME_SPECS
) + (("system", "System", "follow terminal"),)


def detect_system_theme() -> str:
    """Best-effort light/dark guess from the terminal background color."""
    try:
        last = int(os.environ.get("COLORFGBG", "").split(";")[-1])
    except ValueError:
        return DEFAULT_THEME
    return DEFAULT_THEME if last < 8 else "aria-paper"


def resolve_theme(choice: str) -> str:
    """Map a picker choice (including ``system``) to a registered theme name."""
    if choice == "system":
        return detect_system_theme()
    return choice if choice in THEMES else DEFAULT_THEME


NOTEBOOK_CSS = """
Screen {
    background: $background;
    color: $foreground;
}

#masthead {
    height: 3;
    padding: 1 3 0 3;
    border-bottom: solid $border-blurred;
}
Screen.-narrow #masthead { height: 2; padding: 0 2; }
Screen.-compact #brand-mark, Screen.-compact #wordmark, Screen.-compact #app-version,
Screen.-compact #mast-divider { display: none; }
#brand-mark { width: auto; margin-right: 1; }
#wordmark { width: auto; color: $foreground; text-style: bold; }
#app-version { width: auto; margin-left: 1; color: $text-muted; }
#mast-divider { width: 3; margin-left: 1; color: $text-muted; content-align: center middle; }
#thread-title { width: 1fr; color: $foreground; text-style: bold; }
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
    scrollbar-background: $background;
    scrollbar-background-hover: $background;
    scrollbar-background-active: $background;
    scrollbar-color: $border-blurred;
    scrollbar-color-hover: $primary;
    scrollbar-color-active: $primary;
}
/* min-height keeps a short thread at the top while the scroll anchor follows replies. */
#transcript { height: auto; min-height: 100%; padding-bottom: 1; }
#load-earlier {
    width: 100%;
    height: 1;
    margin-bottom: 1;
    border: none;
    color: $primary;
    background: $panel;
    text-align: center;
    content-align: center middle;
}
#load-earlier:hover, #load-earlier:focus {
    color: $foreground;
    background: $surface;
}
.message { height: auto; }
.turn-heading { height: 1; }
.role { width: 1fr; color: $foreground; text-style: bold; }
.timestamp { width: auto; color: $text-muted; margin-left: 2; }
.user-row {
    width: 1fr;
    height: auto;
    margin-top: 1;
    align-horizontal: right;
}
.user-message {
    width: auto;
    max-width: 72;
    height: auto;
    background: $panel;
    padding: 0 2 0 0;
}
.user-rail { width: 1; height: 100%; background: $secondary; }
.user-content { width: 1fr; height: auto; padding: 0 2; }
.user-time {
    width: 1fr;
    height: 1;
    margin-left: 0;
    color: $text-muted;
    text-align: right;
}
.prompt-text { height: auto; padding: 0 0 1 0; color: $foreground; }
Screen.-narrow .user-message { width: 1fr; max-width: 100%; padding: 0 1 0 0; }
.answer-message { padding: 1 1 0 4; margin-bottom: 1; }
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
#transcript MarkdownBullet { color: $text-muted; }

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
#transcript MarkdownBlock > .code_inline { background: $surface; color: $foreground; }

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
    color: $foreground;
}
.thread-name { width: 1fr; height: auto; max-height: 2; text-wrap: wrap; text-overflow: clip; overflow: hidden; }
#threads > ListItem.-current .thread-name { max-height: 3; }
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
#session-speed { display: none; }
#session-context { margin-bottom: 1; }

#composer { height: auto; margin: 0 1 0 0; border-top: solid $border-blurred; }
Screen.-narrow #composer { border-top: none; }
#new-reply { display: none; margin: 0 0 0 2; color: $primary; text-style: bold; }
#turn-status { height: 1; padding: 0 2; }
#mode-chips { height: 1; padding: 0 2; display: none; }
#mode-chips .mode-chip {
    width: auto;
    height: 1;
    margin-right: 2;
    padding: 0 1;
    color: $primary;
    background: $panel;
    border: none;
}
#mode-chips .mode-chip:hover, #mode-chips .mode-chip:focus {
    color: $foreground;
    background: $surface;
}
Screen.-narrow #mode-chips { padding: 0 1; }
#activity-pulse { width: 1; height: 1; margin-right: 1; color: $primary; }
#status { width: 1fr; height: 1; color: $text-muted; }
#status.-error { color: $error; }
#prompt-frame { height: auto; min-height: 3; background: $panel; border-left: solid $border-blurred; }
#prompt-frame:focus-within { background: $surface; border-left: solid $primary; }
#prompt-frame:focus-within #prompt-mark { color: $primary; }
#prompt-mark { width: 3; height: auto; min-height: 1; margin-top: 1; content-align: center middle; color: $text-muted; text-style: bold; }
#prompt, #prompt:focus {
    width: 1fr;
    height: auto;
    min-height: 1;
    max-height: 8;
    margin-top: 1;
    padding: 0;
    border: none;
    background: transparent;
    background-tint: transparent;
    color: $foreground;
}
#prompt > .text-area--placeholder { color: $text-muted; }
#prompt > .text-area--cursor { color: $background; background: $primary; }
#hints { height: 1; margin-top: 1; margin-bottom: 1; padding: 0 1; color: $text-muted; background: $background; }
Screen.-narrow #hints { margin: 0; }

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
Screen.-narrow #enhance { display: none; }
#enhance { margin: 1 0; color: $text-muted; }
#enhance:hover { color: $primary; }
#send { margin: 1 1; color: $primary; text-style: bold; }
#send:disabled { color: $text-disabled; text-style: none; }
#welcome { height: auto; padding: 1 2 0 2; }
Screen.-narrow #welcome { padding: 1 1 0 1; }
Screen.-narrow .starter { margin-bottom: 0; }
#welcome-title { color: $foreground; text-style: bold; }
#welcome-description { width: 100%; height: auto; color: $text-muted; margin-bottom: 1; }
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
.turn-error-row { height: auto; }
.turn-error-row .event { width: 1fr; }
.retry-button { margin-left: 2; color: $primary; }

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
#evidence-title { margin-bottom: 1; color: $foreground; text-style: bold; }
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
#capabilities-title { width: 1fr; color: $foreground; text-style: bold; }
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

ThemePicker, HelpScreen { align: center middle; background: $background 65%; }
#theme-dialog, #help-dialog {
    background: $panel;
    border: round $primary;
    padding: 1 2;
}
#theme-dialog { width: 54; max-width: 94%; height: auto; max-height: 88%; }
#help-dialog { width: 62; max-width: 94%; height: 22; max-height: 88%; }
#theme-title, #help-title { height: 1; color: $foreground; text-style: bold; }
.dialog-caption { width: 1fr; height: auto; color: $text-muted; margin-bottom: 1; }
.dialog-keys { height: 1; color: $text-muted; margin-top: 1; }
#theme-options {
    height: auto;
    max-height: 60%;
    background: $panel;
    background-tint: transparent;
    scrollbar-size: 1 1;
}
#theme-options > .option-list--option { padding: 0 1; }
#theme-options > .option-list--option-highlighted {
    background: $primary 22%;
    color: $foreground;
}
#help-scroll { height: 1fr; scrollbar-size: 1 1; }
.help-section { height: 1; margin-top: 1; color: $text-muted; text-style: bold; }
.help-row { height: auto; }
.help-key { width: 16; color: $primary; }
.help-desc { width: 1fr; height: auto; color: $text-muted; }

RenameThreadScreen { align: center middle; background: $background 65%; }
#rename-dialog {
    width: 54;
    max-width: 94%;
    height: auto;
    background: $panel;
    border: round $border-blurred;
    padding: 1 2;
}
#rename-title { height: 1; color: $foreground; text-style: bold; }
#rename-input { width: 100%; margin-bottom: 1; }
#rename-error { height: 1; color: $error; display: none; }

KnowledgeScreen, MemoryScreen { align: center middle; background: $background 65%; }
#knowledge-dialog {
    width: 82;
    max-width: 94%;
    height: 18;
    max-height: 92%;
    background: $panel;
    border: round $border-blurred;
    padding: 1 2;
}
#knowledge-title { height: 1; color: $foreground; text-style: bold; }
#knowledge-scroll {
    height: 1fr;
    scrollbar-size: 1 1;
    align-horizontal: center;
}
#knowledge-scroll.-empty { scrollbar-size: 0 0; }
#knowledge-summary { width: 100%; height: auto; color: $foreground; }
#knowledge-summary-context {
    width: 100%;
    height: auto;
    color: $text-muted;
    margin-bottom: 1;
}
#knowledge-status {
    width: 100%;
    height: auto;
    color: $text-muted;
    margin: 1 0;
}
#knowledge-status.-error { color: $error; }
#knowledge-list {
    width: 100%;
    height: auto;
    max-height: 20;
    background: $panel;
    background-tint: transparent;
    border: none;
    scrollbar-size: 1 1;
}
#knowledge-empty {
    width: 100%;
    height: auto;
    padding: 1 2;
    margin: 1 0;
    display: none;
    background: $surface;
}
#knowledge-empty-title {
    width: 100%;
    height: auto;
    color: $foreground;
    text-style: bold;
    text-align: center;
    text-wrap: wrap;
}
#knowledge-empty-hint {
    width: 100%;
    height: auto;
    color: $text-muted;
    text-align: center;
    text-wrap: wrap;
}
#knowledge-list > .option-list--option { padding: 0 1; }
#knowledge-list > .option-list--option-highlighted {
    background: $primary 22%;
    color: $foreground;
}
#knowledge-path-row {
    height: 1;
    margin-top: 1;
    padding: 0 1;
    background: $surface;
}
#knowledge-prompt {
    width: 2;
    height: 1;
    color: $primary;
    text-style: bold;
    content-align: center middle;
}
#knowledge-path {
    width: 1fr;
    height: 1;
    margin: 0;
    border: none;
    padding: 0 1 0 0;
    background: transparent;
}
#knowledge-path-row:focus-within { background: $panel; }
#knowledge-path-row:focus-within #knowledge-prompt { color: $secondary; }
#knowledge-actions { height: 1; margin-top: 1; }
#knowledge-actions Button {
    min-width: 9;
    height: 1;
    padding: 0 1;
    border: none;
    background: $surface;
    color: $text-muted;
    margin-right: 1;
}
#knowledge-actions Button:hover { background: $primary 22%; color: $foreground; }
#knowledge-actions Button:focus { background: $primary 22%; color: $foreground; }
#knowledge-actions #knowledge-add { background: $primary; color: $background; }
#knowledge-actions #knowledge-remove { color: $error; }
#knowledge-keys { height: 1; color: $text-muted; margin-top: 1; }
KnowledgeScreen.-compact #knowledge-dialog { height: 16; }
KnowledgeScreen.-compact #knowledge-summary-context { display: none; }
KnowledgeScreen.-compact #knowledge-keys { display: none; }
MemoryScreen.-compact #knowledge-dialog { height: 16; }
MemoryScreen.-compact #knowledge-summary-context { display: none; }
MemoryScreen.-compact #knowledge-keys { display: none; }
"""

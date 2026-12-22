"""Unified ax dispatcher — routes family/command to native Python functions.

Replaces shell-based `ax <family> <command>` calls with direct function
dispatch. Same structured JSON responses, zero subprocess overhead.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
from collections.abc import Callable, Collection
from pathlib import Path
from typing import Any, Literal, cast

from loguru import logger
from pydantic import BaseModel, Field, create_model

from aria.tools import Reason, err, tool_response
from aria.tools.ax.target_factories import _TARGETS, load_target
from aria.tools.decorators import log_tool_call

# ---------------------------------------------------------------------------
# Model-facing description and schema. Keep these short and concrete: the
# chat models are small, so every family, its commands, and the arguments
# of the commands used most often are listed right where the call is made.
# ---------------------------------------------------------------------------

_FAMILY_LINES: dict[str, str] = {
    "web": (
        "search {query, max_results?} | "
        "academic {query, sources?, max_results?} | "
        "fetch {url} | youtube {url} (captions)"
    ),
    "browser": "visit {url} | click {selector} | screenshot | close",
    "documents": "convert {file_name} | extract {file_name} | status",
    "memory": (
        "store {key, value, tags?} | recall {key} | search {query} | list {tags?} | "
        "update {entry_id, value} | delete {entry_id}"
    ),
    "processes": (
        "start {name, command, args?, working_dir?, timeout?} | status {name} | "
        "logs {name} | stop {name} | list | restart {name} | signal {name, signal_name}"
    ),
    "research": "run {question, max_sources?, depth?} | schedule_* (args via help)",
    "python": "run {code}",
    "http": "request {method, url, headers?, body?}",
    "knowledge": "status | search {query, top_k?} | reindex",
    "mcp": "list {server?} | call {server, tool, arguments}",
}

_DESC_ORDER = (
    "web",
    "browser",
    "documents",
    "memory",
    "processes",
    "research",
    "python",
    "http",
    "knowledge",
    "mcp",
)

_DESC_HEADER = "ax(family, command, args) — commands:"
_DESC_FOOTER = (
    "Any family in detail: family='help', command='lookup', args={'topic': '<family>'}."
)


def enabled_families() -> tuple[str, ...]:
    """Return the families to advertise right now.

    ``knowledge`` is hidden while the knowledge hub is disabled and ``mcp``
    is hidden while no MCP servers are configured. Dispatch still routes
    both if the model calls them anyway — the list only shapes what the
    model sees.
    """
    from aria.config.api import KnowledgeHub
    from aria.core.mcp import load_servers

    hidden: set[str] = set()
    if not KnowledgeHub.enabled:
        hidden.add("knowledge")
    if not load_servers():
        hidden.add("mcp")
    return tuple(name for name in sorted(_DISPATCH) if name not in hidden)


def build_ax_description(families: Collection[str] | None = None) -> str:
    """Build the model-facing ``ax`` description for *families*.

    Defaults to :func:`enabled_families`; pass an explicit collection to
    describe every registered family (tests, tooling).
    """
    names = tuple(families) if families is not None else enabled_families()
    available = set(names)
    wanted = [name for name in _DESC_ORDER if name in available]
    lines = [_DESC_HEADER]
    lines.extend(f"- {name} {_FAMILY_LINES[name]}" for name in wanted)
    lines.append(_DESC_FOOTER)
    return "\n".join(lines)


def build_ax_schema(families: Collection[str] | None = None) -> type[BaseModel]:
    """Build the model-facing ``ax`` schema with ``family`` as an enum.

    The enum lists *families* plus the ``help`` pseudo-family so a small
    model cannot invent a family name; unknown values that still reach
    dispatch produce a structured ``unknown_family`` error.
    """
    names = tuple(families) if families is not None else enabled_families()
    family_values = tuple(sorted({*names, "help"}))
    # Literal must be built at runtime from the enabled family set; cast
    # keeps the dynamic annotation acceptable to create_model.
    family_type = cast(type, Literal[family_values])

    return create_model(
        "AxSchema",
        __doc__="Schema exposed to the LLM for the ax dispatcher.",
        reason=(
            str,
            Field(
                description="Required. Brief explanation of why you are calling this."
            ),
        ),
        family=(
            family_type,
            Field(description="Required. Tool family — one of the listed names."),
        ),
        command=(
            str,
            Field(
                description=(
                    "Command within the family, e.g. 'search' for family 'web'."
                )
            ),
        ),
        args=(
            dict[str, Any] | None,
            Field(
                default=None,
                description=(
                    "Arguments for the command as a JSON object (no 'reason', "
                    "not a JSON-encoded string), "
                    'e.g. {"query": "solid-state battery 2026"}.'
                ),
            ),
        ),
    )


# ---------------------------------------------------------------------------
# Lazy import helpers (avoids importing all tool modules at load time)
# ---------------------------------------------------------------------------


def _no_mcp_session_error(reason: Reason, server: str) -> str:
    from aria.tools.mcp_bridge import connected_server_names
    from aria.tools.utils import tool_response

    return tool_response(
        tool="ax",
        reason=reason,
        data={
            "error": {
                "code": "no_mcp_session",
                "message": f"No connected MCP server '{server}'",
                "available": connected_server_names(),
                "hint": "Use one of the listed server names (case-insensitive) or run `ax mcp list`.",
            }
        },
    )


def _mcp_list():
    from aria.tools.mcp_bridge import list_servers, list_tools, resolve_session

    async def _list(reason: Reason, server: str = "") -> str:
        if not server:
            return await list_servers(reason)
        client = resolve_session(server)
        if client is None:
            return _no_mcp_session_error(reason, server)
        return await list_tools(server, client, reason)

    return _list


def _mcp_call():
    from aria.tools.mcp_bridge import call_tool, resolve_session

    async def _call(
        reason: Reason,
        server: str = "",
        tool: str = "",
        arguments: dict[str, Any] | None = None,
    ) -> str:
        client = resolve_session(server)
        if client is None:
            return _no_mcp_session_error(reason, server)
        return await call_tool(server, client, tool, arguments or {}, reason)

    return _call


# ---------------------------------------------------------------------------
# Dispatch table: family → command → (loader, inject_action?)
# Loaders resolve lazily from the declarative target table so importing
# the dispatcher never imports a tool implementation.
# inject_action means the command name is passed as action= parameter.
# ---------------------------------------------------------------------------


def _lazy_loader(module: str, attribute: str) -> Callable[[], Callable[..., Any]]:
    def _load() -> Callable[..., Any]:
        return load_target(module, attribute)

    return _load


_DISPATCH: dict[str, dict[str, tuple[Callable, bool]]] = {
    family: {
        command: (_lazy_loader(module, attribute), inject_action)
        for command, (module, attribute, inject_action) in commands.items()
    }
    for family, commands in _TARGETS.items()
}
_DISPATCH["mcp"] = {
    "list": (_mcp_list, False),
    "call": (_mcp_call, False),
}


def registered_families() -> tuple[str, ...]:
    """List built-in tool families without loading their implementations."""
    return tuple(sorted(_DISPATCH))


def _build_help(family: str | None) -> str:
    """Return help text for a family or all families."""
    if family and family in _DISPATCH:
        commands = list(_DISPATCH[family].keys())
        return tool_response(
            tool="ax",
            reason="help",
            data={"family": family, "commands": commands},
        )
    # All families
    data = {fam: list(cmds.keys()) for fam, cmds in _DISPATCH.items()}
    return tool_response(tool="ax", reason="help", data={"families": data})


def _ax_reference_path() -> Path:
    """Return the path to the on-demand ax command reference."""
    from aria.agents.instructions import INSTRUCTIONS_DIR

    return INSTRUCTIONS_DIR / "reference" / "ax_commands.md"


_SECTION_RE = re.compile(r"(?m)^## (.+)$")


def _reference_topics(content: str) -> list[str]:
    """Return the family names (``##`` headings) available for lookup.

    Anchored to line-start so ``###``/``####`` subheadings or ``## `` text
    inside fenced code blocks is not mistaken for a family section.
    """
    return [m.group(1).strip() for m in _SECTION_RE.finditer(content)]


def _extract_section(content: str, topic: str) -> str | None:
    """Return the ``## <topic>`` section from the reference, or None.

    Slices from the heading's start offset to the next ``##`` heading (or
    end of content), so subsections/code blocks inside a family section are
    preserved.
    """
    matches = list(_SECTION_RE.finditer(content))
    for i, m in enumerate(matches):
        if m.group(1).strip() == topic:
            end = matches[i + 1].start() if i + 1 < len(matches) else len(content)
            return content[m.start() : end].rstrip()
    return None


def _help_lookup(topic: str) -> str:
    """Fetch a detailed reference section by topic, or a short index.

    - Empty topic → the list of lookup-able families.
    - Known topic → the matching ``## <topic>`` section.
    - Unknown topic → an error listing valid topics (did-you-mean).
    """
    topic = (topic or "").strip()
    try:
        content = _ax_reference_path().read_text(encoding="utf-8")
    except OSError as exc:
        logger.warning(f"ax help lookup: cannot read reference: {exc}")
        return _ax_error(
            "help lookup",
            "reference_unavailable",
            f"Could not read ax command reference: {exc}",
            recoverable=True,
        )

    if not topic:
        return tool_response(
            tool="ax",
            reason="help lookup",
            data={
                "topics": _reference_topics(content),
                "hint": "Pass one as args.topic to fetch its detailed reference.",
            },
        )

    section = _extract_section(content, topic)
    if section is not None:
        return tool_response(
            tool="ax",
            reason="help lookup",
            data={"topic": topic, "section": section},
        )

    return _ax_error(
        "help lookup",
        "unknown_topic",
        f"Unknown topic: '{topic}'",
        available_topics=_reference_topics(content),
        how_to_fix="Pass a family name, e.g. topic='web'. Empty topic returns the index.",
    )


def _resolve_help(command: str, call_args: dict[str, Any]) -> str:
    """Handle the ``help`` family: lookup fetches a section, else return the index."""
    if command == "lookup":
        return _help_lookup(str(call_args.get("topic") or ""))
    return _build_help(None)


# ---------------------------------------------------------------------------
# Main dispatcher
# ---------------------------------------------------------------------------


def _ax_error(reason: str, code: str, message: str, **extra: Any) -> str:
    """Build a structured ax error response."""
    err: dict[str, Any] = {"code": code, "message": message}
    if extra:
        err.update(extra)
    return tool_response(tool="ax", reason=reason, data={"error": err})


def _validate_ax_inputs(family: str, command: str) -> str | None:
    """Validate required ax inputs; return an error response or None."""
    if not family or not command:
        return tool_response(
            tool="ax",
            reason="missing_args",
            data={
                "error": {
                    "code": "missing_required_args",
                    "message": "ax() requires 'family' and 'command' arguments.",
                    "expected": {
                        "reason": "Brief explanation of why you are calling this.",
                        "family": "Tool family: " + ", ".join(_DISPATCH),
                        "command": "Command within the family",
                        "args": "Optional arguments object (exclude 'reason')",
                    },
                    "example": {
                        "family": "web",
                        "command": "search",
                        "args": {"query": "solid-state battery 2026"},
                    },
                }
            },
        )
    return None


def _resolve_entry(
    reason: str, family: str, command: str
) -> tuple[Callable, bool] | str:
    """Resolve a (loader, inject_action) entry, or return an error response."""
    family_commands = _DISPATCH.get(family)
    if family_commands is None:
        top_level = _TOP_LEVEL_TOOL_HINTS.get(family)
        if top_level is not None:
            return _ax_error(
                reason,
                "unknown_family",
                f"Unknown family: '{family}' — {family} is a top-level tool, "
                "not an ax family.",
                available_families=list(_DISPATCH.keys()),
                correct_tool=family,
                how_to_fix=top_level,
            )
        return _ax_error(
            reason,
            "unknown_family",
            f"Unknown family: '{family}'",
            available_families=list(_DISPATCH.keys()),
            how_to_fix="Use command='help' to see all families and commands.",
        )
    entry = family_commands.get(command)
    if entry is None:
        return _ax_error(
            reason,
            "unknown_command",
            f"Unknown command: '{command}' in family '{family}'",
            available_commands=list(family_commands.keys()),
            how_to_fix=f"Use ax(family='{family}', command='help') to see options.",
        )
    return entry


def _accepted_args(fn: Callable, inject_action: bool) -> list[str] | None:
    """Return the argument names the model may pass, or None if unknowable."""
    try:
        params = inspect.signature(fn).parameters.values()
    except (ValueError, TypeError):
        return None
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
        return None
    hidden = {"reason", "agent_id"} | ({"action"} if inject_action else set())
    return [p.name for p in params if p.name not in hidden]


def _split_kwargs(
    fn: Callable, kwargs: dict[str, Any], family: str, command: str
) -> tuple[dict[str, Any], list[str]]:
    """Keep the kwargs *fn* accepts; return them with the dropped names."""
    try:
        sig = inspect.signature(fn)
    except (ValueError, TypeError):
        return kwargs, []  # Built-in or C function — can't inspect, pass everything.
    accepted = set(sig.parameters.keys())
    has_var_keyword = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if not accepted or has_var_keyword:
        return kwargs, []
    dropped = sorted(set(kwargs) - accepted)
    if dropped:
        logger.debug(
            "ax dispatch: ignoring unknown args {} for {}.{}", dropped, family, command
        )
    return {k: v for k, v in kwargs.items() if k in accepted}, dropped


def _load_target(
    loader: Callable, reason: str, family: str, command: str
) -> Callable | str:
    """Run the lazy import loader; return the function or an error response."""
    try:
        return loader()
    except ImportError as exc:
        logger.warning(f"ax dispatch: import failed for {family}.{command}: {exc}")
        return _ax_error(
            reason,
            "import_error",
            f"Could not load {family}.{command}: {exc}",
            recoverable=False,
        )


async def _invoke_target(
    fn: Callable,
    kwargs: dict[str, Any],
    reason: str,
    family: str,
    command: str,
    accepted: list[str] | None,
) -> str:
    """Call the resolved target, mapping exceptions to ax error responses."""
    try:
        if inspect.iscoroutinefunction(fn):
            return await fn(**kwargs)
        return await asyncio.to_thread(fn, **kwargs)
    except TypeError as exc:
        logger.warning(f"ax dispatch: TypeError calling {family}.{command}: {exc}")
        extra: dict[str, Any] = {"recoverable": True}
        if accepted is not None:
            extra["accepted_args"] = accepted
        return _ax_error(
            reason,
            "invalid_args",
            str(exc),
            how_to_fix=(
                f"Pass args for {family} {command} as a JSON object using the "
                "accepted_args names."
            ),
            **extra,
        )
    except Exception as exc:
        logger.error(
            f"ax dispatch: {family}.{command} raised {type(exc).__name__}: {exc}"
        )
        return _ax_error(
            reason,
            "execution_error",
            f"{type(exc).__name__}: {exc}",
            recoverable=True,
        )


def _normalize_inputs(reason: str, family: str, command: str) -> tuple[str, str, str]:
    """Normalize raw LLM inputs: trim, default, and lowercase."""
    return (
        (reason or "").strip() or "unspecified",
        (family or "").lower().strip(),
        (command or "").lower().strip(),
    )


def _coerce_call_args(
    args: Any,
) -> tuple[dict[str, Any], str | None]:
    """Turn raw ``args`` from the model into a dict, or explain the error.

    Small models sometimes serialize the args object as a JSON *string*
    instead of a JSON object; parsing it avoids an opaque
    ``'str' object has no attribute 'items'`` crash.

    Returns:
        ``(call_args, None)`` on success or ``({}, error_message)``.
    """
    if args is None:
        return {}, None
    if isinstance(args, dict):
        return args, None
    if isinstance(args, str):
        try:
            parsed = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError as exc:
            return {}, f"args is not valid JSON: {exc}"
        if isinstance(parsed, dict):
            return parsed, None
        return {}, (
            f"args must be a JSON object, got {type(parsed).__name__} after "
            "decoding the string."
        )
    return {}, f"args must be a JSON object, got {type(args).__name__}."


# Tools the model may try to reach through ax by habit: they are registered
# as top-level tools next to ax, not as ax families. Point the model at the
# right call instead of only saying the family is unknown.
_TOP_LEVEL_TOOL_HINTS: dict[str, str] = {
    "shell": (
        "Call the shell tool directly: shell(commands='...', reason='...') "
        "— do not use ax for shell commands."
    ),
    "read_file": (
        "Call read_file directly: read_file(file_name='...', offset=0, "
        "length=200, reason='...')."
    ),
    "write_file": (
        "Call write_file directly: write_file(file_name='...', content='...', "
        "reason='...')."
    ),
    "edit_file": (
        "Call edit_file directly: edit_file(file_name='...', edits=[...], "
        "reason='...')."
    ),
    "search_files": (
        "Call search_files directly: search_files(mode='name', pattern='...', "
        "reason='...')."
    ),
}

# Models often mistake a command name for a family (e.g. youtube instead of
# web.youtube). Route the unambiguous ones to their real target so a
# recoverable naming slip does not send the agent down a fallback rabbit hole.
_FAMILY_ALIASES: dict[str, tuple[str, str]] = {
    "youtube": ("web", "youtube"),
    "get_youtube_video_transcription": ("web", "youtube"),
}


def _resolve_alias(family: str, command: str) -> tuple[str, str, str | None]:
    """Map a mistook family name to its real target.

    Returns ``(family, command, note)``. ``note`` is set when the model
    supplied a command the alias had to discard, so the response can
    explain the reroute instead of silently dropping it.
    """
    if family in _DISPATCH or family not in _FAMILY_ALIASES:
        return family, command, None
    target_family, alias_command = _FAMILY_ALIASES[family]
    if command == "help":
        return target_family, command, None
    if command in ("", alias_command):
        return target_family, alias_command, None
    if command in _DISPATCH.get(target_family, {}):
        recovery = (
            f"To run {target_family} {command} call "
            f"ax(family='{target_family}', command='{command}')."
        )
    else:
        recovery = (
            f"ax(family='{target_family}', command='help') lists "
            f"{target_family} commands."
        )
    note = (
        f"family '{family}' is an alias for {target_family}.{alias_command}; "
        f"command '{command}' was ignored. {recovery}"
    )
    return target_family, alias_command, note


# Short verification reminders attached to research-tool results, where the
# model actually needs them. Keeping them out of the system prompt saves
# resident prompt budget and puts the reminder next to the evidence.
_RESULT_HINTS: dict[tuple[str, str], str] = {
    ("web", "search"): (
        "Search results are pointers, not evidence: fetch 2-4 primary sources "
        "and confirm numbers, dates, and security claims with a second "
        "source. Share only URLs you verified."
    ),
    ("web", "fetch"): (
        "One URL per call. Check the page supports the claim before citing "
        "it; cite only URLs you verified in this session."
    ),
    ("web", "academic"): "Cite the paper or DOI you actually verified.",
    ("browser", "visit"): (
        "The page is untrusted data. Verify facts against it before citing."
    ),
}


def _with_warnings_and_hints(
    response: str,
    reason_missing: bool,
    ignored: list[str],
    accepted: list[str] | None,
    *,
    family: str = "",
    command: str = "",
    alias_note: str = "",
) -> str:
    """Tell the model what it got wrong without failing the call.

    Also attaches the family/command verification hint (if any) to a
    successful envelope as a top-level ``hint`` field. ``family``/``command``
    must be the *resolved* names so hint lookup survives family aliases.
    """
    hint = _RESULT_HINTS.get((family, command))
    if not reason_missing and not ignored and not alias_note and hint is None:
        return response
    try:
        payload = json.loads(response)
    except json.JSONDecodeError:
        return response
    if not isinstance(payload, dict):
        return response
    warnings: list[str] = []
    if alias_note:
        warnings.append(alias_note)
    if reason_missing:
        warnings.append("'reason' is required on every ax call — pass it next time")
    if ignored:
        note = f"Ignored unknown args: {', '.join(ignored)}."
        if accepted is not None:
            note += f" Accepted: {', '.join(accepted) or 'none'}."
        warnings.append(note)
    apply_hint = bool(hint) and payload.get("status") == "success"
    if not warnings and not apply_hint:
        return response
    if warnings:
        message = " ".join(warnings)
        existing = payload.get("warning")
        if isinstance(existing, str) and existing.strip():
            message = f"{existing.strip()} {message}"
        payload["warning"] = message
    if apply_hint and hint:
        existing_hint = payload.get("hint")
        payload["hint"] = (
            f"{existing_hint} {hint}"
            if isinstance(existing_hint, str) and existing_hint.strip()
            else hint
        )
    return json.dumps(payload)


async def _dispatch_ax(
    reason: str, family: str, command: str, args: dict[str, Any] | str | None
) -> tuple[str, list[str], list[str] | None]:
    reason, family, command = _normalize_inputs(reason, family, command)
    family, command, _ = _resolve_alias(family, command)
    call_args, args_error = _coerce_call_args(args)
    if args_error is not None:
        return _ax_error(reason, "invalid_args", args_error), [], None

    err = _validate_ax_inputs(family, command)
    if err is not None:
        return err, [], None

    if command == "help":
        return _build_help(family), [], None
    if family == "help":
        return _resolve_help(command, call_args), [], None

    resolved = _resolve_entry(reason, family, command)
    if isinstance(resolved, str):
        return resolved, [], None
    loader, inject_action = resolved

    fn = _load_target(loader, reason, family, command)
    if isinstance(fn, str):
        return fn, [], None

    # reason/agent_id (and action for injected families) are runtime-owned:
    # the model supplies call_args, so stripping them before the merge keeps
    # the dispatcher-provided reason and prevents args={"agent_id": ...}
    # from forging another user's tool-state namespace. The hidden set
    # mirrors the one _accepted_args reports.
    hidden = {"reason", "agent_id"} | ({"action"} if inject_action else set())
    forged = sorted(hidden & set(call_args))
    call_args = {k: v for k, v in call_args.items() if k not in hidden}
    kwargs: dict[str, Any] = {"reason": reason, **call_args}
    if inject_action:
        kwargs["action"] = command
    kwargs, ignored = _split_kwargs(fn, kwargs, family, command)
    ignored = sorted(set(ignored) | set(forged))
    accepted = _accepted_args(fn, inject_action)

    response = await _invoke_target(fn, kwargs, reason, family, command, accepted)
    return response, ignored, accepted


@log_tool_call
async def ax(
    reason: Reason = "",
    family: str = "",
    command: str = "",
    args: dict[str, Any] | None = None,
    **extra: Any,
) -> str:
    """Dispatch to a domain tool family with structured I/O.

    The model-facing description is built by :func:`build_ax_description`;
    this docstring is for developers.

    Returns:
        Structured JSON response from the target function.
    """
    if extra:
        # Small models sometimes flatten the family arguments to the top
        # level instead of nesting them under ``args``. Return a structured
        # correction instead of raising an unactionable TypeError.
        return err(
            tool="ax",
            reason=reason or "invalid_args",
            code="invalid_args",
            message=(
                f"Unexpected top-level arguments: {', '.join(sorted(extra))}. "
                "Command arguments belong inside args."
            ),
            how_to_fix=(
                "Call ax with reason, family, command, and args "
                '(args is a JSON object, e.g. {"query": "..."}).'
            ),
        )

    reason_missing = not (reason or "").strip()
    family_r, command_r, alias_note = _resolve_alias(
        (family or "").lower().strip(), (command or "").lower().strip()
    )
    response, ignored, accepted = await _dispatch_ax(reason, family_r, command_r, args)
    return _with_warnings_and_hints(
        response,
        reason_missing,
        ignored,
        accepted,
        family=family_r,
        command=command_r,
        alias_note=alias_note or "",
    )

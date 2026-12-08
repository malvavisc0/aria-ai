"""Unified ax dispatcher — routes family/command to native Python functions.

Replaces shell-based `ax <family> <command>` calls with direct function
dispatch. Same structured JSON responses, zero subprocess overhead.
"""

import inspect
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from loguru import logger
from pydantic import BaseModel, Field

from aria.tools import Reason, tool_response
from aria.tools.ax.exceptions import AxDispatchError
from aria.tools.ax.target_factories import (
    _academic_search,
    _browser_click,
    _browser_close,
    _documents_convert,
    _documents_extract,
    _documents_status,
    _download,
    _extras,
    _finance_company,
    _finance_news,
    _finance_stock,
    _http_request,
    _imdb_episodes,
    _imdb_filmography,
    _imdb_movie,
    _imdb_person,
    _imdb_reviews,
    _imdb_search,
    _imdb_trivia,
    _knowledge_reindex,
    _knowledge_search,
    _knowledge_status,
    _memory,
    _process,
    _python,
    _research_run,
    _research_schedule_add,
    _research_schedule_list,
    _research_schedule_pause,
    _research_schedule_remove,
    _research_schedule_resume,
    _visit_url,
    _weather,
    _web_search,
    _youtube,
)
from aria.tools.decorators import log_tool_call

# ---------------------------------------------------------------------------
# Model-facing description and schema. Keep these short and concrete: the
# chat models are small, so every family, its commands, and the arguments
# of the commands used most often are listed right where the call is made.
# ---------------------------------------------------------------------------

AX_DESCRIPTION = """\
Run a domain command: ax(family, command, args). Most-used calls:
- web search {query, max_results?} | academic {query, sources?, max_results?} (arXiv/PubMed/Semantic Scholar) | fetch {url} (static page or file) | visit {url} (JS-rendered page) | click {selector} | close | weather {location} | youtube {url}
- documents convert {file_name} (PDF/Office/HTML to markdown) | extract {file_name} (text from PDF/Office/image) | status
- knowledge status | search {query, top_k?} | reindex {force?}
- research run {question, max_sources?, depth?} (deep research → cited report) | schedule_add {name, question, interval_minutes?} | schedule_list | schedule_remove {schedule_id} | schedule_pause {schedule_id} | schedule_resume {schedule_id}
- memory store {key, value, tags?} | recall {key} | search {query} | list {tags?} | update {entry_id, value} | delete {entry_id}
- processes start {name, command, use_shell?, working_dir?, timeout?} | status {name} | logs {name} | stop {name} | list | restart {name} | signal {name, signal_name}
- dev run {code} or {file} (sandboxed Python)
- http request {method, url, headers?, body?}
- finance stock {ticker} | company {ticker} | news {ticker}
- imdb search {query} | movie {imdb_id} | person {person_id} | filmography {person_id} | episodes {imdb_id} | reviews {imdb_id} | trivia {imdb_id}
- mcp list {server?} | call {server, tool, arguments}
- check extras
Details for any family: family='help', command='lookup', args={'topic': '<family>'}."""


class AxSchema(BaseModel):
    """Schema exposed to the LLM for the ax dispatcher."""

    reason: str = Field(
        description="Required. Brief explanation of why you are calling this."
    )
    family: str = Field(
        description=(
            "Tool family: web, documents, knowledge, research, memory, processes, dev, "
            "http, finance, imdb, mcp, check."
        )
    )
    command: str = Field(
        description="Command within the family, e.g. 'search' for family 'web'."
    )
    args: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Arguments for the command as a JSON object (no 'reason'), "
            'e.g. {"query": "solid-state battery 2026"}.'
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
# inject_action means the command name is passed as action= parameter
# ---------------------------------------------------------------------------

_DISPATCH: dict[str, dict[str, tuple[Callable, bool]]] = {
    "web": {
        "search": (_web_search, False),
        "academic": (_academic_search, False),
        "fetch": (_download, False),
        "visit": (_visit_url, False),
        "click": (_browser_click, False),
        "close": (_browser_close, False),
        "weather": (_weather, False),
        "youtube": (_youtube, False),
    },
    "memory": {
        "store": (_memory, True),
        "recall": (_memory, True),
        "search": (_memory, True),
        "list": (_memory, True),
        "update": (_memory, True),
        "delete": (_memory, True),
    },
    "knowledge": {
        "status": (_knowledge_status, False),
        "search": (_knowledge_search, False),
        "reindex": (_knowledge_reindex, False),
    },
    "research": {
        "run": (_research_run, False),
        "schedule_add": (_research_schedule_add, False),
        "schedule_list": (_research_schedule_list, False),
        "schedule_remove": (_research_schedule_remove, False),
        "schedule_pause": (_research_schedule_pause, False),
        "schedule_resume": (_research_schedule_resume, False),
    },
    "finance": {
        "stock": (_finance_stock, False),
        "company": (_finance_company, False),
        "news": (_finance_news, False),
    },
    "imdb": {
        "search": (_imdb_search, False),
        "movie": (_imdb_movie, False),
        "person": (_imdb_person, False),
        "filmography": (_imdb_filmography, False),
        "episodes": (_imdb_episodes, False),
        "reviews": (_imdb_reviews, False),
        "trivia": (_imdb_trivia, False),
    },
    "http": {
        "request": (_http_request, False),
    },
    "dev": {
        "run": (_python, False),
    },
    "processes": {
        "start": (_process, True),
        "stop": (_process, True),
        "status": (_process, True),
        "logs": (_process, True),
        "list": (_process, True),
        "restart": (_process, True),
        "signal": (_process, True),
    },
    "documents": {
        "convert": (_documents_convert, True),
        "extract": (_documents_extract, True),
        "status": (_documents_status, True),
    },
    "check": {
        "extras": (_extras, False),
    },
    "mcp": {
        "list": (_mcp_list, False),
        "call": (_mcp_call, False),
    },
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
        hint="Pass a family name, e.g. topic='web'. Empty topic returns the index.",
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
        return _ax_error(
            reason,
            "unknown_family",
            f"Unknown family: '{family}'",
            available_families=list(_DISPATCH.keys()),
            hint="Use command='help' to see all families and commands.",
        )
    entry = family_commands.get(command)
    if entry is None:
        return _ax_error(
            reason,
            "unknown_command",
            f"Unknown command: '{command}' in family '{family}'",
            available_commands=list(family_commands.keys()),
            hint=f"Use ax(family='{family}', command='help') to see options.",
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
        return fn(**kwargs)
    except TypeError as exc:
        logger.warning(f"ax dispatch: TypeError calling {family}.{command}: {exc}")
        extra: dict[str, Any] = {"recoverable": True}
        if accepted is not None:
            extra["accepted_args"] = accepted
        return _ax_error(
            reason,
            "invalid_args",
            str(exc),
            hint=(
                f"Pass args for {family} {command} as a JSON object using the "
                "accepted_args names."
            ),
            **extra,
        )
    except AxDispatchError as exc:
        return _ax_error(reason, "dispatch_error", str(exc), recoverable=False)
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


def _normalize_inputs(
    reason: str, family: str, command: str, args: dict[str, Any] | None
) -> tuple[str, str, str, dict[str, Any]]:
    """Normalize raw LLM inputs: trim, default, and lowercase."""
    return (
        (reason or "").strip() or "unspecified",
        (family or "").lower().strip(),
        (command or "").lower().strip(),
        args or {},
    )


def _with_warnings(
    response: str, reason_missing: bool, ignored: list[str], accepted: list[str] | None
) -> str:
    """Tell the model what it got wrong without failing the call."""
    if not reason_missing and not ignored:
        return response
    try:
        payload = json.loads(response)
    except json.JSONDecodeError:
        return response
    if not isinstance(payload, dict):
        return response
    warnings: list[str] = []
    if reason_missing:
        warnings.append("'reason' is required on every ax call — pass it next time")
    if ignored:
        note = f"Ignored unknown args: {', '.join(ignored)}."
        if accepted is not None:
            note += f" Accepted: {', '.join(accepted) or 'none'}."
        warnings.append(note)
    message = " ".join(warnings)
    existing = payload.get("warning")
    if isinstance(existing, str) and existing.strip():
        message = f"{existing.strip()} {message}"
    payload["warning"] = message
    return json.dumps(payload)


async def _dispatch_ax(
    reason: str, family: str, command: str, args: dict[str, Any] | None
) -> tuple[str, list[str], list[str] | None]:
    reason, family, command, call_args = _normalize_inputs(
        reason, family, command, args
    )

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
) -> str:
    """Dispatch to a domain tool family with structured I/O.

    The model-facing description is :data:`AX_DESCRIPTION`; this docstring
    is for developers.

    Returns:
        Structured JSON response from the target function.
    """
    reason_missing = not (reason or "").strip()
    response, ignored, accepted = await _dispatch_ax(reason, family, command, args)
    return _with_warnings(response, reason_missing, ignored, accepted)

"""Read-only inventory of capabilities known to the current Aria session."""

from __future__ import annotations

import asyncio
import shutil
from dataclasses import dataclass
from enum import StrEnum
from importlib.util import find_spec
from typing import TYPE_CHECKING

from llama_index.core.tools import BaseTool

from aria.config.folders import Bin
from aria.config.pdf import Pdf
from aria.config.services import KnowledgeHub, Lightpanda, Vllm, Voice
from aria.core.jobs import list_jobs
from aria.core.mcp import McpStatus
from aria.core.state import _state
from aria.server.voice import get_whisper_manager
from aria.tools.ax.dispatcher import registered_families
from aria.tools.browser.runtime import get_browser_manager

if TYPE_CHECKING:
    from aria.core.engine import ConversationEngine


class Status(StrEnum):
    """A capability's observed or configured state, not a health result."""

    LOADED = "Loaded"
    AVAILABLE = "Available"
    ENABLED = "Enabled"
    REGISTERED = "Registered"
    DISABLED = "Disabled"
    UNAVAILABLE = "Unavailable"
    NOT_CONFIGURED = "Not configured"
    NOT_CHECKED = "Not checked"
    CHECKING = "Checking"
    CONNECTED = "Connected"
    RUNNING = "Running"
    EXITED = "Exited"


@dataclass(frozen=True, slots=True)
class Capability:
    """One capability with an explanation of its state."""

    name: str
    status: Status
    detail: str


def _research_tools(has_dispatcher: bool) -> list[Capability]:
    names = (
        "Web search",
        "Browser",
        "Office and HTML",
        "PDF conversion",
        "Image OCR",
        "Audio transcription",
    )
    if not has_dispatcher:
        return [
            Capability(name, Status.UNAVAILABLE, "Aria's tool dispatcher isn't loaded.")
            for name in names
        ]

    browser = get_browser_manager()
    markitdown = find_spec("markitdown") is not None
    docling = shutil.which(str(Bin.path / "docling")) is not None
    backend = Pdf.backend
    if backend in ("auto", "granite-docling") and docling:
        detail = "Granite-Docling; the converter loads on demand."
        if backend == "auto" and markitdown:
            detail = "Tries Granite-Docling first, then MarkItDown."
        pdf = (Status.AVAILABLE, detail)
    elif backend in ("auto", "markitdown") and markitdown:
        pdf = (Status.AVAILABLE, "MarkItDown converts PDFs to text.")
    elif backend == "granite-docling":
        pdf = (Status.UNAVAILABLE, "Granite-Docling is selected but not installed.")
    elif backend in ("auto", "markitdown"):
        pdf = (Status.UNAVAILABLE, "MarkItDown is not installed.")
    else:
        pdf = (Status.UNAVAILABLE, "ARIA_PDF_BACKEND isn't supported.")

    if not Voice.enabled:
        audio = (Status.DISABLED, "ARIA_VOICE_ENABLED is off.")
    elif get_whisper_manager() is not None:
        audio = (Status.LOADED, "Whisper.cpp is loaded for local audio files.")
    elif (
        not Voice.get_whisper_binary_path()
        or not Voice.get_whisper_model_path().is_file()
    ):
        audio = (
            Status.UNAVAILABLE,
            "Whisper.cpp or its model is missing. Run aria voice download.",
        )
    else:
        audio = (Status.UNAVAILABLE, "Whisper.cpp isn't running in this session.")

    return [
        Capability(
            "Web search",
            Status.AVAILABLE,
            "webserp is on PATH for search and citations.",
        )
        if shutil.which("webserp")
        else Capability(
            "Web search", Status.UNAVAILABLE, "webserp wasn't found on PATH."
        ),
        Capability("Browser", Status.LOADED, "Lightpanda is loaded for rendered pages.")
        if browser is not None and browser.is_running
        else Capability(
            "Browser",
            Status.UNAVAILABLE,
            "Lightpanda isn't running in this session."
            if Lightpanda.is_available()
            else "Lightpanda isn't installed. Run aria lightpanda download.",
        ),
        Capability(
            "Office and HTML",
            Status.AVAILABLE,
            "MarkItDown converts supported files.",
        )
        if markitdown
        else Capability(
            "Office and HTML", Status.UNAVAILABLE, "MarkItDown is not installed."
        ),
        Capability("PDF conversion", *pdf),
        Capability(
            "Image OCR", Status.AVAILABLE, "Granite-Docling extracts text from images."
        )
        if docling
        else Capability(
            "Image OCR", Status.UNAVAILABLE, "Run aria docling install for image OCR."
        ),
        Capability("Audio transcription", *audio),
    ]


async def snapshot_capabilities(
    engine: ConversationEngine,
) -> dict[str, list[Capability]]:
    """Collect known state without running tools, probing servers, or loading models."""
    workflow = _state.agents_workflow
    agent = workflow.agents.get(workflow.root_agent) if workflow else None
    tools = (
        sorted(
            {
                name
                for tool in (agent.tools or [])
                if isinstance(tool, BaseTool) and (name := tool.metadata.name)
            }
        )
        if agent
        else []
    )
    model = _state.llm
    mode = "Remote" if Vllm.remote else "Local"
    session = [
        Capability("Chat model", Status.LOADED, f"{mode} / {model.model}")
        if model
        else Capability("Chat model", Status.UNAVAILABLE, "No chat model is loaded."),
        Capability(
            "Vision",
            Status.ENABLED,
            "Image input is enabled; model support hasn't been checked.",
        )
        if Vllm.vision_enabled
        else Capability(
            "Vision", Status.DISABLED, "Image input is off (ARIA_VLLM_VISION_ENABLED)."
        ),
    ]
    if not KnowledgeHub.enabled:
        session.append(
            Capability(
                "Knowledge hub", Status.DISABLED, "ARIA_KNOWLEDGE_ENABLED is off."
            )
        )
    elif _state.embeddings is None or _state.vector_db is None:
        session.append(
            Capability(
                "Knowledge hub",
                Status.UNAVAILABLE,
                "Embeddings or vector storage aren't loaded.",
            )
        )
    else:
        session.append(
            Capability(
                "Knowledge hub",
                Status.ENABLED,
                "Document retrieval is enabled; index contents haven't been checked.",
            )
        )

    servers = await engine.mcp_status()
    if servers is None:
        integrations = [
            Capability(
                "MCP servers",
                Status.UNAVAILABLE,
                "Could not read the MCP configuration.",
            )
        ]
    elif servers:
        states = {
            McpStatus.NOT_CHECKED: (
                Status.NOT_CHECKED,
                "Connection is attempted on the first turn.",
            ),
            McpStatus.CHECKING: (
                Status.CHECKING,
                "The engine is checking its configured integrations.",
            ),
            McpStatus.CONNECTED: (
                Status.CONNECTED,
                "An MCP session is open.",
            ),
            McpStatus.UNAVAILABLE: (
                Status.UNAVAILABLE,
                "No live session. See Aria's logs.",
            ),
        }
        integrations = [
            Capability(name, *states[state]) for name, state in sorted(servers.items())
        ]
    else:
        integrations = [
            Capability(
                "MCP servers",
                Status.NOT_CONFIGURED,
                "No servers found for this session.",
            )
        ]

    has_dispatcher = "ax" in tools
    agent_tools = [
        Capability("Direct tools", Status.LOADED, ", ".join(tools))
        if tools
        else Capability(
            "Direct tools", Status.UNAVAILABLE, "No direct tools are loaded."
        ),
    ]
    if has_dispatcher:
        agent_tools.append(
            Capability(
                "Tool families", Status.REGISTERED, ", ".join(registered_families())
            )
        )
    groups = {
        "Runtime": session,
        "Research and files": await asyncio.to_thread(_research_tools, has_dispatcher),
        "MCP integrations": integrations,
        "Agent tools": agent_tools,
    }
    # Listed only once Aria has started a job; an empty section is noise.
    if jobs := await asyncio.to_thread(_jobs):
        groups["Background jobs"] = jobs
    return groups


def _jobs() -> list[Capability]:
    return [
        Capability(
            job.name,
            Status.RUNNING if job.running else Status.EXITED,
            f"{job.command}  ·  log {job.stdout_log}"
            if job.stdout_log
            else job.command,
        )
        for job in list_jobs()[:8]
    ]

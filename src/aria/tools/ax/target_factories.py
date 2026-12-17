"""Lazy target table for the ax dispatcher.

Each entry names a ``(module, attribute)`` pair so the dispatcher can
build its routing table at import time without loading any tool
implementation; a target is imported only when its command is actually
dispatched.
"""

from collections.abc import Callable
from importlib import import_module
from typing import Any

# family → command → (module, attribute, inject_action)
# inject_action means the command name is passed as action= parameter.
_TARGETS: dict[str, dict[str, tuple[str, str, bool]]] = {
    "web": {
        "search": ("aria.tools.search.webserp", "web_search", False),
        "academic": ("aria.tools.search.academic", "academic_search", False),
        "fetch": ("aria.tools.search.download", "download", False),
        "youtube": (
            "aria.tools.search.youtube",
            "get_youtube_video_transcription",
            False,
        ),
    },
    "browser": {
        "visit": ("aria.tools.browser.functions", "visit_url", False),
        "click": ("aria.tools.browser.functions", "browser_click", False),
        "screenshot": ("aria.tools.browser.functions", "browser_screenshot", False),
        "close": ("aria.tools.browser.functions", "browser_close", False),
    },
    "memory": {
        "store": ("aria.tools.memory.functions", "memory", True),
        "recall": ("aria.tools.memory.functions", "memory", True),
        "search": ("aria.tools.memory.functions", "memory", True),
        "list": ("aria.tools.memory.functions", "memory", True),
        "update": ("aria.tools.memory.functions", "memory", True),
        "delete": ("aria.tools.memory.functions", "memory", True),
    },
    "knowledge": {
        "status": ("aria.tools.knowledge.functions", "knowledge_status", False),
        "search": ("aria.tools.knowledge.functions", "knowledge_search", False),
        "reindex": ("aria.tools.knowledge.functions", "knowledge_reindex", False),
    },
    "research": {
        "run": ("aria.tools.research.functions", "research_run", False),
        "schedule_add": (
            "aria.tools.research.functions",
            "research_schedule_add",
            False,
        ),
        "schedule_list": (
            "aria.tools.research.functions",
            "research_schedule_list",
            False,
        ),
        "schedule_remove": (
            "aria.tools.research.functions",
            "research_schedule_remove",
            False,
        ),
        "schedule_pause": (
            "aria.tools.research.functions",
            "research_schedule_pause",
            False,
        ),
        "schedule_resume": (
            "aria.tools.research.functions",
            "research_schedule_resume",
            False,
        ),
    },
    "http": {
        "request": ("aria.tools.http.functions", "http_request", False),
    },
    "python": {
        "run": ("aria.tools.development.python", "python", False),
    },
    "processes": {
        "start": ("aria.tools.process.functions", "process", True),
        "stop": ("aria.tools.process.functions", "process", True),
        "status": ("aria.tools.process.functions", "process", True),
        "logs": ("aria.tools.process.functions", "process", True),
        "list": ("aria.tools.process.functions", "process", True),
        "restart": ("aria.tools.process.functions", "process", True),
        "signal": ("aria.tools.process.functions", "process", True),
    },
    "documents": {
        "convert": ("aria.tools.documents.functions", "convert", True),
        "extract": ("aria.tools.documents.functions", "extract", True),
        "status": ("aria.tools.documents.functions", "status", True),
    },
}


def load_target(module: str, attribute: str) -> Callable[..., Any]:
    """Import and return one lazily-resolved tool implementation."""
    return getattr(import_module(module), attribute)

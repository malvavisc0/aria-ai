"""Tool registry for the Aria agent.

Categories:
- core_lite: ``reasoning`` and ``shell``
- files_lite: ``read_file``, ``write_file``, ``edit_file``, ``list_files``,
  ``search_files``
- ax: the unified dispatcher (web, knowledge, finance, imdb, http, dev,
  processes, documents, check, voice, mcp, memory)

Each tool gets a short, plain description written for the model. LlamaIndex
would otherwise prepend the Python signature to the docstring, which costs
tokens and teaches nothing the JSON schema doesn't already say.
"""

from collections.abc import Callable

from llama_index.core.tools import FunctionTool
from loguru import logger

# Tool categories
CORE_LITE = "core_lite"
FILES_LITE = "files_lite"
AX = "ax"

ALL_CATEGORIES = [
    CORE_LITE,
    FILES_LITE,
    AX,
]

DESCRIPTIONS: dict[str, str] = {
    "reasoning": (
        "Structured thinking for hard calls: weigh competing approaches, "
        "diagnose a non-obvious failure, or reconcile conflicting sources. "
        "action='start', then one action='step' per point (content=your "
        "analysis), then action='end'. Skip it for straightforward tasks."
    ),
    "shell": (
        "Run shell commands and wait for them to finish (blocks the turn; "
        "default timeout applies). Use for CLI tools that ax doesn't cover. "
        "For anything that should keep running after you reply, use "
        "ax processes start instead — never '&' or nohup here. Returns "
        "stdout, stderr, and the exit code."
    ),
    "read_file": (
        "Read a text file in chunks of up to max_lines lines. Follow "
        "next_offset while has_more is true. For PDFs and office files, "
        "run ax documents convert first and read the markdown it writes."
    ),
    "write_file": (
        "Create, overwrite, or append to a text file (mode='overwrite' or "
        "'append'). Parent folders are created; overwrites keep a backup."
    ),
    "edit_file": (
        "Change lines of an existing file by line number (read it first). "
        "Insert: length=0 + new_lines. Replace: length>0 + new_lines. "
        "Delete: length>0 without new_lines."
    ),
    "list_files": (
        "List files and folders under path, filtered by a glob pattern; "
        "recursive=true returns a tree."
    ),
    "search_files": (
        "Find files by name (mode='name', glob pattern) or by content "
        "(mode='content', regex). Returns matching files with line context."
    ),
}


def _import_function(module_path: str, function_name: str) -> Callable:
    """Import a function from a module path."""
    import importlib

    module = importlib.import_module(module_path)
    return getattr(module, function_name)


def _build(module: str, name: str, schema: type | None) -> FunctionTool:
    func = _import_function(module, name)
    kwargs: dict = {"description": DESCRIPTIONS[name]}
    if schema is not None:
        kwargs["fn_schema"] = schema
    return FunctionTool.from_defaults(fn=func, **kwargs)


def _get_core_lite_tools() -> list[FunctionTool]:
    """Aria agent core tools: reasoning + shell."""
    from aria.tools.reasoning.functions import ReasoningSchema
    from aria.tools.shell.functions import ShellToolSchema

    return [
        _build("aria.tools.reasoning", "reasoning", ReasoningSchema),
        _build("aria.tools.shell", "shell", ShellToolSchema),
    ]


def _get_file_lite_tools() -> list[FunctionTool]:
    """Aria agent file tools."""
    from aria.tools.files.unified_read import (
        ListFilesSchema,
        ReadFileSchema,
        SearchFilesSchema,
    )
    from aria.tools.files.write_operations import (
        EditFileSchema,
        WriteFileSchema,
    )

    return [
        _build("aria.tools.files", "read_file", ReadFileSchema),
        _build("aria.tools.files", "write_file", WriteFileSchema),
        _build("aria.tools.files", "edit_file", EditFileSchema),
        _build("aria.tools.files", "list_files", ListFilesSchema),
        _build("aria.tools.files", "search_files", SearchFilesSchema),
    ]


def _get_ax_tools() -> list[FunctionTool]:
    """Single unified ax dispatcher tool."""
    from aria.tools.ax import ax
    from aria.tools.ax.dispatcher import AX_DESCRIPTION, AxSchema

    return [
        FunctionTool.from_defaults(
            async_fn=ax, fn_schema=AxSchema, description=AX_DESCRIPTION
        )
    ]


_CATEGORY_LOADERS: dict[str, Callable[[], list[FunctionTool]]] = {
    CORE_LITE: _get_core_lite_tools,
    FILES_LITE: _get_file_lite_tools,
    AX: _get_ax_tools,
}


def get_tools(categories: list[str] | None = None) -> list[FunctionTool]:
    """Get tools by category. None returns all tools.

    When multiple categories are loaded, tools are deduplicated by name
    so the same tool is never registered twice.

    Args:
        categories: List of category names to load.
            None loads all categories.

    Returns:
        List of FunctionTool instances (deduplicated by name).
    """
    if categories is None:
        categories = ALL_CATEGORIES

    tools: list[FunctionTool] = []
    seen: set[str] = set()
    for cat in categories:
        loader = _CATEGORY_LOADERS.get(cat)
        if loader is None:
            logger.warning(f"Unknown tool category: {cat}")
            continue
        try:
            for tool in loader():
                name = tool.metadata.name or ""
                if name not in seen:
                    tools.append(tool)
                    seen.add(name)
        except Exception as exc:
            logger.error(f"Failed to load {cat} tools: {exc}")

    return tools

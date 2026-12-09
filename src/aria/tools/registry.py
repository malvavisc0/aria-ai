"""Tool registry for the Aria agent.

Categories:
- core_lite: ``shell``
- files_lite: ``read_file``, ``write_file``, ``edit_file``, ``search_files``
- ax: the unified dispatcher (web, browser, knowledge, research, memory,
  processes, python, http, documents, mcp)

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

# Descriptions written for the LLM — avoid jargon, describe when to use
DESCRIPTIONS = {
    "shell": (
        "Execute terminal commands and return stdout/stderr with parsed exit "
        "codes. Use this to run CLI tools, git, or any shell binary. Writes to "
        "the workspace only. Not for Python computations — use `ax python run` "
        "for those. Not for background jobs — use `ax processes start`; never "
        "background anything with `&` or `nohup` here."
    ),
    "read_file": (
        "Read a text file in chunks. Use offset/length to page through large "
        "files. Returns lines with line numbers and metadata. For PDFs and "
        "office files, run `ax documents convert` first, then read the "
        "produced markdown."
    ),
    "write_file": (
        "Write text content to a file. Creates parent directories "
        "automatically. Overwrites existing files. Use edit_file for partial "
        "changes to existing files."
    ),
    "edit_file": (
        "Modify a file in place with insert/replace/delete operations at "
        "specific line numbers. Read the file first to know the line numbers. "
        "Returns changed line count."
    ),
    "search_files": (
        "Find files by name (mode='name', regex on file names), search file "
        "contents (mode='content', regex), or show the folder tree "
        "(mode='tree'). Empty pattern lists every file in name mode."
    ),
}


def get_tools(categories: list[str] | None = None) -> list[FunctionTool]:
    """Return registered tool instances, optionally filtered by category.

    Tools are deduplicated by name, so loading the same category twice
    never registers a tool twice.

    Args:
        categories: Category names to load (e.g. [CORE_LITE, FILES_LITE]).
            None loads all categories.

    Returns:
        List of FunctionTool instances (deduplicated by name).
    """
    loaders: dict[str, Callable[[], list[FunctionTool]]] = {
        CORE_LITE: _get_core_lite_tools,
        FILES_LITE: _get_files_lite_tools,
        AX: _get_ax_tools,
    }

    if categories is None:
        categories = ALL_CATEGORIES

    tools: list[FunctionTool] = []
    seen: set[str] = set()
    for cat in categories:
        if cat not in loaders:
            logger.debug(f"Unknown tool category: {cat}")
            continue
        for tool in loaders[cat]():
            name = tool.metadata.name or ""
            if name not in seen:
                tools.append(tool)
                seen.add(name)

    return tools


# ---------------------------------------------------------------------------
# Tool loaders by category
# ---------------------------------------------------------------------------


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
    """Aria agent core tools: shell."""
    from aria.tools.shell.functions import ShellToolSchema

    return [
        _build("aria.tools.shell", "shell", ShellToolSchema),
    ]


def _get_files_lite_tools() -> list[FunctionTool]:
    """Aria agent file tools."""
    from aria.tools.files.unified_read import (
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
        _build("aria.tools.files", "search_files", SearchFilesSchema),
    ]


def _get_ax_tools() -> list[FunctionTool]:
    """Single unified ax dispatcher tool."""
    from aria.tools.ax import ax
    from aria.tools.ax.dispatcher import (
        build_ax_description,
        build_ax_schema,
        enabled_families,
    )

    families = enabled_families()
    return [
        FunctionTool.from_defaults(
            async_fn=ax,
            fn_schema=build_ax_schema(families),
            description=build_ax_description(families),
        )
    ]

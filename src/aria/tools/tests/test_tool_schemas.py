"""Regression tests: every tool parameter must carry a description.

llama-index's auto-schema generation does NOT extract descriptions from
docstrings — it only picks up descriptions from ``Field(description=...)``
in explicit ``fn_schema`` models.  Without descriptions the LLM receives
bare parameter names with no guidance, leading to malformed tool calls.

These tests catch regressions where a new tool or parameter is added
without an explicit schema description.
"""

import json

import pytest

from aria.tools.registry import ALL_CATEGORIES, get_tools

# Categories that require an LLM API key or external services and
# may fail to load in CI.  We still want to test the tools that DO
# load, so we skip categories that fail and test everything else.
_SKIP_LOAD: set[str] = set()


def _load_tools_safely() -> list:
    """Load tools from all categories, skipping ones that fail to import."""
    tools = []
    for cat in ALL_CATEGORIES:
        try:
            tools.extend(get_tools([cat]))
        except Exception:
            _SKIP_LOAD.add(cat)
    return tools


TOOLS = _load_tools_safely()
TOOL_MAP = {t.metadata.name: t for t in TOOLS}


class TestAllToolSchemasHaveDescriptions:
    """Every parameter on every tool must have a Field description."""

    @pytest.mark.parametrize(
        "tool_name",
        sorted(TOOL_MAP.keys()),
    )
    def test_all_parameters_have_descriptions(self, tool_name: str):
        tool = TOOL_MAP[tool_name]
        schema = tool.metadata.fn_schema
        if schema is None:
            pytest.skip(f"{tool_name}: no fn_schema (not a function tool)")

        props = schema.model_json_schema().get("properties", {})
        missing = [param for param, info in props.items() if "description" not in info]
        assert not missing, (
            f"{tool_name}: parameters missing descriptions: {missing}\n"
            f"Schema:\n{json.dumps(props, indent=2)}"
        )


class TestAriaAgentToolSchemas:
    """Focused check on the tools the Aria agent uses every turn."""

    @pytest.fixture(autouse=True)
    def _load_aria_tools(self, monkeypatch):
        # Worst case: every family advertised. Runtime gating may hide
        # knowledge/mcp, but the budget must hold when all are on.
        from aria.tools.ax import dispatcher
        from aria.tools.registry import AX, CORE_LITE, FILES_LITE

        monkeypatch.setattr(
            dispatcher, "enabled_families", lambda: tuple(sorted(dispatcher._DISPATCH))
        )
        self.tools = get_tools([CORE_LITE, FILES_LITE, AX])
        self.tool_map = {t.metadata.name: t for t in self.tools}

    def _schema_params(self, tool_name: str) -> dict:
        tool = self.tool_map[tool_name]
        schema = tool.metadata.fn_schema
        assert schema is not None, f"{tool_name} has no fn_schema"
        return schema.model_json_schema().get("properties", {})

    def test_shell_schema(self):
        props = self._schema_params("shell")
        assert props["commands"]["description"]

    def test_ax_schema(self):
        props = self._schema_params("ax")
        assert props["family"]["description"]
        assert props["command"]["description"]

    def test_ax_family_is_an_enum(self):
        """The model must pick a family from a list, not invent one."""
        props = self._schema_params("ax")
        assert "enum" in props["family"], props["family"]
        assert set(props["family"]["enum"]) >= {
            "web",
            "documents",
            "memory",
            "processes",
            "research",
            "http",
            "dev",
            "help",
        }

    def test_read_file_schema(self):
        props = self._schema_params("read_file")
        assert props["file_name"]["description"]
        assert "absolute" in props["file_name"]["description"].lower()

    def test_write_file_schema(self):
        props = self._schema_params("write_file")
        assert props["file_name"]["description"]
        assert props["contents"]["description"]
        assert props["mode"]["description"]

    def test_edit_file_schema(self):
        props = self._schema_params("edit_file")
        assert props["file_name"]["description"]
        assert props["offset"]["description"]
        assert props["length"]["description"]
        assert props["new_lines"]["description"]

    def test_search_files_schema(self):
        props = self._schema_params("search_files")
        assert props["pattern"]["description"]
        assert props["mode"]["description"]
        assert props["max_depth"]["description"]

    def test_exactly_the_six_chat_tools(self):
        assert sorted(name or "" for name in self.tool_map) == [
            "ax",
            "edit_file",
            "read_file",
            "search_files",
            "shell",
            "write_file",
        ]

    @pytest.mark.parametrize(
        "tool_name",
        [
            "edit_file",
            "read_file",
            "search_files",
            "shell",
            "write_file",
        ],
    )
    def test_descriptions_are_plain_and_short(self, tool_name: str):
        """No Python signature or docstring boilerplate reaches the model."""
        description = self.tool_map[tool_name].metadata.description
        assert not description.startswith(f"{tool_name}(")
        assert "Annotated[" not in description and "FieldInfo" not in description
        assert "Returns:" not in description
        assert len(description) <= 400

    def test_ax_description_lists_families_and_arguments(self):
        """The description must fit the 1,024-char OpenAI tool limit.

        Worst case is measured here (the fixture advertises every family).
        Verbose hints and rarely used arguments stay in ``help`` lookup.
        """
        description = self.tool_map["ax"].metadata.description
        assert not description.startswith("ax(reason")
        assert "web search {query" in description
        assert "processes start {name, command" in description
        assert "worker" not in description
        assert len(description) <= 1024

    def test_shell_steers_background_work_to_processes(self):
        description = self.tool_map["shell"].metadata.description
        assert "ax processes start" in description
        assert "nohup" in description

    def test_total_tool_payload_stays_small(self):
        """Names, descriptions, and schemas the model reads every turn.

        Recalibrated 2026-12-09 after the family removals and the
        list_files/search_files merge: worst case (all families
        advertised) measures ~8.1k chars. Cap set at 8,500 to leave
        room for a new small tool while catching bloat.
        """
        total = sum(
            len(t.metadata.description)
            + len(json.dumps(t.metadata.get_parameters_dict()))
            for t in self.tools
        )
        assert total <= 8_500, f"tool payload grew to {total} chars"

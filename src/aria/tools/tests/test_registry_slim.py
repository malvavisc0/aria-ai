"""Tests for the tool registry: categories load the chat agent's toolset."""

from aria.tools.registry import (
    ALL_CATEGORIES,
    AX,
    CORE_LITE,
    FILES_LITE,
    get_tools,
)


class TestCategories:
    def test_core_lite_loads_reasoning_and_shell(self):
        names = {t.metadata.name for t in get_tools([CORE_LITE])}
        assert names == {"reasoning", "shell"}

    def test_files_lite_loads_five_file_tools(self):
        names = {t.metadata.name for t in get_tools([FILES_LITE])}
        assert names == {
            "read_file",
            "write_file",
            "edit_file",
            "list_files",
            "search_files",
        }

    def test_ax_is_one_dispatcher_tool(self):
        assert [t.metadata.name for t in get_tools([AX])] == ["ax"]


class TestAllCategories:
    def test_none_loads_every_category_once(self):
        names = [t.metadata.name for t in get_tools(None)]
        assert len(names) == len(set(names)) == 8

    def test_all_categories_defined(self):
        assert ALL_CATEGORIES == [CORE_LITE, FILES_LITE, AX]

    def test_unknown_category_is_skipped(self):
        assert get_tools(["nope"]) == []

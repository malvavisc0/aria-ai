"""Tests for load_agent_instructions utility."""

import pytest

from aria.agents.instructions import (
    ALL_BASE_SECTIONS,
    load_agent_instructions,
)


class TestLoadAgentInstructions:
    """Tests for the load_agent_instructions function."""

    def test_loads_aria_instructions(self):
        """Aria instructions should be loaded."""
        result = load_agent_instructions("aria")
        assert "Aria" in result

    def test_loads_consolidated_sections_within_aria(self):
        """Aria's consolidated prompt should load its own sections."""
        result = load_agent_instructions("aria")
        assert "## Hard constraints" in result
        assert "## Workflow" in result
        assert "## Output" in result
        assert "## Voice" in result

    def test_retired_base_content_not_loaded(self):
        """Retired base-section content must not resurface by default."""
        result = load_agent_instructions("aria")
        assert "## Operating Rules" not in result
        assert "## Tool Priority" not in result
        assert "## Failure Handling" not in result

    def test_agent_identity_before_operational_rules(self):
        """Agent identity should appear before operational sections."""
        result = load_agent_instructions("aria")
        aria_pos = result.index("# Aria")
        workflow_pos = result.index("## Workflow")
        assert aria_pos < workflow_pos

    def test_extras_appended(self):
        """Extras should appear in the output."""
        result = load_agent_instructions(
            "aria",
            extras="Custom extra note",
        )
        assert "Custom extra note" in result
        assert "Runtime Context" in result

    def test_unknown_agent_returns_empty(self):
        """Unknown agent name should return empty string."""
        result = load_agent_instructions("nonexistent_agent")
        assert result == ""

    def test_all_agents_load_successfully(self):
        """Every known agent should load without error."""
        agents = ["aria", "prompt_enhancer"]
        for agent in agents:
            result = load_agent_instructions(agent)
            assert len(result) > 100, (
                f"Agent '{agent}' instructions too short "
                f"({len(result)} chars) — likely not loading"
            )

    def test_prompt_enhancer_no_response_style(self):
        """PromptEnhancer should remain specialized."""
        result = load_agent_instructions("prompt_enhancer")
        assert "Response Style" not in result
        assert "Prompt Enhancer" in result
        assert "research assistant" in result  # target-agent capabilities in role line

    def test_variables_substituted_in_resident_only(self):
        """Placeholders in resident content are replaced; extras are not templated.

        Substitution is scoped to identity + base sections only (per the
        hardening pass): runtime-context ``extras`` is never subject to
        variable replacement, so a placeholder there is left verbatim.
        """
        result = load_agent_instructions(
            "aria",
            extras="Value: {{TEST_KEY}}",
            variables={"TEST_KEY": "replaced_value"},
        )
        # extras placeholder is runtime context — left untouched
        assert "{{TEST_KEY}}" in result
        assert "replaced_value" not in result

    def test_unresolved_placeholder_raises(self, tmp_path, monkeypatch):
        """An unresolved resident placeholder must raise, not ship a literal."""
        import aria.agents.instructions as mod

        monkeypatch.setattr(mod, "INSTRUCTIONS_DIR", tmp_path)
        (tmp_path / "unresolved_agent.md").write_text(
            "Hello {{MISSING_KEY}} world", encoding="utf-8"
        )
        with pytest.raises(ValueError, match="Unresolved instruction placeholders"):
            load_agent_instructions("unresolved_agent", base_sections=[])

    def test_resident_placeholder_substituted(self, tmp_path, monkeypatch):
        """A resident placeholder with a matching variable is replaced."""
        import aria.agents.instructions as mod

        monkeypatch.setattr(mod, "INSTRUCTIONS_DIR", tmp_path)
        (tmp_path / "templated_agent.md").write_text(
            "Hello {{NAME}} world", encoding="utf-8"
        )
        result = load_agent_instructions(
            "templated_agent",
            variables={"NAME": "Aria"},
            base_sections=[],
        )
        assert "Hello Aria world" in result
        assert "{{NAME}}" not in result

    def test_unused_variable_key_is_ok(self, tmp_path, monkeypatch):
        """An unused variable key must not trigger the unresolved check."""
        import aria.agents.instructions as mod

        monkeypatch.setattr(mod, "INSTRUCTIONS_DIR", tmp_path)
        (tmp_path / "ok_agent.md").write_text("No placeholders here", encoding="utf-8")
        result = load_agent_instructions(
            "ok_agent",
            variables={"UNUSED": "value"},
            base_sections=[],
        )
        assert "No placeholders here" in result

    def test_requesting_retired_section_is_skipped(self):
        """Requesting a removed section name is skipped, not an error."""
        result = load_agent_instructions("prompt_enhancer", base_sections=["core"])
        assert "Operating Rules" not in result
        assert "Prompt Enhancer" in result  # identity still loads

    def test_base_sections_registry_empty(self):
        """Base sections were consolidated into aria.md; registry stays empty."""
        assert ALL_BASE_SECTIONS == []

    def test_base_sections_empty_list(self):
        """Empty list should load no base sections."""
        result = load_agent_instructions("aria", base_sections=[])
        assert "## Operating Rules" not in result
        assert "## Workflow" in result  # agent-specific still loads

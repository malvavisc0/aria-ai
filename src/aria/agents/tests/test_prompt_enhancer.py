"""Contract tests for the PromptEnhancerAgent prompt wiring."""

from aria.agents.prompt_enhancer import PromptEnhancerAgent


class TestStripIrrelevantExtras:
    """The enhancer never executes commands — its extras must drop tool lists."""

    def test_strips_managed_tools_bullets(self):
        extras = (
            "Runtime context (current session values):\n"
            "\n"
            "- **Date**: August 16th 2026 17:00 (CEST)\n"
            "- **Managed tools**: `/home/d/.aria/bin` on PATH; list with `ax doctor extras`.\n"
        )
        stripped = PromptEnhancerAgent._strip_irrelevant_extras(extras)
        assert "Managed tools" not in stripped
        assert "Venv CLIs" not in stripped
        assert "- **Date**: August 16th 2026" in stripped

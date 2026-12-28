"""Tests for new preflight checks (LLM server, knowledge DB, tool loading)."""

from unittest.mock import MagicMock, patch

from aria.preflight import run_preflight_checks


class TestCheckLlmServer:
    """Test LLM server connectivity check (non-blocking)."""

    @patch("httpx.get")
    def test_llm_server_reachable(self, mock_get):
        """Should pass with model count when server responds."""
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"data": [{"id": "model-1"}]}
        mock_get.return_value = mock_resp

        from aria.preflight import _check_llm_server

        checks = []
        _check_llm_server(checks)
        assert len(checks) == 1
        assert checks[0].passed is True
        assert checks[0].category == "connectivity"
        assert "model" in checks[0].details

    @patch("httpx.get")
    def test_llm_server_unreachable_is_non_blocking(self, mock_get):
        """Should pass even when server is unreachable (non-blocking)."""
        import httpx

        mock_get.side_effect = httpx.ConnectError("refused")

        from aria.preflight import _check_llm_server

        checks = []
        _check_llm_server(checks)
        assert len(checks) == 1
        assert checks[0].passed is True
        assert checks[0].category == "connectivity"
        assert "not reachable" in checks[0].details.lower()


class TestCheckMemoryDb:
    """Test memory database check."""

    @patch("aria.tools.memory.database.MemoryDatabase.__new__")
    def test_memory_db_accessible(self, mock_new):
        """Should pass when memory DB is accessible."""
        mock_new.return_value = MagicMock()

        from aria.preflight import _check_memory_db

        checks = []
        _check_memory_db(checks)
        assert len(checks) == 1
        assert checks[0].passed is True
        assert checks[0].category == "storage"

    @patch(
        "aria.tools.memory.database.MemoryDatabase.__init__",
        side_effect=Exception("DB not found"),
    )
    def test_memory_db_fails(self, mock_init):
        """Should fail when memory DB raises an error."""
        from aria.preflight import _check_memory_db

        checks = []
        _check_memory_db(checks)
        assert len(checks) == 1
        assert checks[0].passed is False
        assert checks[0].category == "storage"


class TestCheckToolLoading:
    """Test tool loading check."""

    def test_tool_loading_ok(self):
        """Should pass when tools load correctly."""
        from aria.preflight import _check_tool_loading

        checks = []
        _check_tool_loading(checks)
        assert len(checks) == 1
        assert checks[0].passed is True
        assert checks[0].category == "tools"
        assert checks[0].details == "6 tools loaded"

    @patch("aria.tools.registry.get_tools")
    def test_tool_loading_fails(self, mock_get_tools):
        """Should fail when tool loading raises an error."""
        mock_get_tools.side_effect = Exception("Import error")

        from aria.preflight import _check_tool_loading

        checks = []
        _check_tool_loading(checks)
        assert len(checks) == 1
        assert checks[0].passed is False
        assert checks[0].category == "tools"


class TestRunPreflightChecks:
    """Test that run_preflight_checks includes new checks."""

    def test_includes_new_categories(self):
        """Preflight result should include connectivity and tools checks."""
        result = run_preflight_checks()
        categories = {c.category for c in result.checks}
        assert "connectivity" in categories
        assert "tools" in categories


class TestCheckDocling:
    """docling is optional — a missing install is a warning, not a failure."""

    @patch("aria.scripts.docling.is_installed", return_value=False)
    def test_missing_is_warning_not_failure(self, _mock_installed):
        from aria.preflight import _check_docling

        checks: list = []
        _check_docling(checks)
        assert len(checks) == 1
        assert checks[0].passed is True
        assert checks[0].warning is True
        assert checks[0].category == "binaries"
        assert "not installed" in checks[0].details
        assert "aria documents install" in checks[0].details

    @patch("aria.scripts.docling.is_installed", return_value=True)
    @patch("aria.scripts.docling.detect_device", return_value="cpu")
    @patch("aria.config.models._resolve_model_path", return_value="/nonexistent")
    @patch("aria.config.pdf.Pdf.model_path", "")
    @patch("aria.config.pdf.Pdf.vlm_device", "auto")
    @patch("aria.config.pdf.Pdf.vlm_model_id", "ibm-granite/granite-docling-258M")
    def test_installed_passes_with_state(self, *_: object) -> None:
        from aria.preflight import _check_docling

        checks: list = []
        _check_docling(checks)
        assert len(checks) == 1
        assert checks[0].passed is True
        assert "installed" in checks[0].details
        assert "device=cpu" in checks[0].details


class TestCheckVision:
    """Vision is opt-in and has no installable artifact: the check is
    purely informational in both states (mirrors the GUI wizard row and
    ``ax doctor preflight`` CLI rendering — parity)."""

    @patch("aria.config.api.Llm.vision_enabled", True)
    def test_enabled_is_informational_enabled_message(self) -> None:
        from aria.preflight import _check_vision

        checks: list = []
        _check_vision(checks)
        assert len(checks) == 1
        assert checks[0].passed is True
        assert checks[0].informational is True
        assert checks[0].category == "binaries"
        assert "Enabled" in checks[0].details

    @patch("aria.config.api.Llm.vision_enabled", False)
    def test_disabled_is_informational_with_clean_message(self) -> None:
        from aria.preflight import _check_vision

        checks: list = []
        _check_vision(checks)
        assert len(checks) == 1
        assert checks[0].passed is True
        assert checks[0].informational is True
        assert checks[0].category == "binaries"
        assert "CHAT_VISION_ENABLED=false" not in checks[0].details
        assert "CHAT_VISION_ENABLED=true" in checks[0].details

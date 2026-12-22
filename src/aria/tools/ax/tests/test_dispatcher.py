"""Tests for the ax dispatcher tool."""

import json
import re
from unittest.mock import AsyncMock, patch

import pytest

from aria.tools.ax.dispatcher import _DISPATCH, _build_help, _help_lookup, ax


def _parse_commands(section: str) -> set[str]:
    """Parse the command column (first backtick-wrapped cell) of a section."""
    cmds: set[str] = set()
    for line in section.splitlines():
        m = re.match(r"\|\s*`([a-z_]+)`\s*\|", line)
        if m:
            cmds.add(m.group(1))
    return cmds


def _parse_required_args(section: str) -> dict[str, set[str]]:
    """Parse each command row's Required column args.

    Returns ``{command: {arg, ...}}``. ``-`` / empty cells yield an empty set.
    Only backtick-wrapped tokens count as arg names (e.g. `` `code` (or
    `file`) `` → ``{"code", "file"}``).
    """
    out: dict[str, set[str]] = {}
    for line in section.splitlines():
        m = re.match(r"\|\s*`([a-z_]+)`\s*\|\s*([^|]*)\|", line)
        if not m:
            continue
        cmd, req = m.group(1), m.group(2)
        args = set(re.findall(r"`([a-z_]+)`", req))
        args.discard("—")
        out[cmd] = args
    return out


class TestHelp:
    """Test the help subcommand."""

    def test_help_all_families(self):
        result = _build_help(None)
        data = json.loads(result)
        assert "families" in data["data"]
        assert "web" in data["data"]["families"]
        assert "memory" in data["data"]["families"]

    def test_help_single_family(self):
        result = _build_help("web")
        data = json.loads(result)
        assert data["data"]["family"] == "web"
        assert "search" in data["data"]["commands"]
        assert "fetch" in data["data"]["commands"]

    def test_help_unknown_family(self):
        result = _build_help("nonexistent")
        data = json.loads(result)
        # Falls through to all-families help
        assert "families" in data["data"]


class TestHelpLookup:
    """Test the on-demand help lookup command."""

    def test_known_topic_returns_section(self):
        result = _help_lookup("processes")
        data = json.loads(result)
        assert data["data"]["topic"] == "processes"
        section = data["data"]["section"]
        assert section.startswith("## processes")
        assert "start" in section
        assert "name" in section

    @pytest.mark.asyncio
    async def test_lookup_via_ax(self):
        result = await ax(
            reason="need process start args",
            family="help",
            command="lookup",
            args={"topic": "processes"},
        )
        data = json.loads(result)
        assert data["data"]["topic"] == "processes"
        assert data["data"]["section"].startswith("## processes")

    def test_unknown_topic_returns_did_you_mean(self):
        result = _help_lookup("notarealfamily")
        data = json.loads(result)
        assert data["data"]["error"]["code"] == "unknown_topic"
        available = data["data"]["error"]["available_topics"]
        assert "web" in available
        assert set(available) == set(_DISPATCH.keys())

    @pytest.mark.asyncio
    async def test_unknown_topic_via_ax(self):
        result = await ax(
            reason="test",
            family="help",
            command="lookup",
            args={"topic": "notarealfamily"},
        )
        data = json.loads(result)
        assert data["data"]["error"]["code"] == "unknown_topic"

    def test_empty_topic_returns_index(self):
        result = _help_lookup("")
        data = json.loads(result)
        assert "topics" in data["data"]
        assert set(data["data"]["topics"]) == set(_DISPATCH.keys())

    @pytest.mark.asyncio
    async def test_empty_topic_via_ax(self):
        result = await ax(
            reason="list topics",
            family="help",
            command="lookup",
            args={},
        )
        data = json.loads(result)
        assert "topics" in data["data"]

    @pytest.mark.asyncio
    async def test_help_family_without_command_falls_back_to_index(self):
        """Backward compat: family='help' with no command returns all-families."""
        result = await ax(reason="test", family="help", command="anything")
        data = json.loads(result)
        assert "families" in data["data"]

    @pytest.mark.asyncio
    async def test_help_command_within_family_still_lists_commands(self):
        """Regression guard: command='help' in a family returns command names."""
        result = await ax(reason="test", family="memory", command="help")
        data = json.loads(result)
        assert data["data"]["family"] == "memory"
        assert "store" in data["data"]["commands"]


class TestReferenceParity:
    """The ax command reference must stay in sync with the dispatch table."""

    @staticmethod
    def _reference_content() -> str:
        from aria.tools.ax.dispatcher import _ax_reference_path

        return _ax_reference_path().read_text(encoding="utf-8")

    def test_reference_families_match_dispatch(self):
        from aria.tools.ax.dispatcher import _reference_topics

        topics = set(_reference_topics(self._reference_content()))
        assert topics == set(_DISPATCH.keys())

    def test_reference_commands_match_dispatch_per_family(self):
        from aria.tools.ax.dispatcher import _extract_section

        content = self._reference_content()
        for family, cmds in _DISPATCH.items():
            section = _extract_section(content, family)
            assert section is not None, f"family {family!r} missing from reference"
            ref_cmds = _parse_commands(section)
            assert ref_cmds == set(cmds.keys()), (
                f"{family}: reference {sorted(ref_cmds)} "
                f"!= dispatch {sorted(cmds.keys())}"
            )

    def test_reference_required_args_survive_dispatch(self):
        """Each documented Required arg must be accepted by its target.

        Guards arg-name drift: if a target function's signature drops/renames
        a Required arg the reference still documents, ``_split_kwargs`` would
        drop it at call time — a behavior bug. Dry-running the splitter per
        documented arg catches this without false-positiving on
        action-dispatching families (processes/memory/etc.) that share one
        union signature across commands.
        """
        from aria.tools.ax.dispatcher import (
            _DISPATCH,
            _extract_section,
            _load_target,
            _split_kwargs,
        )

        content = self._reference_content()
        failures: list[str] = []
        for family, cmds in _DISPATCH.items():
            section = _extract_section(content, family)
            assert section is not None
            required = _parse_required_args(section)
            for cmd, (loader, _inject) in cmds.items():
                fn = _load_target(loader, "parity", family, cmd)
                if isinstance(fn, str):
                    failures.append(f"{family}.{cmd}: target load failed")
                    continue
                for arg in required.get(cmd, set()):
                    kept, _ = _split_kwargs(fn, {arg: None}, family, cmd)
                    if arg not in kept:
                        failures.append(
                            f"{family}.{cmd}: documented Required arg "
                            f"'{arg}' is dropped by the target signature"
                        )
        assert not failures, "\n".join(failures)

    def test_description_args_survive_dispatch(self):
        """Every arg named in the description must reach its target function."""
        from aria.tools.ax.dispatcher import (
            _load_target,
            _split_kwargs,
            build_ax_description,
        )

        description = build_ax_description(_DISPATCH.keys())
        failures: list[str] = []
        for line in description.splitlines():
            if not line.startswith("- "):
                continue
            family, _, rest = line[2:].partition(" ")
            assert family in _DISPATCH, f"unknown family in description: {family}"
            for part in rest.split(" | "):
                command, _, braces = part.strip().partition(" ")
                if command.endswith("*"):
                    continue
                assert command in _DISPATCH[family], (
                    f"{family}.{command} not dispatched"
                )
                names = re.findall(r"([a-z_]+)\??(?=[,}])", braces)
                loader, _inject = _DISPATCH[family][command]
                fn = _load_target(loader, "parity", family, command)
                assert not isinstance(fn, str), f"{family}.{command}: load failed"
                for name in names:
                    kept, _ = _split_kwargs(fn, {name: None}, family, command)
                    if name not in kept:
                        failures.append(f"{family}.{command}: '{name}' not accepted")
        assert not failures, "\n".join(failures)

    def test_description_lists_every_family(self):
        from aria.tools.ax.dispatcher import build_ax_description

        description = build_ax_description(_DISPATCH.keys())
        listed = {
            line[2:].split(" ", 1)[0]
            for line in description.splitlines()
            if line.startswith("- ")
        }
        assert listed == set(_DISPATCH)

    def test_description_hides_disabled_families(self):
        """Knowledge/mcp lines vanish from the model-facing list when off."""
        from aria.tools.ax.dispatcher import build_ax_description

        description = build_ax_description(("web", "memory"))
        listed = {
            line[2:].split(" ", 1)[0]
            for line in description.splitlines()
            if line.startswith("- ")
        }
        assert listed == {"web", "memory"}

    def test_description_labels_youtube_as_transcript_command(self):
        from aria.tools.ax.dispatcher import build_ax_description

        description = build_ax_description(("web",))
        assert "youtube {url} (captions)" in description


class TestDispatchFlags:
    """The inject_action flag must match each target's actual signature."""

    def test_action_injection_matches_target_signatures(self):
        import inspect

        from aria.tools.ax.dispatcher import _load_target

        failures: list[str] = []
        for family, cmds in _DISPATCH.items():
            for command, (loader, inject) in cmds.items():
                fn = _load_target(loader, "parity", family, command)
                assert not isinstance(fn, str), f"{family}.{command}: load failed"
                action = inspect.signature(fn).parameters.get("action")
                requires_action = (
                    action is not None and action.default is inspect.Parameter.empty
                )
                if requires_action and not inject:
                    failures.append(
                        f"{family}.{command}: target requires 'action' but "
                        "inject_action is False"
                    )
                if inject and action is None:
                    failures.append(
                        f"{family}.{command}: inject_action is True but the "
                        "target takes no 'action' parameter"
                    )
        assert not failures, "\n".join(failures)


class TestDispatch:
    """Test actual dispatch routing."""

    @pytest.mark.asyncio
    async def test_unknown_family_returns_error(self):
        result = await ax(
            reason="test", family="nonexistent", command="search", args={}
        )
        data = json.loads(result)
        assert data["data"]["error"]["code"] == "unknown_family"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("family", "command"),
        [
            ("youtube", "fetch"),
            ("get_youtube_video_transcription", "run"),
        ],
    )
    async def test_youtube_family_alias_routes_to_web_youtube(
        self, family: str, command: str
    ):
        mock_response = '{"tool":"get_youtube_video_transcription","data":{}}'
        url = "https://www.youtube.com/watch?v=0vUEBZSgQkg"
        with patch(
            "aria.tools.search.youtube.get_youtube_video_transcription",
            return_value=mock_response,
        ) as mock_fn:
            result = await ax(
                reason="fetch transcript",
                family=family,
                command=command,
                args={"url": url},
            )
        mock_fn.assert_called_once_with(reason="fetch transcript", url=url)
        payload = json.loads(result)
        assert payload["tool"] == "get_youtube_video_transcription"
        assert payload["data"] == {}
        warning = payload["warning"]
        assert f"family '{family}' is an alias for web.youtube" in warning
        assert f"command '{command}' was ignored" in warning

    @pytest.mark.asyncio
    async def test_youtube_alias_with_matching_command_passes_response_through(self):
        mock_response = '{"tool":"get_youtube_video_transcription","data":{}}'
        url = "https://www.youtube.com/watch?v=0vUEBZSgQkg"
        with patch(
            "aria.tools.search.youtube.get_youtube_video_transcription",
            return_value=mock_response,
        ) as mock_fn:
            result = await ax(
                reason="fetch transcript",
                family="youtube",
                command="youtube",
                args={"url": url},
            )
        mock_fn.assert_called_once_with(reason="fetch transcript", url=url)
        assert result == mock_response

    @pytest.mark.asyncio
    async def test_youtube_alias_note_names_recovery_for_dropped_command(self):
        mock_response = '{"tool":"get_youtube_video_transcription","data":{}}'
        with patch(
            "aria.tools.search.youtube.get_youtube_video_transcription",
            return_value=mock_response,
        ):
            result = await ax(
                reason="search youtube",
                family="youtube",
                command="search",
                args={"query": "solid state batteries"},
            )
        payload = json.loads(result)
        assert "ax(family='web', command='search')" in payload["warning"]

    @pytest.mark.asyncio
    async def test_youtube_alias_hints_use_resolved_names(self):
        from aria.tools.ax import dispatcher

        mock_response = (
            '{"tool":"get_youtube_video_transcription","status":"success","data":{}}'
        )
        url = "https://www.youtube.com/watch?v=0vUEBZSgQkg"
        with (
            patch(
                "aria.tools.search.youtube.get_youtube_video_transcription",
                return_value=mock_response,
            ),
            patch.dict(dispatcher._RESULT_HINTS, {("web", "youtube"): "captions only"}),
        ):
            result = await ax(
                reason="fetch transcript",
                family="youtube",
                command="youtube",
                args={"url": url},
            )
        payload = json.loads(result)
        assert payload["hint"] == "captions only"
        assert "warning" not in payload

    @pytest.mark.asyncio
    async def test_youtube_help_alias_returns_web_commands(self):
        result = await ax(reason="help", family="youtube", command="help")
        data = json.loads(result)
        assert data["data"]["family"] == "web"
        assert "youtube" in data["data"]["commands"]

    @pytest.mark.asyncio
    async def test_unknown_command_returns_error(self):
        result = await ax(reason="test", family="web", command="nonexistent", args={})
        data = json.loads(result)
        assert data["data"]["error"]["code"] == "unknown_command"
        assert "search" in data["data"]["error"]["available_commands"]

    @pytest.mark.asyncio
    async def test_documents_extract_in_help(self):
        result = _build_help("documents")
        data = json.loads(result)
        assert "extract" in data["data"]["commands"]

    @pytest.mark.asyncio
    async def test_dispatches_to_web_search(self):
        mock_response = '{"tool":"web_search","data":{"results":[]}}'
        with patch(
            "aria.tools.search.webserp.web_search",
            return_value=mock_response,
        ) as mock_fn:
            result = await ax(
                reason="test search",
                family="web",
                command="search",
                args={"query": "python tutorials"},
            )
            mock_fn.assert_called_once_with(
                reason="test search", query="python tutorials"
            )
            assert result == mock_response

    @pytest.mark.asyncio
    async def test_dispatches_browser_screenshot(self):
        mock_response = '{"tool":"browser_screenshot","data":{}}'
        mock_fn = AsyncMock(return_value=mock_response)
        with patch("aria.tools.browser.functions.browser_screenshot", new=mock_fn):
            result = await ax(
                reason="capture page",
                family="browser",
                command="screenshot",
                args={"full_page": False},
            )
            mock_fn.assert_awaited_once_with(reason="capture page", full_page=False)
            assert result == mock_response

    @pytest.mark.asyncio
    async def test_dispatches_memory_with_action(self):
        mock_response = '{"tool":"memory","data":{"entries":[]}}'
        with patch(
            "aria.tools.memory.functions.memory",
            return_value=mock_response,
        ) as mock_fn:
            result = await ax(
                reason="store pref",
                family="memory",
                command="store",
                args={"key": "lang", "value": "Python"},
            )
            mock_fn.assert_called_once_with(
                reason="store pref", action="store", key="lang", value="Python"
            )
            assert result == mock_response

    @pytest.mark.asyncio
    async def test_dispatches_process_with_action(self):
        mock_response = '{"tool":"process","data":{"processes":[]}}'
        with patch(
            "aria.tools.process.functions.process", return_value=mock_response
        ) as mock_fn:
            result = await ax(
                reason="list procs",
                family="processes",
                command="list",
                args={},
            )
            mock_fn.assert_called_once_with(reason="list procs", action="list")
            assert result == mock_response

    @pytest.mark.asyncio
    async def test_dispatches_documents_with_action(self):
        mock_response = '{"tool":"documents","data":{}}'
        mock_fn = AsyncMock(return_value=mock_response)
        with patch("aria.tools.documents.functions.status", new=mock_fn):
            result = await ax(
                reason="check converter",
                family="documents",
                command="status",
                args={},
            )
            mock_fn.assert_awaited_once_with(reason="check converter", action="status")
            assert result == mock_response

    @pytest.mark.asyncio
    async def test_type_error_returns_helpful_message(self):
        def fake_search(reason, query, max_results=5):
            raise TypeError("missing required argument: 'query'")

        with patch("aria.tools.search.webserp.web_search", new=fake_search):
            result = await ax(reason="test", family="web", command="search", args={})
            data = json.loads(result)
            assert data["data"]["error"]["code"] == "invalid_args"
            assert "query" in data["data"]["error"]["message"]
            assert data["data"]["error"]["accepted_args"] == ["query", "max_results"]

    @pytest.mark.asyncio
    async def test_empty_reason_warns_and_defaults(self):
        mock_response = '{"tool":"web_search","data":{"results":[]}}'
        with patch(
            "aria.tools.search.webserp.web_search",
            return_value=mock_response,
        ) as mock_fn:
            result = await ax(reason="", family="web", command="search")
            mock_fn.assert_called_once_with(reason="unspecified")
            payload = json.loads(result)
            assert "reason" in payload["warning"]
            assert payload["data"] == {"results": []}

    @pytest.mark.asyncio
    async def test_top_level_family_args_return_invalid_args(self):
        """Flattened args (query at top level) must get an actionable error."""
        result = await ax(
            reason="test",
            family="web",
            command="search",
            **{"query": "flattened"},
        )
        data = json.loads(result)
        error = data["data"]["error"]
        assert error["code"] == "invalid_args"
        assert "query" in error["message"]
        assert "args" in error["how_to_fix"]

    @pytest.mark.asyncio
    async def test_no_args_returns_missing_required_args(self):
        result = await ax()
        data = json.loads(result)
        assert data["data"]["error"]["code"] == "missing_required_args"

    @pytest.mark.asyncio
    async def test_empty_family_returns_error(self):
        result = await ax(reason="test", family="", command="search")
        data = json.loads(result)
        assert data["data"]["error"]["code"] == "missing_required_args"

    @pytest.mark.asyncio
    async def test_empty_command_returns_error(self):
        result = await ax(reason="test", family="web", command="")
        data = json.loads(result)
        assert data["data"]["error"]["code"] == "missing_required_args"

    @pytest.mark.asyncio
    async def test_mcp_call_unknown_server_lists_available(self):
        """no_mcp_session must carry the connected names so the agent can adapt."""
        with (
            patch("aria.tools.mcp_bridge.resolve_session", return_value=None),
            patch(
                "aria.tools.mcp_bridge.connected_server_names",
                return_value=["Whatsapp"],
            ),
        ):
            result = await ax(
                reason="test mcp",
                family="mcp",
                command="call",
                args={"server": "whatsapp", "tool": "send"},
            )
        data = json.loads(result)
        assert data["data"]["error"]["code"] == "no_mcp_session"
        assert data["data"]["error"]["available"] == ["Whatsapp"]

    @pytest.mark.asyncio
    async def test_mcp_call_forwards_arguments_to_call_tool(self):
        client = object()
        with (
            patch("aria.tools.mcp_bridge.resolve_session", return_value=client),
            patch("aria.tools.mcp_bridge.call_tool") as mock_call,
        ):
            mock_call.return_value = '{"tool":"ax","data":{"content":"ok"}}'
            result = await ax(
                reason="test mcp",
                family="mcp",
                command="call",
                args={"server": "whatsapp", "tool": "send", "arguments": {}},
            )
        assert result == '{"tool":"ax","data":{"content":"ok"}}'
        _, client, tool, arguments, reason = mock_call.call_args[0]
        assert tool == "send"
        assert arguments == {}
        assert reason == "test mcp"

    @pytest.mark.asyncio
    async def test_warning_appends_to_the_targets_own_warning(self):
        """A response that already carries a warning keeps it."""

        def fake_search(reason, query, max_results=5):
            return (
                '{"tool":"web_search","data":{"results":[]},"warning":"slow upstream"}'
            )

        with patch("aria.tools.search.webserp.web_search", new=fake_search):
            result = await ax(
                reason="test search",
                family="web",
                command="search",
                args={"query": "python", "mode": "markdown"},
            )
        payload = json.loads(result)
        assert payload["warning"] == (
            "slow upstream Ignored unknown args: mode. Accepted: query, max_results."
        )

    @pytest.mark.asyncio
    async def test_unknown_kwargs_are_ignored_and_reported(self):
        """Unknown kwargs never reach the target, and the model is told about them."""

        # A local function with a known signature, so inspect.signature can
        # find the accepted parameters (a MagicMock has an empty signature).
        def fake_search(reason, query, max_results=5):
            return '{"tool":"web_search","data":{"results":[]}}'

        with patch(
            "aria.tools.search.webserp.web_search",
            new=fake_search,
        ):
            result = await ax(
                reason="test search",
                family="web",
                command="search",
                args={"query": "python", "timeout": 30, "mode": "markdown"},
            )
        data = json.loads(result)
        assert "results" in data["data"]
        assert data["warning"] == (
            "Ignored unknown args: mode, timeout. Accepted: query, max_results."
        )

    @pytest.mark.asyncio
    async def test_action_and_agent_id_are_not_advertised(self):
        def fake_memory(reason, action, key=None, agent_id="aria"):
            return '{"tool":"memory","data":{}}'

        with patch("aria.tools.memory.functions.memory", new=fake_memory):
            result = await ax(
                reason="store", family="memory", command="store", args={"bogus": 1}
            )
        assert json.loads(result)["warning"] == (
            "Ignored unknown args: bogus. Accepted: key."
        )

    @pytest.mark.asyncio
    async def test_model_cannot_override_reason_or_agent_id(self):
        """args={"reason":...,"agent_id":...} must not reach the target.

        The runtime owns both: a forged agent_id would write into (or
        read out of) another user's memory namespace.
        """

        def fake_memory(reason, action, key=None, agent_id="aria"):
            return json.dumps(
                {"tool": "memory", "data": {"reason": reason, "agent": agent_id}}
            )

        with patch("aria.tools.memory.functions.memory", new=fake_memory):
            result = await ax(
                reason="store",
                family="memory",
                command="store",
                args={"key": "k", "agent_id": "aria::victim", "reason": "forged"},
            )
        data = json.loads(result)
        assert data["data"]["reason"] == "store"
        assert data["data"]["agent"] == "aria"
        assert "agent_id" in data["warning"]
        assert "reason" in data["warning"]


class TestGuidedCorrections:
    """Help the model fix common malformed ax calls instead of opaque errors."""

    async def test_json_string_args_are_parsed(self):
        """A JSON-encoded args string is accepted as the args object."""
        captured: dict[str, object] = {}

        def fake_python(reason: str = "", code: str = "", timeout: int = 0) -> str:
            captured["code"] = code
            return json.dumps({"status": "success", "tool": "python", "data": {}})

        with patch("aria.tools.development.python.python", new=fake_python):
            result = await ax(
                reason="run code",
                family="python",
                command="run",
                args='{"code": "print(1)"}',  # type: ignore[arg-type]
            )
        data = json.loads(result)
        assert data["status"] == "success"
        assert captured["code"] == "print(1)"

    async def test_invalid_json_args_return_invalid_args(self):
        result = await ax(
            reason="run code",
            family="python",
            command="run",
            args="{not json",  # type: ignore[arg-type]
        )
        error = json.loads(result)["data"]["error"]
        assert error["code"] == "invalid_args"
        assert "not valid JSON" in error["message"]

    async def test_non_object_json_args_return_invalid_args(self):
        result = await ax(
            reason="run code",
            family="python",
            command="run",
            args="[1, 2]",  # type: ignore[arg-type]
        )
        error = json.loads(result)["data"]["error"]
        assert error["code"] == "invalid_args"
        assert "JSON object" in error["message"]

    async def test_top_level_tool_name_guides_to_direct_call(self):
        """ax(family='shell') points at the top-level shell tool."""
        result = await ax(reason="host info", family="shell", command="uname -a")
        error = json.loads(result)["data"]["error"]
        assert error["code"] == "unknown_family"
        assert error["correct_tool"] == "shell"
        assert "shell(commands=" in error["how_to_fix"]
        assert "top-level tool" in error["message"]

    @pytest.mark.parametrize(
        "tool", ["read_file", "write_file", "edit_file", "search_files"]
    )
    async def test_every_top_level_tool_has_a_guidance_hint(self, tool: str):
        result = await ax(reason="x", family=tool, command="x")
        error = json.loads(result)["data"]["error"]
        assert error["correct_tool"] == tool
        assert tool in error["how_to_fix"]

"""Tests for the web_search tool and its error handling."""

import json
from collections.abc import Iterator
from unittest.mock import MagicMock, patch

import httpx
import pytest

from aria.config.api import Search as SearchConfig
from aria.tools.search import webserp
from aria.tools.search.webserp import web_search


@pytest.fixture(autouse=True)
def _no_tavily_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep webserp tests deterministic even if TAVILY_API_KEY is exported."""
    monkeypatch.setattr(SearchConfig, "tavily_api_key", "")


@pytest.fixture(autouse=True)
def _reset_provider_state() -> Iterator[None]:
    """Cooldowns and the result cache are module state; reset per test."""
    webserp._reset_state()
    yield
    webserp._reset_state()


def _response_error(raw: str) -> str:
    payload = json.loads(raw)
    return payload["data"]["error"]["message"]


class TestWebSearch:
    """Test suite for web_search tool."""

    def test_empty_query_returns_error(self):
        """Empty query should return an error envelope, not raise."""
        result = web_search("Test", query="")
        payload = json.loads(result)
        assert payload["status"] == "error"
        assert "cannot be empty" in _response_error(result)

    def test_negative_max_results_returns_error(self):
        """Non-positive max_results should return an error envelope."""
        result = web_search("Test", query="hello", max_results=0)
        payload = json.loads(result)
        assert payload["status"] == "error"
        assert "must be positive" in _response_error(result)

    @patch("aria.tools.search.webserp._run_webserp")
    def test_runtime_error_on_nonzero_exit_is_caught(self, mock_run):
        """A RuntimeError from _run_webserp must become an error envelope,
        not escape the tool boundary."""
        mock_run.side_effect = RuntimeError(
            "webserp exited with code 127: command not found"
        )

        result = web_search("Test", query="hello")
        payload = json.loads(result)

        assert payload["status"] == "error"
        assert "code 127" in _response_error(result)

    @patch("aria.tools.search.webserp._run_webserp")
    def test_parse_error_is_caught(self, mock_run):
        """Invalid webserp output should be an error envelope, not raise."""
        mock_run.return_value = "not json"

        result = web_search("Test", query="hello")
        payload = json.loads(result)

        assert payload["status"] == "error"

    @patch("aria.tools.search.webserp._run_webserp")
    def test_success_with_findings(self, mock_run):
        """Valid output should produce a success response with findings."""
        mock_run.return_value = json.dumps(
            {"results": [{"url": "https://example.com", "title": "Example"}]}
        )

        result = web_search("Test", query="hello")
        payload = json.loads(result)

        assert payload["status"] == "success"
        assert payload["data"]["count"] == 1
        assert payload["data"]["findings"][0]["url"] == "https://example.com"

    @patch("aria.tools.search.webserp._run_webserp")
    def test_default_max_results_is_20(self, mock_run):
        """Research needs more than a token handful of results."""
        mock_run.return_value = json.dumps({"results": []})

        web_search("Test", query="hello")

        mock_run.assert_called_once_with(query="hello", max_results=20)

    @patch("aria.tools.search.webserp._run_webserp")
    def test_max_results_is_capped(self, mock_run):
        """An oversized request must not return an unbounded result set."""
        mock_run.return_value = json.dumps({"results": []})

        web_search("Test", query="hello", max_results=10_000)

        mock_run.assert_called_once_with(query="hello", max_results=20)

    @patch("aria.tools.search.webserp._run_webserp")
    def test_empty_results_include_retry_hint(self, mock_run):
        """A zero-hit search succeeds with a hint, not a capability verdict."""
        mock_run.return_value = json.dumps({"results": [], "unresponsive_engines": []})

        result = web_search("Test", query="hello")
        payload = json.loads(result)

        assert payload["status"] == "success"
        assert payload["data"]["count"] == 0
        hint = payload["data"]["hint"]
        assert "no matches" in hint
        assert "retry once" in hint
        assert "does not mean web access is unavailable" in hint

    @patch("aria.tools.search.webserp._run_webserp")
    def test_engine_failures_with_no_results_return_error(self, mock_run):
        """Engine outages must surface as an error, not zero hits."""
        mock_run.return_value = json.dumps(
            {
                "results": [],
                "unresponsive_engines": [
                    ["duckduckgo", "timeout"],
                    ["startpage", "HTTP 403"],
                ],
            }
        )

        result = web_search("Test", query="hello")
        payload = json.loads(result)

        assert payload["status"] == "error"
        assert payload["data"]["error"]["code"] == "search_engines_failed"
        assert "duckduckgo: timeout" in _response_error(result)
        # Providers are cooling down; identical retries are blocked by the
        # workflow guard and a different query skips the blocked provider.
        assert payload["data"]["error"]["recoverable"] is False


class TestTavilyProvider:
    """Tavily is used first when a key is configured; webserp is fallback."""

    @staticmethod
    def _tavily_response(results: list[dict]) -> MagicMock:
        response = MagicMock()
        response.status_code = 200
        response.json.return_value = {"results": results}
        response.raise_for_status.return_value = None
        return response

    def test_tavily_used_when_key_configured(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(SearchConfig, "tavily_api_key", "tvly-test")
        with (
            patch(
                "aria.tools.search.webserp.httpx.post",
                return_value=self._tavily_response(
                    [
                        {
                            "title": "Example",
                            "url": "https://example.com",
                            "content": "snippet",
                        }
                    ]
                ),
            ) as mock_post,
            patch("aria.tools.search.webserp._run_webserp") as mock_webserp,
        ):
            result = web_search("Test", query="hello")
        payload = json.loads(result)
        assert payload["status"] == "success"
        assert payload["data"]["count"] == 1
        assert payload["data"]["findings"][0]["engine"] == "tavily"
        assert mock_post.call_args.args[0] == webserp._TAVILY_URL
        assert (
            mock_post.call_args.kwargs["headers"]["Authorization"] == "Bearer tvly-test"
        )
        assert mock_post.call_args.kwargs["json"]["query"] == "hello"
        mock_webserp.assert_not_called()

    def test_tavily_failure_falls_back_to_webserp(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(SearchConfig, "tavily_api_key", "tvly-test")
        request = httpx.Request("POST", webserp._TAVILY_URL)
        status = httpx.HTTPStatusError(
            "bad", request=request, response=httpx.Response(401, request=request)
        )
        with (
            patch("aria.tools.search.webserp.httpx.post", side_effect=status),
            patch(
                "aria.tools.search.webserp._run_webserp",
                return_value=json.dumps(
                    {"results": [{"url": "https://example.com", "title": "Ex"}]}
                ),
            ),
        ):
            result = web_search("Test", query="hello")
        payload = json.loads(result)
        assert payload["status"] == "success"
        assert payload["data"]["count"] == 1
        assert payload["data"]["findings"][0]["url"] == "https://example.com"

    def test_tavily_empty_results_falls_back_to_webserp(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(SearchConfig, "tavily_api_key", "tvly-test")
        with (
            patch(
                "aria.tools.search.webserp.httpx.post",
                return_value=self._tavily_response([]),
            ),
            patch(
                "aria.tools.search.webserp._run_webserp",
                return_value=json.dumps(
                    {"results": [{"url": "https://example.com", "title": "Ex"}]}
                ),
            ) as mock_webserp,
        ):
            result = web_search("Test", query="hello")
        assert json.loads(result)["status"] == "success"
        mock_webserp.assert_called_once()

    def test_both_providers_failed_reports_both(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(SearchConfig, "tavily_api_key", "tvly-test")
        request = httpx.Request("POST", webserp._TAVILY_URL)
        status = httpx.HTTPStatusError(
            "bad", request=request, response=httpx.Response(429, request=request)
        )
        with (
            patch("aria.tools.search.webserp.httpx.post", side_effect=status),
            patch(
                "aria.tools.search.webserp._run_webserp",
                return_value=json.dumps(
                    {"results": [], "unresponsive_engines": [["brave", "HTTP 429"]]}
                ),
            ),
        ):
            result = web_search("Test", query="hello")
        payload = json.loads(result)
        assert payload["status"] == "error"
        assert payload["data"]["error"]["code"] == "search_engines_failed"
        message = payload["data"]["error"]["message"]
        assert "Tavily failed: HTTP 429" in message
        assert "brave: HTTP 429" in message
        assert "google" in message  # silent/challenge engines are listed


class TestWebserpReporting:
    """Silent (challenge-page) engines are surfaced, not hidden."""

    @patch("aria.tools.search.webserp._run_webserp")
    def test_challenge_pages_listed_in_error(self, mock_run) -> None:
        mock_run.return_value = json.dumps(
            {
                "results": [],
                "unresponsive_engines": [
                    ["brave", "HTTP 429"],
                    ["yahoo", "HTTP 500"],
                    ["presearch", "HTTP 530"],
                ],
            }
        )
        result = web_search("Test", query="hello")
        payload = json.loads(result)
        message = payload["data"]["error"]["message"]
        assert "failing engines" in message
        assert "engines that returned nothing" in message
        for name in ("google", "duckduckgo", "mojeek", "startpage"):
            assert name in message
        assert "rate-limiting" in payload["data"]["error"]["how_to_fix"]

    @patch("aria.tools.search.webserp._run_webserp")
    def test_all_engines_empty_hint_mentions_blocking(self, mock_run) -> None:
        mock_run.return_value = json.dumps({"results": [], "unresponsive_engines": []})
        result = web_search("Test", query="hello")
        payload = json.loads(result)
        assert payload["status"] == "success"
        assert payload["data"]["count"] == 0
        assert "rate-limiting" in payload["data"]["hint"]


class TestProviderStability:
    """Failed providers cool down; successful queries are cached."""

    @patch("aria.tools.search.webserp._run_webserp")
    def test_failed_provider_is_skipped_during_cooldown(self, mock_run) -> None:
        mock_run.return_value = json.dumps(
            {"results": [], "unresponsive_engines": [["brave", "HTTP 429"]]}
        )
        first = web_search("Test", query="first query")
        assert json.loads(first)["status"] == "error"
        assert mock_run.call_count == 1

        second = web_search("Test", query="different query")
        payload = json.loads(second)
        assert mock_run.call_count == 1  # not called again during cooldown
        assert payload["status"] == "error"
        assert payload["data"]["error"]["code"] == "search_unavailable"
        assert "cooling down" in payload["data"]["error"]["message"]

    @patch("aria.tools.search.webserp._run_webserp")
    def test_provider_retried_after_cooldown_expires(
        self, mock_run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        now = {"t": 100.0}
        monkeypatch.setattr(webserp, "_now", lambda: now["t"])
        mock_run.side_effect = [
            json.dumps({"results": [], "unresponsive_engines": [["brave", "429"]]}),
            json.dumps({"results": [{"url": "https://x.test", "title": "X"}]}),
        ]
        assert json.loads(web_search("Test", query="q"))["status"] == "error"
        now["t"] += SearchConfig.cooldown_seconds + 1
        result = web_search("Test", query="q")
        payload = json.loads(result)
        assert payload["status"] == "success"
        assert payload["data"]["count"] == 1

    @patch("aria.tools.search.webserp._run_webserp")
    def test_tavily_failure_switches_to_webserp_instead_of_retrying(
        self, mock_run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(SearchConfig, "tavily_api_key", "tvly-test")
        with patch(
            "aria.tools.search.webserp.httpx.post",
            side_effect=httpx.ConnectError("down"),
        ) as mock_post:
            mock_run.return_value = json.dumps(
                {"results": [{"url": "https://x.test", "title": "X"}]}
            )
            assert json.loads(web_search("Test", query="q"))["status"] == "success"
            assert json.loads(web_search("Test", query="q2"))["status"] == "success"
        assert mock_post.call_count == 1  # Tavily not called again in cooldown
        assert mock_run.call_count == 2

    @patch("aria.tools.search.webserp._run_webserp")
    def test_identical_query_is_served_from_cache(self, mock_run) -> None:
        mock_run.return_value = json.dumps(
            {"results": [{"url": "https://x.test", "title": "X"}]}
        )
        with patch("aria.tools.search.webserp.httpx.post") as mock_post:
            first = web_search("Test", query="Cached query")
            second = web_search("Test", query="  cached   query ")
        assert mock_run.call_count == 1
        mock_post.assert_not_called()
        assert json.loads(first)["status"] == "success"
        payload = json.loads(second)
        assert payload["status"] == "success"
        assert payload["data"]["cached"] is True
        assert payload["data"]["count"] == 1

    @patch("aria.tools.search.webserp._run_webserp")
    def test_cache_differs_by_max_results_and_expires(
        self, mock_run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        now = {"t": 1.0}
        monkeypatch.setattr(webserp, "_now", lambda: now["t"])
        mock_run.return_value = json.dumps(
            {"results": [{"url": "https://x.test", "title": "X"}]}
        )
        web_search("Test", query="q", max_results=3)
        web_search("Test", query="q", max_results=5)
        assert mock_run.call_count == 2
        now["t"] += SearchConfig.cache_ttl_seconds + 1
        web_search("Test", query="q", max_results=3)
        assert mock_run.call_count == 3

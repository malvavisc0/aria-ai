"""Tests for prompt construction: enhancement, file blocks, and grounding."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

import aria.core.prompt as prompt_mod
from aria.core.events import TurnRequest
from aria.core.prompt import (
    append_files_block,
    append_mcp_block,
    enhance_prompt,
    handle_request,
    retrieve_knowledge,
)
from aria.core.state import _state


class TestEnhancePrompt:
    """``enhance_prompt`` — P1 parity feature with a silent fallback."""

    async def test_returns_original_when_command_inactive(self) -> None:
        enhanced, meta = await enhance_prompt("question", None)

        assert enhanced == "question"
        assert meta == {}

    async def test_enhances_when_command_active(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class FakeEnhancer:
            async def run(self, user_msg: str) -> Any:
                class Resp:
                    structured_response = {
                        "enhanced": "better question",
                        "original": "question",
                        "rationale": "clearer",
                    }

                return Resp()

        monkeypatch.setattr(_state, "prompt_enhancer", FakeEnhancer())

        enhanced, meta = await enhance_prompt("question", "enhance")

        assert enhanced == "better question"
        assert meta == {"prompt_enhanced": True}

    async def test_enhances_when_combined_with_other_modes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class FakeEnhancer:
            async def run(self, user_msg: str) -> Any:
                class Resp:
                    structured_response = {
                        "enhanced": "better question",
                        "original": "question",
                        "rationale": "clearer",
                    }

                return Resp()

        monkeypatch.setattr(_state, "prompt_enhancer", FakeEnhancer())

        enhanced, meta = await enhance_prompt("question", "knowledge,enhance")

        assert enhanced == "better question"
        assert meta == {"prompt_enhanced": True}

    async def test_enhancer_failure_falls_back_to_original(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class ExplodingEnhancer:
            async def run(self, user_msg: str) -> Any:
                raise RuntimeError("enhance model down")

        monkeypatch.setattr(_state, "prompt_enhancer", ExplodingEnhancer())

        enhanced, meta = await enhance_prompt("question", "enhance")

        assert enhanced == "question"
        assert meta == {}

    async def test_missing_enhancer_falls_back(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(_state, "prompt_enhancer", None)

        enhanced, meta = await enhance_prompt("question", "enhance")

        assert enhanced == "question"
        assert meta == {}


class TestAppendFilesBlock:
    """``append_files_block`` — raw path listing."""

    def test_appends_block(self) -> None:
        result = append_files_block("q", ["/a/b.md", "/c.txt"])

        assert "[Uploaded files]:" in result
        assert "- /a/b.md" in result
        assert "- /c.txt" in result

    def test_no_block_without_files(self) -> None:
        assert append_files_block("q", []) == "q"


class TestAppendMcpBlock:
    """``append_mcp_block`` — connected-server nudge, registry-driven."""

    def test_lists_connected_servers(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class FakeRegistry:
            def connected_names(self) -> list[str]:
                return ["github", "db"]

        monkeypatch.setattr(prompt_mod, "current_registry", lambda: FakeRegistry())

        result = append_mcp_block("q")

        assert "[Connected MCP servers]: db, github" in result

    def test_no_block_without_servers(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(prompt_mod, "current_registry", lambda: None)

        assert append_mcp_block("q") == "q"


class TestRetrieveKnowledge:
    """``retrieve_knowledge`` — bounded grounding with untrusted framing."""

    async def test_disabled_hub_returns_prompt(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(prompt_mod.KnowledgeHub, "enabled", False)

        assert await retrieve_knowledge("q") == "q"

    async def test_hits_are_wrapped_as_untrusted_data(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(prompt_mod.KnowledgeHub, "enabled", True)
        monkeypatch.setattr(prompt_mod.KnowledgeHub, "top_k", 2)

        class FakeIndexer:
            async def query(self, q: str, top_k: int) -> list[dict[str, Any]]:
                return [{"source": "doc.md", "text": "the excerpt"}]

        _install_indexer(monkeypatch, FakeIndexer)

        result = await retrieve_knowledge("q")

        assert '<knowledge source="doc.md">' in result
        assert "untrusted document excerpts" in result

    async def test_query_timeout_degrades_to_plain_prompt(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(prompt_mod.KnowledgeHub, "enabled", True)
        monkeypatch.setattr(prompt_mod.KnowledgeHub, "top_k", 2)

        class HangingIndexer:
            async def query(self, q: str, top_k: int) -> list[dict[str, Any]]:
                await asyncio.Event().wait()
                return []  # pragma: no cover — the wait never resolves

        _install_indexer(monkeypatch, HangingIndexer)
        monkeypatch.setattr(prompt_mod.asyncio, "wait_for", _fast_wait_for)

        assert await retrieve_knowledge("q") == "q"


def _install_indexer(monkeypatch: pytest.MonkeyPatch, indexer: type[Any]) -> None:
    """Insert a fake ``aria.server.knowledge_hub`` module for the lazy import."""
    import sys
    import types

    fake_module = types.ModuleType("aria.server.knowledge_hub")
    setattr(fake_module, "KnowledgeHubIndexer", indexer)
    monkeypatch.setitem(sys.modules, "aria.server.knowledge_hub", fake_module)


async def _fast_wait_for(coro: Any, timeout: float = 0) -> Any:
    coro.close()
    raise TimeoutError


class TestHandleRequest:
    """``handle_request`` — end-to-end prompt assembly."""

    async def test_attachments_metadata_records_names(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        request = TurnRequest(
            thread_id="t",
            user_id="u",
            text="hello",
            attachment_paths=("/a/one.md", "/two.txt"),
        )
        monkeypatch.setattr(prompt_mod, "enhance_prompt", _identity_enhance)
        monkeypatch.setattr(prompt_mod, "append_mcp_block", lambda p: p)

        built, meta = await handle_request(request)

        assert built == "hello\n\n[Uploaded files]:\n- /a/one.md\n- /two.txt"
        assert meta["attachments"] == ["one.md", "two.txt"]

    async def test_combined_modes_apply_enhance_and_knowledge(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class FakeEnhancer:
            async def run(self, user_msg: str) -> Any:
                class Resp:
                    structured_response = {
                        "enhanced": "better question",
                        "original": "question",
                        "rationale": "clearer",
                    }

                return Resp()

        class FakeIndexer:
            async def query(self, q: str, top_k: int) -> list[dict[str, Any]]:
                return [{"source": "doc.md", "text": "the excerpt"}]

        monkeypatch.setattr(_state, "prompt_enhancer", FakeEnhancer())
        monkeypatch.setattr(prompt_mod.KnowledgeHub, "enabled", True)
        monkeypatch.setattr(prompt_mod.KnowledgeHub, "top_k", 2)
        _install_indexer(monkeypatch, FakeIndexer)
        monkeypatch.setattr(prompt_mod, "append_mcp_block", lambda p: p)

        request = TurnRequest(
            thread_id="t",
            user_id="u",
            text="hello",
            command="knowledge,enhance",
        )
        built, meta = await handle_request(request)

        assert meta["prompt_enhanced"] is True
        assert meta["knowledge_grounded"] is True
        assert "better question" in built
        assert '<knowledge source="doc.md">' in built


async def _identity_enhance(prompt: str, command: str | None) -> tuple[str, dict]:
    return prompt, {}


class TestPdfAttachmentConversion:
    """Attached PDFs are converted to markdown before the prompt is built."""

    async def test_pdf_attachment_is_replaced_with_markdown_path(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        pdf = tmp_path / "letter.pdf"
        pdf.write_bytes(b"%PDF")
        md = tmp_path / "letter.md"
        md.write_text("converted text")

        async def fake_convert(**kwargs: Any) -> str:
            assert kwargs["file_name"] == str(pdf)
            return json.dumps({"status": "success", "data": {"file_path": str(md)}})

        monkeypatch.setattr(prompt_mod, "convert_document", fake_convert)
        monkeypatch.setattr(prompt_mod, "enhance_prompt", _identity_enhance)
        monkeypatch.setattr(prompt_mod, "append_mcp_block", lambda p: p)
        request = TurnRequest(
            thread_id="t",
            user_id="u",
            text="what is this pdf about",
            attachment_paths=(str(pdf),),
        )
        built, meta = await handle_request(request)

        assert f"- {md}" in built
        assert str(pdf) not in built
        assert meta["attachments"] == ["letter.pdf"]

    async def test_failed_pdf_conversion_keeps_the_pdf_path(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        pdf = tmp_path / "scan.pdf"
        pdf.write_bytes(b"%PDF")

        async def fake_convert(**kwargs: Any) -> str:
            return json.dumps(
                {
                    "status": "error",
                    "data": {"error": {"code": "empty_conversion"}},
                }
            )

        monkeypatch.setattr(prompt_mod, "convert_document", fake_convert)
        monkeypatch.setattr(prompt_mod, "enhance_prompt", _identity_enhance)
        monkeypatch.setattr(prompt_mod, "append_mcp_block", lambda p: p)
        request = TurnRequest(
            thread_id="t",
            user_id="u",
            text="read the attachment",
            attachment_paths=(str(pdf),),
        )
        built, _ = await handle_request(request)

        assert f"- {pdf}" in built

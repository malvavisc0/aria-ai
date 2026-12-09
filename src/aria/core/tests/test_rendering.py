"""Path/URL extraction and artifact tests (ported from the retired web suite)."""

from __future__ import annotations

from pathlib import Path

import pytest

from aria.core.render import (
    CitationRef,
    create_artifacts,
    extract_renderable_items,
    local_artifact,
    sources_footer,
    strip_model_sources,
)


class TestExtractRenderableItems:
    def test_extracts_backtick_path(self, tmp_path: Path) -> None:
        f = tmp_path / "report.md"
        f.write_text("# Report")
        text = f"I saved it to `{f}` for you"
        paths, refs = extract_renderable_items(text)
        assert paths == [str(f)]
        assert refs == []

    def test_extracts_standalone_path_on_own_line(self, tmp_path: Path) -> None:
        f = tmp_path / "report.md"
        f.write_text("# Report")
        text = f"Here's the summary.\n{f}"
        paths, refs = extract_renderable_items(text)
        assert paths == [str(f)]

    def test_extracts_multiple_backtick_paths(self, tmp_path: Path) -> None:
        a = tmp_path / "a.md"
        b = tmp_path / "b.md"
        a.write_text("a")
        b.write_text("b")
        text = f"`{a}` and `{b}`"
        paths, _ = extract_renderable_items(text)
        assert paths == [str(a), str(b)]

    def test_extracts_path_from_markdown_link(self, tmp_path: Path) -> None:
        f = tmp_path / "report.md"
        f.write_text("# Report")
        text = f"[the report]({f})"
        paths, refs = extract_renderable_items(text)
        assert paths == [str(f)]
        assert refs == []

    def test_extracts_backtick_url(self) -> None:
        text = "See `https://example.com/page`"
        _, refs = extract_renderable_items(text)
        assert [r.url for r in refs] == ["https://example.com/page"]

    def test_extracts_standalone_url(self) -> None:
        text = "More here:\nhttps://example.com/page"
        _, refs = extract_renderable_items(text)
        assert [r.url for r in refs] == ["https://example.com/page"]

    def test_markdown_link_keeps_link_text_as_name(self) -> None:
        text = "[the guide](https://example.com/guide)"
        _, refs = extract_renderable_items(text)
        assert refs == [CitationRef("the guide", "https://example.com/guide")]

    def test_markdown_link_with_url_text_has_no_name(self) -> None:
        text = "[https://example.com/x](https://example.com/x)"
        _, refs = extract_renderable_items(text)
        assert refs == [CitationRef(None, "https://example.com/x")]

    def test_ignores_bare_path_in_prose(self, tmp_path: Path) -> None:
        f = tmp_path / "report.md"
        f.write_text("# Report")
        text = f"Look at {f} today"
        paths, _ = extract_renderable_items(text)
        assert paths == []

    def test_extracts_bare_url_in_prose(self) -> None:
        text = "Check https://example.com/page for details."
        _, refs = extract_renderable_items(text)
        assert [r.url for r in refs] == ["https://example.com/page"]

    def test_extracts_bold_wrapped_bare_url(self) -> None:
        text = "See **https://example.com/page**"
        _, refs = extract_renderable_items(text)
        assert [r.url for r in refs] == ["https://example.com/page"]

    def test_bare_url_balanced_parens_preserved(self) -> None:
        text = "See https://en.wikipedia.org/wiki/Foo_(bar) here"
        _, refs = extract_renderable_items(text)
        assert [r.url for r in refs] == ["https://en.wikipedia.org/wiki/Foo_(bar)"]

    def test_bare_url_unbalanced_trailing_paren_trimmed(self) -> None:
        text = "See (https://example.com/page) here"
        _, refs = extract_renderable_items(text)
        assert [r.url for r in refs] == ["https://example.com/page"]

    def test_bare_url_trailing_wildcard_preserved(self) -> None:
        text = "Match https://example.com/* now"
        _, refs = extract_renderable_items(text)
        assert [r.url for r in refs] == ["https://example.com/*"]

    def test_bare_url_sentence_punctuation_trimmed(self) -> None:
        text = "See https://example.com/page."
        _, refs = extract_renderable_items(text)
        assert [r.url for r in refs] == ["https://example.com/page"]

    def test_urls_in_fenced_code_are_not_cited(self) -> None:
        text = "```\ncurl https://example.com/page\n```"
        _, refs = extract_renderable_items(text)
        assert refs == []

    def test_backtick_wrapped_url_is_cited(self) -> None:
        text = "Run `https://example.com/page`"
        _, refs = extract_renderable_items(text)
        assert [r.url for r in refs] == ["https://example.com/page"]

    def test_markdown_name_wins_over_bare_duplicate(self) -> None:
        text = "[first](https://example.com/) and https://example.com/"
        _, refs = extract_renderable_items(text)
        assert refs == [CitationRef("first", "https://example.com/")]

    def test_skips_nonexistent_paths(self) -> None:
        text = "`/definitely/not/a/real/file.md`"
        paths, refs = extract_renderable_items(text)
        assert paths == []
        assert refs == []

    def test_deduplicates(self, tmp_path: Path) -> None:
        f = tmp_path / "report.md"
        f.write_text("x")
        text = f"`{f}` and again `{f}`"
        paths, refs = extract_renderable_items(text)
        assert paths == [str(f)]

    def test_deduplicates_urls_keeping_first_name(self) -> None:
        text = "[first](https://example.com/) and [second](https://example.com/)"
        _, refs = extract_renderable_items(text)
        assert refs == [CitationRef("first", "https://example.com/")]


class TestLocalArtifact:
    def test_text_file_kind(self, tmp_path: Path) -> None:
        f = tmp_path / "report.md"
        f.write_text("# Report")
        artifact = local_artifact(str(f))
        assert artifact.kind == "text"
        assert artifact.name == "report.md"
        assert artifact.path == str(f)
        assert artifact.size == len("# Report")

    def test_image_kind(self, tmp_path: Path) -> None:
        f = tmp_path / "photo.png"
        f.write_bytes(b"\x89PNG")
        assert local_artifact(str(f)).kind == "image"

    def test_pdf_kind(self, tmp_path: Path) -> None:
        f = tmp_path / "doc.pdf"
        f.write_bytes(b"%PDF")
        assert local_artifact(str(f)).kind == "pdf"

    def test_unknown_ext_is_file(self, tmp_path: Path) -> None:
        f = tmp_path / "data.bin"
        f.write_bytes(b"\x00")
        assert local_artifact(str(f)).kind == "file"


class TestCreateArtifacts:
    async def test_local_paths_become_artifacts(self, tmp_path: Path) -> None:
        f = tmp_path / "report.md"
        f.write_text("# Report")
        artifacts, names = await create_artifacts([str(f)], [])
        assert len(artifacts) == 1
        assert artifacts[0].name == "report.md"
        assert names == []

    async def test_citation_ref_uses_link_text_as_name(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from aria.core.citations import CitationContent

        fetched: list[list[tuple[str, str]]] = []

        async def fake_fetch(refs: list[tuple[str, str]]) -> list[CitationContent]:
            fetched.append(list(refs))
            return [
                CitationContent(
                    name=name,
                    url=url,
                    content_type="text/markdown",
                    text="body",
                )
                for name, url in refs
            ]

        monkeypatch.setattr("aria.core.render.fetch_citations", fake_fetch)
        monkeypatch.setattr("aria.core.render.Workspace.path", tmp_path)
        artifacts, names = await create_artifacts(
            [], [CitationRef("the guide", "https://example.com/guide")]
        )

        assert fetched == [[("the guide", "https://example.com/guide")]]
        assert names == ["the guide"]
        assert artifacts[0].kind == "citation"
        assert artifacts[0].name == "the guide"
        assert artifacts[0].path is not None
        assert Path(artifacts[0].path).read_text(encoding="utf-8") == "body"

    async def test_citation_keeps_inline_url_after_redirect(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from aria.core.citations import CitationContent

        async def fake_fetch(refs: list[tuple[str, str]]) -> list[CitationContent]:
            return [
                CitationContent(
                    name="guide",
                    url="https://docs.example.com/actual-guide",
                    source_url=source,
                    content_type="text/markdown",
                    text="body",
                )
                for _, source in refs
            ]

        monkeypatch.setattr("aria.core.render.fetch_citations", fake_fetch)
        monkeypatch.setattr("aria.core.render.Workspace.path", tmp_path)
        artifacts, names = await create_artifacts(
            [], [CitationRef("the guide", "https://example.com/guide")]
        )
        assert names == ["guide"]
        assert artifacts[0].kind == "citation"
        assert artifacts[0].url == "https://example.com/guide"


class TestSourcesFooter:
    def test_footer_lists_names(self) -> None:
        assert sources_footer(["A", "B"]) == "\n\n**Sources:** " + " · ".join(
            ["A", "B"]
        )

    def test_footer_empty_without_names(self) -> None:
        assert sources_footer([]) == ""


class TestStripModelSources:
    """The model imitates the pipeline's ``**Sources:**`` footer it sees in
    history; the trailer must be stripped before appending the real one."""

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("Answer.\n\n**Sources:** ocenaudio", "Answer."),
            ("Answer.\n\n**Sources:** a · b · c", "Answer."),
            ("Answer.\n\n**Source:** one", "Answer."),
            ("Answer.\n**Sources:** x", "Answer."),
            ("Answer.\n\n\n**SOURCES:** y\n", "Answer."),
            ("Answer text.", "Answer text."),
            (
                "Answer with **Sources:** inline mention.",
                "Answer with **Sources:** inline mention.",
            ),
        ],
    )
    def test_strip(self, text: str, expected: str) -> None:
        assert strip_model_sources(text) == expected

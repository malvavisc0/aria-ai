"""Tests for the deterministic research pipeline."""

from __future__ import annotations

import json

import pytest

from aria.tools.research import pipeline
from aria.tools.research.pipeline import (
    Claim,
    ResearchResult,
    citation_audit,
    quote_supported,
    run_research,
    subquestion_coverage,
    verify_report,
)
from aria.tools.research.sources import Source


class TestQuoteSupport:
    def test_exact_match(self):
        assert quote_supported("The sky is blue", "Well. The sky is blue today.")

    def test_punctuation_drift(self):
        source = "The quick brown fox jumps over the lazy dog near the river."
        quote = "the QUICK brown fox jumps over the lazy dog near the river"
        assert quote_supported(quote, source)

    def test_substituted_word_rejected(self):
        source = "The trial found the drug cut deaths in adults."
        quote = "The trial found the drug cut deaths in mice."
        assert not quote_supported(quote, source)

    def test_unrelated_quote(self):
        assert not quote_supported(
            "Quantum computers factor integers", "The sky is blue."
        )

    def test_too_short(self):
        assert not quote_supported("blue", "The sky is blue.")


class TestJsonExtraction:
    def test_fenced_json(self):
        raw = 'Here you go:\n```json\n{"subquestions": ["a", "b"]}\n```\n'
        from aria.llm.utility import json_object

        assert json_object(raw) == {"subquestions": ["a", "b"]}

    def test_invalid_json(self):
        from aria.llm.utility import json_object

        assert json_object("not json") == {}

    def test_surrounding_prose(self):
        from aria.llm.utility import json_object

        assert json_object('Sure! {"claims": []} done') == {"claims": []}


class TestCitationVerification:
    def test_invalid_citations_removed(self):
        sources = [
            Source(url="https://a.test", title="A"),
            Source(url="https://b.test", title="B"),
        ]
        report, invalid = verify_report("Claim [1] and [9] and [2].", sources)
        assert invalid == [9]
        assert "Claim [1] and  and [2]." in report


@pytest.mark.asyncio
async def test_run_research_writes_verified_artifacts(monkeypatch, tmp_path):
    async def fake_plan(question, deadline=None):
        return ["what is true?", "what is contested?"]

    async def fake_gather(question, subquestions, *, max_sources, **kwargs):
        return [
            Source(
                url="https://example.test/a",
                title="Source A",
                text="The sky is blue. Water is wet.",
                source_type="web",
                fetch_ok=True,
            ),
            Source(
                url="https://example.test/b",
                title="Source B",
                text="Water is wet in most conditions.",
                source_type="arxiv",
                fetch_ok=True,
            ),
        ]

    async def fake_extract(question, source, deadline=None):
        quote = "The sky is blue" if "sky" in source.text else "Water is wet"
        return [
            Claim(
                text=quote,
                quote=quote,
                source_index=0,
                source_url=source.url,
                verified=quote_supported(quote, source.text),
            )
        ]

    async def fake_report(question, subquestions, sources, claims, deadline=None):
        return "## Bottom line\nBlue [1]. Bogus [9].\n\n## Findings\nWet [2]."

    monkeypatch.setattr(pipeline, "plan", fake_plan)
    monkeypatch.setattr(pipeline, "gather", fake_gather)
    monkeypatch.setattr(pipeline, "extract_claims", fake_extract)
    monkeypatch.setattr(pipeline, "write_report", fake_report)
    monkeypatch.setattr(pipeline.Workspace, "path", tmp_path)

    result = await run_research("Why is the sky blue?", max_sources=4)

    assert isinstance(result, ResearchResult)
    assert result.report_path.exists()
    assert result.evidence_path.exists()
    assert result.invalid_citations == [9]
    assert len(result.sources) == 2
    assert len(result.claims) == 2
    assert "citation_audit" in result.as_dict()
    assert len(result.coverage) == 2
    text = result.report_path.read_text(encoding="utf-8")
    assert "[1]" in text
    assert "[9]" not in text
    assert "## Sources" in text
    assert "Method and verification" in text
    evidence = json.loads(result.evidence_path.read_text(encoding="utf-8"))
    assert evidence["question"] == "Why is the sky blue?"
    assert len(evidence["sources"]) == 2


@pytest.mark.asyncio
async def test_run_research_rejects_empty_question():
    with pytest.raises(ValueError):
        await run_research("   ")


def test_citation_audit_flags_unbacked_sentences():
    sources = [
        Source(url="https://a.test", title="Cardiology trial"),
        Source(url="https://b.test", title="Physics review"),
    ]
    claims = [
        Claim(
            text="GLP-1 receptor agonists reduced cardiovascular events in adults",
            quote="GLP-1 receptor agonists reduced cardiovascular events in adults.",
            source_index=1,
            verified=True,
        ),
        Claim(
            text="Quantum error correction uses surface codes",
            quote="Quantum error correction uses surface codes.",
            source_index=2,
            verified=True,
        ),
    ]
    report = (
        "GLP-1 receptor agonists reduced cardiovascular events in adults [1]. "
        "The stock market rose sharply on Tuesday [2]."
    )
    audit = citation_audit(report, claims, sources)
    assert audit["cited_sentences"] == 2
    assert audit["supported"] == 1
    assert audit["unsupported"] == 1
    assert audit["unsupported_sentences"][0]["citations"] == [2]


def test_subquestion_coverage_reports_gaps():
    claims = [
        Claim(
            text="GLP-1 receptor agonists reduced cardiovascular events in adults",
            quote="GLP-1 receptor agonists reduced cardiovascular events in adults.",
            source_index=1,
            verified=True,
        )
    ]
    coverage = subquestion_coverage(
        ["GLP-1 cardiovascular outcomes", "marine biology of coral reefs"], claims
    )
    assert coverage[0]["covered"] is True
    assert coverage[1]["covered"] is False


@pytest.mark.asyncio
async def test_no_verified_evidence_skips_llm_report(monkeypatch, tmp_path):
    async def fake_plan(question, deadline=None):
        return [question]

    async def fake_gather(question, subquestions, *, max_sources, **kwargs):
        return [
            Source(
                url="https://example.test/empty",
                title="Empty paper",
                source_type="pubmed",
                abstract="",
                fetch_ok=False,
            )
        ]

    async def no_claims(question, source, deadline=None):
        return []

    async def explode(*_args, **_kwargs):
        raise AssertionError("report writer must not run without verified evidence")

    monkeypatch.setattr(pipeline, "plan", fake_plan)
    monkeypatch.setattr(pipeline, "gather", fake_gather)
    monkeypatch.setattr(pipeline, "extract_claims", no_claims)
    monkeypatch.setattr(pipeline, "write_report", explode)
    monkeypatch.setattr(pipeline.Workspace, "path", tmp_path)

    result = await run_research("unanswerable question", max_sources=3)
    text = result.report_path.read_text(encoding="utf-8")
    assert "enough readable, verified evidence" in text
    assert result.claims == []
    assert result.citation_audit["cited_sentences"] == 0


def test_dedupe_drops_empty_academic_sources():
    from aria.tools.research.sources import _rank_and_dedupe

    sources = [
        Source(
            url="https://pubmed.test/empty",
            title="Empty PubMed",
            source_type="pubmed",
            abstract="",
        ),
        Source(
            url="https://example.test/page",
            title="Web page",
            text="Useful readable web content.",
            source_type="web",
        ),
    ]
    selected = _rank_and_dedupe(sources, 2)
    assert [source.source_type for source in selected] == ["web"]

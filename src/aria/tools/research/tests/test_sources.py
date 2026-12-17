"""Tests for research source canonicalisation and SSRF pinning."""

from __future__ import annotations

import socket

import pytest

from aria.tools.research.sources import (
    _canonical_url,
    _host_header,
    _pinned_url,
    _resolve_public_ip,
    select_relevant_text,
)


def test_canonical_url_keeps_identity_query():
    url = "https://www.youtube.com/watch?v=abc123&t=42&utm_source=x&fbclid=y"
    canonical = _canonical_url(url)
    assert "v=abc123" in canonical
    assert "t=42" in canonical
    assert "utm_source" not in canonical
    assert "fbclid" not in canonical


def test_canonical_url_normalises_scheme_host_and_slash():
    assert _canonical_url("HTTPS://Example.COM/Path/") == "https://example.com/Path"


def test_pinned_url_replaces_host_and_keeps_query():
    assert (
        _pinned_url("https://example.com/a?b=1", "93.184.216.34")
        == "https://93.184.216.34/a?b=1"
    )


def test_pinned_url_keeps_non_default_port():
    assert (
        _pinned_url("http://example.com:8080/a", "93.184.216.34")
        == "http://93.184.216.34:8080/a"
    )


def test_pinned_url_brackets_ipv6():
    assert (
        _pinned_url("https://example.com/a", "2606:2800:220:1:248:1893:25c8:1946")
        == "https://[2606:2800:220:1:248:1893:25c8:1946]/a"
    )


def test_host_header_includes_non_default_port():
    assert _host_header("https://example.com/a") == "example.com"
    assert _host_header("https://example.com:8443/a") == "example.com:8443"


@pytest.mark.asyncio
async def test_resolve_public_ip_rejects_private(monkeypatch):
    infos = [(None, None, None, None, ("127.0.0.1", 0))]
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: infos)
    assert await _resolve_public_ip("example.test", 443) is None


@pytest.mark.asyncio
async def test_resolve_public_ip_returns_global(monkeypatch):
    infos = [(None, None, None, None, ("93.184.216.34", 0))]
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: infos)
    assert await _resolve_public_ip("example.test", 443) == "93.184.216.34"


def test_select_relevant_text_prefers_question_paragraphs():
    text = (
        "This introduction discusses the history of the field and unrelated "
        "administrative details about the conference venue and travel. "
        "\n\n"
        "The randomized trial found GLP-1 receptor agonists reduced major "
        "adverse cardiovascular events in adults with type 2 diabetes. "
        "\n\n"
        "An appendix lists the acknowledgements, reviewer names, and funding "
        "agency administrative codes for the project."
    )
    selected = select_relevant_text(
        text, "GLP-1 cardiovascular outcomes", max_chars=500, max_paragraphs=1
    )
    assert "GLP-1" in selected
    assert "acknowledgements" not in selected


@pytest.mark.asyncio
async def test_academic_source_uses_full_text_when_available(monkeypatch):
    import aria.tools.research.sources as sources

    async def fake_fetch(url):
        assert url == "https://example.test/paper.pdf"
        return (
            url,
            b"<html><body><p>Full paper results show a strong effect.</p></body></html>",
            "text/html",
        )

    monkeypatch.setattr(sources, "_fetch_bytes", fake_fetch)
    source = sources.Source(
        url="https://example.test/abs",
        title="Paper",
        abstract="Short abstract.",
        source_type="arxiv",
        pdf_url="https://example.test/paper.pdf",
    )
    fetched = await sources.fetch_source(source)
    assert fetched.fetch_ok is True
    assert fetched.full_text is True
    assert "strong effect" in fetched.text


@pytest.mark.asyncio
async def test_academic_source_falls_back_to_abstract(monkeypatch):
    import aria.tools.research.sources as sources

    async def fake_fetch(_url):
        return None

    monkeypatch.setattr(sources, "_fetch_bytes", fake_fetch)
    source = sources.Source(
        url="https://example.test/abs",
        title="Paper",
        abstract="Short abstract.",
        source_type="arxiv",
        pdf_url="https://example.test/paper.pdf",
    )
    fetched = await sources.fetch_source(source)
    assert fetched.fetch_ok is True
    assert fetched.full_text is False
    assert fetched.readable_text() == "Short abstract."
    # The abstract fallback succeeded, so the source is not errored even
    # though full text was unavailable.
    assert fetched.error is None

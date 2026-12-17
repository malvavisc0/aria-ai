"""Web CLI — search, fetch, and read video transcripts.

Internet-facing commands live here:

    ax web search "query"        Search the web
    ax web fetch "url"           Download a file or raw URL content
    ax web youtube "url"         Fetch a YouTube transcript

Interactive pages live in ``ax browser`` (visit, click, screenshot, close).
"""

import asyncio

import typer

app = typer.Typer(help="Search the web, fetch content, and read video transcripts.")


@app.command("search")
def search_cmd(
    query: str = typer.Argument(..., help="Search query"),
    max_results: int | None = typer.Option(
        5, "--max-results", "-n", help="Number of results to return"
    ),
):
    """Search the web and return matching results.

    Returns URLs only — use ``ax browser visit`` or ``ax web fetch``
    to get page content.
    """
    from aria.tools.search import web_search

    result = web_search(
        reason="CLI web search",
        query=query,
        max_results=max_results,
    )
    typer.echo(result)


@app.command("fetch")
def fetch_cmd(
    url: str = typer.Argument(..., help="URL to fetch"),
):
    """Download a file or fetch raw URL content.

    Auto-detects whether the URL points to a file (PDF, image, archive)
    or a website. Files are downloaded directly; websites are rendered
    via the browser and saved as text artifacts.

    For interactive browsing (visit -> click -> close), use ``ax browser visit``.
    """
    from aria.tools.errors import ToolError
    from aria.tools.search import download as _download
    from aria.tools.search._url_classifier import URLType, classify_url

    # The classifier runs the SSRF guard; translate its refusal like any
    # other adapter error instead of leaking a traceback.
    try:
        url_type = classify_url(url)
    except ToolError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc

    if url_type == URLType.FILE:
        result = _download(reason="CLI fetch (auto-classified as file)", url=url)
    else:
        from aria.tools.browser.functions import visit_url as _visit_url

        result = asyncio.run(
            _visit_url(
                reason="CLI fetch (auto-classified as website)",
                url=url,
            )
        )
    typer.echo(result)


@app.command("youtube")
def youtube_cmd(
    url: str = typer.Argument(..., help="YouTube video URL"),
    languages: str | None = typer.Option(
        None,
        "--languages",
        "-l",
        help="Comma-separated language codes (e.g. de,en)",
    ),
):
    """Fetch a YouTube video transcript and save it to disk."""
    from aria.tools.search import get_youtube_video_transcription

    lang_list = [lang.strip() for lang in languages.split(",")] if languages else None
    result = get_youtube_video_transcription(
        reason="CLI YouTube transcript",
        url=url,
        languages=lang_list,
    )
    typer.echo(result)

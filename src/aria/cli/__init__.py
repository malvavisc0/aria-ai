"""Shared CLI utilities for the ``aria`` and ``ax`` command-line interfaces."""


def configure_cli_logging() -> None:
    """Silence noisy loggers for clean CLI output."""
    import logging

    from loguru import logger

    logging.basicConfig(level=logging.WARNING)
    # basicConfig is a no-op if anything added a root handler first — force it.
    logging.getLogger().setLevel(logging.WARNING)

    # Keep CLI entry points clean: Loguru logs go to files, not stdout/stderr.
    logger.remove()

    # Always silence noisy low-level loggers — never useful in CLI output.
    for _name in (
        "aiosqlite",
        "asyncio",
        "chromadb",
        "filelock",
        "huggingface_hub",
        "httpcore",
        "httpx",
        "markdown_it",
        "sentence_transformers",
        "transformers",
        "urllib3",
    ):
        logging.getLogger(_name).setLevel(logging.WARNING)

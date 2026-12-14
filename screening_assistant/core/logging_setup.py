"""Console logging configuration."""

import logging

from rich.console import Console
from rich.logging import RichHandler

NOISY_LOGGERS: tuple[str, ...] = ("httpx", "mcp", "openai")


def configure_logging(console: Console, *, is_verbose: bool = False) -> None:
    """Route log records to the rich console; third-party loggers are kept at WARNING."""
    logging.basicConfig(
        level=logging.WARNING,
        format="%(message)s",
        handlers=[RichHandler(console=console, show_path=False)],
        force=True
    )
    logging.getLogger("screening_assistant").setLevel(logging.DEBUG if is_verbose else logging.INFO)
    
    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
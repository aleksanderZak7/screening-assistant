"""Building the workbook from stored results."""

import logging
from datetime import datetime
from pathlib import Path

from screening_assistant.core.config import AppConfig
from screening_assistant.documents.document import discover_articles
from screening_assistant.domain.result import ArticleResult, RunSummary
from screening_assistant.reporting.excel_writer import write_workbook
from screening_assistant.repositories.result_repository import ResultRepository

logger: logging.Logger = logging.getLogger(__name__)

LOCKED_FILE_TIMESTAMP_FORMAT: str = "%Y%m%d-%H%M%S"


def collect_results(config: AppConfig, repository: ResultRepository) -> list[ArticleResult]:
    """Stored results of the articles that are currently in the articles directory."""
    articles: dict[str, Path] = discover_articles(config.articles_dir, is_recursive=config.input.recursive)
    found: list[ArticleResult | None] = [repository.find(article_id) for article_id in articles]
    return [result for result in found if result is not None]


def save_workbook(config: AppConfig, repository: ResultRepository, run: RunSummary) -> Path:
    """Write the workbook; if the target is locked (open in Excel), write a timestamped copy instead.

    Returns:
        The path that was actually written.
    """
    results: list[ArticleResult] = collect_results(config, repository)
    try:
        write_workbook(config.output_file, results, config, run)
        return config.output_file
    except PermissionError:
        stamp: str = datetime.now().strftime(LOCKED_FILE_TIMESTAMP_FORMAT)
        fallback: Path = config.output_file.with_name(f"{config.output_file.stem}-{stamp}.xlsx")
        logger.warning(f"{config.output_file} is locked (open in Excel?); writing {fallback} instead")
        write_workbook(fallback, results, config, run)
        return fallback
"""Building the workbook from stored results."""

import logging
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from screening_assistant.core.config import AppConfig, ResearchConfig
from screening_assistant.documents.document import discover_articles
from screening_assistant.domain.candidate import Candidate, CandidateStatus, ResearchSummary
from screening_assistant.domain.result import ArticleResult, RunSummary
from screening_assistant.reporting.excel_writer import write_workbook
from screening_assistant.reporting.research_writer import write_research_workbook
from screening_assistant.repositories.candidate_repository import JsonCandidateRepository, SearchSnapshot
from screening_assistant.repositories.result_repository import ResultRepository

logger: logging.Logger = logging.getLogger(__name__)

LOCKED_FILE_TIMESTAMP_FORMAT: str = "%Y%m%d-%H%M%S"


def collect_results(config: AppConfig, repository: ResultRepository) -> list[ArticleResult]:
    """Stored results of the articles that are currently in the articles directory."""
    articles: dict[str, Path] = discover_articles(config.articles_dir, is_recursive=config.input.recursive)
    found: list[ArticleResult | None] = [repository.find(article_id) for article_id in articles]
    return [result for result in found if result is not None]


def save_with_fallback(output_file: Path, write: Callable[[Path], None]) -> Path:
    """Write a workbook; if the target is locked (open in Excel), write a timestamped copy instead.

    Returns:
        The path that was actually written.
    """
    try:
        write(output_file)
        return output_file
    except PermissionError:
        stamp: str = datetime.now().strftime(LOCKED_FILE_TIMESTAMP_FORMAT)
        fallback: Path = output_file.with_name(f"{output_file.stem}-{stamp}.xlsx")
        logger.warning(f"{output_file} is locked (open in Excel?); writing {fallback} instead")
        write(fallback)
        return fallback


def save_workbook(config: AppConfig, repository: ResultRepository, run: RunSummary) -> Path:
    """Write the screening workbook from the stored results (see save_with_fallback)."""
    results: list[ArticleResult] = collect_results(config, repository)
    return save_with_fallback(config.output_file, lambda path: write_workbook(path, results, config, run))


def collect_candidate_results(candidates: list[Candidate], repository: ResultRepository) -> list[ArticleResult]:
    """Stored results of the assessed candidates, with the source research mode knows about them."""
    results: list[ArticleResult] = []
    for candidate in candidates:
        if candidate.status not in (CandidateStatus.ACCEPTED, CandidateStatus.REJECTED) or candidate.download is None:
            continue
        result: ArticleResult | None = repository.find(candidate.download.file_name or '')
        if result is not None:
            results.append(result.model_copy(update={"source": candidate.source}))
    return results


def rebuild_research_workbook(research: ResearchConfig, screening: AppConfig, candidates: JsonCandidateRepository,
                              results: ResultRepository) -> Path | None:
    """Write the research workbook from everything stored for the query, or None when it was never searched."""
    snapshot: SearchSnapshot | None = candidates.find_snapshot(research.query)
    if snapshot is None:
        return None
    found: list[Candidate | None] = [candidates.find(candidate_id) for candidate_id in snapshot.candidate_ids]
    stored: list[Candidate] = [candidate for candidate in found if candidate is not None]
    summary = ResearchSummary(
        started_at=datetime.now(),
        searched_at=snapshot.searched_at,
        total_results=snapshot.total_results,
        is_from_snapshot=True
    )
    summary.status_counts.update(candidate.status for candidate in stored)
    return save_research_workbook(research, screening, stored, collect_candidate_results(stored, results), summary)


def save_research_workbook(research: ResearchConfig, screening: AppConfig, candidates: list[Candidate],
                           results: list[ArticleResult], summary: ResearchSummary) -> Path:
    """Write the research workbook (see save_with_fallback)."""
    return save_with_fallback(
        research.output_file,
        lambda path: write_research_workbook(path, candidates, results, research, screening, summary)
    )
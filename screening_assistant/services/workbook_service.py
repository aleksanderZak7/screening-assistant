"""Bringing the workbook up to date with the stored results; what is already in it stays."""

import logging
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from zipfile import BadZipFile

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
# Called with the workbook to extend and the path to save it to.
WorkbookWriter = Callable[[Path, Path], None]


def collect_results(config: AppConfig, repository: ResultRepository) -> list[ArticleResult]:
    """Stored results of the articles that are currently in the articles directory."""
    articles: dict[str, Path] = discover_articles(config.articles_dir, is_recursive=config.input.recursive)
    found: list[ArticleResult | None] = [repository.find(article_id) for article_id in articles]
    return [result for result in found if result is not None]


def save_with_fallback(output_file: Path, write: WorkbookWriter) -> Path:
    """Extend a workbook; if it is locked (open in Excel) or damaged, leave it and write a timestamped copy instead.

    The next run with the original closed adds everything that is missing from it.

    Returns:
        The path that was actually written.
    """
    try:
        write(output_file, output_file)
        return output_file
    except (PermissionError, BadZipFile) as e:
        stamp: str = datetime.now().strftime(LOCKED_FILE_TIMESTAMP_FORMAT)
        fallback: Path = output_file.with_name(f"{output_file.stem}-{stamp}.xlsx")
        reason: str = "is locked (open in Excel?)" if isinstance(e, PermissionError) else "is not a readable workbook"
        logger.warning(f"{output_file} {reason}; writing {fallback} instead")
    try:
        write(output_file, fallback)
    except (PermissionError, BadZipFile):
        # The original cannot even be read, so the copy starts empty.
        write(fallback, fallback)
    return fallback


def save_workbook(config: AppConfig, repository: ResultRepository, run: RunSummary, *, should_refresh: bool = False) -> Path:
    """Add the stored results to the screening workbook (see write_workbook and save_with_fallback)."""
    results: list[ArticleResult] = collect_results(config, repository)
    return save_with_fallback(
        config.output_file,
        lambda existing, path: write_workbook(existing, path, results, config, run, should_refresh=should_refresh)
    )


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
    """Refresh the research workbook from everything stored for the query, or None when it was never searched."""
    snapshot: SearchSnapshot | None = candidates.find_snapshot(research.query)
    if snapshot is None:
        return None
    found: list[Candidate | None] = [candidates.find(candidate_id) for candidate_id in snapshot.candidate_ids]
    stored: list[Candidate] = [candidate for candidate in found if candidate is not None]
    summary = ResearchSummary(
        started_at=datetime.now(),
        searched_at=snapshot.searched_at,
        total_results=snapshot.total_results,
        is_from_snapshot=True,
        kept_statuses=frozenset({CandidateStatus.ACCEPTED})
    )
    summary.status_counts.update(candidate.status for candidate in stored)
    return save_research_workbook(research, screening, stored, collect_candidate_results(stored, results), summary, should_refresh=True)


def save_research_workbook(research: ResearchConfig, screening: AppConfig, candidates: list[Candidate],
                           results: list[ArticleResult], summary: ResearchSummary, *, should_refresh: bool = False) -> Path:
    """Add records and results to the research workbook (see save_with_fallback)."""
    return save_with_fallback(
        research.output_file,
        lambda existing, path: write_research_workbook(
            existing, path, candidates, results, research, screening, summary, should_refresh=should_refresh
        )
    )
"""Use case: research mode - find articles in Scopus and take each one as far through the pipeline as it goes."""

import logging
from collections.abc import AsyncGenerator, Callable
from contextlib import AsyncExitStack, aclosing
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from types import TracebackType
from typing import Protocol, Self

from screening_assistant.core.config import AppConfig, ResearchConfig
from screening_assistant.core.errors import (
    ArticleProcessingError,
    DocumentError,
    DownloadError,
    FatalLlmError,
    LlmError,
    QuotaExceededError,
)
from screening_assistant.domain.assessment import Decision
from screening_assistant.domain.candidate import (
    Candidate,
    CandidateStatus,
    ResearchSummary,
    ScopusRecord,
)
from screening_assistant.domain.download import PdfDownload
from screening_assistant.domain.prescreen import PrescreenDecision
from screening_assistant.domain.result import ArticleResult
from screening_assistant.domain.source import SourceBasis, SourceInfo, SourceRejection
from screening_assistant.repositories.candidate_repository import JsonCandidateRepository, SearchSnapshot
from screening_assistant.services.candidate_screener import CandidateScreener
from screening_assistant.services.pdf_downloader import PdfDownloader
from screening_assistant.services.prescreener import Prescreener
from screening_assistant.services.workbook_service import collect_candidate_results, save_research_workbook
from screening_assistant.sources.checker import screen_source

logger: logging.Logger = logging.getLogger(__name__)


MAX_CONSECUTIVE_FAILURES: int = 3
# `run --limit` when it is not given in research mode.
DEFAULT_KEPT_LIMIT: int = 100


class ResearchStage(StrEnum):
    """The last step `run --stop-after` performs."""

    SEARCH = "search"
    PRESCREEN = "prescreen"
    DOWNLOAD = "download"


class RecordSearcher(Protocol):
    total_results: int | None

    def search(self, query: str) -> AsyncGenerator[ScopusRecord]: ...


class SourceVerifier(Protocol):
    """The SourceChecker of screening; used as an async context manager around the run."""

    async def __aenter__(self) -> Self: ...

    async def __aexit__(self, exc_type: type[BaseException] | None, exc_value: BaseException | None, traceback: TracebackType | None) -> None: ...

    async def check(self, doi: str | None, first_pages_text: str, *, is_doi_trusted: bool = False) -> SourceInfo: ...


# Called with the candidate and whether it was assessed in this run.
ProgressCallback = Callable[[Candidate, bool], None]


@dataclass(frozen=True)
class ResearchOptions:
    """`limit` is the number of new accepted articles, or of those that pass the last step without the full assessment."""

    should_refresh_search: bool = False
    limit: int = DEFAULT_KEPT_LIMIT


@dataclass
class SearchScan:
    """How far the query has been read (known_ids, in relevance order) and which records this run covered."""

    known_ids: dict[str, None] = field(default_factory=dict)
    visited_ids: list[str] = field(default_factory=list)
    searched_at: str | None = None
    total_results: int | None = None
    scanned: int = 0
    is_exhausted: bool = False
    is_searched: bool = False
    consecutive_failures: int = 0


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def record_text(record: ScopusRecord) -> str:
    """What stands in for the first pages of the PDF when the source is checked before download."""
    return '\n'.join(part for part in (record.title, record.abstract or '') if part)


def _with_download(candidate: Candidate, download: PdfDownload) -> Candidate:
    status: CandidateStatus = CandidateStatus.NO_PDF
    if download.file_name is not None:
        status = CandidateStatus.DOWNLOADED
    elif download.failure is not None:
        status = CandidateStatus.DOWNLOAD_FAILED
    return candidate.model_copy(update={"status": status, "download": download, "updated_at": _now()})


def _with_result(candidate: Candidate, result: ArticleResult) -> Candidate:
    is_accepted: bool = result.assessment is not None and result.assessment.decision == Decision.ACCEPTED
    status: CandidateStatus = CandidateStatus.ACCEPTED if is_accepted else CandidateStatus.REJECTED
    return candidate.model_copy(update={"status": status, "updated_at": _now()})


def _with_decision(candidate: Candidate, decision: PrescreenDecision) -> Candidate:
    status: CandidateStatus = CandidateStatus.PRESCREENED if decision.include else CandidateStatus.EXCLUDED
    return candidate.model_copy(update={"status": status, "prescreen": decision, "updated_at": _now()})


class ResearchService:
    """Runs the steps it is given the tools for: source check, prescreening, download and assessment."""

    def __init__(self, research: ResearchConfig, screening: AppConfig, searcher: RecordSearcher,
                 repository: JsonCandidateRepository, source_checker: SourceVerifier | None = None,
                 prescreener: Prescreener | None = None, downloader: PdfDownloader | None = None,
                 screener: CandidateScreener | None = None, on_progress: ProgressCallback | None = None) -> None:
        self.research: ResearchConfig = research
        self.screening: AppConfig = screening
        self.searcher: RecordSearcher = searcher
        self.repository: JsonCandidateRepository = repository
        self.source_checker: SourceVerifier | None = source_checker
        self.prescreener: Prescreener | None = prescreener
        self.downloader: PdfDownloader | None = downloader
        self.screener: CandidateScreener | None = screener
        self.on_progress: ProgressCallback | None = on_progress

    async def run(self, options: ResearchOptions) -> ResearchSummary:
        """Take the query's records one by one (saved ones first, then new ones from Scopus) through the pipeline."""
        summary = ResearchSummary(started_at=datetime.now(), limit=options.limit)
        if self.prescreener is not None:
            summary.kept_statuses -= {CandidateStatus.SOURCE_CHECKED}
        if self.downloader is not None:
            summary.kept_statuses -= {CandidateStatus.SOURCE_CHECKED, CandidateStatus.PRESCREENED}
        if self.screener is not None and self.screener.assessor is not None:
            summary.kept_statuses = frozenset({CandidateStatus.ACCEPTED})
        scan: SearchScan = self._start_scan(options)
        
        try:
            async with AsyncExitStack() as stack:
                if self.source_checker is not None:
                    await stack.enter_async_context(self.source_checker)
                if self.prescreener is not None:
                    await stack.enter_async_context(self.prescreener)
                if self.screener is not None and self.screener.assessor is not None:
                    await stack.enter_async_context(self.screener.assessor)
                await self._process_saved(scan, summary)
                if self._needs_search(scan, summary):
                    await self._process_search(scan, summary)
                
        except QuotaExceededError as e:
            summary.stopped_reason = str(e)
            logger.warning(f"Research stopped: {e}")
            
        finally:
            summary.searched_at = scan.searched_at
            summary.total_results = scan.total_results
            summary.openalex_remaining_usd = self.downloader.remaining_usd if self.downloader is not None else None
            summary.is_from_snapshot = not scan.is_searched and scan.searched_at is not None
            summary.status_counts.update(candidate.status for candidate in self._load_candidates(list(scan.known_ids)))
            candidates: list[Candidate] = self._load_candidates(scan.visited_ids)
            results: list[ArticleResult] = (
                collect_candidate_results(candidates, self.screener.results) if self.screener is not None else []
            )
            save_research_workbook(self.research, self.screening, candidates, results, summary)
        return summary

    def _start_scan(self, options: ResearchOptions) -> SearchScan:
        saved: SearchSnapshot | None = (
            None if options.should_refresh_search else self.repository.find_snapshot(self.research.query)
        )
        if saved is None:
            return SearchScan()
        return SearchScan(
            known_ids=dict.fromkeys(saved.candidate_ids),
            searched_at=saved.searched_at,
            total_results=saved.total_results,
            scanned=saved.scanned,
            is_exhausted=saved.is_exhausted
        )

    def _is_done(self, summary: ResearchSummary) -> bool:
        return summary.kept >= summary.limit

    def _needs_search(self, scan: SearchScan, summary: ResearchSummary) -> bool:
        return not scan.is_exhausted and not self._is_done(summary)

    async def _process_saved(self, scan: SearchScan, summary: ResearchSummary) -> None:
        for candidate_id in scan.known_ids:
            if self._is_done(summary):
                return
            candidate: Candidate | None = self.repository.find(candidate_id)
            if candidate is not None:
                await self._process(candidate, scan, summary)

    async def _process_search(self, scan: SearchScan, summary: ResearchSummary) -> None:
        """Read the query from its first result, skipping known records; what was read is saved even on an error."""
        read: int = 0
        try:
            async with aclosing(self.searcher.search(self.research.query)) as records:
                async for record in records:
                    read += 1
                    scan.is_searched = True
                    if record.candidate_id in scan.known_ids:
                        continue
                    
                    candidate: Candidate | None = self.repository.find(record.candidate_id)
                    if candidate is None:
                        candidate = Candidate(record=record, updated_at=_now())
                        self.repository.save(candidate)
                    scan.known_ids[record.candidate_id] = None
                    await self._process(candidate, scan, summary)
                    
                    if self._is_done(summary):
                        break
                else:
                    scan.is_searched = True
                    scan.is_exhausted = True
        finally:
            if scan.is_searched:
                scan.scanned = max(scan.scanned, read)
                self._save_snapshot(scan)

    def _save_snapshot(self, scan: SearchScan) -> None:
        scan.searched_at = _now()
        scan.total_results = self.searcher.total_results or 0
        self.repository.save_snapshot(
            SearchSnapshot(
                query=self.research.query,
                searched_at=scan.searched_at,
                total_results=scan.total_results,
                scanned=scan.scanned,
                is_exhausted=scan.is_exhausted,
                candidate_ids=tuple(scan.known_ids)
            )
        )

    async def _process(self, candidate: Candidate, scan: SearchScan, summary: ResearchSummary) -> None:
        """Advance one candidate; when only this record fails it keeps its last finished step for the next run.

        Raises:
            FatalLlmError: After MAX_CONSECUTIVE_FAILURES failed records in a row (the next ones would fail too).
            QuotaExceededError: When a service's limit is used up.
        """
        candidate_id: str = candidate.candidate_id
        scan.visited_ids.append(candidate_id)
        is_assessing: bool = self.screener is not None and self.screener.assessor is not None
        assessed_before: int = summary.assessed
        try:
            updated: Candidate = await self._advance(candidate, summary)
            scan.consecutive_failures = 0
            # An interrupted run leaves an accepted article with an earlier status, so only an assessment makes it new.
            is_new: bool = (
                summary.assessed > assessed_before if is_assessing else candidate.status not in summary.kept_statuses
            )
            
            if is_new and updated.status in summary.kept_statuses:
                summary.kept += 1
                
            if updated != candidate:
                summary.processed += 1
                if self.on_progress is not None:
                    self.on_progress(updated, summary.assessed > assessed_before)
        except FatalLlmError:
            raise
        except (LlmError, ArticleProcessingError, DocumentError, DownloadError) as e:
            summary.errors[candidate_id] = str(e)
            logger.error(f"{candidate_id}: {e}")
            scan.consecutive_failures += 1
            if scan.consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                raise FatalLlmError(f"{MAX_CONSECUTIVE_FAILURES} records in a row failed, the last one with: {e}") from e

    async def _advance(self, candidate: Candidate, summary: ResearchSummary) -> Candidate:
        """Take the candidate through the steps and save it; results of finished steps are reused."""
        # Every other status is looked at again in each run (finished steps are reused).
        if candidate.status == CandidateStatus.NO_DOI:
            return candidate
        
        result: Candidate = await self._check_source(candidate)
        if result.status == CandidateStatus.SOURCE_CHECKED:
            decision: PrescreenDecision | None = result.prescreen
            if self.prescreener is not None and (
                decision is None or (self.research.recheck_on_change and decision.fingerprint != self.prescreener.fingerprint)
            ):
                # Saved first, so the source is not checked again when the decision fails.
                self.repository.save(result)
                decision = await self.prescreener.decide(result)
                summary.prompt_tokens += decision.usage.prompt_tokens
                summary.completion_tokens += decision.usage.completion_tokens
                
            if decision is not None:
                result = _with_decision(result, decision)
        if result.status == CandidateStatus.PRESCREENED:
            result = await self._download_and_assess(result, summary)
        if result.model_copy(update={"updated_at": candidate.updated_at}) == candidate:
            return candidate
        self.repository.save(result)
        return result

    async def _download_and_assess(self, candidate: Candidate, summary: ResearchSummary) -> Candidate:
        """The steps that need the PDF; an article with a current stored result needs neither."""
        stored: ArticleResult | None = self.screener.find_current(candidate) if self.screener is not None else None
        if self.screener is not None and stored is not None:
            # Usually gone already; left behind when a run was interrupted right after the assessment.
            self.screener.discard_pdf(candidate)
            return _with_result(candidate, stored)

        result: Candidate = await self._download(candidate, summary)
        if result.status != CandidateStatus.DOWNLOADED or self.screener is None or self.screener.assessor is None:
            return result
        # Saved first, so the PDF is used by the next run when the assessment fails or stops.
        self.repository.save(result)
        if self.on_progress is not None:
            self.on_progress(result, False)
        assessed: ArticleResult = await self.screener.assess(result)
        summary.assessed += 1
        summary.assessment_prompt_tokens += assessed.usage.prompt_tokens
        summary.assessment_completion_tokens += assessed.usage.completion_tokens
        return _with_result(result, assessed)

    async def _download(self, candidate: Candidate, summary: ResearchSummary) -> Candidate:
        """Get the PDF, unless an earlier run did; a saved PDF that is gone from the temp folder is fetched again."""
        download: PdfDownload | None = candidate.download
        if self.downloader is not None and (
            download is None or (download.file_name is not None and not self.downloader.has_file(download))
        ):
            # Saved first, so the decision is not paid for again when the download fails.
            self.repository.save(candidate)
            download = await self.downloader.fetch(candidate)
            if download.file_name is not None:
                summary.downloaded += 1
        return candidate if download is None else _with_download(candidate, download)

    def _load_candidates(self, candidate_ids: list[str]) -> list[Candidate]:
        found: list[Candidate | None] = [self.repository.find(candidate_id) for candidate_id in candidate_ids]
        return [candidate for candidate in found if candidate is not None]

    async def _check_source(self, candidate: Candidate) -> Candidate:
        """The source check of screening, run on the Scopus record; the DOI comes from Scopus, so it is trusted."""
        record: ScopusRecord = candidate.record
        info: SourceInfo | None = candidate.source
        status: CandidateStatus = CandidateStatus.SOURCE_CHECKED
        rejection: SourceRejection | None = None
        if not record.doi:
            status = CandidateStatus.NO_DOI
        elif self.source_checker is not None:
            if info is None or info.basis == SourceBasis.LOOKUP_FAILED:
                info = await self.source_checker.check(record.doi, record_text(record), is_doi_trusted=True)
                
            rejection = screen_source(info, self.screening.source_check)
            if rejection is not None:
                status = CandidateStatus.SCREENED_OUT
                
        return candidate.model_copy(
            update={"status": status, "source": info, "source_rejection": rejection, "updated_at": _now()}
        )
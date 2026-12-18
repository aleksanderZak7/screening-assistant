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
from screening_assistant.core.errors import ArticleProcessingError, FatalLlmError, LlmError, QuotaExceededError
from screening_assistant.domain.candidate import (
    KEPT_STATUSES,
    Candidate,
    CandidateStatus,
    ResearchSummary,
    ScopusRecord,
)
from screening_assistant.domain.prescreen import PrescreenDecision
from screening_assistant.domain.source import SourceBasis, SourceInfo, SourceRejection
from screening_assistant.repositories.candidate_repository import JsonCandidateRepository, SearchSnapshot
from screening_assistant.services.prescreener import Prescreener
from screening_assistant.services.workbook_service import save_research_workbook
from screening_assistant.sources.checker import screen_source

logger: logging.Logger = logging.getLogger(__name__)


# Statuses whose steps are looked at again in every run; the remaining ones are final or belong to later steps.
REVIEWED_STATUSES: frozenset[CandidateStatus] = frozenset(
    {
        CandidateStatus.FOUND,
        CandidateStatus.SOURCE_CHECKED,
        CandidateStatus.SCREENED_OUT,
        CandidateStatus.PRESCREENED,
        CandidateStatus.EXCLUDED
    }
)
MAX_CONSECUTIVE_FAILURES: int = 3
# `run --limit` when it is not given in research mode.
DEFAULT_KEPT_LIMIT: int = 100


class ResearchStage(StrEnum):
    """The last step `run --stop-after` performs (later stages add download)."""

    SEARCH = "search"
    PRESCREEN = "prescreen"


class RecordSearcher(Protocol):
    total_results: int | None

    def search(self, query: str, max_results: int | None) -> AsyncGenerator[ScopusRecord]: ...


class SourceVerifier(Protocol):
    """The SourceChecker of screening; used as an async context manager around the run."""

    async def __aenter__(self) -> Self: ...

    async def __aexit__(self, exc_type: type[BaseException] | None, exc_value: BaseException | None, traceback: TracebackType | None) -> None: ...

    async def check(self, doi: str | None, first_pages_text: str, *, is_doi_trusted: bool = False) -> SourceInfo: ...


ProgressCallback = Callable[[Candidate], None]


@dataclass(frozen=True)
class ResearchOptions:
    """`limit` is the number of kept articles to collect - dropped ones (e.g. by the source filter) do not count."""

    should_refresh_search: bool = False
    limit: int | None = None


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


def _with_decision(candidate: Candidate, decision: PrescreenDecision) -> Candidate:
    status: CandidateStatus = CandidateStatus.PRESCREENED if decision.include else CandidateStatus.EXCLUDED
    return candidate.model_copy(update={"status": status, "prescreen": decision, "updated_at": _now()})


class ResearchService:
    """Runs the steps it is given the tools for: without a prescreener it stops after the source check."""

    def __init__(self, research: ResearchConfig, screening: AppConfig, searcher: RecordSearcher,
                 repository: JsonCandidateRepository, source_checker: SourceVerifier | None = None,
                 prescreener: Prescreener | None = None, on_progress: ProgressCallback | None = None) -> None:
        self.research: ResearchConfig = research
        self.screening: AppConfig = screening
        self.searcher: RecordSearcher = searcher
        self.repository: JsonCandidateRepository = repository
        self.source_checker: SourceVerifier | None = source_checker
        self.prescreener: Prescreener | None = prescreener
        self.on_progress: ProgressCallback | None = on_progress

    async def run(self, options: ResearchOptions) -> ResearchSummary:
        """Take the query's records one by one (saved ones first, then new ones from Scopus) through the pipeline."""
        summary = ResearchSummary(started_at=datetime.now(), limit=options.limit)
        if self.prescreener is not None:
            summary.kept_statuses = KEPT_STATUSES - {CandidateStatus.SOURCE_CHECKED}
        scan: SearchScan = self._start_scan(options)
        
        try:
            async with AsyncExitStack() as stack:
                if self.source_checker is not None:
                    await stack.enter_async_context(self.source_checker)
                if self.prescreener is not None:
                    await stack.enter_async_context(self.prescreener)
                await self._process_saved(scan, summary)
                if self._needs_search(scan, summary):
                    await self._process_search(scan, summary)
                
        except QuotaExceededError as e:
            summary.stopped_reason = str(e)
            logger.warning(f"Research stopped: {e}")
            
        finally:
            summary.searched_at = scan.searched_at
            summary.total_results = scan.total_results
            summary.is_from_snapshot = not scan.is_searched and scan.searched_at is not None
            candidates: list[Candidate] = self._load_candidates(scan.visited_ids)
            save_research_workbook(self.research, self.screening, candidates, summary)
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

    def _is_done(self, scan: SearchScan, summary: ResearchSummary) -> bool:
        if summary.limit is not None:
            return summary.kept >= summary.limit
        return len(scan.visited_ids) >= self.research.max_results

    def _needs_search(self, scan: SearchScan, summary: ResearchSummary) -> bool:
        if scan.is_exhausted or self._is_done(scan, summary):
            return False
        return summary.limit is not None or scan.scanned < self.research.max_results

    async def _process_saved(self, scan: SearchScan, summary: ResearchSummary) -> None:
        for candidate_id in scan.known_ids:
            if self._is_done(scan, summary):
                return
            candidate: Candidate | None = self.repository.find(candidate_id)
            if candidate is not None:
                await self._process(candidate, scan, summary)

    async def _process_search(self, scan: SearchScan, summary: ResearchSummary) -> None:
        """Read the query from its first result, skipping known records; what was read is saved even on an error."""
        max_results: int | None = None if summary.limit is not None else self.research.max_results
        read: int = 0
        try:
            async with aclosing(self.searcher.search(self.research.query, max_results)) as records:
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
                    
                    if summary.limit is not None and self._is_done(scan, summary):
                        break
                else:
                    scan.is_searched = True
                    scan.is_exhausted = max_results is None or read < max_results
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
        try:
            updated: Candidate = await self._advance(candidate, summary)
            scan.consecutive_failures = 0
            if updated != candidate:
                summary.processed += 1
                if self.on_progress is not None:
                    self.on_progress(updated)
        except FatalLlmError:
            raise
        except (LlmError, ArticleProcessingError) as e:
            summary.errors[candidate_id] = str(e)
            logger.error(f"{candidate_id}: {e}")
            scan.consecutive_failures += 1
            if scan.consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                raise FatalLlmError(f"{MAX_CONSECUTIVE_FAILURES} records in a row failed, the last one with: {e}") from e
        finally:
            stored: Candidate | None = self.repository.find(candidate_id)
            summary.status_counts[stored.status if stored is not None else candidate.status] += 1

    async def _advance(self, candidate: Candidate, summary: ResearchSummary) -> Candidate:
        """Take the candidate through the steps and save it; results of finished steps are reused."""
        if candidate.status not in REVIEWED_STATUSES:
            return candidate
        
        result: Candidate = await self._check_source(candidate)
        if result.status == CandidateStatus.SOURCE_CHECKED:
            decision: PrescreenDecision | None = result.prescreen
            if self.prescreener is not None and (decision is None or decision.fingerprint != self.prescreener.fingerprint):
                # Saved first, so the source is not checked again when the decision fails.
                self.repository.save(result)
                decision = await self.prescreener.decide(result)
                summary.prompt_tokens += decision.usage.prompt_tokens
                summary.completion_tokens += decision.usage.completion_tokens
                
            if decision is not None:
                result = _with_decision(result, decision)
        if result.model_copy(update={"updated_at": candidate.updated_at}) == candidate:
            return candidate
        self.repository.save(result)
        return result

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
"""Use case: research mode - find articles in Scopus and take each one as far through the pipeline as it goes."""

import logging
from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from types import TracebackType
from typing import Protocol, Self

from screening_assistant.core.config import AppConfig, ResearchConfig
from screening_assistant.core.errors import QuotaExceededError
from screening_assistant.domain.candidate import Candidate, CandidateStatus, ResearchSummary, ScopusRecord
from screening_assistant.domain.source import SourceInfo, SourceRejection
from screening_assistant.repositories.candidate_repository import JsonCandidateRepository, SearchSnapshot
from screening_assistant.services.workbook_service import save_research_workbook
from screening_assistant.sources.checker import screen_source

logger: logging.Logger = logging.getLogger(__name__)


class ResearchStage(StrEnum):
    """The last step `run --stop-after` performs (later stages add prescreen and download)."""

    SEARCH = "search"


class RecordSearcher(Protocol):
    total_results: int | None

    def search(self, query: str, max_results: int) -> AsyncIterator[ScopusRecord]: ...


class SourceVerifier(Protocol):
    """The SourceChecker of screening; used as an async context manager around the run."""

    async def __aenter__(self) -> Self: ...

    async def __aexit__(self, exc_type: type[BaseException] | None, exc_value: BaseException | None,
                        traceback: TracebackType | None) -> None: ...

    async def check(self, doi: str | None, first_pages_text: str, *, is_doi_trusted: bool = False) -> SourceInfo: ...


ProgressCallback = Callable[[Candidate], None]


@dataclass(frozen=True)
class ResearchOptions:
    should_refresh_search: bool = False
    limit: int | None = None


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def record_text(record: ScopusRecord) -> str:
    """What stands in for the first pages of the PDF when the source is checked before download."""
    return '\n'.join(part for part in (record.title, record.abstract or '') if part)


class ResearchService:
    def __init__(self, research: ResearchConfig, screening: AppConfig, searcher: RecordSearcher,
                 repository: JsonCandidateRepository, source_checker: SourceVerifier | None = None,
                 on_progress: ProgressCallback | None = None) -> None:
        self.research: ResearchConfig = research
        self.screening: AppConfig = screening
        self.searcher: RecordSearcher = searcher
        self.repository: JsonCandidateRepository = repository
        self.source_checker: SourceVerifier | None = source_checker
        self.on_progress: ProgressCallback | None = on_progress

    async def run(self, options: ResearchOptions) -> ResearchSummary:
        """Search (or reuse the saved search), then advance every unfinished candidate one step at a time."""
        summary = ResearchSummary(started_at=datetime.now())
        snapshot: SearchSnapshot | None = None
        
        try:
            async with AsyncExitStack() as stack:
                if self.source_checker is not None:
                    await stack.enter_async_context(self.source_checker)
                snapshot = await self._load_or_search(options, summary)
                await self._advance_all(snapshot, options, summary)
                
        except QuotaExceededError as e:
            summary.stopped_reason = str(e)
            logger.warning(f"Research stopped: {e}")
            
        finally:
            candidates: list[Candidate] = self._load_candidates(snapshot) if snapshot is not None else []
            summary.status_counts.update(candidate.status for candidate in candidates)
            save_research_workbook(self.research, self.screening, candidates, summary)
        return summary

    async def _load_or_search(self, options: ResearchOptions, summary: ResearchSummary) -> SearchSnapshot:
        query: str = self.research.query
        if not options.should_refresh_search:
            saved: SearchSnapshot | None = self.repository.find_snapshot(query, self.research.max_results)
            if saved is not None:
                summary.is_from_snapshot = True
                summary.searched_at = saved.searched_at
                summary.total_results = saved.total_results
                return saved
            
        snapshot: SearchSnapshot = await self._search(query)
        summary.searched_at = snapshot.searched_at
        summary.total_results = snapshot.total_results
        return snapshot

    async def _search(self, query: str) -> SearchSnapshot:
        """Run the query and save each new record at once; the snapshot is saved only for a complete search."""
        candidate_ids: dict[str, None] = {}
        async for record in self.searcher.search(query, self.research.max_results):
            if record.candidate_id in candidate_ids:
                continue
            
            candidate_ids[record.candidate_id] = None
            if self.repository.find(record.candidate_id) is None:
                self.repository.save(Candidate(record=record, updated_at=_now()))
                
        snapshot = SearchSnapshot(
            query=query,
            max_results=self.research.max_results,
            searched_at=_now(),
            total_results=self.searcher.total_results or 0,
            candidate_ids=tuple(candidate_ids)
        )
        self.repository.save_snapshot(snapshot)
        return snapshot

    def _load_candidates(self, snapshot: SearchSnapshot) -> list[Candidate]:
        found: list[Candidate | None] = [self.repository.find(candidate_id) for candidate_id in snapshot.candidate_ids]
        return [candidate for candidate in found if candidate is not None]

    async def _advance_all(self, snapshot: SearchSnapshot, options: ResearchOptions, summary: ResearchSummary) -> None:
        pending: list[Candidate] = [
            candidate for candidate in self._load_candidates(snapshot) if candidate.status == CandidateStatus.FOUND
        ]
        
        if options.limit is not None:
            pending = pending[: options.limit]
            
        for candidate in pending:
            updated: Candidate = await self._check_source(candidate)
            self.repository.save(updated)
            summary.processed += 1
            if self.on_progress is not None:
                self.on_progress(updated)

    async def _check_source(self, candidate: Candidate) -> Candidate:
        """The source check of screening, run on the Scopus record; the DOI comes from Scopus, so it is trusted."""
        record: ScopusRecord = candidate.record
        if not record.doi:
            return candidate.model_copy(update={"status": CandidateStatus.NO_DOI, "updated_at": _now()})
        if self.source_checker is None:
            return candidate.model_copy(update={"status": CandidateStatus.SOURCE_CHECKED, "updated_at": _now()})
        
        info: SourceInfo = await self.source_checker.check(record.doi, record_text(record), is_doi_trusted=True)
        rejection: SourceRejection | None = screen_source(info, self.screening.source_check)
        status: CandidateStatus = (
            CandidateStatus.SCREENED_OUT if rejection is not None else CandidateStatus.SOURCE_CHECKED
        )
        return candidate.model_copy(update={"status": status, "source": info, "source_rejection": rejection, "updated_at": _now()})
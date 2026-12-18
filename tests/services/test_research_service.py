"""Research mode, stage 1: search, source check, resume from the cache and stop on a used-up quota."""

from collections.abc import AsyncGenerator
from types import TracebackType
from typing import Any, Self

import pytest
from openpyxl import load_workbook

from screening_assistant.core.config import ConfigFile, load_config
from screening_assistant.core.errors import QuotaExceededError
from screening_assistant.domain.candidate import Candidate, CandidateStatus, ResearchSummary, ScopusRecord
from screening_assistant.domain.source import PeerReview, SourceBasis, SourceInfo, SubjectRank
from screening_assistant.reporting.labels import get_research_labels
from screening_assistant.repositories.candidate_repository import JsonCandidateRepository, research_cache_dir
from screening_assistant.services.research_service import ResearchOptions, ResearchService
from tests.conftest import ConfigWriter

QUERY: str = "TITLE-ABS-KEY(triage)"
GOOD_DOI: str = "10.1000/good"
WEAK_DOI: str = "10.1000/weak"


def make_record(number: int, doi: str | None) -> ScopusRecord:
    return ScopusRecord(eid=f"2-s2.0-{number}", doi=doi, title=f"Article {number}", abstract="Abstract text.")


class FakeSearcher:
    def __init__(self, records: list[ScopusRecord], total_results: int = 100) -> None:
        self.records: list[ScopusRecord] = records
        self.reported_total: int = total_results
        self.total_results: int | None = None
        self.calls: int = 0

    async def search(self, query: str, max_results: int | None) -> AsyncGenerator[ScopusRecord]:
        self.calls += 1
        self.total_results = self.reported_total
        for record in self.records[:max_results]:
            yield record


class FakeChecker:
    """Returns a high percentile for GOOD_DOI (and DOIs starting with it) and a low one for any other DOI; can run out of quota."""

    def __init__(self, quota_after: int | None = None) -> None:
        self.checked: list[str] = []
        self.quota_after: int | None = quota_after
        self.trusted: list[bool] = []

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, exc_type: type[BaseException] | None, exc_value: BaseException | None,
                        traceback: TracebackType | None) -> None:
        return None

    async def check(self, doi: str | None, first_pages_text: str, *, is_doi_trusted: bool = False) -> SourceInfo:
        if self.quota_after is not None and len(self.checked) >= self.quota_after:
            raise QuotaExceededError("Scopus Serial Title", detail="quota used up")
        assert doi is not None
        self.checked.append(doi)
        self.trusted.append(is_doi_trusted)
        percentile: int = 90 if doi.startswith(GOOD_DOI) else 10
        return SourceInfo(
            doi=doi,
            is_doi_confirmed=is_doi_trusted,
            venue="Journal of Tests",
            peer_review=PeerReview.YES,
            basis=SourceBasis.SCOPUS_INDEXED,
            citescore=5.0,
            citescore_year=2025,
            subject_ranks=(SubjectRank(subject="Medicine", rank=3, percentile=percentile),)
        )


@pytest.fixture
def config_file(write_config: ConfigWriter, screening_section: dict[str, Any]) -> ConfigFile:
    screening: dict[str, Any] = {
        **screening_section,
        "source_check": {"enabled": True, "require_peer_reviewed": True, "min_citescore_percentile": 50}
    }
    research: dict[str, Any] = {
        "enabled": True, "query": QUERY, "max_results": 10, "output_file": "output/research.xlsx"
    }
    return load_config(write_config({"research": research, "screening": screening}))


def _service(config_file: ConfigFile, searcher: FakeSearcher, checker: FakeChecker | None) -> ResearchService:
    return ResearchService(
        research=config_file.research,
        screening=config_file.screening,
        searcher=searcher,
        repository=_repository(config_file),
        source_checker=checker
    )


def _repository(config_file: ConfigFile) -> JsonCandidateRepository:
    return JsonCandidateRepository(research_cache_dir(config_file.screening.resolved_cache_dir))


def _records() -> list[ScopusRecord]:
    return [make_record(1, GOOD_DOI), make_record(2, WEAK_DOI), make_record(3, None)]


async def test_search_then_source_check_sets_each_status(config_file: ConfigFile) -> None:
    checker = FakeChecker()
    summary: ResearchSummary = await _service(config_file, FakeSearcher(_records()), checker).run(ResearchOptions())

    repository: JsonCandidateRepository = _repository(config_file)
    good: Candidate | None = repository.find(GOOD_DOI)
    weak: Candidate | None = repository.find(WEAK_DOI)
    no_doi: Candidate | None = repository.find("eid:2-s2.0-3")
    assert good is not None and good.status == CandidateStatus.SOURCE_CHECKED
    
    assert good.source is not None and good.source.is_doi_confirmed
    assert weak is not None and weak.status == CandidateStatus.SCREENED_OUT
    assert weak.source_rejection is not None
    assert no_doi is not None and no_doi.status == CandidateStatus.NO_DOI
    assert checker.checked == [GOOD_DOI, WEAK_DOI]
    assert checker.trusted == [True, True]
    
    assert summary.processed == 3
    assert summary.total_results == 100
    assert summary.stopped_reason is None


async def test_second_run_reuses_the_saved_search_and_checks_nothing(config_file: ConfigFile) -> None:
    await _service(config_file, FakeSearcher(_records()), FakeChecker()).run(ResearchOptions())
    searcher = FakeSearcher(_records())
    checker = FakeChecker()

    summary: ResearchSummary = await _service(config_file, searcher, checker).run(ResearchOptions())

    assert searcher.calls == 0
    assert checker.checked == []
    assert summary.is_from_snapshot
    assert summary.processed == 0
    assert summary.status_counts[CandidateStatus.SOURCE_CHECKED] == 1


async def test_refresh_search_adds_new_records_and_keeps_finished_ones(config_file: ConfigFile) -> None:
    await _service(config_file, FakeSearcher(_records()[:1]), FakeChecker()).run(ResearchOptions())
    searcher = FakeSearcher(_records())
    checker = FakeChecker()

    await _service(config_file, searcher, checker).run(ResearchOptions(should_refresh_search=True))

    assert searcher.calls == 1
    assert checker.checked == [WEAK_DOI]


async def test_used_up_quota_stops_the_run_and_the_next_run_resumes(config_file: ConfigFile) -> None:
    summary: ResearchSummary = await _service(config_file, FakeSearcher(_records()), FakeChecker(quota_after=1)).run(ResearchOptions())

    assert summary.stopped_reason is not None and "Scopus Serial Title" in summary.stopped_reason
    assert summary.processed == 1
    assert config_file.research.output_file.exists()

    checker = FakeChecker()
    await _service(config_file, FakeSearcher(_records()), checker).run(ResearchOptions())

    assert checker.checked == [WEAK_DOI]


def _many_records() -> list[ScopusRecord]:
    """Twelve records (more than max_results): every third one passes the source filter."""
    return [make_record(n, f"{GOOD_DOI}.{n}" if n % 3 == 0 else f"{WEAK_DOI}.{n}") for n in range(1, 13)]


async def test_limit_counts_only_kept_articles(config_file: ConfigFile) -> None:
    checker = FakeChecker()

    summary: ResearchSummary = await _service(config_file, FakeSearcher(_many_records()), checker).run(ResearchOptions(limit=2))

    assert summary.kept == 2
    assert summary.status_counts[CandidateStatus.SCREENED_OUT] == 4
    assert len(checker.checked) == 6


async def test_limit_searches_past_max_results(config_file: ConfigFile) -> None:
    summary: ResearchSummary = await _service(config_file, FakeSearcher(_many_records()), FakeChecker()).run(ResearchOptions(limit=4))

    assert config_file.research.max_results == 10
    assert summary.kept == 4
    assert summary.processed == 12


async def test_same_limit_again_makes_no_calls_and_a_higher_one_continues(config_file: ConfigFile) -> None:
    await _service(config_file, FakeSearcher(_many_records()), FakeChecker()).run(ResearchOptions(limit=2))

    searcher = FakeSearcher(_many_records())
    checker = FakeChecker()
    repeated: ResearchSummary = await _service(config_file, searcher, checker).run(ResearchOptions(limit=2))
    assert (searcher.calls, checker.checked, repeated.kept) == (0, [], 2)

    extended: ResearchSummary = await _service(config_file, searcher, checker).run(ResearchOptions(limit=3))
    assert searcher.calls == 1
    assert checker.checked == [f"{WEAK_DOI}.7", f"{WEAK_DOI}.8", f"{GOOD_DOI}.9"]
    assert extended.kept == 3


async def test_limit_higher_than_the_results_ends_without_searching_again(config_file: ConfigFile) -> None:
    await _service(config_file, FakeSearcher(_many_records()), FakeChecker()).run(ResearchOptions(limit=50))
    searcher = FakeSearcher(_many_records())

    summary: ResearchSummary = await _service(config_file, searcher, FakeChecker()).run(ResearchOptions(limit=50))

    assert summary.kept == 4
    assert searcher.calls == 0


async def test_run_without_limit_after_a_limited_one_covers_max_results(config_file: ConfigFile) -> None:
    await _service(config_file, FakeSearcher(_many_records()), FakeChecker()).run(ResearchOptions(limit=1))
    
    checker = FakeChecker()
    summary: ResearchSummary = await _service(config_file, FakeSearcher(_many_records()), checker).run(ResearchOptions())

    assert len(checker.checked) == 7
    assert summary.status_counts.total() == 10


async def test_workbook_shows_the_search_keywords(config_file: ConfigFile) -> None:
    await _service(config_file, FakeSearcher(_records()), FakeChecker()).run(ResearchOptions())

    rows: list[tuple[Any, ...]] = list(load_workbook(config_file.research.output_file)["research"].iter_rows(values_only=True))
    column: int = rows[0].index(get_research_labels(config_file.screening.output_language).search_keywords)
    assert [row[column] for row in rows[1:]] == ["triage"] * 3


async def test_workbook_lists_every_record_in_search_order(config_file: ConfigFile) -> None:
    await _service(config_file, FakeSearcher(_records()), FakeChecker()).run(ResearchOptions())

    workbook = load_workbook(config_file.research.output_file)
    assert workbook.sheetnames == ["research", "_run_info"]
    rows: list[tuple[Any, ...]] = list(workbook["research"].iter_rows(values_only=True))
    assert [row[0] for row in rows[1:]] == ["Article 1", "Article 2", "Article 3"]
    run_info: dict[Any, Any] = dict(workbook["_run_info"].iter_rows(values_only=True)) # type: ignore
    assert run_info["Scopus query"] == QUERY
    assert run_info["Records in workbook"] == 3


async def test_without_source_check_records_with_a_doi_pass_unchecked(config_file: ConfigFile) -> None:
    summary: ResearchSummary = await _service(config_file, FakeSearcher(_records()), None).run(ResearchOptions())

    assert summary.status_counts[CandidateStatus.SOURCE_CHECKED] == 2
    assert summary.status_counts[CandidateStatus.NO_DOI] == 1
"""Research mode: search, source check, prescreening, download, resume from the cache and stop on a used-up quota."""

from collections.abc import AsyncGenerator
from types import TracebackType
from typing import Any, Self

import pytest
from openpyxl import load_workbook

from screening_assistant.core.config import ConfigFile, ResearchConfig, load_config
from screening_assistant.core.errors import DownloadError, FatalLlmError, LlmError, QuotaExceededError
from screening_assistant.domain.candidate import Candidate, CandidateStatus, ResearchSummary, ScopusRecord
from screening_assistant.domain.download import DownloadFailure, PdfDownload
from screening_assistant.domain.prescreen import PrescreenDecision, QuoteField, ResearchFlag, ResearchQuote
from screening_assistant.domain.result import TokenUsage
from screening_assistant.domain.source import PeerReview, SourceBasis, SourceInfo, SubjectRank
from screening_assistant.reporting.labels import get_research_labels
from screening_assistant.repositories.candidate_repository import JsonCandidateRepository, research_cache_dir
from screening_assistant.services.research_service import ResearchOptions, ResearchService
from tests.conftest import ConfigWriter

QUERY: str = "TITLE-ABS-KEY(<keywords>)"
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

    async def search(self, query: str) -> AsyncGenerator[ScopusRecord]:
        self.calls += 1
        self.total_results = self.reported_total
        for record in self.records:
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
            subject_ranks=(SubjectRank(subject="<Subject area>", rank=3, percentile=percentile),)
        )


class FakePrescreener:
    """Includes every record except the skipped ids; can fail for some ids or run out of quota."""

    def __init__(self, *, skipped: tuple[str, ...] = (), failing: tuple[str, ...] = (), quota_after: int | None = None,
                 fingerprint: str = "v1") -> None:
        self.skipped: tuple[str, ...] = skipped
        self.failing: tuple[str, ...] = failing
        self.quota_after: int | None = quota_after
        self.fingerprint: str = fingerprint
        self.decided: list[str] = []

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, exc_type: type[BaseException] | None, exc_value: BaseException | None,
                        traceback: TracebackType | None) -> None:
        return None

    async def decide(self, candidate: Candidate) -> PrescreenDecision:
        if self.quota_after is not None and len(self.decided) >= self.quota_after:
            raise QuotaExceededError("Claude Code", detail="limit")
        if candidate.candidate_id in self.failing:
            raise LlmError("no decision")
        self.decided.append(candidate.candidate_id)
        return PrescreenDecision(
            include=candidate.candidate_id not in self.skipped,
            reason="Because.",
            quotes=(ResearchQuote(text="Invented", field=QuoteField.ABSTRACT, is_verified=False),),
            flags=(ResearchFlag.UNVERIFIED_QUOTES,),
            model="test-model",
            fingerprint=self.fingerprint,
            usage=TokenUsage(prompt_tokens=10, completion_tokens=2)
        )


class FakeDownloader:
    """Saves a PDF of every record except the given ids; `files` stands for the temp folder."""

    def __init__(self, *, closed: tuple[str, ...] = (), broken: tuple[str, ...] = (), failing: tuple[str, ...] = (), 
                 quota_after: int | None = None, files: set[str] | None = None) -> None:
        self.closed: tuple[str, ...] = closed
        self.broken: tuple[str, ...] = broken
        self.failing: tuple[str, ...] = failing
        self.quota_after: int | None = quota_after
        self.files: set[str] = files if files is not None else set()
        self.fetched: list[str] = []
        self.remaining_usd: float | None = 0.42

    def has_file(self, download: PdfDownload) -> bool:
        return download.file_name in self.files

    async def fetch(self, candidate: Candidate) -> PdfDownload:
        candidate_id: str = candidate.candidate_id
        if self.quota_after is not None and len(self.fetched) >= self.quota_after:
            raise QuotaExceededError("OpenAlex", detail="daily budget used up")
        if candidate_id in self.failing:
            raise DownloadError("OpenAlex returned HTTP 500")
        self.fetched.append(candidate_id)
        if candidate_id in self.closed:
            return PdfDownload(openalex_id="W1", open_access_status="closed")
        if candidate_id in self.broken:
            return PdfDownload(openalex_id="W1", failure=DownloadFailure.NOT_PDF)
        self.files.add(f"{candidate_id}.pdf")
        return PdfDownload(
            openalex_id="W1", open_access_status="gold", license="cc-by", file_name=f"{candidate_id}.pdf",
            page_count=7, is_confirmed=False
        )


@pytest.fixture
def config_file(write_config: ConfigWriter, screening_section: dict[str, Any]) -> ConfigFile:
    screening: dict[str, Any] = {
        **screening_section,
        "source_check": {"enabled": True, "require_peer_reviewed": True, "min_citescore_percentile": 50}
    }
    research: dict[str, Any] = {
        "enabled": True, "query": QUERY, "output_file": "output/research.xlsx"
    }
    return load_config(write_config({"research": research, "screening": screening}))


def _with_recheck(config_file: ConfigFile) -> ConfigFile:
    research: ResearchConfig = config_file.research.model_copy(update={"recheck_on_change": True})
    return config_file.model_copy(update={"research": research})


def _service(config_file: ConfigFile, searcher: FakeSearcher, checker: FakeChecker | None,
             prescreener: FakePrescreener | None = None, downloader: FakeDownloader | None = None) -> ResearchService:
    return ResearchService(
        research=config_file.research,
        screening=config_file.screening,
        searcher=searcher,
        repository=_repository(config_file),
        source_checker=checker,
        prescreener=prescreener,
        downloader=downloader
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
    """Twelve records: every third one passes the source filter."""
    return [make_record(n, f"{GOOD_DOI}.{n}" if n % 3 == 0 else f"{WEAK_DOI}.{n}") for n in range(1, 13)]


async def test_limit_counts_only_kept_articles(config_file: ConfigFile) -> None:
    checker = FakeChecker()
    summary: ResearchSummary = await _service(config_file, FakeSearcher(_many_records()), checker).run(ResearchOptions(limit=2))

    assert summary.kept == 2
    assert summary.status_counts[CandidateStatus.SCREENED_OUT] == 4
    assert len(checker.checked) == 6


async def test_limit_searches_until_enough_articles_are_kept(config_file: ConfigFile) -> None:
    summary: ResearchSummary = await _service(config_file, FakeSearcher(_many_records()), FakeChecker()).run(ResearchOptions(limit=4))

    assert summary.kept == 4
    assert summary.processed == 12


async def test_same_limit_again_continues_with_new_articles(config_file: ConfigFile) -> None:
    await _service(config_file, FakeSearcher(_many_records()), FakeChecker()).run(ResearchOptions(limit=2))

    searcher = FakeSearcher(_many_records())
    checker = FakeChecker()
    summary: ResearchSummary = await _service(config_file, searcher, checker).run(ResearchOptions(limit=1))

    assert searcher.calls == 1
    assert checker.checked == [f"{WEAK_DOI}.7", f"{WEAK_DOI}.8", f"{GOOD_DOI}.9"]
    assert (summary.kept, summary.total_kept) == (1, 3)


async def test_limit_higher_than_the_results_ends_without_searching_again(config_file: ConfigFile) -> None:
    await _service(config_file, FakeSearcher(_many_records()), FakeChecker()).run(ResearchOptions(limit=50))
    searcher = FakeSearcher(_many_records())

    summary: ResearchSummary = await _service(config_file, searcher, FakeChecker()).run(ResearchOptions(limit=50))

    assert (summary.kept, summary.total_kept) == (0, 4)
    assert searcher.calls == 0


async def test_workbook_shows_the_search_keywords(config_file: ConfigFile) -> None:
    await _service(config_file, FakeSearcher(_records()), FakeChecker()).run(ResearchOptions())
    rows: list[tuple[Any, ...]] = list(load_workbook(config_file.research.output_file)["research"].iter_rows(values_only=True))
    column: int = rows[0].index(get_research_labels(config_file.screening.output_language).search_keywords)
    assert [row[column] for row in rows[1:]] == ["<keywords>"] * 3


async def test_workbook_lists_every_record_in_search_order(config_file: ConfigFile) -> None:
    await _service(config_file, FakeSearcher(_records()), FakeChecker()).run(ResearchOptions())

    workbook = load_workbook(config_file.research.output_file)
    assert workbook.sheetnames == ["research", "accepted", "rejected", "_run_info"]
    rows: list[tuple[Any, ...]] = list(workbook["research"].iter_rows(values_only=True))
    
    assert [row[0] for row in rows[1:]] == ["Article 1", "Article 2", "Article 3"]
    run_info: dict[Any, Any] = dict(workbook["_run_info"].iter_rows(values_only=True)) # type: ignore
    assert run_info["Scopus query"] == QUERY
    assert run_info["Records in workbook"] == 3


async def test_without_source_check_records_with_a_doi_pass_unchecked(config_file: ConfigFile) -> None:
    summary: ResearchSummary = await _service(config_file, FakeSearcher(_records()), None).run(ResearchOptions())

    assert summary.status_counts[CandidateStatus.SOURCE_CHECKED] == 2
    assert summary.status_counts[CandidateStatus.NO_DOI] == 1


def _good_records(count: int) -> list[ScopusRecord]:
    return [make_record(number, f"{GOOD_DOI}.{number}") for number in range(1, count + 1)]


async def test_prescreen_decides_only_on_records_that_pass_the_source_check(config_file: ConfigFile) -> None:
    prescreener = FakePrescreener()
    summary: ResearchSummary = await _service(config_file, FakeSearcher(_records()), FakeChecker(), prescreener).run(ResearchOptions())

    assert prescreener.decided == [GOOD_DOI]
    assert summary.status_counts[CandidateStatus.PRESCREENED] == 1
    assert (summary.prompt_tokens, summary.completion_tokens) == (10, 2)


async def test_stored_decisions_are_reused_until_a_recheck_is_configured(config_file: ConfigFile) -> None:
    records: list[ScopusRecord] = _good_records(2)
    skipped: tuple[str, ...] = (f"{GOOD_DOI}.2",)
    await _service(config_file, FakeSearcher(records), FakeChecker(), FakePrescreener(skipped=skipped)).run(ResearchOptions())

    same = FakePrescreener()
    repeated: ResearchSummary = await _service(config_file, FakeSearcher(records), FakeChecker(), same).run(ResearchOptions())
    
    assert same.decided == []
    assert repeated.processed == 0
    assert repeated.status_counts[CandidateStatus.EXCLUDED] == 1

    checker = FakeChecker()
    changed = FakePrescreener(fingerprint="v2")
    kept: ResearchSummary = await _service(config_file, FakeSearcher(records), checker, changed).run(ResearchOptions())
    assert changed.decided == []
    assert kept.processed == 0

    redone: ResearchSummary = await _service(_with_recheck(config_file), FakeSearcher(records), checker, changed).run(ResearchOptions())
    assert len(changed.decided) == 2
    assert checker.checked == []
    assert redone.status_counts[CandidateStatus.PRESCREENED] == 2


async def test_stopping_after_the_search_keeps_earlier_decisions(config_file: ConfigFile) -> None:
    records: list[ScopusRecord] = _good_records(1)
    await _service(config_file, FakeSearcher(records), FakeChecker(), FakePrescreener()).run(ResearchOptions())
    summary: ResearchSummary = await _service(config_file, FakeSearcher(records), FakeChecker()).run(ResearchOptions())

    assert summary.processed == 0
    assert summary.status_counts[CandidateStatus.PRESCREENED] == 1


async def test_limit_does_not_count_articles_skipped_by_the_agent(config_file: ConfigFile) -> None:
    prescreener = FakePrescreener(skipped=(f"{GOOD_DOI}.1", f"{GOOD_DOI}.2"))
    summary: ResearchSummary = await _service(config_file, FakeSearcher(_good_records(6)), FakeChecker(), prescreener).run(ResearchOptions(limit=2))

    assert summary.kept == 2
    assert len(prescreener.decided) == 4


async def test_limit_decides_on_articles_that_only_passed_the_source_check(config_file: ConfigFile) -> None:
    await _service(config_file, FakeSearcher(_good_records(3)), FakeChecker()).run(ResearchOptions(limit=2))
    prescreener = FakePrescreener()
    summary: ResearchSummary = await _service(config_file, FakeSearcher(_good_records(3)), FakeChecker(), prescreener).run(ResearchOptions(limit=2))

    assert len(prescreener.decided) == 2
    assert summary.kept == 2


async def test_one_failed_decision_does_not_stop_the_run_and_is_retried(config_file: ConfigFile) -> None:
    failing: str = f"{GOOD_DOI}.1"
    summary: ResearchSummary = await _service(
        config_file, FakeSearcher(_good_records(2)), FakeChecker(), FakePrescreener(failing=(failing,))
    ).run(ResearchOptions())

    assert list(summary.errors) == [failing]
    assert summary.status_counts[CandidateStatus.SOURCE_CHECKED] == 1
    assert summary.status_counts[CandidateStatus.PRESCREENED] == 1

    retry = FakePrescreener()
    await _service(config_file, FakeSearcher(_good_records(2)), FakeChecker(), retry).run(ResearchOptions())
    assert retry.decided == [failing]


async def test_repeated_failures_stop_the_run_and_the_workbook_is_written(config_file: ConfigFile) -> None:
    failing: tuple[str, ...] = tuple(f"{GOOD_DOI}.{number}" for number in range(1, 6))
    service: ResearchService = _service(config_file, FakeSearcher(_good_records(5)), FakeChecker(), FakePrescreener(failing=failing))

    with pytest.raises(FatalLlmError, match="in a row"):
        await service.run(ResearchOptions())

    assert config_file.research.output_file.exists()


async def test_model_quota_stops_the_run_and_keeps_the_source_check(config_file: ConfigFile) -> None:
    summary: ResearchSummary = await _service(
        config_file, FakeSearcher(_good_records(3)), FakeChecker(), FakePrescreener(quota_after=1)
    ).run(ResearchOptions())

    assert summary.stopped_reason is not None and "Claude Code" in summary.stopped_reason
    checker = FakeChecker()
    prescreener = FakePrescreener()
    await _service(config_file, FakeSearcher(_good_records(3)), checker, prescreener).run(ResearchOptions())
    assert checker.checked == [f"{GOOD_DOI}.3"]
    assert prescreener.decided == [f"{GOOD_DOI}.2", f"{GOOD_DOI}.3"]


async def test_changed_source_filter_is_applied_to_saved_records(config_file: ConfigFile) -> None:
    await _service(config_file, FakeSearcher(_records()), FakeChecker()).run(ResearchOptions())
    rules = config_file.screening.source_check.model_copy(update={"min_citescore_percentile": None})
    relaxed: ConfigFile = config_file.model_copy(
        update={"screening": config_file.screening.model_copy(update={"source_check": rules})}
    )
    checker = FakeChecker()

    summary: ResearchSummary = await _service(relaxed, FakeSearcher(_records()), checker).run(ResearchOptions())

    assert checker.checked == []
    assert summary.status_counts[CandidateStatus.SOURCE_CHECKED] == 2


async def test_workbook_shows_the_decision_with_flagged_quotes(config_file: ConfigFile) -> None:
    prescreener = FakePrescreener(skipped=(GOOD_DOI,))
    await _service(config_file, FakeSearcher(_records()), FakeChecker(), prescreener).run(ResearchOptions())

    labels = get_research_labels(config_file.screening.output_language)
    rows: list[tuple[Any, ...]] = list(load_workbook(config_file.research.output_file)["research"].iter_rows(values_only=True))
    
    first: dict[str, Any] = dict(zip(rows[0], rows[1], strict=True))
    assert first[labels.decision] == "False"
    assert first[labels.reason] == "Because."
    assert "Invented" in first[labels.quotes] and labels.field_names[QuoteField.ABSTRACT] in first[labels.quotes]
    assert first[labels.flags] == labels.flag_texts[ResearchFlag.UNVERIFIED_QUOTES]
    assert rows[2][rows[0].index(labels.decision)] is None


def _ids(count: int) -> list[str]:
    return [f"{GOOD_DOI}.{number}" for number in range(1, count + 1)]


async def _download_run(config_file: ConfigFile, downloader: FakeDownloader | None, *, count: int = 3, limit: int = 100,
                        prescreener: FakePrescreener | None = None) -> ResearchSummary:
    return await _service(
        config_file, FakeSearcher(_good_records(count)), FakeChecker(), prescreener or FakePrescreener(), downloader
    ).run(ResearchOptions(limit=limit))


async def test_only_included_articles_are_downloaded_and_each_gets_a_status(config_file: ConfigFile) -> None:
    first, second, third, fourth = _ids(4)
    downloader = FakeDownloader(closed=(second,), broken=(third,))

    summary: ResearchSummary = await _download_run(
        config_file, downloader, count=4, prescreener=FakePrescreener(skipped=(fourth,))
    )

    assert downloader.fetched == [first, second, third]
    assert summary.downloaded == 1
    assert summary.openalex_remaining_usd == 0.42
    assert summary.status_counts == {
        CandidateStatus.DOWNLOADED: 1, CandidateStatus.NO_PDF: 1, CandidateStatus.DOWNLOAD_FAILED: 1,
        CandidateStatus.EXCLUDED: 1
    }


async def test_limit_counts_only_downloaded_articles(config_file: ConfigFile) -> None:
    downloader = FakeDownloader(closed=tuple(_ids(2)))
    summary: ResearchSummary = await _download_run(config_file, downloader, count=6, limit=2)

    assert summary.kept == 2
    assert downloader.fetched == _ids(4)


async def test_articles_included_by_an_earlier_run_are_downloaded_later(config_file: ConfigFile) -> None:
    await _download_run(config_file, None, limit=2)
    prescreener = FakePrescreener()
    downloader = FakeDownloader()
    summary: ResearchSummary = await _download_run(config_file, downloader, limit=2, prescreener=prescreener)

    assert prescreener.decided == []
    assert downloader.fetched == _ids(2)
    assert summary.kept == 2


async def test_second_run_downloads_only_files_missing_from_temp(config_file: ConfigFile) -> None:
    first, second, third = _ids(3)
    downloader = FakeDownloader(closed=(third,))
    await _download_run(config_file, downloader)
    repeated = FakeDownloader(files=downloader.files)
    summary: ResearchSummary = await _download_run(config_file, repeated)
    
    assert repeated.fetched == []
    assert summary.processed == 0
    incomplete = FakeDownloader(files={f"{first}.pdf"})
    await _download_run(config_file, incomplete)
    assert incomplete.fetched == [second]


async def test_openalex_budget_stops_the_run_and_the_next_run_continues(config_file: ConfigFile) -> None:
    downloader = FakeDownloader(quota_after=1)
    summary: ResearchSummary = await _download_run(config_file, downloader)
    assert summary.stopped_reason is not None and "OpenAlex" in summary.stopped_reason
    assert summary.status_counts[CandidateStatus.PRESCREENED] == 1

    prescreener = FakePrescreener()
    later = FakeDownloader(files=downloader.files)
    await _download_run(config_file, later, prescreener=prescreener)
    assert later.fetched == _ids(3)[1:]
    assert prescreener.decided == _ids(3)[2:]


async def test_server_error_keeps_the_article_for_the_next_run(config_file: ConfigFile) -> None:
    first: str = _ids(1)[0]
    downloader = FakeDownloader(failing=(first,))
    summary: ResearchSummary = await _download_run(config_file, downloader)
    assert list(summary.errors) == [first]
    assert summary.downloaded == 2

    retry = FakeDownloader(files=downloader.files)
    await _download_run(config_file, retry)
    assert retry.fetched == [first]


async def test_changed_criteria_decide_again_without_a_second_download(config_file: ConfigFile) -> None:
    first, second = _ids(2)
    downloader = FakeDownloader()
    await _download_run(config_file, downloader, count=2)

    later = FakeDownloader(files=downloader.files)
    summary: ResearchSummary = await _download_run(
        _with_recheck(config_file), later, count=2, prescreener=FakePrescreener(fingerprint="v2", skipped=(first,))
    )

    assert later.fetched == []
    assert summary.status_counts == {CandidateStatus.EXCLUDED: 1, CandidateStatus.DOWNLOADED: 1}


async def test_workbook_shows_the_pdf_its_license_and_a_warning(config_file: ConfigFile) -> None:
    await _download_run(config_file, FakeDownloader(), count=1)
    workbook = load_workbook(config_file.research.output_file)
    labels = get_research_labels(config_file.screening.output_language)
    rows: list[tuple[Any, ...]] = list(workbook["research"].iter_rows(values_only=True))
    
    row: dict[str, Any] = dict(zip(rows[0], rows[1], strict=True))
    assert f"{GOOD_DOI}.1.pdf (7" in row[labels.pdf] and labels.pdf_unconfirmed in row[labels.pdf]
    assert row[labels.pdf_license] == "gold, cc-by"
    run_info: dict[Any, Any] = dict(workbook["_run_info"].iter_rows(values_only=True)) # type: ignore
    
    assert run_info["PDFs downloaded in this run"] == 1
    assert run_info["OpenAlex budget left (USD)"] == 0.42
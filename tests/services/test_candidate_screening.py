"""The full assessment in research mode, and stopping on a used-up model limit in both modes."""

import hashlib
import json
from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import httpx2
import openai
import pymupdf
import pytest
from openpyxl import Workbook, load_workbook
from typer.testing import CliRunner

from screening_assistant.cli import app as cli
from screening_assistant.core.config import AppConfig, ConfigFile, load_config
from screening_assistant.core.errors import ArticleProcessingError, LlmError, QuotaExceededError
from screening_assistant.domain.assessment import Assessment, Confidence, Decision
from screening_assistant.domain.candidate import Candidate, CandidateStatus, ResearchSummary, ScopusRecord
from screening_assistant.domain.download import PdfDownload
from screening_assistant.domain.prescreen import PrescreenDecision
from screening_assistant.domain.result import ArticleResult, FlagCode, RunSummary, TokenUsage
from screening_assistant.domain.source import SourceInfo
from screening_assistant.llm.quota import quota_error
from screening_assistant.repositories.candidate_repository import JsonCandidateRepository, research_cache_dir
from screening_assistant.repositories.result_repository import JsonResultRepository
from screening_assistant.services import claude_code_assessor
from screening_assistant.services.candidate_screener import CandidateScreener
from screening_assistant.services.claude_cli import CliOutcome
from screening_assistant.services.claude_code_assessor import ClaudeCodeAssessor
from screening_assistant.services.research_service import ResearchOptions, ResearchService
from screening_assistant.services.screening_service import RunOptions, ScreeningService
from tests.conftest import ConfigWriter

FIRST, SECOND, THIRD = "10.1/a", "10.1/b", "10.1/c"
LIMIT_TEXT: str = "You've hit your limit · resets 3pm (Europe/Warsaw)"


def file_name(doi: str) -> str:
    return f"{doi.replace('/', '_')}.pdf"


class FakeSearcher:
    total_results: int | None = 3

    async def search(self, query: str) -> AsyncGenerator[ScopusRecord]:
        for doi in (FIRST, SECOND, THIRD):
            yield ScopusRecord(eid=doi, doi=doi, title=f"Article {doi}", abstract="Abstract.")


class FakePrescreener:
    fingerprint: str = "v1"

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, exc_type: type[BaseException] | None, exc_value: BaseException | None, traceback: TracebackType | None) -> None:
        return None

    async def decide(self, candidate: Candidate) -> PrescreenDecision:
        return PrescreenDecision(include=True, reason="Fits.", fingerprint=self.fingerprint)


class FakeDownloader:
    """Writes a real file into the temp folder."""

    remaining_usd: float | None = None

    def __init__(self, temp_dir: Path, *, is_confirmed: bool = True) -> None:
        self.temp_dir: Path = temp_dir
        self.is_confirmed: bool = is_confirmed
        self.fetched: list[str] = []

    def has_file(self, download: PdfDownload) -> bool:
        return (self.temp_dir / str(download.file_name)).is_file()

    async def fetch(self, candidate: Candidate) -> PdfDownload:
        doi: str = candidate.candidate_id
        self.fetched.append(doi)
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        (self.temp_dir / file_name(doi)).write_bytes(doi.encode())
        return PdfDownload(
            file_name=file_name(doi), sha256=hashlib.sha256(doi.encode()).hexdigest(), page_count=1,
            is_confirmed=self.is_confirmed
        )


class FakeAssessor:
    """Accepts every article except the rejected ones; can fail for some or run out of its limit."""

    def __init__(self, *, rejected: tuple[str, ...] = (), failing: tuple[str, ...] = (), quota_after: int | None = None,
                 reported_doi: str | None = None) -> None:
        self.rejected: tuple[str, ...] = tuple(file_name(doi) for doi in rejected)
        self.failing: tuple[str, ...] = tuple(file_name(doi) for doi in failing)
        self.quota_after: int | None = quota_after
        self.reported_doi: str | None = reported_doi
        self.assessed: list[str] = []

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, exc_type: type[BaseException] | None, exc_value: BaseException | None, traceback: TracebackType | None) -> None:
        return None

    async def assess(self, article_id: str, file_path: Path) -> ArticleResult:
        assert file_path.is_file()
        if self.quota_after is not None and len(self.assessed) >= self.quota_after:
            raise QuotaExceededError("Claude Code", datetime(2026, 12, 19, 15, tzinfo=UTC), "limit")
        if article_id in self.failing:
            raise ArticleProcessingError("no accepted assessment")
        self.assessed.append(article_id)
        decision: Decision = Decision.REJECTED if article_id in self.rejected else Decision.ACCEPTED
        
        return ArticleResult(
            article_id=article_id, file_path=str(file_path),
            file_sha256=hashlib.sha256(file_path.read_bytes()).hexdigest(), model="test-model",
            processed_at="2026-12-19T10:00:00+00:00", references_stripped=True,
            usage=TokenUsage(prompt_tokens=100, completion_tokens=20),
            assessment=Assessment(
                title=f"Title of {article_id}", publisher="Publisher", doi=self.reported_doi, summary="Summary.",
                decision=decision, decision_rationale="Because.", confidence=Confidence.HIGH
            )
        )


@pytest.fixture
def config_path(write_config: ConfigWriter, screening_section: dict[str, Any]) -> Path:
    research: dict[str, Any] = {"enabled": True, "query": "TITLE(<keywords>)", "output_file": "output/research.xlsx"}
    return write_config({"research": research, "screening": screening_section})


@pytest.fixture
def config_file(config_path: Path) -> ConfigFile:
    return load_config(config_path)


def _candidates(config_file: ConfigFile) -> JsonCandidateRepository:
    return JsonCandidateRepository(research_cache_dir(config_file.screening.resolved_cache_dir))


def _results(config_file: ConfigFile) -> JsonResultRepository:
    return JsonResultRepository(config_file.screening.resolved_cache_dir)


async def _run(config_file: ConfigFile, assessor: FakeAssessor | None, downloader: FakeDownloader | None = None, *,
               should_force: bool = False, limit: int = 100) -> ResearchSummary:
    screening: AppConfig = config_file.screening
    service = ResearchService(
        research=config_file.research, screening=screening, searcher=FakeSearcher(),
        repository=_candidates(config_file), prescreener=FakePrescreener(),
        downloader=downloader or FakeDownloader(screening.articles_dir),
        screener=CandidateScreener(screening, _results(config_file), assessor, should_force=should_force),
        on_progress=cli._print_candidate
    )
    return await service.run(ResearchOptions(limit=limit))


def _temp_files(config_file: ConfigFile) -> list[str]:
    return sorted(path.name for path in config_file.screening.articles_dir.iterdir())


def _workbook(config_file: ConfigFile) -> Workbook:
    return load_workbook(config_file.research.output_file)


async def test_downloaded_articles_are_assessed_and_their_pdfs_deleted(config_file: ConfigFile) -> None:
    summary: ResearchSummary = await _run(config_file, FakeAssessor(rejected=(SECOND,)))

    assert summary.status_counts == {CandidateStatus.ACCEPTED: 2, CandidateStatus.REJECTED: 1}
    assert (summary.assessed, summary.assessment_prompt_tokens, summary.assessment_completion_tokens) == (3, 300, 60)
    assert _temp_files(config_file) == []

    workbook: Workbook = _workbook(config_file)
    assert workbook.sheetnames == ["research", "accepted", "rejected", "_run_info"]
    assert workbook["accepted"].max_row == 3
    assert workbook["rejected"]["A2"].value == f"Title of {file_name(SECOND)}"


async def test_limit_counts_only_accepted_articles(config_file: ConfigFile) -> None:
    assessor = FakeAssessor(rejected=(FIRST,))
    summary: ResearchSummary = await _run(config_file, assessor, limit=2)

    assert (summary.kept, summary.total_kept) == (2, 2)
    assert assessor.assessed == [file_name(FIRST), file_name(SECOND), file_name(THIRD)]


async def test_limit_starts_from_zero_in_every_run_and_includes_waiting_pdfs(config_file: ConfigFile) -> None:
    await _run(config_file, FakeAssessor(), limit=1)
    await _run(config_file, FakeAssessor(quota_after=0))
    assert _temp_files(config_file) == [file_name(SECOND)]

    assessor = FakeAssessor()
    summary: ResearchSummary = await _run(config_file, assessor, limit=1)

    assert assessor.assessed == [file_name(SECOND)]
    assert (summary.kept, summary.total_kept) == (1, 2)


async def test_limit_also_applies_to_forced_assessments(config_file: ConfigFile) -> None:
    await _run(config_file, FakeAssessor())
    forced = FakeAssessor()
    await _run(config_file, forced, should_force=True, limit=1)
    assert forced.assessed == [file_name(FIRST)]


async def test_failed_article_does_not_use_up_the_limit(config_file: ConfigFile) -> None:
    assessor = FakeAssessor(failing=(FIRST,))
    summary: ResearchSummary = await _run(config_file, assessor, limit=1)
    assert (assessor.assessed, summary.kept) == ([file_name(SECOND)], 1)


async def test_accepted_article_with_a_lost_status_is_not_reported_or_counted_as_new(config_file: ConfigFile, capsys: pytest.CaptureFixture[str]) -> None:
    await _run(config_file, FakeAssessor(), limit=1)
    repository: JsonCandidateRepository = _candidates(config_file)
    accepted: Candidate | None = repository.find(FIRST)
    
    assert accepted is not None
    repository.save(accepted.model_copy(update={"status": CandidateStatus.SOURCE_CHECKED}))
    capsys.readouterr()

    assessor = FakeAssessor()
    summary: ResearchSummary = await _run(config_file, assessor, limit=1)
    printed: list[str] = [line.strip() for line in capsys.readouterr().out.splitlines()]
    assert (assessor.assessed, summary.kept, summary.total_kept) == ([file_name(SECOND)], 1, 2)
    assert [line.rsplit(maxsplit=1)[0] for line in printed] == ["accepted (already assessed)", "PDF downloaded", "accepted"]


@pytest.mark.parametrize("should_force", [False, True])
async def test_article_added_from_a_folder_is_recognised_by_its_doi(config_file: ConfigFile, tmp_path: Path, should_force: bool) -> None:
    folder: Path = tmp_path / "own"
    folder.mkdir()
    (folder / "own.pdf").write_bytes(b"own")
    config: AppConfig = config_file.screening.model_copy(
        update={"articles_dir": folder, "output_file": config_file.research.output_file}
    )
    results: JsonResultRepository = _results(config_file)
    await ScreeningService(config, FakeAssessor(reported_doi=FIRST), results).run(RunOptions())
    stored: ArticleResult | None = results.find("own.pdf")
    assert stored is not None
    results.save(stored.model_copy(update={"source": SourceInfo(doi=FIRST, is_doi_confirmed=True)}))

    assessor = FakeAssessor(reported_doi=FIRST if should_force else None)
    summary: ResearchSummary = await _run(config_file, assessor, limit=1, should_force=should_force)

    assert assessor.assessed == [file_name(FIRST if should_force else SECOND)]
    assert summary.kept == 1
    links: list[Any] = [row[-1].hyperlink.target for row in _workbook(config_file)["accepted"].iter_rows(min_row=2)] # type: ignore
    assert len(links) == (1 if should_force else 2)


async def test_second_run_neither_downloads_nor_assesses(config_file: ConfigFile) -> None:
    await _run(config_file, FakeAssessor())
    assessor = FakeAssessor()
    downloader = FakeDownloader(config_file.screening.articles_dir)
    summary: ResearchSummary = await _run(config_file, assessor, downloader)

    assert (assessor.assessed, downloader.fetched, summary.processed) == ([], [], 0)
    assert _workbook(config_file)["accepted"].max_row == 4


async def test_model_limit_keeps_the_pdf_for_the_next_run(config_file: ConfigFile) -> None:
    summary: ResearchSummary = await _run(config_file, FakeAssessor(quota_after=1))
    assert summary.stopped_reason is not None and "Claude Code" in summary.stopped_reason
    assert _temp_files(config_file) == [file_name(SECOND)]

    assessor = FakeAssessor()
    downloader = FakeDownloader(config_file.screening.articles_dir)
    await _run(config_file, assessor, downloader)
    assert assessor.assessed == [file_name(SECOND), file_name(THIRD)]
    assert downloader.fetched == [THIRD]


async def test_failed_assessment_keeps_the_pdf_and_is_retried(config_file: ConfigFile) -> None:
    summary: ResearchSummary = await _run(config_file, FakeAssessor(failing=(FIRST,)))
    assert list(summary.errors) == [FIRST]
    assert summary.status_counts[CandidateStatus.DOWNLOADED] == 1
    assert _temp_files(config_file) == [file_name(FIRST)]

    retry = FakeAssessor()
    await _run(config_file, retry)
    assert retry.assessed == [file_name(FIRST)]


async def test_changed_screening_settings_or_force_assess_again(config_file: ConfigFile) -> None:
    await _run(config_file, FakeAssessor())
    forced = FakeAssessor()
    await _run(config_file, forced, should_force=True)
    assert len(forced.assessed) == 3

    project = config_file.screening.project.model_copy(update={"topic": "Another topic"})
    changed: ConfigFile = config_file.model_copy(
        update={"screening": config_file.screening.model_copy(update={"project": project})}
    )
    again = FakeAssessor()
    await _run(changed, again)
    assert len(again.assessed) == 3


async def test_run_that_stops_after_the_download_keeps_stored_assessments(config_file: ConfigFile) -> None:
    await _run(config_file, FakeAssessor(), limit=2)
    downloader = FakeDownloader(config_file.screening.articles_dir)
    summary: ResearchSummary = await _run(config_file, None, downloader)

    assert summary.status_counts == {CandidateStatus.ACCEPTED: 2, CandidateStatus.DOWNLOADED: 1}
    assert downloader.fetched == [THIRD]


@pytest.mark.parametrize(
    ("reported_doi", "is_confirmed", "expected"),
    [
        ("https://doi.org/10.1/A", True, None), ("10.48550/arxiv.1", True, "10.48550/arxiv.1"), (None, False, ''),
        (None, True, None)
    ],
)
async def test_other_version_of_the_article_is_flagged(config_file: ConfigFile, reported_doi: str | None, is_confirmed: bool,
                                                       expected: str | None) -> None:
    downloader = FakeDownloader(config_file.screening.articles_dir, is_confirmed=is_confirmed)
    await _run(config_file, FakeAssessor(reported_doi=reported_doi), downloader, limit=1)

    stored: ArticleResult | None = _results(config_file).find(file_name(FIRST))
    assert stored is not None
    details: list[str] = [flag.detail for flag in stored.flags if flag.code == FlagCode.OTHER_VERSION]
    assert details == ([] if expected is None else [expected])


async def test_rebuild_excel_restores_the_research_workbook(config_path: Path, config_file: ConfigFile) -> None:
    await _run(config_file, FakeAssessor(rejected=(SECOND,)))
    config_file.research.output_file.unlink()
    result = CliRunner().invoke(cli.app, ["rebuild-excel", str(config_path)])

    assert result.exit_code == 0, result.output
    workbook: Workbook = _workbook(config_file)
    assert (workbook["research"].max_row, workbook["accepted"].max_row, workbook["rejected"].max_row) == (4, 3, 2)
    run_info: dict[Any, Any] = dict(workbook["_run_info"].iter_rows(values_only=True)) # type: ignore
    assert run_info["Counted for this query so far"] == 2
    assert not config_file.screening.output_file.exists()


def test_rebuild_excel_before_the_first_run_writes_nothing(config_path: Path, config_file: ConfigFile) -> None:
    result = CliRunner().invoke(cli.app, ["rebuild-excel", str(config_path)])

    assert result.exit_code == cli.EXIT_USAGE_ERROR
    assert not config_file.research.output_file.exists()


async def test_model_limit_stops_plain_screening_after_the_finished_articles(write_config: ConfigWriter, screening_section: dict[str, Any]) -> None:
    config: AppConfig = load_config(write_config({"screening": screening_section})).screening
    config.articles_dir.mkdir()
    for doi in (FIRST, SECOND, THIRD):
        (config.articles_dir / file_name(doi)).write_bytes(doi.encode())

    summary: RunSummary = await ScreeningService(
        config, FakeAssessor(quota_after=1), JsonResultRepository(config.resolved_cache_dir)
    ).run(RunOptions())

    assert summary.stopped_reason is not None and "Claude Code" in summary.stopped_reason
    assert (summary.processed, summary.errors) == (1, {})
    run_info: dict[Any, Any] = dict(load_workbook(config.output_file)["_run_info"].iter_rows(values_only=True)) # type: ignore
    assert run_info["Stopped"] == summary.stopped_reason


@pytest.mark.parametrize(
    ("content", "language", "should_force", "expected_cached"),
    [
        (b"old", "pl", False, 1),
        (b"new", "pl", False, 0),
        (b"old", "en", False, 0),
        (b"old", "pl", True, 0)
    ],
    ids=["unchanged", "file changed", "settings changed", "forced"]
)
async def test_plain_screening_reuses_only_a_current_result(write_config: ConfigWriter, screening_section: dict[str, Any], content: bytes,
                                                            language: str, should_force: bool, expected_cached: int) -> None:
    config: AppConfig = load_config(write_config({"screening": screening_section})).screening
    config.articles_dir.mkdir()
    pdf_path: Path = config.articles_dir / file_name(FIRST)
    pdf_path.write_bytes(b"old")
    results = JsonResultRepository(config.resolved_cache_dir)
    await ScreeningService(config, FakeAssessor(), results).run(RunOptions())

    pdf_path.write_bytes(content)
    changed: AppConfig = config.model_copy(update={"output_language": language})
    summary: RunSummary = await ScreeningService(changed, FakeAssessor(), results).run(RunOptions(should_force=should_force))

    assert (summary.from_cache, summary.processed) == (expected_cached, 1 - expected_cached)


async def test_claude_code_limit_is_recognised_in_the_full_assessment(config_path: Path, config_file: ConfigFile, tmp_path: Path,
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    async def run(command: list[str], prompt: str, work_dir: Path, timeout: float) -> CliOutcome:
        server: dict[str, Any] = json.loads((work_dir / "mcp.json").read_text(encoding="utf-8"))["mcpServers"]["screening"]
        assert server["args"][-2:] == ["--config", str(config_path.resolve())]
        return CliOutcome(1, {"is_error": True, "result": LIMIT_TEXT}, '')

    monkeypatch.setattr(claude_code_assessor, "run_claude", run)
    monkeypatch.setattr(claude_code_assessor, "find_claude_executable", lambda name: name)
    pdf_path: Path = tmp_path / "article.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page().insert_textbox((50, 80, 545, 300), "Some text of the article. " * 8)
        pdf.save(pdf_path)

    async with ClaudeCodeAssessor(config_file.screening, config_path, _results(config_file)) as assessor:
        with pytest.raises(QuotaExceededError) as caught:
            await assessor.assess("article.pdf", pdf_path)

    assert caught.value.retry_at is not None


def test_openai_limits_are_recognised_and_other_errors_are_not() -> None:
    request = httpx2.Request("POST", "https://api.openai.com/v1/chat/completions")
    response = httpx2.Response(429, headers={"retry-after": "60"}, request=request)
    error = LlmError("failed")
    assert quota_error(error) is None

    error.__cause__ = openai.RateLimitError("rate limited", response=response, body=None)
    limited: QuotaExceededError | None = quota_error(error)
    assert limited is not None and "OpenAI" in limited.service and limited.retry_at is not None

    error.__cause__ = openai.RateLimitError("insufficient_quota", response=response, body=None)
    empty: QuotaExceededError | None = quota_error(error)
    assert empty is not None and "credit" in empty.detail
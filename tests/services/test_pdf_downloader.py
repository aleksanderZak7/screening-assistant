"""Looking an article up in OpenAlex, downloading its PDF and rejecting unusable files."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx2
import pymupdf
import pytest

from screening_assistant.core.errors import ConfigError, DownloadError, QuotaExceededError
from screening_assistant.domain.candidate import Candidate, ScopusRecord
from screening_assistant.domain.download import DownloadFailure, PdfDownload
from screening_assistant.services.pdf_downloader import OpenAlexDownloader, pdf_file_name
from screening_assistant.sources.openalex import MAX_RATE_LIMIT_WAITS, OpenAlexClient

API_KEY: str = "test-key"
TITLE: str = "A sufficiently long article title for the check"
CANDIDATE = Candidate(record=ScopusRecord(eid='1', doi="10.1000/a(b)", title=TITLE), updated_at="2026-12-18")
BUDGET: dict[str, str] = {"x-ratelimit-remaining-usd": "0.5", "x-ratelimit-reset": "3600"}
EMPTY_BUDGET: dict[str, str] = {"x-ratelimit-remaining-usd": "0.001", "x-ratelimit-reset": "3600"}

Handler = Callable[[httpx2.Request], httpx2.Response]


def make_pdf(text: str, *, password: str | None = None) -> bytes:
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((50, 80), text)
        if password is None:
            return pdf.tobytes()
        return pdf.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw=password, owner_pw=password)


def work_response(*, has_pdf: bool = True, headers: dict[str, str] | None = None) -> httpx2.Response:
    payload: dict[str, Any] = {
        "id": "https://openalex.org/W123",
        "has_content": {"pdf": has_pdf},
        "open_access": {"oa_status": "gold"},
        "best_oa_location": {"license": "cc-by"} if has_pdf else None
    }
    return httpx2.Response(200, json=payload, headers=headers or BUDGET)


class FakeOpenAlex:
    """Answers the lookup with `work` and the download with `files` in turn (the last one repeats)."""

    def __init__(self, *files: httpx2.Response, work: httpx2.Response | None = None) -> None:
        self.files: list[httpx2.Response] = list(files)
        self.work: httpx2.Response = work if work is not None else work_response()
        self.requests: list[httpx2.Request] = []
        self.delays: list[float] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        if request.url.host == "api.openalex.org":
            return self.work
        return self.files.pop(0) if len(self.files) > 1 else self.files[0]

    async def sleep(self, seconds: float) -> None:
        self.delays.append(seconds)

    async def fetch(self, target_dir: Path, *, max_pdf_mb: float = 1.0) -> PdfDownload:
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(self)) as http:
            client = OpenAlexClient(http, API_KEY, sleep=self.sleep)
            return await OpenAlexDownloader(client, target_dir, max_pdf_mb).fetch(CANDIDATE)


def pdf_response(content: bytes) -> httpx2.Response:
    return httpx2.Response(200, content=content, headers=BUDGET)


async def test_pdf_is_saved_with_its_details_and_the_key_stays_out_of_the_url(tmp_path: Path) -> None:
    api = FakeOpenAlex(pdf_response(make_pdf(TITLE)))

    download: PdfDownload = await api.fetch(tmp_path)

    assert download.file_name == pdf_file_name("10.1000/a(b)")
    assert [path.name for path in tmp_path.iterdir()] == [download.file_name]
    assert (download.open_access_status, download.license, download.page_count) == ("gold", "cc-by", 1)
    assert download.is_confirmed is True
    assert [str(request.url).split('?')[0] for request in api.requests] == [
        "https://api.openalex.org/works/doi:10.1000/a%28b%29", "https://content.openalex.org/works/W123.pdf"
    ]
    assert all(request.headers["Authorization"] == f"Bearer {API_KEY}" for request in api.requests)
    assert all(API_KEY not in str(request.url) for request in api.requests)


@pytest.mark.parametrize(("text", "expected"), [
        ("Another article altogether, not the one we want", False),
        ("A new title, https://doi.org/10.1000/A(b)", True),
        ('', None)
    ])
async def test_pdf_is_confirmed_by_its_doi_and_kept_when_unconfirmed(tmp_path: Path, text: str, expected: bool | None) -> None:
    download: PdfDownload = await FakeOpenAlex(pdf_response(make_pdf(text))).fetch(tmp_path)

    assert download.file_name is not None
    assert download.is_confirmed is expected


@pytest.mark.parametrize(
    ("content", "failure"),
    [
        (b"<html>Please log in</html>", DownloadFailure.NOT_PDF),
        (b'', DownloadFailure.NOT_PDF),
        (b"%PDF-1.7 and nothing more", DownloadFailure.UNREADABLE),
        (make_pdf(TITLE, password="secret"), DownloadFailure.UNREADABLE),
        (b"%PDF-" + b'0' * 1024 * 1024, DownloadFailure.TOO_LARGE)
    ],
    ids=["html", "empty", "damaged", "password", "too large"]
)
async def test_unusable_file_is_rejected_and_deleted(tmp_path: Path, content: bytes, failure: DownloadFailure) -> None:
    download: PdfDownload = await FakeOpenAlex(pdf_response(content)).fetch(tmp_path)

    assert download.failure == failure
    assert download.file_name is None
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("work", [work_response(has_pdf=False), httpx2.Response(404, headers=BUDGET)], ids=["closed", "unknown"])
async def test_article_without_a_pdf_costs_no_download(tmp_path: Path, work: httpx2.Response) -> None:
    api = FakeOpenAlex(pdf_response(b''), work=work)

    download: PdfDownload = await api.fetch(tmp_path)

    assert (download.file_name, download.failure) == (None, None)
    assert len(api.requests) == 1


async def test_used_up_budget_stops_before_the_download(tmp_path: Path) -> None:
    api = FakeOpenAlex(pdf_response(b''), work=work_response(headers=EMPTY_BUDGET))

    with pytest.raises(QuotaExceededError, match="budget") as caught:
        await api.fetch(tmp_path)

    assert caught.value.retry_at is not None
    assert len(api.requests) == 1


async def test_rate_limit_with_budget_left_is_waited_out(tmp_path: Path) -> None:
    limited = httpx2.Response(429, headers={**BUDGET, "Retry-After": "200"})
    api = FakeOpenAlex(limited, pdf_response(make_pdf(TITLE)))

    download: PdfDownload = await api.fetch(tmp_path)

    assert download.file_name is not None
    assert api.delays == [200.0]


async def test_rate_limit_that_does_not_pass_stops_the_run(tmp_path: Path) -> None:
    api = FakeOpenAlex(httpx2.Response(429, headers=BUDGET))

    with pytest.raises(QuotaExceededError, match="rate limit"):
        await api.fetch(tmp_path)

    assert len(api.delays) == MAX_RATE_LIMIT_WAITS


@pytest.mark.parametrize("status", [302, 404, 500])
async def test_unexpected_answer_can_be_retried_and_leaves_no_file(tmp_path: Path, status: int) -> None:
    api = FakeOpenAlex(httpx2.Response(status, headers={**BUDGET, "Location": "http://example.org/file.pdf"}))

    with pytest.raises(DownloadError):
        await api.fetch(tmp_path)

    assert len(api.requests) == 2
    assert list(tmp_path.iterdir()) == []


async def test_rejected_key_is_a_config_error_without_the_key(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as caught:
        await FakeOpenAlex(pdf_response(b''), work=httpx2.Response(401)).fetch(tmp_path)

    assert API_KEY not in str(caught.value)


def test_file_names_are_safe_and_distinct() -> None:
    names: set[str] = {pdf_file_name("10.1/a:b"), pdf_file_name("10.1/a_b"), pdf_file_name("10.1/" + 'x' * 300)}

    assert len(names) == 3
    assert all(len(name) < 100 and '/' not in name and ':' not in name for name in names)


async def test_has_file_notices_a_missing_or_changed_pdf(tmp_path: Path) -> None:
    download: PdfDownload = await FakeOpenAlex(pdf_response(make_pdf(TITLE))).fetch(tmp_path)
    assert download.file_name is not None
    async with httpx2.AsyncClient() as http:
        downloader = OpenAlexDownloader(OpenAlexClient(http, API_KEY), tmp_path, 1.0)

        assert downloader.has_file(download)
        (tmp_path / download.file_name).write_bytes(b"changed")
        assert not downloader.has_file(download)
        (tmp_path / download.file_name).unlink()
        assert not downloader.has_file(download)
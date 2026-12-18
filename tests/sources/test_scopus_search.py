"""Scopus Search: parsing records and pages, cursor paging, missing abstracts and API errors."""

import json
from typing import Any

import httpx2
import pytest

from screening_assistant.core.errors import ConfigError, QuotaExceededError
from screening_assistant.domain.candidate import ScopusRecord
from screening_assistant.sources.scopus_search import ScopusSearchClient, SearchPage, parse_page, parse_record

QUERY: str = "TITLE-ABS-KEY(<keyword 1> AND <keyword 2>)"


def make_entry(number: int, *, doi: str | None = "10.1000/ABC.{n}", abstract: str | None = "An abstract.") -> dict[str, Any]:
    entry: dict[str, Any] = {
        "eid": f"2-s2.0-{number}",
        "dc:title": f"Article {number}",
        "prism:publicationName": "Journal of Tests",
        "prism:coverDate": "2024-05-01",
        "subtypeDescription": "Article",
        "prism:aggregationType": "Journal",
        "prism:issn": "12345678",
        "prism:eIssn": "87654321",
        "openaccessFlag": True,
        "authkeywords": "<keyword 1> | <keyword 2> | ",
        "link": [
            {"@ref": "self", "@href": "https://api.elsevier.com/x"},
            {"@ref": "scopus", "@href": f"https://www.scopus.com/record/{number}"}
        ]
    }
    if doi is not None:
        entry["prism:doi"] = doi.format(n=number)
    if abstract is not None:
        entry["dc:description"] = abstract
    return entry


def make_payload(entries: list[dict[str, Any]], total: int, next_cursor: str | None = "NEXT") -> dict[str, Any]:
    results: dict[str, Any] = {"opensearch:totalResults": str(total), "entry": entries}
    if next_cursor is not None:
        results["cursor"] = {"@current": '*', "@next": next_cursor}
    return {"search-results": results}


async def no_sleep(seconds: float) -> None:
    return None


def test_parse_record_reads_every_field() -> None:
    record: ScopusRecord | None = parse_record(make_entry(1))

    assert record is not None
    assert record.eid == "2-s2.0-1"
    assert record.doi == "10.1000/abc.1"
    assert record.title == "Article 1"
    assert record.abstract == "An abstract."
    assert record.keywords == ("<keyword 1>", "<keyword 2>")
    assert record.venue == "Journal of Tests"
    assert record.year == 2024
    assert record.document_type == "Article"
    assert record.aggregation_type == "Journal"
    assert record.issns == ("12345678", "87654321")
    assert record.is_open_access is True
    assert record.scopus_url == "https://www.scopus.com/record/1"


def test_record_without_doi_is_identified_by_eid() -> None:
    record: ScopusRecord | None = parse_record(make_entry(7, doi=None))

    assert record is not None
    assert record.doi is None
    assert record.candidate_id == "eid:2-s2.0-7"


def test_placeholder_entry_of_an_empty_result_is_skipped() -> None:
    page: SearchPage = parse_page(make_payload([{"@_fa": "true", "error": "Result set was empty"}], 0))

    assert page.records == ()
    assert page.total_results == 0
    assert page.next_cursor is None


def _client(handler: Any) -> tuple[ScopusSearchClient, httpx2.AsyncClient]:
    http = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    return ScopusSearchClient(http, "test-key", sleep=no_sleep), http


async def _collect(client: ScopusSearchClient, max_results: int) -> list[ScopusRecord]:
    return [record async for record in client.search(QUERY, max_results)]


async def test_search_follows_the_cursor_until_max_results() -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        cursor: str = request.url.params["cursor"]
        start: int = 0 if cursor == '*' else 25
        entries: list[dict[str, Any]] = [make_entry(start + index) for index in range(25)]
        return httpx2.Response(200, json=make_payload(entries, total=577, next_cursor=f"after-{start}"))

    client, http = _client(handler)
    async with http:
        records: list[ScopusRecord] = await _collect(client, 30)

    assert len(records) == 30
    assert [request.url.params["count"] for request in requests] == ["25", '5']
    assert requests[0].url.params["view"] == "COMPLETE"
    assert requests[0].url.params["cursor"] == '*'
    assert requests[1].url.params["cursor"] == "after-0"
    assert requests[0].headers["X-ELS-APIKey"] == "test-key"
    assert client.total_results == 577


async def test_search_stops_when_scopus_has_no_more_records() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=make_payload([make_entry(1), make_entry(2)], total=2, next_cursor=None))

    client, http = _client(handler)
    async with http:
        records: list[ScopusRecord] = await _collect(client, 200)

    assert [record.eid for record in records] == ["2-s2.0-1", "2-s2.0-2"]


async def test_first_page_without_abstracts_means_no_institutional_access() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=make_payload([make_entry(1, abstract=None)], total=1, next_cursor=None))

    client, http = _client(handler)
    async with http:
        with pytest.raises(ConfigError, match="no abstracts"):
            await _collect(client, 10)


async def test_rejected_key_is_a_config_error() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(401, json={"error": "invalid"})

    client, http = _client(handler)
    async with http:
        with pytest.raises(ConfigError, match="rejected the key"):
            await _collect(client, 10)


async def test_used_up_quota_stops_with_the_reset_time() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        headers: dict[str, str] = {"X-ELS-Status": "QUOTA_EXCEEDED - Quota Exceeded", "X-RateLimit-Reset": "1797925292"}
        return httpx2.Response(429, headers=headers, content=json.dumps({}).encode())

    client, http = _client(handler)
    async with http:
        with pytest.raises(QuotaExceededError) as caught:
            await _collect(client, 10)

    assert caught.value.service == "Scopus Search"
    assert caught.value.retry_at is not None
    assert int(caught.value.retry_at.timestamp()) == 1797925292
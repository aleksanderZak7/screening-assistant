"""Elsevier Scopus Search API (view=COMPLETE): records with abstract and author keywords for research mode."""

import asyncio
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from typing import Any

import httpx2

from screening_assistant.core.errors import ConfigError, SourceLookupError
from screening_assistant.domain.candidate import ScopusRecord
from screening_assistant.sources.crossref import normalize_doi
from screening_assistant.sources.rate_limits import Sleep, get_with_backoff, raise_for_quota
from screening_assistant.sources.scopus import HTTP_AUTH_ERRORS, HTTP_OK, as_list

SCOPUS_SEARCH_URL: str = "https://api.elsevier.com/content/search/scopus"
# view=COMPLETE allows at most 25 records per request.
PAGE_SIZE: int = 25
FIRST_CURSOR: str = '*'
SCOPUS_RECORD_LINK: str = "scopus"
KEYWORD_SEPARATOR: str = '|'
YEAR_LENGTH: int = 4


@dataclass(frozen=True)
class SearchPage:
    records: tuple[ScopusRecord, ...]
    total_results: int
    next_cursor: str | None


def _year(cover_date: Any) -> int | None:
    text: str = str(cover_date or '')
    return int(text[:YEAR_LENGTH]) if text[:YEAR_LENGTH].isdigit() else None


def _keywords(value: Any) -> tuple[str, ...]:
    """Author keywords come as one string: "first | second | third"."""
    if not isinstance(value, str):
        return ()
    return tuple(keyword.strip() for keyword in value.split(KEYWORD_SEPARATOR) if keyword.strip())


def _issns(entry: dict[str, Any]) -> tuple[str, ...]:
    values: list[str] = [str(entry[key]).strip() for key in ("prism:issn", "prism:eIssn") if entry.get(key)]
    return tuple(dict.fromkeys(value for value in values if value))


def _record_url(entry: dict[str, Any]) -> str | None:
    for link in as_list(entry.get("link")):
        if isinstance(link, dict) and link.get("@ref") == SCOPUS_RECORD_LINK:
            return link.get("@href")
    return None


def _is_open_access(entry: dict[str, Any]) -> bool | None:
    flag: Any = entry.get("openaccessFlag")
    if isinstance(flag, bool):
        return flag
    if isinstance(flag, str) and flag.lower() in ("true", "false"):
        return flag.lower() == "true"
    return None


def _text(value: Any) -> str | None:
    text: str = str(value).strip() if value is not None else ''
    return text or None


def parse_record(entry: dict[str, Any]) -> ScopusRecord | None:
    """One Scopus Search entry, or None for the placeholder entry of an empty result."""
    eid: str | None = _text(entry.get("eid"))
    if entry.get("error") or eid is None:
        return None
    doi: str | None = _text(entry.get("prism:doi"))
    return ScopusRecord(
        eid=eid,
        doi=normalize_doi(doi) if doi else None,
        title=_text(entry.get("dc:title")) or '',
        abstract=_text(entry.get("dc:description")),
        keywords=_keywords(entry.get("authkeywords")),
        venue=_text(entry.get("prism:publicationName")),
        year=_year(entry.get("prism:coverDate")),
        document_type=_text(entry.get("subtypeDescription")),
        aggregation_type=_text(entry.get("prism:aggregationType")),
        issns=_issns(entry),
        is_open_access=_is_open_access(entry),
        scopus_url=_record_url(entry)
    )


def parse_page(payload: dict[str, Any]) -> SearchPage:
    results: dict[str, Any] = payload.get("search-results") or {}
    parsed: list[ScopusRecord | None] = [
        parse_record(entry) for entry in as_list(results.get("entry")) if isinstance(entry, dict)
    ]
    records: tuple[ScopusRecord, ...] = tuple(record for record in parsed if record is not None)
    try:
        total: int = int(results.get("opensearch:totalResults") or 0)
    except (TypeError, ValueError):
        total = 0
    next_cursor: str | None = (results.get("cursor") or {}).get("@next") if records else None
    return SearchPage(records=records, total_results=total, next_cursor=next_cursor)


class ScopusSearchClient:
    """Pages through one Scopus query with a cursor; Search shares the weekly quota of the API key."""

    def __init__(self, http: httpx2.AsyncClient, api_key: str, sleep: Sleep = asyncio.sleep) -> None:
        self.http: httpx2.AsyncClient = http
        self.headers: dict[str, str] = {"X-ELS-APIKey": api_key, "Accept": "application/json"}
        self.sleep: Sleep = sleep
        self.total_results: int | None = None

    async def fetch_page(self, query: str, cursor: str, count: int) -> SearchPage:
        """One page of results.

        Raises:
            ConfigError: When the key is rejected, or the response has no abstracts (no institutional access).
            QuotaExceededError: When the weekly quota is used up.
            SourceLookupError: On network errors or unexpected responses.
        """
        params: dict[str, str | int] = {
            "query": query,
            "cursor": cursor,
            "count": count,
            "view": "COMPLETE",
            "sort": "relevancy"
        }
        try:
            response: httpx2.Response = await get_with_backoff(
                self.http, SCOPUS_SEARCH_URL, params=params, headers=self.headers, sleep=self.sleep
            )
        except httpx2.HTTPError as e:
            raise SourceLookupError(f"Scopus Search request failed: {e}") from e
        if response.status_code in HTTP_AUTH_ERRORS:
            raise ConfigError(
                f"Scopus Search rejected the key (HTTP {response.status_code}): view=COMPLETE needs your "
                "institution's network or an institutional token"
            )
        raise_for_quota(response, "Scopus Search")
        if response.status_code != HTTP_OK:
            raise SourceLookupError(f"Scopus Search returned HTTP {response.status_code}: {response.text[:200]}")
        return parse_page(response.json())

    async def search(self, query: str, max_results: int | None) -> AsyncGenerator[ScopusRecord]:
        """Yield up to max_results records (None: all) in relevance order; total_results is set after the first page.

        Raises:
            ConfigError: When the first page has records but none of them has an abstract - view=COMPLETE is
                not available to this key outside the institution's network.
            QuotaExceededError, SourceLookupError: As in fetch_page.
        """
        cursor: str | None = FIRST_CURSOR
        yielded: int = 0
        is_first_page: bool = True
        while cursor is not None and (max_results is None or yielded < max_results):
            count: int = PAGE_SIZE if max_results is None else min(PAGE_SIZE, max_results - yielded)
            page: SearchPage = await self.fetch_page(query, cursor, count)
            if is_first_page:
                self.total_results = page.total_results
                if page.records and not any(record.abstract for record in page.records):
                    raise ConfigError(
                        "Scopus returned no abstracts: view=COMPLETE needs your institution's network (or an "
                        "institutional token); research mode cannot prescreen without abstracts"
                    )
                is_first_page = False
            for record in page.records[:count]:
                yield record
                yielded += 1
            cursor = page.next_cursor
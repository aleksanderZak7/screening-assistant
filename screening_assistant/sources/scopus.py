"""Elsevier Scopus Serial Title API (view=CITESCORE): CiteScore and rank / percentile per subject area."""

import asyncio
from dataclasses import dataclass
from typing import Any

import httpx2

from screening_assistant.core.errors import ConfigError, SourceLookupError
from screening_assistant.domain.source import SubjectRank
from screening_assistant.sources.rate_limits import Sleep, get_with_backoff, raise_for_quota

SERIAL_TITLE_URL: str = "https://api.elsevier.com/content/serial/title/issn/"
COMPLETE_STATUS: str = "Complete"
ALL_DOCUMENTS: str = "all"
SCOPUS_SOURCE_LINK: str = "scopus-source"
HTTP_OK: int = 200
HTTP_NOT_FOUND: int = 404
# The key is missing, invalid or not entitled to the API (often: not on the institution's network).
HTTP_AUTH_ERRORS: frozenset[int] = frozenset({401, 403})


@dataclass(frozen=True)
class ScopusSerial:
    title: str | None
    url: str | None
    aggregation_type: str | None
    citescore: float | None
    citescore_year: int | None
    subject_ranks: tuple[SubjectRank, ...]


def as_list(value: Any) -> list[Any]:
    """Elsevier JSON gives a single object instead of a one-item list."""
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _to_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _scopus_url(entry: dict[str, Any]) -> str | None:
    for link in as_list(entry.get("link")):
        if isinstance(link, dict) and link.get("@ref") == SCOPUS_SOURCE_LINK:
            return link.get("@href")
    return None


def _latest_complete_year(entries: list[Any]) -> dict[str, Any] | None:
    """The newest CiteScore year with status Complete (an In-Progress year is a partial tracker)."""
    complete: list[dict[str, Any]] = [
        item for item in entries if isinstance(item, dict) and item.get("@status") == COMPLETE_STATUS
    ]
    candidates: list[dict[str, Any]] = complete or [item for item in entries if isinstance(item, dict)]
    return max(candidates, key=lambda item: _to_int(item.get("@year")) or 0, default=None)


def _all_documents_info(year_info: dict[str, Any]) -> dict[str, Any]:
    information: list[Any] = as_list(year_info.get("citeScoreInformationList"))
    records: list[Any] = as_list(information[0].get("citeScoreInfo")) if information else []
    for record in records:
        if isinstance(record, dict) and record.get("docType") == ALL_DOCUMENTS:
            return record
    return records[0] if records and isinstance(records[0], dict) else {}


def parse_serial(entry: dict[str, Any]) -> ScopusSerial:
    subjects: dict[str, str] = {
        str(area.get("@code")): str(area.get('$'))
        for area in as_list(entry.get("subject-area"))
        if isinstance(area, dict)
    }
    year_info: dict[str, Any] | None = _latest_complete_year(
        as_list((entry.get("citeScoreYearInfoList") or {}).get("citeScoreYearInfo"))
    )
    info: dict[str, Any] = _all_documents_info(year_info) if year_info else {}
    ranks: list[SubjectRank] = []
    for item in as_list(info.get("citeScoreSubjectRank")):
        rank: int | None = _to_int(item.get("rank"))
        percentile: int | None = _to_int(item.get("percentile"))
        if rank is not None and percentile is not None:
            code: str = str(item.get("subjectCode"))
            ranks.append(SubjectRank(subject=subjects.get(code, code), rank=rank, percentile=percentile))
    return ScopusSerial(
        title=entry.get("dc:title"),
        url=_scopus_url(entry),
        aggregation_type=entry.get("prism:aggregationType"),
        citescore=_to_float(info.get("citeScore")),
        citescore_year=_to_int(year_info.get("@year")) if year_info else None,
        subject_ranks=tuple(sorted(ranks, key=lambda rank: -rank.percentile))
    )


class ScopusClient:
    def __init__(self, http: httpx2.AsyncClient, api_key: str, sleep: Sleep = asyncio.sleep) -> None:
        self.http: httpx2.AsyncClient = http
        self.headers: dict[str, str] = {"X-ELS-APIKey": api_key, "Accept": "application/json"}
        self.sleep: Sleep = sleep

    async def fetch(self, issn: str) -> ScopusSerial | None:
        """Return the serial title, or None when Scopus does not index this ISSN.

        Raises:
            ConfigError: When the API key is rejected (every lookup would fail).
            QuotaExceededError: When the weekly quota of the key is used up (the run stops).
            SourceLookupError: On network errors or unexpected responses.
        """
        try:
            response: httpx2.Response = await get_with_backoff(
                self.http, SERIAL_TITLE_URL + issn, params={"view": "CITESCORE"}, headers=self.headers,
                sleep=self.sleep
            )
        except httpx2.HTTPError as e:
            raise SourceLookupError(f"Scopus request failed: {e}") from e
        if response.status_code in HTTP_AUTH_ERRORS:
            raise ConfigError(
                f"Scopus API rejected the key (HTTP {response.status_code}): check SCOPUS_API_KEY and whether "
                "your institution's network or entitlement is required"
            )
        raise_for_quota(response, "Scopus Serial Title")
        if response.status_code == HTTP_NOT_FOUND:
            return None
        if response.status_code != HTTP_OK:
            raise SourceLookupError(f"Scopus returned HTTP {response.status_code}")
        entries: list[Any] = as_list((response.json().get("serial-metadata-response") or {}).get("entry"))
        if not entries or not isinstance(entries[0], dict) or entries[0].get("error"):
            return None
        return parse_serial(entries[0])
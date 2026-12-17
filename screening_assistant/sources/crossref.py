"""Crossref REST API: publication type, venue, ISSN, retractions and preprint relations of a DOI."""

import asyncio
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import httpx2

from screening_assistant.core.errors import SourceLookupError
from screening_assistant.sources.rate_limits import Sleep, get_with_backoff, raise_for_quota

CROSSREF_WORKS_URL: str = "https://api.crossref.org/works/"
CLIENT_NAME: str = "screening-assistant/0.2"
DOI_PREFIX: re.Pattern[str] = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.IGNORECASE)
HTTP_OK: int = 200
HTTP_NOT_FOUND: int = 404


@dataclass(frozen=True)
class CrossrefWork:
    doi: str
    title: str | None
    work_type: str | None
    subtype: str | None
    venue: str | None
    publisher: str | None
    year: int | None
    issns: tuple[str, ...]
    is_retracted: bool
    published_version_doi: str | None


def normalize_doi(doi: str) -> str:
    """Lower-case DOI without a resolver prefix or trailing punctuation."""
    return DOI_PREFIX.sub('', doi.strip()).rstrip(".,;)").lower()


def _first(values: Any) -> str | None:
    if isinstance(values, list) and values and isinstance(values[0], str):
        return values[0].strip() or None
    return None


def _year(message: dict[str, Any]) -> int | None:
    for key in ("published", "issued", "published-print", "published-online"):
        parts: Any = message.get(key, {}).get("date-parts")
        if isinstance(parts, list) and parts and parts[0] and isinstance(parts[0][0], int):
            return parts[0][0]
    return None


def _is_retracted(message: dict[str, Any]) -> bool:
    updates: Any = message.get("updated-by") or []
    return any(
        "retraction" in f"{update.get('type', '')} {update.get('update-type', '')}".lower() 
        for update in updates if isinstance(update, dict)
    )


def _published_version_doi(message: dict[str, Any]) -> str | None:
    relations: Any = (message.get("relation") or {}).get("is-preprint-of") or []
    for relation in relations:
        if isinstance(relation, dict) and relation.get("id-type") == "doi" and relation.get("id"):
            return normalize_doi(str(relation["id"]))
    return None


def parse_work(doi: str, message: dict[str, Any]) -> CrossrefWork:
    return CrossrefWork(
        doi=doi,
        title=_first(message.get("title")),
        work_type=message.get("type"),
        subtype=message.get("subtype"),
        venue=_first(message.get("container-title")),
        publisher=message.get("publisher"),
        year=_year(message),
        issns=tuple(dict.fromkeys(str(issn) for issn in message.get("ISSN") or [])),
        is_retracted=_is_retracted(message),
        published_version_doi=_published_version_doi(message)
    )


class CrossrefClient:
    def __init__(self, http: httpx2.AsyncClient, mailto: str | None = None, sleep: Sleep = asyncio.sleep) -> None:
        self.http: httpx2.AsyncClient = http
        self.sleep: Sleep = sleep
        agent: str = f"{CLIENT_NAME} (mailto:{mailto})" if mailto else CLIENT_NAME
        self.headers: dict[str, str] = {"User-Agent": agent}

    async def fetch(self, doi: str) -> CrossrefWork | None:
        """Return the work or None when Crossref does not know the DOI.

        Raises:
            QuotaExceededError: When Crossref keeps answering 429 after the retries (the run stops).
            SourceLookupError: On network errors or unexpected responses.
        """
        try:
            response: httpx2.Response = await get_with_backoff(
                self.http, CROSSREF_WORKS_URL + quote(doi, safe='/'), headers=self.headers, sleep=self.sleep
            )
        except httpx2.HTTPError as e:
            raise SourceLookupError(f"Crossref request failed: {e}") from e
        raise_for_quota(response, "Crossref")
        if response.status_code == HTTP_NOT_FOUND:
            return None
        if response.status_code != HTTP_OK:
            raise SourceLookupError(f"Crossref returned HTTP {response.status_code}")
        
        message: Any = response.json().get("message")
        if not isinstance(message, dict):
            raise SourceLookupError("Crossref returned no work metadata")
        return parse_work(doi, message)
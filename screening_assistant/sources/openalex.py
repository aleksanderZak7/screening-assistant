"""OpenAlex: looking up an article by DOI (free) and downloading its open-access PDF (paid from the daily budget)."""

import asyncio
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx2

from screening_assistant.core.errors import ConfigError, DownloadError, QuotaExceededError
from screening_assistant.domain.download import DownloadFailure
from screening_assistant.sources.rate_limits import HTTP_TOO_MANY_REQUESTS, Sleep

logger: logging.Logger = logging.getLogger(__name__)

OPENALEX_SERVICE: str = "OpenAlex"
OPENALEX_WORKS_URL: str = "https://api.openalex.org/works/doi:"
OPENALEX_CONTENT_URL: str = "https://content.openalex.org/works/"
WORK_FIELDS: str = "id,has_content,open_access,best_oa_location"
WORK_ID: re.Pattern[str] = re.compile(r"W\d+")
PDF_PRICE_USD: float = 0.01

HTTP_OK: int = 200
HTTP_UNAUTHORIZED: int = 401
HTTP_NOT_FOUND: int = 404

RESET_HEADER: str = "x-ratelimit-reset"
REMAINING_HEADER: str = "x-ratelimit-remaining-usd"
PREPAID_HEADER: str = "x-ratelimit-prepaid-remaining-usd"

# A new account may spend only $0.10 per 5 minutes, so a 429 with budget left is worth waiting out.
MAX_RATE_LIMIT_WAITS: int = 4
DEFAULT_WAIT_SECONDS: float = 90.0
MAX_WAIT_SECONDS: float = 330.0


@dataclass(frozen=True)
class OpenAlexWork:
    work_id: str
    has_pdf: bool
    open_access_status: str | None
    license: str | None


def _number(headers: Mapping[str, str], name: str) -> float | None:
    try:
        return float(headers[name])
    except (KeyError, ValueError):
        return None


def parse_openalex_work(payload: dict[str, Any]) -> OpenAlexWork:
    """The parts of a work needed to download it.

    Raises:
        DownloadError: When the response has no valid work id.
    """
    work_id: str = str(payload.get("id") or '').rsplit('/', maxsplit=1)[-1]
    if WORK_ID.fullmatch(work_id) is None:
        raise DownloadError(f"OpenAlex returned an unexpected work id: {work_id[:50]!r}")
    
    return OpenAlexWork(
        work_id=work_id,
        has_pdf=(payload.get("has_content") or {}).get("pdf") is True,
        open_access_status=(payload.get("open_access") or {}).get("oa_status"),
        license=(payload.get("best_oa_location") or {}).get("license")
    )


class OpenAlexClient:
    """Sends the key in a header, never in the URL; redirects are not followed."""

    def __init__(self, http: httpx2.AsyncClient, api_key: str, sleep: Sleep = asyncio.sleep) -> None:
        self.http: httpx2.AsyncClient = http
        self.headers: dict[str, str] = {"Authorization": f"Bearer {api_key}"}
        self.sleep: Sleep = sleep
        self.remaining_usd: float | None = None
        self.resets_at: datetime | None = None

    async def find_work(self, doi: str) -> OpenAlexWork | None:
        """The article with this DOI, or None when OpenAlex does not know it.

        Raises:
            ConfigError: When the key is rejected.
            QuotaExceededError: When the rate limit does not pass.
            DownloadError: On network errors or unexpected responses.
        """
        url: str = f"{OPENALEX_WORKS_URL}{quote(doi, safe='/')}"
        try:
            response: httpx2.Response = await self._open(url, params={"select": WORK_FIELDS})
            try:
                if response.status_code == HTTP_NOT_FOUND:
                    return None
                await response.aread()
                payload: Any = response.json()
            finally:
                await response.aclose()
                
        except (httpx2.HTTPError, ValueError) as e:
            raise DownloadError(f"OpenAlex lookup failed: {type(e).__name__}: {e}") from e
        return parse_openalex_work(payload if isinstance(payload, dict) else {})

    async def download_pdf(self, work_id: str, target: Path, max_bytes: int) -> DownloadFailure | None:
        """Save the PDF of a work to target; returns TOO_LARGE as soon as the size limit is passed.

        Raises:
            ConfigError: When the key is rejected.
            QuotaExceededError: When the daily budget is used up.
            DownloadError: On network errors or unexpected responses.
        """
        self._require_budget()
        try:
            response: httpx2.Response = await self._open(f"{OPENALEX_CONTENT_URL}{work_id}.pdf")
            try:
                if response.status_code == HTTP_NOT_FOUND:
                    raise DownloadError(f"OpenAlex lists a PDF of {work_id} but does not have the file")
                size: int = 0
                with target.open("wb") as file:
                    async for chunk in response.aiter_bytes():
                        size += len(chunk)
                        if size > max_bytes:
                            return DownloadFailure.TOO_LARGE
                        file.write(chunk)
            finally:
                await response.aclose()
        except httpx2.HTTPError as e:
            raise DownloadError(f"OpenAlex download failed: {type(e).__name__}: {e}") from e
        return None

    async def _open(self, url: str, params: Mapping[str, str] | None = None) -> httpx2.Response:
        """Send a GET and return the unread response with status 200 or 404, waiting out short rate limits."""
        waits: int = 0
        while True:
            request: httpx2.Request = self.http.build_request("GET", url, params=params, headers=self.headers)
            response: httpx2.Response = await self.http.send(request, stream=True, follow_redirects=False)
            self._note_budget(response.headers)
            
            if response.status_code in (HTTP_OK, HTTP_NOT_FOUND):
                return response
            await response.aclose()
            
            if response.status_code == HTTP_UNAUTHORIZED:
                raise ConfigError("OpenAlex rejected the API key (research.openalex_api_key or OPENALEX_API_KEY)")
            if response.status_code != HTTP_TOO_MANY_REQUESTS:
                raise DownloadError(f"OpenAlex returned HTTP {response.status_code}")

            self._require_budget()
            delay: float = _number(response.headers, "retry-after") or DEFAULT_WAIT_SECONDS
            if delay > MAX_WAIT_SECONDS or waits >= MAX_RATE_LIMIT_WAITS:
                raise QuotaExceededError(OPENALEX_SERVICE, datetime.now(UTC) + timedelta(seconds=delay), "rate limit")
            
            logger.info(f"OpenAlex rate limit: waiting {delay:.0f} s")
            await self.sleep(delay)
            waits += 1

    def _note_budget(self, headers: Mapping[str, str]) -> None:
        remaining: float | None = _number(headers, REMAINING_HEADER)
        if remaining is None:
            return
        self.remaining_usd = remaining + (_number(headers, PREPAID_HEADER) or 0.0)
        seconds: float | None = _number(headers, RESET_HEADER)
        self.resets_at = datetime.now(UTC) + timedelta(seconds=seconds) if seconds is not None else None

    def _require_budget(self) -> None:
        """Stop before a request that the remaining budget cannot pay for."""
        if self.remaining_usd is not None and self.remaining_usd < PDF_PRICE_USD:
            raise QuotaExceededError(OPENALEX_SERVICE, self.resets_at, "daily budget used up")
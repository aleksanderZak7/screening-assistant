"""HTTP 429 handling: wait out short rate limits, stop the run when a quota is used up."""

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from datetime import UTC, datetime

import httpx2

from screening_assistant.core.errors import QuotaExceededError

HTTP_TOO_MANY_REQUESTS: int = 429
MAX_RATE_LIMIT_RETRIES: int = 3
BASE_RETRY_DELAY_SECONDS: float = 1.0
MAX_RETRY_DELAY_SECONDS: float = 30.0

ELSEVIER_STATUS_HEADER: str = "x-els-status"
ELSEVIER_QUOTA_STATUS: str = "QUOTA_EXCEEDED"
ELSEVIER_REMAINING_HEADER: str = "x-ratelimit-remaining"
ELSEVIER_RESET_HEADER: str = "x-ratelimit-reset"

Sleep = Callable[[float], Awaitable[None]]


def retry_delay(response: httpx2.Response, attempt: int) -> float:
    """Seconds to wait before the next attempt: Retry-After when given, otherwise exponential backoff."""
    header: str | None = response.headers.get("retry-after")
    try:
        delay: float = float(header) if header is not None else BASE_RETRY_DELAY_SECONDS * 2 ** attempt
    except ValueError:
        delay = BASE_RETRY_DELAY_SECONDS * 2 ** attempt
    return min(max(delay, 0.0), MAX_RETRY_DELAY_SECONDS)


def is_elsevier_quota_used_up(headers: Mapping[str, str]) -> bool:
    return ELSEVIER_QUOTA_STATUS in headers.get(ELSEVIER_STATUS_HEADER, '').upper() or headers.get(ELSEVIER_REMAINING_HEADER) == '0'


def elsevier_reset_time(headers: Mapping[str, str]) -> datetime | None:
    """When the Elsevier quota resets: x-ratelimit-reset is a Unix timestamp."""
    try:
        return datetime.fromtimestamp(int(headers.get(ELSEVIER_RESET_HEADER, '')), tz=UTC)
    except (ValueError, OverflowError, OSError):
        return None


async def get_with_backoff(http: httpx2.AsyncClient, url: str, *, params: Mapping[str, str | int] | None = None,
                           headers: Mapping[str, str] | None = None, sleep: Sleep = asyncio.sleep) -> httpx2.Response:
    """GET that waits and retries on a short rate limit (429); returns the last response, possibly still a 429.

    Raises:
        httpx2.HTTPError: On network errors (the caller wraps them).
    """
    attempt: int = 0
    while True:
        response: httpx2.Response = await http.get(url, params=params, headers=headers)
        if (
            response.status_code != HTTP_TOO_MANY_REQUESTS
            or is_elsevier_quota_used_up(response.headers)
            or attempt >= MAX_RATE_LIMIT_RETRIES
        ):
            return response
        await sleep(retry_delay(response, attempt))
        attempt += 1


def raise_for_quota(response: httpx2.Response, service: str) -> None:
    """Stop the run when the service still answers 429 after the retries (or its quota is used up).

    Raises:
        QuotaExceededError: With the reset time when the service gives one (Elsevier).
    """
    if response.status_code != HTTP_TOO_MANY_REQUESTS:
        return
    detail: str = "quota used up" if is_elsevier_quota_used_up(response.headers) else "rate limit"
    raise QuotaExceededError(service, elsevier_reset_time(response.headers), detail)
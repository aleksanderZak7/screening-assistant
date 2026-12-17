"""Short rate limits are waited out; a used-up quota stops the run."""

import httpx2
import pytest

from screening_assistant.core.errors import QuotaExceededError
from screening_assistant.sources.crossref import CrossrefClient
from screening_assistant.sources.rate_limits import MAX_RATE_LIMIT_RETRIES, get_with_backoff, retry_delay

URL: str = "https://api.example.org/works"


class RecordingSleep:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)


def _http(responses: list[httpx2.Response]) -> httpx2.AsyncClient:
    remaining: list[httpx2.Response] = list(responses)

    def handler(request: httpx2.Request) -> httpx2.Response:
        return remaining.pop(0) if len(remaining) > 1 else remaining[0]

    return httpx2.AsyncClient(transport=httpx2.MockTransport(handler))


async def test_short_rate_limit_is_waited_out_and_retried() -> None:
    sleep = RecordingSleep()
    responses: list[httpx2.Response] = [
        httpx2.Response(429, headers={"Retry-After": '2'}),
        httpx2.Response(429),
        httpx2.Response(200, json={"ok": True})
    ]

    async with _http(responses) as http:
        response: httpx2.Response = await get_with_backoff(http, URL, sleep=sleep)

    assert response.status_code == 200
    assert sleep.delays == [2.0, 2.0]


async def test_gives_up_after_the_retries_and_returns_the_429() -> None:
    sleep = RecordingSleep()
    async with _http([httpx2.Response(429)]) as http:
        response: httpx2.Response = await get_with_backoff(http, URL, sleep=sleep)

    assert response.status_code == 429
    assert len(sleep.delays) == MAX_RATE_LIMIT_RETRIES


async def test_used_up_elsevier_quota_is_not_retried() -> None:
    sleep = RecordingSleep()
    async with _http([httpx2.Response(429, headers={"X-RateLimit-Remaining": '0'})]) as http:
        response: httpx2.Response = await get_with_backoff(http, URL, sleep=sleep)

    assert response.status_code == 429
    assert sleep.delays == []


@pytest.mark.parametrize(
    ("headers", "attempt", "expected"),
    [({"Retry-After": "5"}, 0, 5.0), ({}, 2, 4.0), ({"Retry-After": "soon"}, 0, 1.0), ({"Retry-After": "999"}, 0, 30.0)],
)
def test_retry_delay(headers: dict[str, str], attempt: int, expected: float) -> None:
    assert retry_delay(httpx2.Response(429, headers=headers), attempt) == expected


async def test_crossref_that_keeps_answering_429_stops_the_run() -> None:
    async with _http([httpx2.Response(429)]) as http:
        client = CrossrefClient(http, sleep=RecordingSleep())

        with pytest.raises(QuotaExceededError, match="Crossref"):
            await client.fetch("10.1000/abc")
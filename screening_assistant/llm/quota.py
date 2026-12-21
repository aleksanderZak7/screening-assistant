"""Recognising a used-up limit behind a failed API call, so the run stops instead of failing article by article."""

from datetime import UTC, datetime, timedelta

import anthropic
import openai

from screening_assistant.core.errors import LlmError, QuotaExceededError

ANTHROPIC_SERVICE: str = "Anthropic API"
OPENAI_SERVICE: str = "OpenAI-compatible API"
NO_CREDIT_TEXTS: tuple[str, ...] = ("credit balance is too low", "insufficient_quota")
SPEND_LIMIT_ERRORS: tuple[type[anthropic.AnthropicError], ...] = (
    anthropic.PaymentRequiredError,
    anthropic.ContractSpendLimitReachedError,
    anthropic.EnforcedSpendLimitReachedError,
    anthropic.LinkedOrganizationSpendLimitReachedError
)


def quota_error(error: LlmError) -> QuotaExceededError | None:
    """The used-up limit behind a failed call, or None (the SDKs have already retried short rate limits)."""
    cause: BaseException | None = error.__cause__
    service: str = OPENAI_SERVICE if isinstance(cause, openai.OpenAIError) else ANTHROPIC_SERVICE
    message: str = str(cause).lower()
    if isinstance(cause, SPEND_LIMIT_ERRORS) or any(text in message for text in NO_CREDIT_TEXTS):
        return QuotaExceededError(service, detail="no credit left or spend limit reached")
    if not isinstance(cause, (anthropic.RateLimitError, openai.RateLimitError)):
        return None
    try:
        seconds: float = float(cause.response.headers.get("retry-after", ''))
    except ValueError:
        return QuotaExceededError(service, detail="rate limit")
    return QuotaExceededError(service, datetime.now(UTC) + timedelta(seconds=seconds), "rate limit")

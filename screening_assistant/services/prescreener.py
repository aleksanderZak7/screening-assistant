"""Prescreening through the Anthropic API: a short tool-calling loop per Scopus record."""

from datetime import UTC, datetime, timedelta
from types import TracebackType
from typing import Protocol, Self

import anthropic

from screening_assistant.agent.prescreen import (
    DECISION_TOOL_NAME,
    PRESCREEN_EFFORT,
    PRESCREEN_MODEL,
    DecisionReview,
    DecisionReviewer,
    build_decision_tool,
    build_prescreen_system_prompt,
    build_record_message,
    compute_prescreen_fingerprint,
)
from screening_assistant.core.config import AppConfig, LlmConfig, ResearchConfig
from screening_assistant.core.errors import LlmError, QuotaExceededError
from screening_assistant.domain.candidate import Candidate
from screening_assistant.domain.prescreen import PrescreenDecision
from screening_assistant.domain.result import TokenUsage
from screening_assistant.llm.client import ChatClient
from screening_assistant.llm.messages import (
    ChatMessage,
    ChatResponse,
    ToolDefinition,
    system_message,
    tool_message,
    user_message,
)

ANTHROPIC_SERVICE: str = "Anthropic API"
MAX_STEPS: int = 5
DECISION_REMINDER: str = f"Do not answer in plain text. Call the `{DECISION_TOOL_NAME}` tool with the decision."
NO_CREDIT_TEXT: str = "credit balance is too low"
SPEND_LIMIT_ERRORS: tuple[type[anthropic.AnthropicError], ...] = (
    anthropic.PaymentRequiredError,
    anthropic.ContractSpendLimitReachedError,
    anthropic.EnforcedSpendLimitReachedError,
    anthropic.LinkedOrganizationSpendLimitReachedError
)


class Prescreener(Protocol):
    """Decides whether a record is worth downloading; `fingerprint` tells which stored decisions are still valid."""

    fingerprint: str

    async def __aenter__(self) -> Self: ...

    async def __aexit__(self, exc_type: type[BaseException] | None, exc_value: BaseException | None,
                        traceback: TracebackType | None) -> None: ...

    async def decide(self, candidate: Candidate) -> PrescreenDecision:
        """Decide on one record.

        Raises:
            QuotaExceededError: When a limit is used up (the run stops and can be resumed).
            FatalLlmError: When every record would fail the same way.
            LlmError, ArticleProcessingError: When only this record failed.
        """
        ...


def prescreen_llm_config(llm: LlmConfig) -> LlmConfig:
    """The screening LLM settings (key, endpoint, timeout) with the research model."""
    return llm.model_copy(update={"model": PRESCREEN_MODEL, "effort": PRESCREEN_EFFORT})


def quota_error(error: LlmError) -> QuotaExceededError | None:
    """The used-up limit behind a failed Anthropic call (the SDK has already retried short rate limits)."""
    cause: BaseException | None = error.__cause__
    if isinstance(cause, SPEND_LIMIT_ERRORS) or NO_CREDIT_TEXT in str(cause).lower():
        return QuotaExceededError(ANTHROPIC_SERVICE, detail="no credit left or spend limit reached")
    if not isinstance(cause, anthropic.RateLimitError):
        return None
    try:
        seconds: float = float(cause.response.headers.get("retry-after", ''))
    except ValueError:
        return QuotaExceededError(ANTHROPIC_SERVICE, detail="rate limit")
    return QuotaExceededError(ANTHROPIC_SERVICE, datetime.now(UTC) + timedelta(seconds=seconds), "rate limit")


class ApiPrescreener:
    """Prescreener backed by a ChatClient (the Anthropic API)."""

    def __init__(self, research: ResearchConfig, screening: AppConfig, llm: ChatClient) -> None:
        self.llm: ChatClient = llm
        self.quote_threshold: float = screening.agent.quote_match_threshold
        self.system_prompt: str = build_prescreen_system_prompt(research.prescreen, screening.output_language)
        self.fingerprint: str = compute_prescreen_fingerprint(research.prescreen, screening.output_language)
        self.tools: list[ToolDefinition] = [build_decision_tool()]

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, exc_type: type[BaseException] | None, exc_value: BaseException | None, traceback: TracebackType | None) -> None:
        return None

    async def decide(self, candidate: Candidate) -> PrescreenDecision:
        """Ask until a valid decision is submitted (see Prescreener.decide for the errors)."""
        reviewer = DecisionReviewer(candidate.record, self.fingerprint, self.quote_threshold)
        messages: list[ChatMessage] = [
            system_message(self.system_prompt), user_message(build_record_message(candidate.record))
        ]
        usage = TokenUsage()
        for _ in range(MAX_STEPS):
            response: ChatResponse = await self._complete(messages)
            usage = usage.plus(response.prompt_tokens, response.completion_tokens)
            messages.append(response.to_message())
            if not response.tool_calls:
                messages.append(user_message(DECISION_REMINDER))
                continue
            
            for call in response.tool_calls:
                if call.name != DECISION_TOOL_NAME:
                    messages.append(tool_message(call, f"Error: unknown tool '{call.name}'."))
                    continue
                
                review: DecisionReview = reviewer.review(call.arguments)
                if review.decision is not None:
                    return review.decision.model_copy(update={"usage": usage})
                messages.append(tool_message(call, review.message))
        raise LlmError(f"The model did not submit a valid decision within {MAX_STEPS} steps")

    async def _complete(self, messages: list[ChatMessage]) -> ChatResponse:
        try:
            return await self.llm.complete(messages, self.tools)
        except LlmError as e:
            quota: QuotaExceededError | None = quota_error(e)
            if quota is not None:
                raise quota from e
            raise
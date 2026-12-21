"""Stored per-article result and run statistics."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from screening_assistant.domain.assessment import Assessment
from screening_assistant.domain.source import SourceInfo, SourceRejection


class FlagCode(StrEnum):
    NO_TEXT_LAYER = "no_text_layer"
    UNVERIFIED_QUOTES = "unverified_quotes"
    UNVERIFIED_ABSTRACT = "unverified_abstract"
    UNVERIFIED_KEYWORDS = "unverified_keywords"
    MISSING_QUOTE = "missing_quote"
    LOW_CONFIDENCE = "low_confidence"
    SOURCE_RETRACTED = "source_retracted"
    SOURCE_NOT_PEER_REVIEWED = "source_not_peer_reviewed"
    SOURCE_UNKNOWN = "source_unknown"
    OTHER_VERSION = "other_version"


class Flag(BaseModel):
    """Something a human reviewer should look at; `detail` is code-specific (count, column, page range)."""

    model_config = ConfigDict(frozen=True)

    code: FlagCode
    detail: str = ''


class TokenUsage(BaseModel):
    model_config = ConfigDict(frozen=True)

    prompt_tokens: int = 0
    completion_tokens: int = 0

    def plus(self, prompt_tokens: int, completion_tokens: int) -> "TokenUsage":
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + prompt_tokens,
            completion_tokens=self.completion_tokens + completion_tokens
        )


class ArticleResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    article_id: str
    file_path: str
    file_sha256: str
    config_fingerprint: str = ''
    model: str
    processed_at: str
    references_stripped: bool
    # None when the source filter rejected the article before it was sent to the model.
    assessment: Assessment | None
    flags: tuple[Flag, ...] = ()
    usage: TokenUsage = TokenUsage()
    agent_steps: int = 0
    source: SourceInfo | None = None
    source_rejection: SourceRejection | None = None


@dataclass
class RunSummary:
    """Statistics of one `run` invocation, shown in the console and in the _run_info sheet."""

    started_at: datetime
    processed: int = 0
    from_cache: int = 0
    screened_out: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    stopped_reason: str | None = None
    errors: dict[str, str] = field(default_factory=dict)

    def record(self, result: ArticleResult) -> None:
        self.processed += 1
        self.prompt_tokens += result.usage.prompt_tokens
        self.completion_tokens += result.usage.completion_tokens
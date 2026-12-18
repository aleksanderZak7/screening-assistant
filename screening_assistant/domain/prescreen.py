"""The research agent's decision on one Scopus record, made from its title, keywords and abstract."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from screening_assistant.domain.result import TokenUsage


class QuoteField(StrEnum):
    """Part of the Scopus record a quote was copied from."""

    TITLE = "title"
    KEYWORDS = "keywords"
    ABSTRACT = "abstract"


class ResearchFlag(StrEnum):
    """Something a human should look at in a prescreen decision."""

    NO_ABSTRACT = "no_abstract"
    NO_QUOTES = "no_quotes"
    UNVERIFIED_QUOTES = "unverified_quotes"


class ResearchQuote(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    field: QuoteField
    is_verified: bool | None = None
    match_score: float | None = None


class PrescreenDecision(BaseModel):
    """`include` True: download and assess the article; False: skip it, with the documented reason."""

    model_config = ConfigDict(frozen=True)

    include: bool
    reason: str
    quotes: tuple[ResearchQuote, ...] = ()
    flags: tuple[ResearchFlag, ...] = ()
    model: str = ''
    fingerprint: str = ''
    decided_at: str = ''
    usage: TokenUsage = TokenUsage()
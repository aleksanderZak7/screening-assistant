"""The assessment the agent submits for one article."""

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Decision(StrEnum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"


class Confidence(StrEnum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True)


class Quote(FrozenModel):
    text: str
    page: int | None = None
    is_verified: bool | None = None
    match_score: float | None = None


class ColumnValue(FrozenModel):
    description: str
    quotes: tuple[Quote, ...] = ()


class Assessment(FrozenModel):
    title: str
    abstract: Quote | None = None
    keywords: Quote | None = None
    agent_keywords: tuple[str, ...] = ()
    publisher: str
    year: str | None = None
    doi: str | None = None
    summary: str
    decision: Decision
    decision_rationale: str
    decision_quotes: tuple[Quote, ...] = ()
    confidence: Confidence
    columns: dict[str, ColumnValue] = Field(default_factory=dict)

    @field_validator("abstract", "keywords", mode="before")
    @classmethod
    def _verbatim_from_text(cls, value: Any) -> Any:
        """Accept a plain string as well as {text, page}; an empty text means none."""
        if isinstance(value, str):
            return {"text": value} if value.strip() else None
        if isinstance(value, dict) and not str(value.get("text") or '').strip():
            return None
        return value

    @field_validator("agent_keywords", mode="after")
    @classmethod
    def _clean_keywords(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        cleaned: list[str] = []
        for keyword in value:
            stripped: str = keyword.strip()
            if stripped and stripped.lower() not in (seen.lower() for seen in cleaned):
                cleaned.append(stripped)
        return tuple(cleaned)

    def all_quotes(self) -> list[Quote]:
        """Every quote of the assessment: decision quotes first, then column quotes."""
        quotes: list[Quote] = list(self.decision_quotes)
        for value in self.columns.values():
            quotes.extend(value.quotes)
        return quotes
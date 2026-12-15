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
    publisher: str
    year: str | None = None
    doi: str | None = None
    summary: str
    decision: Decision
    decision_rationale: str
    decision_quotes: tuple[Quote, ...] = ()
    confidence: Confidence
    columns: dict[str, ColumnValue] = Field(default_factory=dict)

    @field_validator("abstract", mode="before")
    @classmethod
    def _abstract_from_text(cls, value: Any) -> Any:
        """Accept a plain string as well as {text, page}; an empty abstract means none."""
        if isinstance(value, str):
            return {"text": value} if value.strip() else None
        if isinstance(value, dict) and not str(value.get("text") or '').strip():
            return None
        return value

    def all_quotes(self) -> list[Quote]:
        """Every quote of the assessment: decision quotes first, then column quotes."""
        quotes: list[Quote] = list(self.decision_quotes)
        for value in self.columns.values():
            quotes.extend(value.quotes)
        return quotes
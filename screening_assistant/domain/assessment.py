"""The assessment the agent submits for one article."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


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
    publisher: str
    year: str | None = None
    doi: str | None = None
    summary: str
    decision: Decision
    decision_rationale: str
    decision_quotes: tuple[Quote, ...] = ()
    confidence: Confidence
    columns: dict[str, ColumnValue] = Field(default_factory=dict)

    def all_quotes(self) -> list[Quote]:
        """Every quote of the assessment: decision quotes first, then column quotes."""
        quotes: list[Quote] = list(self.decision_quotes)
        for value in self.columns.values():
            quotes.extend(value.quotes)
        return quotes
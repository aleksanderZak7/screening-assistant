"""Research mode: articles found in Scopus and how far each one got through the research pipeline."""

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from screening_assistant.domain.download import PdfDownload
from screening_assistant.domain.prescreen import PrescreenDecision
from screening_assistant.domain.source import SourceInfo, SourceRejection

EID_PREFIX: str = "eid:"


class CandidateStatus(StrEnum):
    """Intermediate statuses resume at the next step; final ones are never processed again."""

    FOUND = "found"
    SOURCE_CHECKED = "source_checked"
    PRESCREENED = "prescreened"
    DOWNLOADED = "downloaded"
    NO_DOI = "no_doi"
    SCREENED_OUT = "screened_out"
    EXCLUDED = "excluded"
    NO_PDF = "no_pdf"
    DOWNLOAD_FAILED = "download_failed"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    FAILED = "failed"


FINAL_STATUSES: frozenset[CandidateStatus] = frozenset(
    {
        CandidateStatus.NO_DOI,
        CandidateStatus.SCREENED_OUT,
        CandidateStatus.EXCLUDED,
        CandidateStatus.NO_PDF,
        CandidateStatus.DOWNLOAD_FAILED,
        CandidateStatus.ACCEPTED,
        CandidateStatus.REJECTED,
        CandidateStatus.FAILED
    }
)

# Articles that passed the steps done so far; only these count towards `run --limit`.
KEPT_STATUSES: frozenset[CandidateStatus] = frozenset(
    {
        CandidateStatus.SOURCE_CHECKED,
        CandidateStatus.PRESCREENED,
        CandidateStatus.DOWNLOADED,
        CandidateStatus.ACCEPTED,
        CandidateStatus.REJECTED
    }
)


class ScopusRecord(BaseModel):
    """One Scopus Search result (view COMPLETE)."""

    model_config = ConfigDict(frozen=True)

    eid: str
    doi: str | None = None
    title: str
    abstract: str | None = None
    keywords: tuple[str, ...] = ()
    venue: str | None = None
    year: int | None = None
    document_type: str | None = None
    aggregation_type: str | None = None
    issns: tuple[str, ...] = ()
    is_open_access: bool | None = None
    scopus_url: str | None = None

    @property
    def candidate_id(self) -> str:
        """The lower-case DOI, or the Scopus EID for a record without one."""
        return self.doi if self.doi else f"{EID_PREFIX}{self.eid}"


class Candidate(BaseModel):
    """A Scopus record together with everything research mode has learned about it so far."""

    model_config = ConfigDict(frozen=True)

    record: ScopusRecord
    status: CandidateStatus = CandidateStatus.FOUND
    source: SourceInfo | None = None
    source_rejection: SourceRejection | None = None
    prescreen: PrescreenDecision | None = None
    download: PdfDownload | None = None
    updated_at: str

    @property
    def candidate_id(self) -> str:
        return self.record.candidate_id

    @property
    def is_final(self) -> bool:
        return self.status in FINAL_STATUSES


@dataclass
class ResearchSummary:
    """What one research run did; written to the workbook's _run_info sheet."""

    started_at: datetime
    searched_at: str | None = None
    total_results: int | None = None
    is_from_snapshot: bool = False
    processed: int = 0
    limit: int = 0
    # Articles waiting for a later step of this run do not count, e.g. SOURCE_CHECKED in a run that prescreens
    kept_statuses: frozenset[CandidateStatus] = KEPT_STATUSES
    prompt_tokens: int = 0
    completion_tokens: int = 0
    downloaded: int = 0
    openalex_remaining_usd: float | None = None
    assessed: int = 0
    assessment_prompt_tokens: int = 0
    assessment_completion_tokens: int = 0
    stopped_reason: str | None = None
    status_counts: Counter[CandidateStatus] = field(default_factory=Counter)
    errors: dict[str, str] = field(default_factory=dict)

    @property
    def kept(self) -> int:
        return sum(count for status, count in self.status_counts.items() if status in self.kept_statuses)
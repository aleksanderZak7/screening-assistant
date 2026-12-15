"""Bibliographic facts about where an article was published (Crossref + Scopus)."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict


class PeerReview(StrEnum):
    YES = "yes"
    NO = "no"
    UNKNOWN = "unknown"


class SourceBasis(StrEnum):
    """Why the peer-review verdict is what it is (translated in the workbook)."""

    SCOPUS_INDEXED = "scopus_indexed"
    PREPRINT = "preprint"
    ARXIV_PREPRINT = "arxiv_preprint"
    NO_DOI = "no_doi"
    DOI_NOT_FOUND = "doi_not_found"
    OTHER_TYPE = "other_type"
    NO_ISSN = "no_issn"
    NOT_IN_SCOPUS = "not_in_scopus"
    SCOPUS_NOT_CHECKED = "scopus_not_checked"
    LOOKUP_FAILED = "lookup_failed"


class RejectionCode(StrEnum):
    RETRACTED = "retracted"
    NOT_PEER_REVIEWED = "not_peer_reviewed"
    PEER_REVIEW_UNKNOWN = "peer_review_unknown"
    LOW_PERCENTILE = "low_percentile"
    PERCENTILE_UNKNOWN = "percentile_unknown"


class SourceRejection(BaseModel):
    """A source-filter rule the article fails; it is rejected regardless of the model's assessment."""

    model_config = ConfigDict(frozen=True)

    code: RejectionCode
    detail: str = ''


class SubjectRank(BaseModel):
    """Position of a serial title in one Scopus subject area (CiteScore)."""

    model_config = ConfigDict(frozen=True)

    subject: str
    rank: int
    percentile: int


class SourceInfo(BaseModel):
    """What is known about the publication venue of one article; `basis` explains the peer-review verdict.

    `is_doi_confirmed` is True when the DOI is known to belong to this article (its Crossref title appears on the
    first pages, or the model reported it after reading the article); only then may the source filter reject the
    article before it is sent to the model.
    """

    model_config = ConfigDict(frozen=True)

    doi: str | None = None
    is_doi_confirmed: bool = False
    title: str | None = None
    work_type: str | None = None
    venue: str | None = None
    publisher: str | None = None
    year: int | None = None
    issns: tuple[str, ...] = ()
    is_retracted: bool = False
    published_version_doi: str | None = None
    scopus_title: str | None = None
    scopus_url: str | None = None
    scopus_type: str | None = None
    citescore: float | None = None
    citescore_year: int | None = None
    subject_ranks: tuple[SubjectRank, ...] = ()
    peer_review: PeerReview = PeerReview.UNKNOWN
    basis: SourceBasis = SourceBasis.NO_DOI
    basis_detail: str = ''

    @property
    def best_percentile(self) -> int | None:
        return max((rank.percentile for rank in self.subject_ranks), default=None)
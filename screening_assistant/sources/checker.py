"""Combines Crossref and Scopus into a SourceInfo and applies the source-filter rules of config.json.

Peer review is inferred, never read from a database: a journal or proceedings article whose venue is indexed in
Scopus (which only indexes titles with peer review) counts as peer reviewed; preprints do not; anything else is
unknown and flagged for a human.
"""

import re
from types import TracebackType
from typing import Self

import httpx2
from rapidfuzz import fuzz

from screening_assistant.core.config import SourceCheckConfig
from screening_assistant.core.errors import SourceLookupError
from screening_assistant.documents.quotes import normalize
from screening_assistant.domain.result import Flag, FlagCode
from screening_assistant.domain.source import (
    PeerReview,
    RejectionCode,
    SourceBasis,
    SourceInfo,
    SourceRejection,
)
from screening_assistant.sources.crossref import CrossrefClient, CrossrefWork, normalize_doi
from screening_assistant.sources.scopus import ScopusClient, ScopusSerial

ARXIV_DOI_PREFIX: str = "10.48550/"
# The stamp arXiv prints on the margin of its PDFs, e.g. "arXiv:2101.01234v2 [cs.LG] 3 Feb 2021".
ARXIV_STAMP: re.Pattern[str] = re.compile(r"arXiv:(\d{4}\.\d{4,5})(?:v\d+)?\s*\[[^\]]+\]")
PREPRINT_TYPE: str = "posted-content"
PREPRINT_SUBTYPE: str = "preprint"
PEER_REVIEWED_TYPES: frozenset[str] = frozenset({"journal-article", "proceedings-article"})
MIN_TITLE_CHARS: int = 10
TITLE_MATCH_THRESHOLD: float = 90.0


def is_title_in_text(title: str | None, text: str) -> bool:
    """True when the Crossref title of a DOI appears on the article's first pages."""
    if not title:
        return False
    normalized_title: str = normalize(title)
    if len(normalized_title) < MIN_TITLE_CHARS:
        return False
    return fuzz.partial_ratio(normalized_title, normalize(text)) >= TITLE_MATCH_THRESHOLD


def screen_source(info: SourceInfo | None, rules: SourceCheckConfig) -> SourceRejection | None:
    """The first filter rule the source fails, or None when it passes (or filtering is off)."""
    if info is None or not rules.enabled:
        return None
    if info.is_retracted:
        return SourceRejection(code=RejectionCode.RETRACTED)
    if rules.require_peer_reviewed:
        if info.peer_review == PeerReview.NO:
            return SourceRejection(code=RejectionCode.NOT_PEER_REVIEWED, detail=info.basis.value)
        if info.peer_review == PeerReview.UNKNOWN and rules.reject_unknown:
            return SourceRejection(code=RejectionCode.PEER_REVIEW_UNKNOWN, detail=info.basis.value)
    if rules.min_citescore_percentile is not None:
        best: int | None = info.best_percentile
        if best is None:
            return SourceRejection(code=RejectionCode.PERCENTILE_UNKNOWN) if rules.reject_unknown else None
        if best < rules.min_citescore_percentile:
            return SourceRejection(
                code=RejectionCode.LOW_PERCENTILE, detail=f"{best} < {rules.min_citescore_percentile:g}"
            )
    return None


def source_flags(info: SourceInfo | None) -> tuple[Flag, ...]:
    """Facts about the source a human should look at, independent of the filter rules."""
    if info is None:
        return ()
    flags: list[Flag] = []
    if info.is_retracted:
        flags.append(Flag(code=FlagCode.SOURCE_RETRACTED))
    if info.peer_review == PeerReview.NO:
        flags.append(Flag(code=FlagCode.SOURCE_NOT_PEER_REVIEWED))
    elif info.peer_review == PeerReview.UNKNOWN:
        flags.append(Flag(code=FlagCode.SOURCE_UNKNOWN))
    return tuple(flags)


def _arxiv_info(arxiv_id: str, *, is_confirmed: bool) -> SourceInfo:
    return SourceInfo(
        doi=f"{ARXIV_DOI_PREFIX}arxiv.{arxiv_id}",
        is_doi_confirmed=is_confirmed,
        work_type=PREPRINT_TYPE,
        venue="arXiv",
        peer_review=PeerReview.NO,
        basis=SourceBasis.ARXIV_PREPRINT
    )


class SourceChecker:
    """Looks up articles in Crossref and Scopus; used as an async context manager that owns the HTTP client."""

    def __init__(self, rules: SourceCheckConfig, scopus_api_key: str | None,
                 http: httpx2.AsyncClient | None = None) -> None:
        self.rules: SourceCheckConfig = rules
        self.scopus_api_key: str | None = scopus_api_key
        self._http: httpx2.AsyncClient | None = http
        self._owns_http: bool = http is None
        self._serials: dict[str, ScopusSerial | None] = {}
        self.crossref: CrossrefClient | None = None
        self.scopus: ScopusClient | None = None

    async def __aenter__(self) -> Self:
        if self._http is None:
            self._http = httpx2.AsyncClient(timeout=self.rules.timeout_seconds)
        self.crossref = CrossrefClient(self._http, self.rules.crossref_mailto)
        self.scopus = ScopusClient(self._http, self.scopus_api_key) if self.scopus_api_key else None
        return self

    async def __aexit__(self, exc_type: type[BaseException] | None, exc_value: BaseException | None,
                        traceback: TracebackType | None) -> None:
        if self._owns_http and self._http is not None:
            await self._http.aclose()
            self._http = None

    async def check(self, doi: str | None, first_pages_text: str, *, is_doi_trusted: bool = False) -> SourceInfo:
        """Describe the source of an article.

        Args:
            doi: DOI found in the PDF or reported by the model; None when unknown.
            first_pages_text: Text of the first pages, used to confirm that the DOI belongs to the article.
            is_doi_trusted: The DOI comes from the model, which read the article.

        Raises:
            ConfigError: When Scopus rejects the API key.
        """
        if self.crossref is None:
            raise RuntimeError("SourceChecker must be used as an async context manager")
        arxiv_stamp: re.Match[str] | None = ARXIV_STAMP.search(first_pages_text)
        if not doi:
            if arxiv_stamp:
                return _arxiv_info(arxiv_stamp.group(1), is_confirmed=True)
            return SourceInfo(basis=SourceBasis.NO_DOI)

        normalized: str = normalize_doi(doi)
        if normalized.startswith(ARXIV_DOI_PREFIX):
            arxiv_id: str = normalized.removeprefix(f"{ARXIV_DOI_PREFIX}arxiv.")
            return _arxiv_info(arxiv_id, is_confirmed=is_doi_trusted or arxiv_stamp is not None)
        try:
            work: CrossrefWork | None = await self.crossref.fetch(normalized)
        except SourceLookupError as e:
            return SourceInfo(
                doi=normalized, is_doi_confirmed=is_doi_trusted, basis=SourceBasis.LOOKUP_FAILED, basis_detail=str(e)
            )
        if work is None:
            return SourceInfo(doi=normalized, is_doi_confirmed=is_doi_trusted, basis=SourceBasis.DOI_NOT_FOUND)
        return await self._describe(work, is_confirmed=is_doi_trusted or is_title_in_text(work.title, first_pages_text))

    async def _describe(self, work: CrossrefWork, *, is_confirmed: bool) -> SourceInfo:
        info = SourceInfo(
            doi=work.doi,
            is_doi_confirmed=is_confirmed,
            title=work.title,
            work_type=work.work_type,
            venue=work.venue,
            publisher=work.publisher,
            year=work.year,
            issns=work.issns,
            is_retracted=work.is_retracted,
            published_version_doi=work.published_version_doi
        )
        if work.work_type == PREPRINT_TYPE or work.subtype == PREPRINT_SUBTYPE:
            return info.model_copy(
                update={
                    "peer_review": PeerReview.NO,
                    "basis": SourceBasis.PREPRINT,
                    "basis_detail": work.venue or work.publisher or ''
                }
            )
        if work.work_type not in PEER_REVIEWED_TYPES:
            return info.model_copy(update={"basis": SourceBasis.OTHER_TYPE, "basis_detail": work.work_type or ''})
        if self.scopus is None:
            return info.model_copy(update={"basis": SourceBasis.SCOPUS_NOT_CHECKED})
        if not work.issns:
            return info.model_copy(update={"basis": SourceBasis.NO_ISSN})
        try:
            serial: ScopusSerial | None = await self._find_serial(work.issns)
        except SourceLookupError as e:
            return info.model_copy(update={"basis": SourceBasis.LOOKUP_FAILED, "basis_detail": str(e)})
        if serial is None:
            return info.model_copy(update={"basis": SourceBasis.NOT_IN_SCOPUS})
        return info.model_copy(
            update={
                "scopus_title": serial.title,
                "scopus_url": serial.url,
                "scopus_type": serial.aggregation_type,
                "citescore": serial.citescore,
                "citescore_year": serial.citescore_year,
                "subject_ranks": serial.subject_ranks,
                "peer_review": PeerReview.YES,
                "basis": SourceBasis.SCOPUS_INDEXED,
                "basis_detail": serial.aggregation_type or ''
            }
        )

    async def _find_serial(self, issns: tuple[str, ...]) -> ScopusSerial | None:
        """The first ISSN Scopus indexes; results are kept for the run, since many articles share a journal."""
        if self.scopus is None:
            return None
        for issn in issns:
            if issn not in self._serials:
                self._serials[issn] = await self.scopus.fetch(issn)
            if self._serials[issn] is not None:
                return self._serials[issn]
        return None

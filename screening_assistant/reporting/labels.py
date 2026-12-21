"""Workbook labels per output language."""

from dataclasses import dataclass

from screening_assistant.domain.assessment import Confidence
from screening_assistant.domain.candidate import CandidateStatus
from screening_assistant.domain.download import DownloadFailure
from screening_assistant.domain.prescreen import QuoteField, ResearchFlag
from screening_assistant.domain.result import Flag, FlagCode
from screening_assistant.domain.source import (
    PeerReview,
    RejectionCode,
    SourceBasis,
    SourceInfo,
    SourceRejection,
    SubjectRank,
)


@dataclass(frozen=True)
class Labels:
    title: str
    abstract: str
    keywords: str
    agent_keywords: str
    publisher: str
    year: str
    doi: str
    summary: str
    quotes_suffix: str
    rationale: str
    decision_quotes: str
    confidence: str
    flags: str
    file: str
    page_abbreviation: str
    unverified: str
    confidence_values: dict[Confidence, str]
    flag_texts: dict[FlagCode, str]
    source_type: str
    source_venue: str
    peer_review: str
    citescore: str
    subject_ranks: str
    source_filter: str
    retracted: str
    published_version: str
    rank_template: str
    peer_review_values: dict[PeerReview, str]
    basis_texts: dict[SourceBasis, str]
    rejection_texts: dict[RejectionCode, str]

    def describe_flag(self, flag: Flag) -> str:
        text: str = self.flag_texts[flag.code]
        return f"{text}: {flag.detail}" if flag.detail else text

    def describe_peer_review(self, info: SourceInfo) -> str:
        """Verdict, its basis and notable facts (retraction, published version of a preprint)."""
        first_line: str = f"{self.peer_review_values[info.peer_review]} - {self.basis_texts[info.basis]}"
        if info.basis_detail:
            first_line += f" ({info.basis_detail})"
        lines: list[str] = [first_line]
        if info.is_retracted:
            lines.append(self.retracted)
        if info.published_version_doi:
            lines.append(f"{self.published_version}: {info.published_version_doi}")
        return '\n'.join(lines)

    def describe_rank(self, rank: SubjectRank) -> str:
        return self.rank_template.format(subject=rank.subject, rank=rank.rank, percentile=rank.percentile)

    def describe_rejection(self, rejection: SourceRejection) -> str:
        text: str = self.rejection_texts[rejection.code]
        detail: str = rejection.detail
        if rejection.code in (RejectionCode.NOT_PEER_REVIEWED, RejectionCode.PEER_REVIEW_UNKNOWN) and detail:
            detail = self.basis_texts.get(SourceBasis(detail), detail)
        return f"{text}: {detail}" if detail else text


POLISH = Labels(
    title="Tytuł",
    abstract="Abstrakt",
    keywords="Słowa kluczowe (artykuł)",
    agent_keywords="Słowa kluczowe (agent)",
    publisher="Wydawnictwo",
    year="Rok",
    doi="DOI",
    summary="Streszczenie",
    quotes_suffix="cytaty",
    rationale="Uzasadnienie decyzji",
    decision_quotes="Cytaty (decyzja)",
    confidence="Pewność",
    flags="Flagi",
    file="Plik",
    page_abbreviation="s.",
    unverified="!NIEZWERYFIKOWANY",
    confidence_values={Confidence.HIGH: "wysoka", Confidence.MEDIUM: "średnia", Confidence.LOW: "niska"},
    flag_texts={
        FlagCode.NO_TEXT_LAYER: "Brak warstwy tekstu (skan) - cytatów nie da się zweryfikować",
        FlagCode.UNVERIFIED_QUOTES: "Niezweryfikowane cytaty",
        FlagCode.UNVERIFIED_ABSTRACT: "Abstrakt niezgodny z tekstem PDF",
        FlagCode.UNVERIFIED_KEYWORDS: "Słowa kluczowe niezgodne z tekstem PDF",
        FlagCode.MISSING_QUOTE: "Brak cytatu",
        FlagCode.LOW_CONFIDENCE: "Niska pewność decyzji",
        FlagCode.SOURCE_RETRACTED: "Artykuł wycofany (retraction)",
        FlagCode.SOURCE_NOT_PEER_REVIEWED: "Źródło nierecenzowane (preprint)",
        FlagCode.SOURCE_UNKNOWN: "Nie udało się potwierdzić recenzji źródła",
        FlagCode.OTHER_VERSION: "Oceniony PDF to prawdopodobnie inna wersja niż w Scopus (np. preprint)"
    },
    source_type="Typ publikacji",
    source_venue="Czasopismo / konferencja",
    peer_review="Recenzowane",
    citescore="CiteScore (Scopus)",
    subject_ranks="Pozycja i percentyl w dziedzinie (Scopus)",
    source_filter="Odrzucone przez filtr źródła",
    retracted="WYCOFANY (retraction)",
    published_version="Wersja opublikowana",
    rank_template="{subject}: pozycja {rank}, percentyl {percentile}",
    peer_review_values={PeerReview.YES: "tak", PeerReview.NO: "nie", PeerReview.UNKNOWN: "nieznane"},
    basis_texts={
        SourceBasis.SCOPUS_INDEXED: "źródło indeksowane w Scopus",
        SourceBasis.PREPRINT: "preprint",
        SourceBasis.ARXIV_PREPRINT: "preprint arXiv",
        SourceBasis.NO_DOI: "nie znaleziono DOI",
        SourceBasis.DOI_NOT_FOUND: "DOI nieznany w Crossref",
        SourceBasis.OTHER_TYPE: "inny typ publikacji",
        SourceBasis.NO_ISSN: "brak ISSN źródła",
        SourceBasis.NOT_IN_SCOPUS: "źródła nie ma w Scopus",
        SourceBasis.SCOPUS_NOT_CHECKED: "Scopus nie sprawdzony (brak SCOPUS_API_KEY)",
        SourceBasis.LOOKUP_FAILED: "błąd zapytania"
    },
    rejection_texts={
        RejectionCode.RETRACTED: "artykuł wycofany",
        RejectionCode.NOT_PEER_REVIEWED: "źródło nierecenzowane",
        RejectionCode.PEER_REVIEW_UNKNOWN: "nie potwierdzono recenzji",
        RejectionCode.LOW_PERCENTILE: "percentyl CiteScore poniżej progu",
        RejectionCode.PERCENTILE_UNKNOWN: "brak percentyla CiteScore"
    }
)

ENGLISH = Labels(
    title="Title",
    abstract="Abstract",
    keywords="Keywords (article)",
    agent_keywords="Keywords (agent)",
    publisher="Publisher",
    year="Year",
    doi="DOI",
    summary="Summary",
    quotes_suffix="quotes",
    rationale="Decision rationale",
    decision_quotes="Quotes (decision)",
    confidence="Confidence",
    flags="Flags",
    file="File",
    page_abbreviation="p.",
    unverified="!UNVERIFIED",
    confidence_values={Confidence.HIGH: "high", Confidence.MEDIUM: "medium", Confidence.LOW: "low"},
    flag_texts={
        FlagCode.NO_TEXT_LAYER: "No text layer (scan) - quotes cannot be verified",
        FlagCode.UNVERIFIED_QUOTES: "Unverified quotes",
        FlagCode.UNVERIFIED_ABSTRACT: "Abstract does not match the PDF text",
        FlagCode.UNVERIFIED_KEYWORDS: "Keywords do not match the PDF text",
        FlagCode.MISSING_QUOTE: "Missing quote",
        FlagCode.LOW_CONFIDENCE: "Low decision confidence",
        FlagCode.SOURCE_RETRACTED: "Article retracted",
        FlagCode.SOURCE_NOT_PEER_REVIEWED: "Source not peer reviewed (preprint)",
        FlagCode.SOURCE_UNKNOWN: "Peer review of the source could not be confirmed",
        FlagCode.OTHER_VERSION: "The assessed PDF is probably another version than in Scopus (e.g. a preprint)"
    },
    source_type="Publication type",
    source_venue="Journal / conference",
    peer_review="Peer reviewed",
    citescore="CiteScore (Scopus)",
    subject_ranks="Rank and percentile in subject area (Scopus)",
    source_filter="Rejected by the source filter",
    retracted="RETRACTED",
    published_version="Published version",
    rank_template="{subject}: rank {rank}, percentile {percentile}",
    peer_review_values={PeerReview.YES: "yes", PeerReview.NO: "no", PeerReview.UNKNOWN: "unknown"},
    basis_texts={
        SourceBasis.SCOPUS_INDEXED: "source indexed in Scopus",
        SourceBasis.PREPRINT: "preprint",
        SourceBasis.ARXIV_PREPRINT: "arXiv preprint",
        SourceBasis.NO_DOI: "no DOI found",
        SourceBasis.DOI_NOT_FOUND: "DOI unknown to Crossref",
        SourceBasis.OTHER_TYPE: "other publication type",
        SourceBasis.NO_ISSN: "source has no ISSN",
        SourceBasis.NOT_IN_SCOPUS: "source not in Scopus",
        SourceBasis.SCOPUS_NOT_CHECKED: "Scopus not checked (no SCOPUS_API_KEY)",
        SourceBasis.LOOKUP_FAILED: "lookup failed"
    },
    rejection_texts={
        RejectionCode.RETRACTED: "article retracted",
        RejectionCode.NOT_PEER_REVIEWED: "source not peer reviewed",
        RejectionCode.PEER_REVIEW_UNKNOWN: "peer review not confirmed",
        RejectionCode.LOW_PERCENTILE: "CiteScore percentile below threshold",
        RejectionCode.PERCENTILE_UNKNOWN: "no CiteScore percentile"
    }
)

LABELS_BY_LANGUAGE: dict[str, Labels] = {"pl": POLISH, "en": ENGLISH}


def get_labels(language: str) -> Labels:
    return LABELS_BY_LANGUAGE.get(language, ENGLISH)


@dataclass(frozen=True)
class ResearchLabels:
    """Labels of the research sheet; source columns reuse Labels."""

    document_type: str
    open_access: str
    search_keywords: str
    status: str
    decision: str
    reason: str
    quotes: str
    flags: str
    yes: str
    no: str
    field_names: dict[QuoteField, str]
    flag_texts: dict[ResearchFlag, str]
    status_texts: dict[CandidateStatus, str]
    pdf: str
    pdf_license: str
    pdf_pages: str
    pdf_unconfirmed: str
    pdf_no_text: str
    failure_texts: dict[DownloadFailure, str]


POLISH_RESEARCH = ResearchLabels(
    document_type="Typ dokumentu (Scopus)",
    open_access="Otwarty dostęp (Scopus)",
    search_keywords="Zapytanie (słowa kluczowe)",
    status="Status",
    decision="Wstępna decyzja",
    reason="Uzasadnienie wstępnej decyzji",
    quotes="Cytaty (wstępna decyzja)",
    flags="Flagi (wstępna decyzja)",
    yes="tak",
    no="nie",
    field_names={
        QuoteField.TITLE: "tytuł",
        QuoteField.KEYWORDS: "słowa kluczowe",
        QuoteField.ABSTRACT: "abstrakt"
    },
    flag_texts={
        ResearchFlag.NO_ABSTRACT: "Brak abstraktu w Scopus",
        ResearchFlag.NO_QUOTES: "Decyzja bez cytatu",
        ResearchFlag.UNVERIFIED_QUOTES: "Cytat niezgodny z rekordem"
    },
    status_texts={
        CandidateStatus.FOUND: "znaleziony",
        CandidateStatus.SOURCE_CHECKED: "źródło sprawdzone",
        CandidateStatus.PRESCREENED: "po wstępnej selekcji",
        CandidateStatus.DOWNLOADED: "PDF pobrany",
        CandidateStatus.NO_DOI: "brak DOI",
        CandidateStatus.SCREENED_OUT: "odrzucony przez filtr źródła",
        CandidateStatus.EXCLUDED: "pominięty przez agenta research",
        CandidateStatus.NO_PDF: "brak PDF w otwartym dostępie",
        CandidateStatus.DOWNLOAD_FAILED: "błąd pobierania",
        CandidateStatus.ACCEPTED: "zaakceptowany",
        CandidateStatus.REJECTED: "odrzucony",
        CandidateStatus.FAILED: "błąd"
    },
    pdf="PDF (OpenAlex)",
    pdf_license="Dostęp i licencja PDF",
    pdf_pages="str.",
    pdf_unconfirmed="UWAGA: na pierwszych stronach nie ma DOI ani tytułu ze Scopus - może to być inna wersja (np. preprint) lub inny artykuł",
    pdf_no_text="UWAGA: PDF bez warstwy tekstowej (skan)",
    failure_texts={
        DownloadFailure.NOT_PDF: "pobrany plik nie jest PDF-em",
        DownloadFailure.TOO_LARGE: "plik większy niż research.max_pdf_mb",
        DownloadFailure.UNREADABLE: "PDF uszkodzony lub zabezpieczony hasłem"
    }
)

ENGLISH_RESEARCH = ResearchLabels(
    document_type="Document type (Scopus)",
    open_access="Open access (Scopus)",
    search_keywords="Search query (keywords)",
    status="Status",
    decision="Prescreen decision",
    reason="Prescreen rationale",
    quotes="Quotes (prescreen)",
    flags="Flags (prescreen)",
    yes="yes",
    no="no",
    field_names={
        QuoteField.TITLE: "title",
        QuoteField.KEYWORDS: "keywords",
        QuoteField.ABSTRACT: "abstract"
    },
    flag_texts={
        ResearchFlag.NO_ABSTRACT: "No abstract in Scopus",
        ResearchFlag.NO_QUOTES: "Decision without a quote",
        ResearchFlag.UNVERIFIED_QUOTES: "Quote does not match the record"
    },
    status_texts={
        CandidateStatus.FOUND: "found",
        CandidateStatus.SOURCE_CHECKED: "source checked",
        CandidateStatus.PRESCREENED: "prescreened",
        CandidateStatus.DOWNLOADED: "PDF downloaded",
        CandidateStatus.NO_DOI: "no DOI",
        CandidateStatus.SCREENED_OUT: "rejected by the source filter",
        CandidateStatus.EXCLUDED: "skipped by the research agent",
        CandidateStatus.NO_PDF: "no open-access PDF",
        CandidateStatus.DOWNLOAD_FAILED: "download failed",
        CandidateStatus.ACCEPTED: "accepted",
        CandidateStatus.REJECTED: "rejected",
        CandidateStatus.FAILED: "error"
    },
    pdf="PDF (OpenAlex)",
    pdf_license="PDF access and license",
    pdf_pages="pages",
    pdf_unconfirmed="WARNING: the first pages show neither the DOI nor the Scopus title - it may be another version (e.g. a preprint) or another article",
    pdf_no_text="WARNING: the PDF has no text layer (scan)",
    failure_texts={
        DownloadFailure.NOT_PDF: "the downloaded file is not a PDF",
        DownloadFailure.TOO_LARGE: "file larger than research.max_pdf_mb",
        DownloadFailure.UNREADABLE: "PDF damaged or password-protected"
    }
)

RESEARCH_LABELS_BY_LANGUAGE: dict[str, ResearchLabels] = {"pl": POLISH_RESEARCH, "en": ENGLISH_RESEARCH}


def get_research_labels(language: str) -> ResearchLabels:
    return RESEARCH_LABELS_BY_LANGUAGE.get(language, ENGLISH_RESEARCH)
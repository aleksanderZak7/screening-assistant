"""Workbook labels per output language."""

from dataclasses import dataclass

from screening_assistant.domain.assessment import Confidence
from screening_assistant.domain.result import Flag, FlagCode


@dataclass(frozen=True)
class Labels:
    title: str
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

    def describe_flag(self, flag: Flag) -> str:
        text: str = self.flag_texts[flag.code]
        return f"{text}: {flag.detail}" if flag.detail else text


POLISH = Labels(
    title="Tytuł",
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
        FlagCode.MISSING_QUOTE: "Brak cytatu",
        FlagCode.LOW_CONFIDENCE: "Niska pewność decyzji"
    }
)

ENGLISH = Labels(
    title="Title",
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
        FlagCode.MISSING_QUOTE: "Missing quote",
        FlagCode.LOW_CONFIDENCE: "Low decision confidence"
    }
)

LABELS_BY_LANGUAGE: dict[str, Labels] = {"pl": POLISH, "en": ENGLISH}


def get_labels(language: str) -> Labels:
    return LABELS_BY_LANGUAGE.get(language, ENGLISH)
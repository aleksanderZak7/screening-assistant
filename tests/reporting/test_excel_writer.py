"""Which year and DOI a workbook row shows when the PDF and Crossref disagree."""

from typing import Any

import pytest

from screening_assistant.core.config import AppConfig
from screening_assistant.domain.assessment import Assessment, Confidence, Decision
from screening_assistant.domain.result import ArticleResult
from screening_assistant.domain.source import SourceInfo
from screening_assistant.reporting.excel_writer import build_headers, build_row
from screening_assistant.reporting.labels import Labels, get_labels

PUBLISHED = SourceInfo(doi="10.1/published", year=2024, is_doi_confirmed=True)


@pytest.mark.parametrize(
    ("source", "reported_doi", "expected"),
    [
        (PUBLISHED, None, ("2024", "10.1/published")),
        (PUBLISHED.model_copy(update={"is_doi_confirmed": False}), "10.1/reported", ("2022", "10.1/reported")),
        (SourceInfo(doi="10.1/reported", is_doi_confirmed=True), "10.1/reported", ("2022", "10.1/reported")),
        (None, None, ("2022", ''))
    ],
    ids=["preprint PDF", "unconfirmed DOI", "no year found", "no source check"]
)
def test_row_shows_confirmed_year_and_doi(screening_section: dict[str, Any], source: SourceInfo | None,
                                          reported_doi: str | None, expected: tuple[str, str]) -> None:
    config: AppConfig = AppConfig.model_validate(screening_section)
    assessment = Assessment(
        title="Title", publisher="Publisher", year="2022", doi=reported_doi, summary="Summary.",
        decision=Decision.ACCEPTED, decision_rationale="Fits.", confidence=Confidence.HIGH
    )
    result = ArticleResult(
        article_id="a", file_path="a.pdf", file_sha256="hash", model="model", processed_at="2026-01-01T00:00:00+00:00",
        references_stripped=False, assessment=assessment, source=source
    )
    labels: Labels = get_labels(config.output_language)
    row: dict[str, Any] = dict(zip(build_headers(config, labels), build_row(result, config, labels), strict=True))
    
    assert (row[labels.year], row[labels.doi]) == expected
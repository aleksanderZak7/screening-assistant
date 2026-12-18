"""Keywords shown in the workbook are read from the Scopus query."""

import pytest

from screening_assistant.domain.search_query import extract_search_keywords


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("TITLE-ABS-KEY(explainable AND triage) AND PUBYEAR > 2018 AND DOCTYPE(ar OR cp)", "explainable AND triage"),
        ('TITLE-ABS-KEY((xai OR "explainable AI") AND triage)', '(xai OR "explainable AI") AND triage'),
        ("TITLE(triage) AND AUTHKEY(xai)", "triage; xai"),
        ("title-abs-key(triage) AND NOT TITLE(nurse)", "triage; NOT (nurse)"),
        ('KEY("smile :)" AND triage)', '"smile :)" AND triage'),
        ("triage AND xai", "triage AND xai"),
        ("TITLE(triage", "TITLE(triage")
    ],
)
def test_extract_search_keywords(query: str, expected: str) -> None:
    assert extract_search_keywords(query) == expected
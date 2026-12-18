"""Keywords shown in the workbook are read from the Scopus query."""

import pytest

from screening_assistant.domain.search_query import extract_search_keywords


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("TITLE-ABS-KEY(<keyword 1> AND <keyword 2>) AND PUBYEAR > 2018 AND DOCTYPE(ar OR cp)", "<keyword 1> AND <keyword 2>"),
        ('TITLE-ABS-KEY((<keyword 2> OR "<exact phrase>") AND <keyword 1>)', '(<keyword 2> OR "<exact phrase>") AND <keyword 1>'),
        ("TITLE(<keyword 1>) AND AUTHKEY(<keyword 2>)", "<keyword 1>; <keyword 2>"),
        ("title-abs-key(<keyword 1>) AND NOT TITLE(<excluded keyword>)", "<keyword 1>; NOT (<excluded keyword>)"),
        ('KEY("smile :)" AND <keyword 1>)', '"smile :)" AND <keyword 1>'),
        ("<keyword 1> AND <keyword 2>", "<keyword 1> AND <keyword 2>"),
        ("TITLE(<keyword 1>", "TITLE(<keyword 1>")
    ],
)
def test_extract_search_keywords(query: str, expected: str) -> None:
    assert extract_search_keywords(query) == expected
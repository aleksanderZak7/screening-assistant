"""Research prompt, fingerprint and the check of a submitted decision."""

import json
from typing import Any

import pytest

from screening_assistant.agent.prescreen import (
    DecisionReview,
    DecisionReviewer,
    build_prescreen_system_prompt,
    build_record_message,
    compute_prescreen_fingerprint,
)
from screening_assistant.core.config import PrescreenConfig
from screening_assistant.domain.candidate import ScopusRecord
from screening_assistant.domain.prescreen import QuoteField, ResearchFlag

RECORD = ScopusRecord(
    eid='1', doi="10.1/a", title="<Topic of work>", keywords=("<keyword 1>", "<keyword 2>"),
    abstract="We evaluate a method for the topic of work on a sample data set and report the results."
)
GOOD_QUOTE: dict[str, str] = {"text": "a method for the topic of work on a sample data set", "field": "abstract"}
BAD_QUOTE: dict[str, str] = {"text": "a sentence that was invented and is not in the record", "field": "abstract"}
THRESHOLD: float = 90.0


def submission(*quotes: dict[str, str], **overrides: Any) -> str:
    return json.dumps({"include": True, "reason": "Fits.", "quotes": list(quotes), **overrides})


def make_reviewer(record: ScopusRecord = RECORD) -> DecisionReviewer:
    return DecisionReviewer(record, "fingerprint", THRESHOLD)


@pytest.mark.parametrize("include", [True, False])
def test_decision_with_a_verified_quote_is_accepted(include: bool) -> None:
    review: DecisionReview = make_reviewer().review(submission(GOOD_QUOTE, include=include))

    assert review.decision is not None
    assert review.decision.include is include
    assert review.decision.quotes[0].is_verified
    assert review.decision.flags == ()
    assert review.decision.fingerprint == "fingerprint"


@pytest.mark.parametrize(
    ("quotes", "flag"), [((BAD_QUOTE,), ResearchFlag.UNVERIFIED_QUOTES), ((), ResearchFlag.NO_QUOTES)]
)
def test_wrong_or_missing_quotes_are_sent_back_once_and_then_flagged(quotes: tuple[dict[str, str], ...], flag: ResearchFlag) -> None:
    reviewer: DecisionReviewer = make_reviewer()

    first: DecisionReview = reviewer.review(submission(*quotes))
    second: DecisionReview = reviewer.review(submission(*quotes))

    assert first.decision is None and "NOT accepted" in first.message
    assert second.decision is not None
    assert second.decision.flags == (flag,)


def test_quote_from_another_field_gets_the_right_field() -> None:
    review: DecisionReview = make_reviewer().review(submission({"text": "<keyword 2>", "field": "title"}))

    assert review.decision is not None
    assert review.decision.quotes[0].field == QuoteField.KEYWORDS


def test_quote_longer_than_the_title_is_not_verified_by_the_title_inside_it() -> None:
    quote: dict[str, str] = {"text": "<Topic of work> followed by a claim that the title does not make", "field": "title"}

    review: DecisionReview = make_reviewer().review(submission(quote))

    assert review.decision is None


@pytest.mark.parametrize("arguments", ["{", submission(GOOD_QUOTE, reason="  "), submission(GOOD_QUOTE, include="perhaps"), "{}"])
def test_invalid_arguments_are_never_accepted(arguments: str) -> None:
    reviewer: DecisionReviewer = make_reviewer()

    assert [reviewer.review(arguments).decision for _ in range(3)] == [None, None, None]


def test_missing_abstract_is_flagged_and_announced_to_the_model() -> None:
    record: ScopusRecord = RECORD.model_copy(update={"abstract": None})
    review: DecisionReview = make_reviewer(record).review(submission({"text": "<Topic of work>", "field": "title"}))

    assert review.decision is not None
    assert review.decision.flags == (ResearchFlag.NO_ABSTRACT,)
    assert "<abstract>\n(not available)" in build_record_message(record)


def test_prompt_contains_the_configured_criteria() -> None:
    prescreen = PrescreenConfig(context="<Description of the review>.", accept=("<Accept rule>",), skip=("<Skip rule>",))

    prompt: str = build_prescreen_system_prompt(prescreen, "pl")

    for text in ("<Description of the review>.", "- <Accept rule>", "- <Skip rule>", "in Polish", "When in doubt, include"):
        assert text in prompt


def test_fingerprint_changes_with_criteria_and_language() -> None:
    base = PrescreenConfig(context="A")

    assert compute_prescreen_fingerprint(base, "pl") == compute_prescreen_fingerprint(PrescreenConfig(context="A"), "pl")
    assert compute_prescreen_fingerprint(base, "pl") != compute_prescreen_fingerprint(base, "en")
    assert compute_prescreen_fingerprint(base, "pl") != compute_prescreen_fingerprint(PrescreenConfig(context="B"), "pl")
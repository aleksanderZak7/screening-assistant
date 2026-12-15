"""Validation of a submitted assessment: schema, configured columns and verbatim quotes."""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from pydantic import ValidationError

from screening_assistant.agent.prompts import get_not_stated_marker
from screening_assistant.core.config import AppConfig, ColumnConfig
from screening_assistant.domain.article import QuoteVerification
from screening_assistant.domain.assessment import Assessment, ColumnValue, Confidence, Quote
from screening_assistant.domain.result import Flag, FlagCode

VERBATIM_PREVIEW_CHARS: int = 120
KEYWORD_SEPARATOR: re.Pattern[str] = re.compile(r"\s*[;,\u00b7\u2022|]\s*")
KEYWORD_SEPARATORS: tuple[str, ...] = (" \u00b7 ", "; ", ", ", " \u2022 ", " | ", " ")


def keyword_separator_variants(text: str) -> list[str]:
    """The keyword list rejoined with each common separator."""
    keywords: list[str] = [keyword for keyword in KEYWORD_SEPARATOR.split(text.strip()) if keyword]
    variants: list[str] = [separator.join(keywords) for separator in KEYWORD_SEPARATORS]
    return [variant for variant in dict.fromkeys(variants) if variant != text.strip()]


class QuoteVerifier(Protocol):
    async def verify_quote(self, article_id: str, quote: str) -> QuoteVerification: ...


@dataclass(frozen=True)
class SubmissionReview:
    """Outcome of reviewing one submit_assessment call.

    `problems` must be fixed by the model; `quote_problems` are sent back only while fix rounds remain.
    """

    assessment: Assessment | None
    problems: tuple[str, ...] = ()
    quote_problems: tuple[str, ...] = ()

    @property
    def has_problems(self) -> bool:
        return bool(self.problems or self.quote_problems)

    def to_feedback(self) -> str:
        lines: list[str] = [
            "The assessment was NOT accepted. Fix the problems below and call submit_assessment again "
            "with the COMPLETE corrected assessment."
        ]
        if self.problems:
            lines.append("Structural problems:")
            lines.extend(f"- {problem}" for problem in self.problems)
        if self.quote_problems:
            lines.append(
                "Quote problems - these quotes were not found verbatim in the article text. Find the exact wording "
                "in the PDF and copy it character for character (you can check it with verify_quote), or remove the "
                "quote and the claim it supports:"
            )
            lines.extend(f"- {problem}" for problem in self.quote_problems)
        return '\n'.join(lines)


def is_not_stated(description: str, language: str) -> bool:
    return description.strip().lower().startswith(get_not_stated_marker(language).lower())


class SubmissionReviewer:
    def __init__(self, config: AppConfig, tools: QuoteVerifier) -> None:
        self.config: AppConfig = config
        self.tools: QuoteVerifier = tools

    async def review(self, article_id: str, raw_arguments: str) -> SubmissionReview:
        """Parse, validate and quote-check a submission.

        Returns:
            The review; its assessment (when parseable) has canonical column names and verified quotes.
        """
        parsed: Assessment | str = _parse(raw_arguments)
        if isinstance(parsed, str):
            return SubmissionReview(assessment=None, problems=(parsed,))

        columns, missing = self._canonical_columns(parsed.columns)
        problems: tuple[str, ...] = (
            (f"Missing columns: {', '.join(missing)}. Provide all configured columns.",) if missing else ()
        )
        missing_quote_problems: list[str] = self._find_missing_quotes(parsed.decision_quotes, columns)

        decision_quotes, decision_problems = await self._verify_all(article_id, parsed.decision_quotes, "decision")
        abstract, abstract_problems = await self._verify_verbatim(
            article_id, parsed.abstract, "abstract", "mark text inserted into it by the layout with [...]"
        )
        
        keywords, keyword_problems = await self._verify_verbatim(
            article_id, parsed.keywords, "keywords", "keep the separators as printed, or use null if the "
            "article lists no keywords", variants=keyword_separator_variants
        )
        
        if not parsed.agent_keywords:
            problems = (*problems, "agent_keywords is empty: give 5-10 keywords based on the article.")
        verified_columns: dict[str, ColumnValue] = {}
        column_problems: list[str] = []
        
        for name, value in columns.items():
            quotes, quote_problems = await self._verify_all(article_id, value.quotes, name)
            verified_columns[name] = value.model_copy(update={"quotes": quotes})
            column_problems.extend(quote_problems)

        assessment: Assessment = parsed.model_copy(
            update={
                "abstract": abstract,
                "keywords": keywords,
                "decision_quotes": decision_quotes,
                "columns": verified_columns
            }
        )
        return SubmissionReview(
            assessment=assessment,
            problems=problems,
            quote_problems=(
                *missing_quote_problems, *abstract_problems, *keyword_problems, *decision_problems, *column_problems
            )
        )

    def _canonical_columns(self, submitted: dict[str, ColumnValue]) -> tuple[dict[str, ColumnValue], list[str]]:
        """Match submitted column keys case-insensitively to configured names; drop unknown keys."""
        configured: dict[str, str] = {column.name.lower(): column.name for column in self.config.columns}
        columns: dict[str, ColumnValue] = {}
        for key, value in submitted.items():
            canonical: str | None = configured.get(key.strip().lower())
            if canonical is not None:
                columns[canonical] = value
                
        missing: list[str] = [name for name in configured.values() if name not in columns]
        return columns, missing

    def _find_missing_quotes(self, decision_quotes: tuple[Quote, ...], columns: dict[str, ColumnValue]) -> list[str]:
        problems: list[str] = []
        if not decision_quotes:
            problems.append("decision_quotes is empty: support the decision with at least one quote.")
            
        marker: str = get_not_stated_marker(self.config.output_language)
        for column in self.config.columns:
            value: ColumnValue | None = columns.get(column.name)
            if value is not None and self.is_quote_missing(column, value):
                problems.append(f"Column '{column.name}' needs a supporting quote, or the description must be exactly \"{marker}\".")
        return problems

    def is_quote_missing(self, column: ColumnConfig, value: ColumnValue) -> bool:
        return (
            column.is_quote_required
            and not value.quotes
            and not is_not_stated(value.description, self.config.output_language)
        )

    async def _verify_verbatim(self, article_id: str, text: Quote | None, label: str, hint: str, 
                               variants: Callable[[str], list[str]] | None = None) -> tuple[Quote | None, list[str]]:
        """Verify a field copied verbatim from the article (abstract, keywords) like a quote."""
        if text is None:
            return None, []
        verified, _ = await self._verify_all(article_id, (text,), label)
        
        checked: Quote = verified[0]
        for variant in variants(text.text) if variants is not None and checked.is_verified is False else []:
            alternative, _ = await self._verify_all(article_id, (text.model_copy(update={"text": variant}),), label)
            if alternative[0].is_verified:
                # Keep the model's spelling; only the verification result comes from the variant.
                checked = alternative[0].model_copy(update={"text": text.text})
                break
        if checked.is_verified is not False:
            return checked, []
        
        start: str = text.text.strip()[:VERBATIM_PREVIEW_CHARS]
        problem: str = f"[{label}] starting \"{start}...\" (match score {checked.match_score}) - copy the {label} exactly as printed; {hint}"
        return checked, [problem]

    async def _verify_all(self, article_id: str, quotes: tuple[Quote, ...], label: str) -> tuple[tuple[Quote, ...], list[str]]:
        verified: list[Quote] = []
        problems: list[str] = []
        for quote in quotes:
            check: QuoteVerification = await self.tools.verify_quote(article_id, quote.text)
            page: int | None = check.page if check.is_verified and check.page else quote.page
            verified.append(
                quote.model_copy(
                    update={
                        "is_verified": check.is_verified,
                        "match_score": check.score,
                        "page": page
                    }
                )
            )
            if not check.is_verified:
                problems.append(f"[{label}] \"{quote.text}\" (match score {check.score})")
        return tuple(verified), problems


def collect_flags(config: AppConfig, reviewer: SubmissionReviewer, assessment: Assessment, *, has_text: bool) -> tuple[Flag, ...]:
    """Flags for a human reviewer.

    Args:
        config: Application configuration.
        reviewer: Reviewer used to decide whether a column lacks a required quote.
        assessment: The accepted assessment.
        has_text: Whether the PDF has a text layer; without it no quote can be verified.
    """
    flags: list[Flag] = []
    if not has_text:
        flags.append(Flag(code=FlagCode.NO_TEXT_LAYER))
        
    if assessment.abstract is not None and assessment.abstract.is_verified is False:
        flags.append(Flag(code=FlagCode.UNVERIFIED_ABSTRACT))

    if assessment.keywords is not None and assessment.keywords.is_verified is False:
        flags.append(Flag(code=FlagCode.UNVERIFIED_KEYWORDS))
    unverified_count: int = sum(1 for quote in assessment.all_quotes() if quote.is_verified is False)
    
    if unverified_count:
        flags.append(Flag(code=FlagCode.UNVERIFIED_QUOTES, detail=str(unverified_count)))
        
    for column in config.columns:
        value: ColumnValue | None = assessment.columns.get(column.name)
        if value is not None and reviewer.is_quote_missing(column, value):
            flags.append(Flag(code=FlagCode.MISSING_QUOTE, detail=column.name))
            
    if assessment.confidence == Confidence.LOW:
        flags.append(Flag(code=FlagCode.LOW_CONFIDENCE))
    return tuple(flags)


def _parse(raw_arguments: str) -> Assessment | str:
    """Return the parsed assessment, or a problem description for the model."""
    try:
        payload: Any = json.loads(raw_arguments)
    except json.JSONDecodeError as e:
        return f"Arguments are not valid JSON: {e}"
    if not isinstance(payload, dict):
        return "Arguments must be a JSON object."
    try:
        return Assessment.model_validate(payload)
    except ValidationError as e:
        return f"Schema validation failed: {e}"
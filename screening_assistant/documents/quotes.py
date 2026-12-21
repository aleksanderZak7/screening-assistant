"""Deterministic verification that quotes produced by the model really occur in the article."""

import bisect
import re
import unicodedata
from rapidfuzz import fuzz

from screening_assistant.domain.article import QuoteVerification

# Typographic quotes, dashes, non-breaking space and soft hyphen are mapped to plain ASCII before matching.
CHARACTER_MAP: dict[int, str] = str.maketrans(
    {
        '\u2018': "'",
        '\u2019': "'",
        '\u201a': "'",
        '\u201b': "'",
        '\u201c': '"',
        '\u201d': '"',
        '\u201e': '"',
        '\u00ab': '"',
        '\u00bb': '"',
        '\u2010': '-',
        '\u2011': '-',
        '\u2012': '-',
        '\u2013': '-',
        '\u2014': '-',
        '\u2212': '-',
        '\u00a0': ' ',
        '\u00ad': ''
    }
)
ELLIPSIS_SPLIT: re.Pattern[str] = re.compile(r"\s*(?:\.\.\.|…|\[\.\.\.\]|\[…\])\s*")
HYPHENATED_LINE_BREAK: re.Pattern[str] = re.compile(r"(\w)-\s*\n\s*(\w)")
# Markup of the text sent to the model that may be copied into a quote.
MARKUP_TAG: re.Pattern[str] = re.compile(r"</?(?:sup|sub)>", re.IGNORECASE)
WHITESPACE: re.Pattern[str] = re.compile(r"\s+")
# Shorter fragments around an ellipsis ("the ... model") match almost anywhere, so they are ignored.
MIN_SEGMENT_CHARS: int = 12
EXACT_MATCH_SCORE: float = 100.0


def normalize(text: str) -> str:
    """Normalize text for matching: unicode forms, quotes, dashes, hyphenation and whitespace."""
    result: str = unicodedata.normalize("NFKC", text).translate(CHARACTER_MAP)
    result = HYPHENATED_LINE_BREAK.sub(r"\1\2", result)
    result = WHITESPACE.sub(' ', result)
    return result.strip().lower()


def _split_segments(quote: str) -> list[str]:
    cleaned: str = MARKUP_TAG.sub('', quote).strip().strip("\"'").strip()
    segments: list[str] = [normalize(part) for part in ELLIPSIS_SPLIT.split(cleaned)]
    non_empty: list[str] = [segment for segment in segments if segment]
    long_segments: list[str] = [segment for segment in non_empty if len(segment) >= MIN_SEGMENT_CHARS]
    return long_segments or non_empty


class QuoteIndex:
    """Normalized article text with a mapping from character offsets back to page numbers."""

    def __init__(self, pages: tuple[str, ...] | list[str]) -> None:
        normalized_pages: list[str] = [normalize(page) for page in pages]
        
        self.page_starts: list[int] = []
        offset: int = 0
        for page_text in normalized_pages:
            self.page_starts.append(offset)
            offset += len(page_text) + 1
        self.text: str = ' '.join(normalized_pages)

    def page_at(self, offset: int) -> int:
        return bisect.bisect_right(self.page_starts, offset)

    def _find_segment(self, segment: str, threshold: float) -> tuple[float, int | None]:
        position: int = self.text.find(segment)
        if position >= 0:
            return EXACT_MATCH_SCORE, position
        if not self.text:
            return 0.0, None
        alignment = fuzz.partial_ratio_alignment(segment, self.text, score_cutoff=threshold)
        if alignment is None:
            return 0.0, None
        return float(alignment.score), alignment.dest_start

    def check(self, quote: str, threshold: float) -> QuoteVerification:
        """Check a quote against the article; an ellipsis splits it into segments that must all be found.

        Args:
            quote: Quote as written by the model.
            threshold: Minimum fuzzy match score (0-100) for every segment.

        Returns:
            Whether the quote is verified, the lowest segment score and the page of the first match.
        """
        segments: list[str] = _split_segments(quote)
        if not segments:
            return QuoteVerification(is_verified=False, score=0.0, page=None)
        
        matches: list[tuple[float, int | None]] = [self._find_segment(segment, threshold) for segment in segments]
        lowest_score: float = min(score for score, _ in matches)
        positions: list[int] = [position for _, position in matches if position is not None]
        
        page: int | None = self.page_at(positions[0]) if positions else None
        return QuoteVerification(is_verified=lowest_score >= threshold, score=round(lowest_score, 1), page=page)
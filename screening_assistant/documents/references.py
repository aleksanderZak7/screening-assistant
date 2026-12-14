"""Locating and removing the reference list of an article."""

import re
from dataclasses import dataclass

REFERENCES_HEADING: re.Pattern[str] = re.compile(
    r"^\s*(?:[0-9IVX]+\.?\s*)?(?:references(?: and notes)?|bibliography|literature cited|works cited|"
    r"cited literature|literatura|bibliografia|piśmiennictwo|literaturverzeichnis)\s*:?\s*$",
    re.IGNORECASE
)
BACK_MATTER_HEADING: re.Pattern[str] = re.compile(
    r"^\s*(?:[0-9A-Z]+\.?\s*)?(?:appendix|appendices|supplementary (?:material|materials|information|data)|"
    r"załącznik|załączniki|aneks)\b.{0,80}$",
    re.IGNORECASE
)
# A heading in the first part of the text is a table of contents entry or a mention, not the reference list.
REFERENCES_MIN_POSITION: float = 0.4


@dataclass(frozen=True, order=True)
class LinePosition:
    page: int
    line: int


@dataclass(frozen=True)
class ReferenceSpan:
    """Lines [start, end) belong to the reference list; end is None when it runs to the end of the document."""

    start: LinePosition
    end: LinePosition | None

    def contains(self, position: LinePosition) -> bool:
        return position >= self.start and (self.end is None or position < self.end)


def _find_start(page_lines: list[list[str]]) -> LinePosition | None:
    total_chars: int = sum(len(line) + 1 for lines in page_lines for line in lines)
    if total_chars == 0:
        return None
    
    start: LinePosition | None = None
    offset: int = 0
    for page_index, lines in enumerate(page_lines):
        for line_index, line in enumerate(lines):
            if offset / total_chars >= REFERENCES_MIN_POSITION and REFERENCES_HEADING.match(line):
                start = LinePosition(page_index, line_index)
            offset += len(line) + 1
    return start


def _find_end(page_lines: list[list[str]], start: LinePosition) -> LinePosition | None:
    for page_index in range(start.page, len(page_lines)):
        first_line: int = start.line + 1 if page_index == start.page else 0
        for line_index in range(first_line, len(page_lines[page_index])):
            if BACK_MATTER_HEADING.match(page_lines[page_index][line_index]):
                return LinePosition(page_index, line_index)
    return None


def locate_references(page_lines: list[list[str]]) -> ReferenceSpan | None:
    """Find the reference list in text given as lines per page.

    The last references heading after REFERENCES_MIN_POSITION of the text starts the span; the first
    appendix / supplementary heading after it ends the span, so appendices are kept.

    Args:
        page_lines: For every page, its text lines in reading order.

    Returns:
        The span to remove, or None when no reference heading was found.
    """
    start: LinePosition | None = _find_start(page_lines)
    if start is None:
        return None
    return ReferenceSpan(start=start, end=_find_end(page_lines, start))
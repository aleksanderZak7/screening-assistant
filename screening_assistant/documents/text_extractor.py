"""Turns an article PDF into Markdown text for the model: fewer tokens than the PDF, whose pages also count as images.

The characters come from the PDF's own text layer, never from OCR, which guesses them. The layout analysis keeps
the reading order of columns and the cells of tables; text it leaves out is added at the end of its page. A page whose
sentences it mixed up (e.g. the cells of a table without lines) is sent as the plain text layer instead.
"""

import re
from collections import Counter
from dataclasses import dataclass

import pymupdf
import pymupdf4llm

from screening_assistant.core.errors import DocumentError
from screening_assistant.documents.pdf_trimmer import TrimmedPdf
from screening_assistant.documents.quotes import QuoteIndex

MIN_PAGE_CHARS: int = 100
# A line repeated on this many pages (page numbers ignored) is a running header, a footer or a download stamp.
MIN_REPEATED_PAGES: int = 3
# Share of a line's words that must be missing from the Markdown for the line to count as left out.
MISSING_WORDS_SHARE: float = 0.6
# A page is mixed up when at least this many of its sentences, and this share, are not in its text layer.
MIN_MIXED_SENTENCES: int = 3
MIXED_SENTENCES_SHARE: float = 0.3
SENTENCE_MATCH_THRESHOLD: float = 90.0
MIN_SENTENCE_CHARS: int = 60

PICTURE_START: str = "<!-- Start of picture text -->"
PICTURE_END: str = "<!-- End of picture text -->"
NO_PAGE_TEXT: str = "[No text on this page: probably a figure or a scan]"
LEFT_OUT_HEADER: str = "[Other text on this page]"

SENTENCE_END: re.Pattern[str] = re.compile(r"(?<=[.!?])\s+")
WORD: re.Pattern[str] = re.compile(r"\w+")
DIGITS: re.Pattern[str] = re.compile(r"\d+")
HYPHENATED_CELL_BREAK: re.Pattern[str] = re.compile(r"(\w)-<br>(?=\w)")
CELL_BREAK: re.Pattern[str] = re.compile(r"\s*<br>\s*")
STRONG_OR_STRUCK: re.Pattern[str] = re.compile(r"\*\*|~~")
EMPHASIS: re.Pattern[str] = re.compile(r"(?<!\w)_(\S(?:[^_\n]*\S)?)_(?!\w)")
BLANK_LINES: re.Pattern[str] = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class ExtractedText:
    text: str
    original_page_numbers: tuple[int, ...]
    references_removed: bool


def _clean_markdown(markdown: str) -> str:
    """Drop formatting that only costs tokens and would end up in quotes; table cells and superscripts stay."""
    result: str = markdown.replace(PICTURE_START, "[Text in a figure or formula]").replace(PICTURE_END, '')
    result = HYPHENATED_CELL_BREAK.sub(r"\1", result)
    result = CELL_BREAK.sub(' ', result)
    result = STRONG_OR_STRUCK.sub('', result)
    result = EMPHASIS.sub(r"\1", result)
    return BLANK_LINES.sub("\n\n", result).strip()


def _line_key(line: str) -> str:
    return DIGITS.sub('#', line.strip().lower())


def _repeated_lines(pages: list[str]) -> set[str]:
    counts: Counter[str] = Counter(key for page in pages for key in {_line_key(line) for line in page.splitlines()})
    return {key for key, count in counts.items() if count >= MIN_REPEATED_PAGES}


def find_left_out_lines(plain: str, markdown: str, repeated: set[str]) -> list[str]:
    """Lines of the page's text layer that did not make it into the Markdown, without running headers."""
    available: Counter[str] = Counter(WORD.findall(markdown.lower()))
    left_out: list[str] = []
    for line in plain.splitlines():
        words: list[str] = WORD.findall(line.lower())
        if not words:
            continue
        missing: int = 0
        for word in words:
            if available[word] > 0:
                available[word] -= 1
            else:
                missing += 1
        if missing / len(words) > MISSING_WORDS_SHARE and _line_key(line) not in repeated:
            left_out.append(line.strip())
    return left_out


def is_mixed_up(plain: str, body: str) -> bool:
    """Whether the layout analysis joined text that does not belong together."""
    sentences: list[str] = [
        sentence
        for line in body.splitlines()
        if not line.startswith(('|', '['))
        for sentence in SENTENCE_END.split(line)
        if len(sentence) >= MIN_SENTENCE_CHARS
    ]
    index = QuoteIndex([plain])
    mixed: int = sum(1 for sentence in sentences if not index.check(sentence, SENTENCE_MATCH_THRESHOLD).is_verified)
    return mixed >= MIN_MIXED_SENTENCES and mixed / len(sentences) >= MIXED_SENTENCES_SHARE


def _build_page(number: int, plain: str, markdown: str, repeated: set[str]) -> str:
    body: str = _clean_markdown(markdown)
    if is_mixed_up(plain, body):
        return f"[Page {number}]\n{plain.strip()}"
    # Hyphenated line breaks are joined in the Markdown, so they are joined here before comparing.
    left_out: list[str] = find_left_out_lines(re.sub(r"(\w)-\n(?=\w)", r"\1", plain), body, repeated)
    parts: list[str] = [f"[Page {number}]", body or NO_PAGE_TEXT]
    if left_out:
        parts.extend([LEFT_OUT_HEADER, '\n'.join(left_out)])
    return '\n'.join(parts)


def extract_text(pdf: TrimmedPdf, file_name: str) -> ExtractedText:
    """Convert the prepared PDF to Markdown, each page starting with its original page number.

    Raises:
        DocumentError: If the PDF cannot be read, or most of its pages have no text (a scan).
    """
    try:
        with pymupdf.open(stream=pdf.data, filetype="pdf") as document:
            plain_pages: list[str] = [page.get_text("text") for page in document] # type: ignore
            empty_pages: int = sum(1 for page in plain_pages if len(page.strip()) < MIN_PAGE_CHARS)
            if empty_pages * 2 > len(plain_pages):
                raise DocumentError(
                    f"{file_name} has no text on {empty_pages} of {len(plain_pages)} pages (probably a scan): "
                    "set screening.input.format to \"pdf\" to assess it"
                )
            chunks: list[dict[str, str]] = pymupdf4llm.to_markdown(document, page_chunks=True, use_ocr=False) # type: ignore
    except (pymupdf.FileDataError, RuntimeError, ValueError) as e:
        raise DocumentError(f"Cannot extract the text of {file_name}: {e}") from e

    repeated: set[str] = _repeated_lines(plain_pages)
    pages: list[str] = [
        _build_page(number, plain, chunk["text"], repeated)
        for number, plain, chunk in zip(pdf.original_page_numbers, plain_pages, chunks, strict=True)
    ]
    # Broken fonts can yield lone surrogates, which cannot be sent as UTF-8.
    text: str = "\n\n".join(pages).encode("utf-8", errors="replace").decode("utf-8")
    return ExtractedText(text, pdf.original_page_numbers, pdf.references_removed)

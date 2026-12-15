"""Builds a copy of a PDF with the reference list removed, to send the PDF itself to the LLM."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf

from screening_assistant.core.errors import DocumentError
from screening_assistant.documents.references import LinePosition, ReferenceSpan, locate_references

TEXT_BLOCK_TYPE: int = 0
# Only text lines are needed; without this flag PyMuPDF also extracts every image, which can take seconds
# on pages built from thousands of small images.
TEXT_ONLY_FLAGS: int = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
WHITE: tuple[float, float, float] = (1.0, 1.0, 1.0)
# Line boxes include ascender/descender space; shrinking avoids touching characters of neighbouring lines.
LINE_BOX_INSET: float = 0.5


@dataclass(frozen=True)
class TrimmedPdf:
    data: bytes
    original_page_numbers: tuple[int, ...]
    references_removed: bool


@dataclass(frozen=True)
class PdfLine:
    text: str
    rect: pymupdf.Rect


def _read_lines(page: Any) -> list[PdfLine]:
    lines: list[PdfLine] = []
    for block in page.get_text("dict", flags=TEXT_ONLY_FLAGS)["blocks"]:
        if block.get("type") != TEXT_BLOCK_TYPE:
            continue
        
        for line in block["lines"]:
            text: str = ''.join(span["text"] for span in line["spans"])
            lines.append(PdfLine(text=text, rect=pymupdf.Rect(line["bbox"])))
    return lines


def _redact_lines(page: Any, lines: list[PdfLine]) -> None:
    for line in lines:
        rect: pymupdf.Rect = line.rect + (0, LINE_BOX_INSET, 0, -LINE_BOX_INSET)
        page.add_redact_annot(rect, fill=WHITE)
    page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE)


def _remove_span(pdf: Any, layout: list[list[PdfLine]], span: ReferenceSpan) -> list[int]:
    """Redact reference lines in place; return indexes of pages that consist only of references."""
    pages_to_delete: list[int] = []
    for page_index, lines in enumerate(layout):
        inside: list[PdfLine] = [
            line for line_index, line in enumerate(lines) if span.contains(LinePosition(page_index, line_index))
        ]
        if not inside:
            continue
        if len(inside) == len(lines):
            pages_to_delete.append(page_index)
        else:
            _redact_lines(pdf[page_index], inside)
    return pages_to_delete


def trim_references_from_pdf(path: Path) -> TrimmedPdf:
    """Return the PDF without its reference list.

    Pages made only of references are deleted; on pages that also hold body text or appendices, only the
    reference lines are redacted, so figures and the remaining text stay intact.

    Args:
        path: Original PDF file (never modified).

    Returns:
        PDF bytes plus the original page numbers of the pages that were kept.

    Raises:
        DocumentError: If the PDF cannot be opened.
    """
    try:
        with pymupdf.open(path) as pdf:
            page_count: int = pdf.page_count
            layout: list[list[PdfLine]] = [_read_lines(page) for page in pdf]
            span: ReferenceSpan | None = locate_references([[line.text for line in lines] for lines in layout])
            
            if span is None:
                return TrimmedPdf(path.read_bytes(), tuple(range(1, page_count + 1)), references_removed=False)
            
            deleted: list[int] = _remove_span(pdf, layout, span)
            if deleted:
                pdf.delete_pages(deleted)
            data: bytes = pdf.tobytes(garbage=3, deflate=True)
            
    except (pymupdf.FileDataError, RuntimeError) as e:
        raise DocumentError(f"Cannot trim PDF {path.name}: {e}") from e
    kept: tuple[int, ...] = tuple(index + 1 for index in range(page_count) if index not in deleted)
    return TrimmedPdf(data=data, original_page_numbers=kept, references_removed=True)


def prepare_pdf_for_model(path: Path, *, remove_references: bool) -> TrimmedPdf:
    """The PDF exactly as the model receives it: trimmed of its reference list, or the original file.

    Raises:
        DocumentError: If the PDF cannot be opened.
    """
    if remove_references:
        return trim_references_from_pdf(path)
    try:
        with pymupdf.open(path) as pdf:
            page_count: int = pdf.page_count
    except (pymupdf.FileDataError, RuntimeError) as e:
        raise DocumentError(f"Cannot open PDF {path.name}: {e}") from e
    return TrimmedPdf(path.read_bytes(), tuple(range(1, page_count + 1)), references_removed=False)
"""The article as Markdown text: page numbers, tables, left-out text and scans."""

from pathlib import Path

import pymupdf
import pytest

from screening_assistant.core.errors import DocumentError
from screening_assistant.documents.pdf_trimmer import TrimmedPdf, prepare_pdf_for_model
from screening_assistant.documents.quotes import QuoteIndex
from screening_assistant.documents.text_extractor import (
    ExtractedText,
    _clean_markdown,
    _repeated_lines,
    extract_text,
    find_left_out_lines,
    is_mixed_up,
)

SENTENCE: str = "The study describes the method and reports what was measured in every group of samples. "
TABLE: tuple[tuple[str, ...], ...] = (("Model", "Score", "Error", "Size"), ("Alpha", "0.91", "0.12", "12"), ("Beta", "0.87", '', '3'))


def _add_page(pdf: pymupdf.Document, text: str) -> pymupdf.Page:
    page: pymupdf.Page = pdf.new_page()
    page.insert_textbox((50, 60, 545, 300), text, fontsize=11)
    return page


def _extract(pdf: pymupdf.Document, page_numbers: tuple[int, ...]) -> ExtractedText:
    return extract_text(TrimmedPdf(pdf.tobytes(), page_numbers, references_removed=True), "article.pdf")


def test_every_page_starts_with_its_original_number() -> None:
    with pymupdf.open() as pdf:
        _add_page(pdf, f"First page. {SENTENCE * 3}")
        _add_page(pdf, f"Second page. {SENTENCE * 3}")
        article: ExtractedText = _extract(pdf, (1, 7))

    first, second = article.text.split("[Page 7]")
    assert first.startswith("[Page 1]") and "First page." in first
    assert "Second page." in second
    assert (article.original_page_numbers, article.references_removed) == ((1, 7), True)


def test_empty_table_cell_does_not_shift_the_values() -> None:
    with pymupdf.open() as pdf:
        page: pymupdf.Page = _add_page(pdf, SENTENCE * 3)
        for row, cells in enumerate(TABLE):
            for column, cell in enumerate(cells):
                box = pymupdf.Rect(50 + column * 110, 400 + row * 20, 160 + column * 110, 420 + row * 20)
                page.draw_rect(box)
                page.insert_textbox(box + (3, 3, 0, 0), cell, fontsize=9)
        text: str = _extract(pdf, (1,)).text

    assert "|Alpha|0.91|0.12|12|" in text
    assert "|Beta|0.87||3|" in text


def test_scan_is_refused_with_a_hint(tmp_path: Path) -> None:
    path: Path = tmp_path / "scan.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.save(path)

    with pytest.raises(DocumentError, match="screening.input.format"):
        extract_text(prepare_pdf_for_model(path, remove_references=True), path.name)


def test_page_without_text_is_marked_when_the_others_have_it() -> None:
    with pymupdf.open() as pdf:
        _add_page(pdf, SENTENCE * 3)
        pdf.new_page()
        text: str = _extract(pdf, (1, 2)).text

    assert "[Page 2]\n[No text on this page" in text


def test_text_missing_from_the_layout_is_found_without_running_headers() -> None:
    pages: list[str] = [f"Journal of Tests {number}\nBody text.\n" for number in range(1, 4)]
    repeated: set[str] = _repeated_lines(pages)
    left_out: list[str] = find_left_out_lines("Journal of Tests 2\nBody text.\nbk = P(bias, c)\n", "Body text.", repeated)

    assert left_out == ["bk = P(bias, c)"]


def test_sentences_joined_across_table_cells_are_detected() -> None:
    left: list[str] = [f"The first cell number {n} describes a limitation of the data that were used." for n in range(4)]
    right: list[str] = [f"The second cell number {n} says how the finished model could be applied." for n in range(4)]
    plain: str = '\n'.join([*left, *right])
    crossed: str = '\n'.join(f"{a[:35]} {b[:40]} {a[35:]}" for a, b in zip(left, right, strict=True))

    assert is_mixed_up(plain, crossed)
    assert not is_mixed_up(plain, plain)


def test_formatting_is_removed_but_superscripts_and_names_stay() -> None:
    markdown: str = "**Bold** and _italic_, snake_case_name, 10<sup>-3</sup>\n|phy-<br>sics|two<br>words|"
    assert _clean_markdown(markdown) == "Bold and italic, snake_case_name, 10<sup>-3</sup>\n|physics|two words|"


def test_quote_with_superscript_markup_matches_the_text_layer() -> None:
    index = QuoteIndex(["The error stayed below 10-3 in all of the experiments."])
    assert index.check("The error stayed below 10<sup>-3</sup> in all", 100).is_verified
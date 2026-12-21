"""Article PDFs: discovery, hashing and text extraction for quote verification.

This plain text is used only internally (quote verification, detection of scanned PDFs, DOI). What the model
receives is made by pdf_trimmer and text_extractor, so an extraction error there cannot confirm its own quotes.
"""

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from screening_assistant.core.errors import DocumentError

pymupdf.TOOLS.mupdf_display_errors(False)
pymupdf.TOOLS.mupdf_display_warnings(False)

PDF_SUFFIX: str = ".pdf"
DOI_PATTERN: re.Pattern[str] = re.compile(r"\b(10\.\d{4,9}/[^\s\"<>]+)", re.IGNORECASE)
DOI_SEARCH_PAGES: int = 2
HASH_CHUNK_BYTES: int = 1 << 20


@dataclass(frozen=True)
class Document:
    article_id: str
    path: Path
    pages: tuple[str, ...]
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def has_text(self) -> bool:
        return any(page.strip() for page in self.pages)


def find_doi(pages: list[str], metadata: dict[str, str]) -> str | None:
    """Return the first DOI found in the metadata or on the first pages."""
    candidates: list[str] = [metadata.get("subject", ''), metadata.get("keywords", ''), *pages[:DOI_SEARCH_PAGES]]
    for text in candidates:
        match: re.Match[str] | None = DOI_PATTERN.search(text)
        if match:
            return match.group(1).rstrip(".,;)")
    return None


def compute_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(HASH_CHUNK_BYTES), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_document(path: Path, article_id: str) -> Document:
    """Extract the text of every page of the PDF (the full article, references included).

    Raises:
        DocumentError: If the PDF cannot be opened.
    """
    try:
        with pymupdf.open(path) as pdf:
            pages: list[str] = [page.get_text("text") for page in pdf] # type: ignore
            raw_metadata: dict[str, str | None] = pdf.metadata or {} # type: ignore
            
    except (pymupdf.FileDataError, RuntimeError) as e:
        raise DocumentError(f"Cannot open PDF {path.name}: {e}") from e
    metadata: dict[str, str] = {key: value.strip() for key, value in raw_metadata.items() if value and value.strip()}
    
    doi: str | None = find_doi(pages, metadata)
    if doi:
        metadata = {**metadata, "doi_detected": doi}
    return Document(article_id=article_id, path=path, pages=tuple(pages), metadata=metadata)


def discover_articles(articles_dir: Path, *, is_recursive: bool = False) -> dict[str, Path]:
    """Map article_id (path relative to articles_dir, with forward slashes) to the PDF file.

    Raises:
        DocumentError: If the directory does not exist.
    """
    if not articles_dir.is_dir():
        raise DocumentError(f"Articles directory does not exist: {articles_dir}")
    pattern: str = "**/*" if is_recursive else '*'
    return {
        path.relative_to(articles_dir).as_posix(): path
        for path in sorted(articles_dir.glob(pattern))
        if path.is_file() and path.suffix.lower() == PDF_SUFFIX
    }
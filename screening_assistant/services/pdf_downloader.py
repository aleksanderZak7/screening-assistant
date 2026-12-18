"""Getting one candidate's open-access PDF into the temp folder and checking that the file is usable."""

import hashlib
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import pymupdf

from screening_assistant.core.errors import DocumentError
from screening_assistant.documents.document import Document, compute_file_sha256, load_document
from screening_assistant.domain.candidate import Candidate, ScopusRecord
from screening_assistant.domain.download import DownloadFailure, PdfDownload
from screening_assistant.sources.checker import is_title_in_text
from screening_assistant.sources.openalex import OpenAlexClient, OpenAlexWork

PDF_MAGIC: bytes = b"%PDF-"
PDF_MAGIC_WINDOW: int = 1024
BYTES_PER_MB: int = 1024 * 1024
CONFIRMATION_PAGES: int = 2
PART_PREFIX: str = "part_"
UNSAFE_FILENAME_CHARS: re.Pattern[str] = re.compile(r"[^A-Za-z0-9.-]+")
MAX_NAME_CHARS: int = 80
NAME_HASH_LENGTH: int = 8


class PdfDownloader(Protocol):
    @property
    def remaining_usd(self) -> float | None: ...

    async def fetch(self, candidate: Candidate) -> PdfDownload: ...

    def has_file(self, download: PdfDownload) -> bool: ...


def pdf_file_name(doi: str) -> str:
    """Readable file name of a DOI; the hash keeps DOIs that differ only in replaced characters apart."""
    readable: str = UNSAFE_FILENAME_CHARS.sub('_', doi)[:MAX_NAME_CHARS]
    return f"{readable}_{hashlib.sha256(doi.encode("utf-8")).hexdigest()[:NAME_HASH_LENGTH]}.pdf"


def read_pdf(path: Path) -> Document | DownloadFailure:
    """Open a downloaded file, or say why it cannot be used (a web page, a damaged or password-protected PDF)."""
    with path.open("rb") as file:
        if PDF_MAGIC not in file.read(PDF_MAGIC_WINDOW):
            return DownloadFailure.NOT_PDF
    try:
        with pymupdf.open(path) as pdf:
            if pdf.needs_pass or pdf.page_count == 0:
                return DownloadFailure.UNREADABLE
        return load_document(path, path.name)
    except (DocumentError, RuntimeError, ValueError):
        return DownloadFailure.UNREADABLE


def is_same_article(record: ScopusRecord, text: str) -> bool | None:
    """True when the text of the first pages shows the record's DOI or title; None when there is no text."""
    if not text.strip():
        return None
    return (record.doi is not None and record.doi in text.lower()) or is_title_in_text(record.title, text)


class OpenAlexDownloader:
    def __init__(self, client: OpenAlexClient, target_dir: Path, max_pdf_mb: float) -> None:
        self.client: OpenAlexClient = client
        self.target_dir: Path = target_dir
        self.max_bytes: int = int(max_pdf_mb * BYTES_PER_MB)

    @property
    def remaining_usd(self) -> float | None:
        return self.client.remaining_usd

    def has_file(self, download: PdfDownload) -> bool:
        """True when the PDF is still in the temp folder, unchanged."""
        if download.file_name is None:
            return False
        path: Path = self.target_dir / download.file_name
        return path.is_file() and compute_file_sha256(path) == download.sha256

    async def fetch(self, candidate: Candidate) -> PdfDownload:
        """Look the DOI up and download the PDF when OpenAlex has one; a rejected file is deleted.

        Raises:
            ConfigError: When the key is rejected.
            QuotaExceededError: When the OpenAlex budget is used up.
            DownloadError: When this article should be tried again later (network or server error).
        """
        doi: str | None = candidate.record.doi
        checked_at: str = datetime.now(UTC).isoformat(timespec="seconds")
        work: OpenAlexWork | None = await self.client.find_work(doi) if doi else None
        if doi is None or work is None:
            return PdfDownload(checked_at=checked_at)
        result = PdfDownload(
            openalex_id=work.work_id,
            open_access_status=work.open_access_status,
            license=work.license,
            checked_at=checked_at
        )
        if not work.has_pdf:
            return result

        self.target_dir.mkdir(parents=True, exist_ok=True)
        target: Path = self.target_dir / pdf_file_name(doi)
        part: Path = target.with_name(f"{PART_PREFIX}{target.name}")
        
        try:
            failure: DownloadFailure | None = await self.client.download_pdf(work.work_id, part, self.max_bytes)
            content: Document | DownloadFailure = failure if failure is not None else read_pdf(part)
            
            if isinstance(content, DownloadFailure):
                return result.model_copy(update={"failure": content})
            text: str = '\n'.join(content.pages[:CONFIRMATION_PAGES])
            
            saved: PdfDownload = result.model_copy(
                update={
                    "file_name": target.name,
                    "sha256": compute_file_sha256(part),
                    "size_bytes": part.stat().st_size,
                    "page_count": len(content.pages),
                    "is_confirmed": is_same_article(candidate.record, text)
                }
            )
            part.replace(target)
            return saved
        
        finally:
            part.unlink(missing_ok=True)
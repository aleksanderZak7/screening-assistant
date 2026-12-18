"""Domain model of an article's open-access PDF: where OpenAlex has it and what the download gave."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict


class DownloadFailure(StrEnum):
    """Why a downloaded file was thrown away; downloading it again would give the same file."""

    NOT_PDF = "not_pdf"
    TOO_LARGE = "too_large"
    UNREADABLE = "unreadable"


class PdfDownload(BaseModel):
    """Result of looking for one article's PDF in OpenAlex."""

    model_config = ConfigDict(frozen=True)

    openalex_id: str | None = None
    open_access_status: str | None = None
    license: str | None = None
    file_name: str | None = None
    sha256: str | None = None
    size_bytes: int | None = None
    page_count: int | None = None
    is_confirmed: bool | None = None
    failure: DownloadFailure | None = None
    checked_at: str = ''
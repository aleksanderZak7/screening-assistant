"""Exception hierarchy of the application."""

from datetime import datetime


class ScreeningError(Exception):
    """Base class for all application errors."""


class ConfigError(ScreeningError):
    """Raised when config.json or the environment settings are missing or invalid."""


class DocumentError(ScreeningError):
    """Raised when an article file cannot be found or read."""


class ArticleProcessingError(ScreeningError):
    """Raised when an article cannot be assessed (no text layer, no valid submission, ...)."""


class SourceLookupError(ScreeningError):
    """Raised when a bibliographic service (Crossref, Scopus) cannot be queried for one article."""


class DownloadError(ScreeningError):
    """Raised when one article's PDF cannot be downloaded now (network or server error); worth trying again later."""


class LlmError(ScreeningError):
    """Raised when the LLM call for one article fails (refusal, truncated reply, provider error)."""


class FatalLlmError(LlmError):
    """Raised when every article would fail the same way (bad key, unknown model, missing CLI) - the run stops."""


class QuotaExceededError(ScreeningError):
    """Raised when a service's daily, weekly or subscription limit is used up - the run stops and can be resumed."""

    def __init__(self, service: str, retry_at: datetime | None = None, detail: str = '') -> None:
        self.service: str = service
        self.retry_at: datetime | None = retry_at
        self.detail: str = detail
        when: str = (
            f"retry after {retry_at.astimezone().isoformat(timespec='minutes')}"
            if retry_at is not None
            else "the service did not say when the limit resets"
        )
        reason: str = f": {detail}" if detail else ''
        super().__init__(f"{service} limit reached{reason} ({when})")
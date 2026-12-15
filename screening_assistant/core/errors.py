"""Exception hierarchy of the application."""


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


class LlmError(ScreeningError):
    """Raised when the LLM call for one article fails (refusal, truncated reply, provider error)."""


class FatalLlmError(LlmError):
    """Raised when every article would fail the same way (bad key, unknown model, missing CLI) - the run stops."""
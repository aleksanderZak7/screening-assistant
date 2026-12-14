"""Repository of article documents for the MCP server, with lazy loading and an mtime-based cache."""

from dataclasses import dataclass, field
from pathlib import Path

from screening_assistant.core.config import DEFAULT_QUOTE_THRESHOLD, AppConfig
from screening_assistant.core.errors import DocumentError
from screening_assistant.documents.document import Document, discover_articles, load_document
from screening_assistant.documents.quotes import QuoteIndex


@dataclass(frozen=True)
class ServerSettings:
    articles_dir: Path
    is_recursive: bool = False
    should_strip_references: bool = True
    quote_threshold: float = DEFAULT_QUOTE_THRESHOLD


def server_settings_from_config(config: AppConfig) -> ServerSettings:
    return ServerSettings(
        articles_dir=config.articles_dir,
        is_recursive=config.input.recursive,
        should_strip_references=config.strip_references,
        quote_threshold=config.agent.quote_match_threshold
    )


@dataclass(frozen=True)
class LoadedArticle:
    modified_at: float
    document: Document
    quote_index: QuoteIndex


@dataclass
class ArticleStore:
    settings: ServerSettings
    _loaded: dict[str, LoadedArticle] = field(default_factory=dict)

    def list_articles(self) -> dict[str, Path]:
        return discover_articles(self.settings.articles_dir, is_recursive=self.settings.is_recursive)

    def resolve_path(self, article_id: str) -> Path:
        """Map an article_id to its file; only files inside articles_dir are reachable.

        Raises:
            DocumentError: If the id is unknown.
        """
        path: Path | None = self.list_articles().get(article_id)
        if path is None:
            raise DocumentError(f"Unknown article_id '{article_id}'")
        return path

    def get(self, article_id: str) -> LoadedArticle:
        path: Path = self.resolve_path(article_id)
        modified_at: float = path.stat().st_mtime
        cached: LoadedArticle | None = self._loaded.get(article_id)
        if cached is not None and cached.modified_at == modified_at:
            return cached
        document: Document = load_document(path, article_id)
        loaded = LoadedArticle(modified_at, document, QuoteIndex(document.pages))
        self._loaded[article_id] = loaded
        return loaded
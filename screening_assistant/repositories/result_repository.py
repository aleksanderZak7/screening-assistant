"""Persistence of per-article results (JSON files), making runs resumable."""

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Protocol

from pydantic import ValidationError

from screening_assistant.core.config import AppConfig, ArticleFormat
from screening_assistant.documents.document import compute_file_sha256
from screening_assistant.domain.result import ArticleResult

logger: logging.Logger = logging.getLogger(__name__)

FINGERPRINT_LENGTH: int = 16
UNSAFE_FILENAME_CHARS: re.Pattern[str] = re.compile(r"[^A-Za-z0-9._-]")


def compute_config_fingerprint(config: AppConfig) -> str:
    """Hash of every setting that changes the assessment; a different fingerprint forces re-processing."""
    relevant: dict[str, object] = {
        "provider": config.llm.provider.value,
        "model": config.llm.model,
        "language": config.output_language,
        "strip_references": config.strip_references,
        "project": config.project.model_dump(mode="json"),
        "columns": [column.model_dump(mode="json") for column in config.columns]
    }
    if config.input.format != ArticleFormat.PDF:
        # Left out for PDF, so results from before this setting existed stay valid.
        relevant["article_format"] = config.input.format.value
    encoded: bytes = json.dumps(relevant, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:FINGERPRINT_LENGTH]


class ResultRepository(Protocol):
    def find(self, article_id: str) -> ArticleResult | None: ...

    def save(self, result: ArticleResult) -> None: ...


class JsonResultRepository:
    """One JSON file per article in the cache directory."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir: Path = cache_dir

    def _path_for(self, article_id: str) -> Path:
        safe_name: str = UNSAFE_FILENAME_CHARS.sub('_', article_id.replace('/', "__"))
        return self.cache_dir / f"{safe_name}.json"

    def find(self, article_id: str) -> ArticleResult | None:
        path: Path = self._path_for(article_id)
        try:
            return ArticleResult.model_validate_json(path.read_text(encoding="utf-8"))

        except FileNotFoundError:
            return None

        except (ValidationError, ValueError) as e:
            logger.warning(f"Ignoring unreadable cache entry {path.name}: {e}")
            return None

    def save(self, result: ArticleResult) -> None:
        """Write atomically (temporary file + rename) so an interrupted run never leaves a broken entry."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path: Path = self._path_for(result.article_id)

        temporary: Path = path.with_suffix(".tmp")
        temporary.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        temporary.replace(path)


def is_result_current(repository: ResultRepository, fingerprint: str, article_id: str, path: Path) -> bool:
    """True when a stored result exists for the same configuration and the same file content."""
    cached: ArticleResult | None = repository.find(article_id)
    return (
        cached is not None
        and cached.config_fingerprint == fingerprint
        and cached.file_sha256 == compute_file_sha256(path)
    )
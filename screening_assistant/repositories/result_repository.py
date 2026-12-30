"""Persistence of per-article results (JSON files), making runs resumable."""

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Protocol

from pydantic import ValidationError

from screening_assistant.core.config import AppConfig, ArticleFormat
from screening_assistant.domain.result import ArticleResult
from screening_assistant.repositories.candidate_repository import write_atomically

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

    def find_all(self) -> list[ArticleResult]: ...

    def save(self, result: ArticleResult) -> None: ...


class JsonResultRepository:
    """One JSON file per article in the cache directory."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir: Path = cache_dir

    def _path_for(self, article_id: str) -> Path:
        safe_name: str = UNSAFE_FILENAME_CHARS.sub('_', article_id.replace('/', "__"))
        return self.cache_dir / f"{safe_name}.json"

    def find(self, article_id: str) -> ArticleResult | None:
        return self._read(self._path_for(article_id))

    def find_all(self) -> list[ArticleResult]:
        found: list[ArticleResult | None] = [self._read(path) for path in sorted(self.cache_dir.glob("*.pdf.json"))]
        return [result for result in found if result is not None]

    @staticmethod
    def _read(path: Path) -> ArticleResult | None:
        try:
            return ArticleResult.model_validate_json(path.read_text(encoding="utf-8"))

        except FileNotFoundError:
            return None

        except (ValidationError, ValueError) as e:
            logger.warning(f"Ignoring unreadable cache entry {path.name}: {e}")
            return None

    def save(self, result: ArticleResult) -> None:
        write_atomically(self._path_for(result.article_id), result.model_dump_json(indent=2))

"""Persistence of research mode: one JSON file per candidate and a snapshot of each Scopus search."""

import hashlib
import json
import logging
import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from screening_assistant.domain.candidate import Candidate

logger: logging.Logger = logging.getLogger(__name__)

RESEARCH_CACHE_DIR_NAME: str = "research"
CANDIDATES_DIR_NAME: str = "candidates"
SNAPSHOT_PREFIX: str = "search_"
SNAPSHOT_HASH_LENGTH: int = 16
UNSAFE_FILENAME_CHARS: re.Pattern[str] = re.compile(r"[^A-Za-z0-9._-]")


class SearchSnapshot(BaseModel):
    """The records one Scopus query returned, in relevance order, so later runs do not search again."""

    model_config = ConfigDict(frozen=True)

    query: str
    max_results: int
    searched_at: str
    total_results: int
    candidate_ids: tuple[str, ...]


def _write_atomically(path: Path, content: str) -> None:
    """Temporary file + rename, so an interrupted run never leaves a broken entry."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path = path.with_suffix(".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def compute_search_key(query: str, max_results: int) -> str:
    encoded: bytes = json.dumps({"query": query.strip(), "max_results": max_results}).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:SNAPSHOT_HASH_LENGTH]


class JsonCandidateRepository:
    """`<cache>/research/candidates/<id>.json` per candidate and `<cache>/research/search_<hash>.json` per search."""

    def __init__(self, research_cache_dir: Path) -> None:
        self.research_cache_dir: Path = research_cache_dir

    def _candidate_path(self, candidate_id: str) -> Path:
        safe_name: str = UNSAFE_FILENAME_CHARS.sub('_', candidate_id)
        return self.research_cache_dir / CANDIDATES_DIR_NAME / f"{safe_name}.json"

    def _snapshot_path(self, query: str, max_results: int) -> Path:
        return self.research_cache_dir / f"{SNAPSHOT_PREFIX}{compute_search_key(query, max_results)}.json"

    def find(self, candidate_id: str) -> Candidate | None:
        path: Path = self._candidate_path(candidate_id)
        try:
            candidate = Candidate.model_validate_json(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (ValidationError, ValueError) as e:
            logger.warning(f"Ignoring unreadable research cache entry {path.name}: {e}")
            return None
        # Two DOIs may map to the same file name; never return another article's entry.
        return candidate if candidate.candidate_id == candidate_id else None

    def save(self, candidate: Candidate) -> None:
        _write_atomically(self._candidate_path(candidate.candidate_id), candidate.model_dump_json(indent=2))

    def find_snapshot(self, query: str, max_results: int) -> SearchSnapshot | None:
        path: Path = self._snapshot_path(query, max_results)
        try:
            return SearchSnapshot.model_validate_json(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (ValidationError, ValueError) as e:
            logger.warning(f"Ignoring unreadable search snapshot {path.name}: {e}")
            return None

    def save_snapshot(self, snapshot: SearchSnapshot) -> None:
        _write_atomically(
            self._snapshot_path(snapshot.query, snapshot.max_results), snapshot.model_dump_json(indent=2)
        )


def research_cache_dir(screening_cache_dir: Path) -> Path:
    """Research data lives next to the screening results, in their cache folder."""
    return screening_cache_dir / RESEARCH_CACHE_DIR_NAME

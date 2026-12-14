"""Use case: export the PDFs exactly as the LLM receives them (without the reference list)."""

from dataclasses import dataclass
from pathlib import Path

from screening_assistant.core.config import AppConfig
from screening_assistant.core.errors import DocumentError
from screening_assistant.documents.pdf_trimmer import TrimmedPdf, prepare_pdf_for_model
from screening_assistant.services.screening_service import RunOptions, select_articles

TRIMMED_DIR_NAME: str = "trimmed_pdfs"


@dataclass(frozen=True)
class TrimOutcome:
    article_id: str
    output_path: Path | None
    is_references_removed: bool
    kept_pages: tuple[int, ...] = ()
    error: str | None = None


def default_trim_dir(config: AppConfig) -> Path:
    return config.output_file.parent / TRIMMED_DIR_NAME


def export_trimmed_pdfs(config: AppConfig, output_dir: Path) -> list[TrimOutcome]:
    """Write a trimmed copy of every PDF article into output_dir (original files are never changed)."""
    outcomes: list[TrimOutcome] = []
    for article_id, path in select_articles(config, RunOptions()).items():
        try:
            trimmed: TrimmedPdf = prepare_pdf_for_model(path, remove_references=config.strip_references)
        except DocumentError as e:
            outcomes.append(TrimOutcome(article_id, None, False, error=str(e)))
            continue
        target: Path = output_dir / article_id
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(trimmed.data)
        outcomes.append(TrimOutcome(article_id, target, trimmed.references_removed, trimmed.original_page_numbers))
    return outcomes
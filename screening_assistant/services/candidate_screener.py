"""The last step of research mode: the full assessment of a downloaded article with the screening engine."""

import logging
from functools import cached_property
from pathlib import Path

from screening_assistant.core.config import AppConfig
from screening_assistant.domain.candidate import Candidate
from screening_assistant.domain.download import PdfDownload
from screening_assistant.domain.result import ArticleResult, Flag, FlagCode
from screening_assistant.repositories.result_repository import ResultRepository, compute_config_fingerprint
from screening_assistant.services.screening_service import ArticleAssessor
from screening_assistant.sources.checker import source_flags
from screening_assistant.sources.crossref import normalize_doi

logger: logging.Logger = logging.getLogger(__name__)


def version_flags(candidate: Candidate, result: ArticleResult) -> tuple[Flag, ...]:
    """A flag when the PDF seems to be another version of the article than the one in Scopus (e.g. a preprint)."""
    reported: str | None = result.assessment.doi if result.assessment is not None else None
    if reported:
        doi: str = normalize_doi(reported)
        return () if doi == candidate.record.doi else (Flag(code=FlagCode.OTHER_VERSION, detail=doi),)
    is_unconfirmed: bool = candidate.download is not None and candidate.download.is_confirmed is False
    return (Flag(code=FlagCode.OTHER_VERSION),) if is_unconfirmed else ()


class CandidateScreener:
    """Assesses downloaded candidates and finds their stored results; without an assessor it only finds them.

    A result is stored under the PDF's file name. The PDF is deleted once its result is stored and stays in the
    temp folder when the assessment fails or stops, so the next run does not download it again.
    """

    def __init__(self, screening: AppConfig, results: ResultRepository, assessor: ArticleAssessor | None = None, *,
                 should_force: bool = False) -> None:
        self.screening: AppConfig = screening
        self.results: ResultRepository = results
        self.assessor: ArticleAssessor | None = assessor
        self.should_force: bool = should_force
        self.fingerprint: str = compute_config_fingerprint(screening)

    def find_current(self, candidate: Candidate) -> ArticleResult | None:
        """The stored result for the same PDF and the same screening settings (None with --force).

        A candidate without a PDF may have been assessed from a file the user added, so it is looked up by its DOI.
        """
        if self.should_force and self.assessor is not None:
            return None
        download: PdfDownload | None = candidate.download
        if download is None or download.file_name is None:
            return self._current_by_doi.get(candidate.record.doi or '')
        stored: ArticleResult | None = self.results.find(download.file_name)
        if stored is None or stored.assessment is None:
            return None
        is_current: bool = stored.config_fingerprint == self.fingerprint and stored.file_sha256 == download.sha256
        return stored if is_current else None

    @cached_property
    def _current_by_doi(self) -> dict[str, ArticleResult]:
        return {
            normalize_doi(result.source.doi): result
            for result in self.results.find_all()
            if result.assessment is not None and result.config_fingerprint == self.fingerprint
            and result.source is not None and result.source.doi and result.source.is_doi_confirmed
        }

    async def assess(self, candidate: Candidate) -> ArticleResult:
        """Assess the downloaded PDF, store the result with the source found by research, delete the PDF.

        The source is not looked up again, also when the model reports another DOI: the record from Scopus decides
        about the source filter, and the difference is flagged.

        Raises:
            QuotaExceededError: When the model's limit is used up.
            FatalLlmError: When every article would fail the same way.
            LlmError, ArticleProcessingError, DocumentError: When only this article failed.
        """
        if self.assessor is None or candidate.download is None or candidate.download.file_name is None:
            raise RuntimeError("assess needs an assessor and a downloaded PDF")
        file_name: str = candidate.download.file_name
        result: ArticleResult = await self.assessor.assess(file_name, self.screening.articles_dir / file_name)
        stored: ArticleResult = result.model_copy(
            update={
                "config_fingerprint": self.fingerprint,
                "source": candidate.source,
                "flags": (*result.flags, *source_flags(candidate.source), *version_flags(candidate, result))
            }
        )
        self.results.save(stored)
        self.discard_pdf(candidate)
        return stored

    def discard_pdf(self, candidate: Candidate) -> None:
        """Delete the candidate's PDF from the temp folder; a file open in a viewer is left for the next run."""
        if candidate.download is None or candidate.download.file_name is None:
            return
        path: Path = self.screening.articles_dir / candidate.download.file_name
        try:
            path.unlink(missing_ok=True)
        except OSError as e:
            logger.warning(f"Could not delete {path.name}: {e}")

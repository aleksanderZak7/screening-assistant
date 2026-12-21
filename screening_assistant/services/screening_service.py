"""Use case: assess all articles one by one and write the workbook."""

import logging
import sys
from collections.abc import Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from types import TracebackType
from typing import Protocol, Self

from mcp import Client, StdioServerParameters
from mcp.server.mcpserver import MCPServer

from screening_assistant.agent.article_agent import ArticleAgent
from screening_assistant.agent.toolbox import McpArticleTools
from screening_assistant.core.config import AppConfig
from screening_assistant.core.errors import (
    ArticleProcessingError,
    DocumentError,
    FatalLlmError,
    LlmError,
    QuotaExceededError,
)
from screening_assistant.documents.document import Document, compute_file_sha256, discover_articles, load_document
from screening_assistant.domain.result import ArticleResult, RunSummary
from screening_assistant.domain.source import SourceInfo, SourceRejection
from screening_assistant.llm.client import ChatClient
from screening_assistant.llm.quota import quota_error
from screening_assistant.repositories.result_repository import (
    ResultRepository,
    compute_config_fingerprint,
    is_result_current,
)
from screening_assistant.services.workbook_service import save_workbook
from screening_assistant.sources.checker import SourceChecker, screen_source, source_flags
from screening_assistant.sources.crossref import normalize_doi

logger: logging.Logger = logging.getLogger(__name__)

MCP_SERVER_MODULE: str = "screening_assistant.mcp_server"
DETECTED_DOI_KEY: str = "doi_detected"
# The DOI and title of an article are printed on its first pages.
FIRST_PAGES_FOR_SOURCE: int = 2

McpTarget = StdioServerParameters | MCPServer


class ArticleAssessor(Protocol):
    """Assesses articles; used as an async context manager around a whole run."""

    async def __aenter__(self) -> Self: 
        ...

    async def __aexit__(self, exc_type: type[BaseException] | None, exc_value: BaseException | None, traceback: TracebackType | None) -> None: 
        ...

    async def assess(self, article_id: str, file_path: Path) -> ArticleResult:
        """Raises ArticleProcessingError / LlmError for this article, FatalLlmError / QuotaExceededError for the run."""
        ...


class AgentAssessor:
    """The built-in agent loop (OpenAI-compatible or Anthropic API) over the read-only MCP server."""

    def __init__(self, config: AppConfig, llm: ChatClient, mcp_target: McpTarget) -> None:
        self.config: AppConfig = config
        self.llm: ChatClient = llm
        self.mcp_target: McpTarget = mcp_target
        self._stack = AsyncExitStack()
        self._agent: ArticleAgent | None = None

    async def __aenter__(self) -> Self:
        client: Client = await self._stack.enter_async_context(Client(self.mcp_target))
        self._agent = ArticleAgent(self.config, self.llm, McpArticleTools(client))
        return self

    async def __aexit__(self, exc_type: type[BaseException] | None, exc_value: BaseException | None, traceback: TracebackType | None) -> None:
        self._agent = None
        await self._stack.aclose()

    async def assess(self, article_id: str, file_path: Path) -> ArticleResult:
        if self._agent is None:
            raise RuntimeError("AgentAssessor must be used as an async context manager")
        try:
            return await self._agent.assess(article_id, file_path)
        except LlmError as e:
            quota: QuotaExceededError | None = quota_error(e)
            if quota is not None:
                raise quota from e
            raise


class ArticleStatus(StrEnum):
    STARTED = "started"
    CACHED = "cached"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    FAILED = "failed"


ProgressCallback = Callable[[str, ArticleStatus], None]


@dataclass(frozen=True)
class RunOptions:
    should_force: bool = False
    only: tuple[str, ...] = ()
    limit: int | None = None


def build_server_parameters(config: AppConfig) -> StdioServerParameters:
    """Launch parameters of the articles MCP server subprocess (the API key is not passed to it)."""
    arguments: list[str] = [
        "-m",
        MCP_SERVER_MODULE,
        "--articles-dir",
        str(config.articles_dir),
        "--quote-threshold",
        str(config.agent.quote_match_threshold)
    ]
    if config.input.recursive:
        arguments.append("--recursive")
    if not config.strip_references:
        arguments.append("--no-strip-references")
    return StdioServerParameters(command=sys.executable, args=arguments)


def select_articles(config: AppConfig, options: RunOptions) -> dict[str, Path]:
    """Articles to process, filtered by --only (article id or file name) and --limit."""
    articles: dict[str, Path] = discover_articles(config.articles_dir, is_recursive=config.input.recursive)
    if options.only:
        wanted: set[str] = {name.lower() for name in options.only}
        
        articles = {
            article_id: path
            for article_id, path in articles.items()
            if article_id.lower() in wanted or path.name.lower() in wanted
        }
    if options.limit is not None:
        articles = dict(list(articles.items())[: options.limit])
    return articles


@dataclass(frozen=True)
class SourceLookup:
    info: SourceInfo
    first_pages_text: str


class ScreeningService:
    def __init__(self, config: AppConfig, assessor: ArticleAssessor, repository: ResultRepository,
                 on_progress: ProgressCallback | None = None, source_checker: SourceChecker | None = None) -> None:
        self.config: AppConfig = config
        self.assessor: ArticleAssessor = assessor
        self.repository: ResultRepository = repository
        self.on_progress: ProgressCallback | None = on_progress
        self.source_checker: SourceChecker | None = source_checker
        self.fingerprint: str = compute_config_fingerprint(config)

    def _report(self, article_id: str, status: ArticleStatus) -> None:
        if self.on_progress is not None:
            self.on_progress(article_id, status)

    async def run(self, options: RunOptions) -> RunSummary:
        """Assess every selected article sequentially, then (re)write the workbook from all stored results.

        With source checking enabled, each article's source is looked up first; an article whose DOI is confirmed
        and whose source fails the filter is rejected without calling the model. A used-up limit ends the run
        early (summary.stopped_reason); the next run continues with the remaining articles.

        Raises:
            FatalLlmError: A problem that would fail every article (bad key, unknown model, missing CLI);
                the workbook is still written.
            ConfigError: The Scopus API key was rejected; the workbook is still written.
        """
        summary = RunSummary(started_at=datetime.now())
        try:
            async with AsyncExitStack() as stack:
                if self.source_checker is not None:
                    await stack.enter_async_context(self.source_checker)
                selected: dict[str, Path] = select_articles(self.config, options)
                pending: dict[str, Path] = await self._skip_cached(selected, options, summary)
                if pending:
                    await self._assess_all(pending, summary)
        except QuotaExceededError as e:
            summary.stopped_reason = str(e)
            logger.warning(f"Screening stopped: {e}")
        finally:
            save_workbook(self.config, self.repository, summary)
        return summary

    def _is_current(self, article_id: str, path: Path, options: RunOptions) -> ArticleResult | None:
        """The stored result when it can be reused, otherwise None."""
        if options.should_force or not is_result_current(self.repository, self.fingerprint, article_id, path):
            return None
        stored: ArticleResult | None = self.repository.find(article_id)
        if stored is None:
            return None
        # An article rejected by the source filter must be assessed once the filter no longer rejects it.
        if stored.assessment is None and screen_source(stored.source, self.config.source_check) is None:
            return None
        return stored

    async def _skip_cached(self, articles: dict[str, Path], options: RunOptions,
                           summary: RunSummary) -> dict[str, Path]:
        pending: dict[str, Path] = {}
        for article_id, path in articles.items():
            stored: ArticleResult | None = self._is_current(article_id, path, options)
            if stored is None:
                pending[article_id] = path
                continue
            if self.source_checker is not None and stored.source is None and stored.assessment is not None:
                await self._add_missing_source(stored, path)
            summary.from_cache += 1
            self._report(article_id, ArticleStatus.CACHED)
        return pending

    async def _add_missing_source(self, stored: ArticleResult, path: Path) -> None:
        """Look up the source of an article assessed before source checking was enabled (no model call)."""
        try:
            lookup: SourceLookup = await self._lookup_source(stored.article_id, path)
        except DocumentError as e:
            logger.warning(f"{stored.article_id}: source not checked: {e}")
            return
        info: SourceInfo = await self._confirm_source(lookup, stored)
        self.repository.save(stored.model_copy(update={"source": info, "flags": (*stored.flags, *source_flags(info))}))

    async def _lookup_source(self, article_id: str, path: Path) -> SourceLookup:
        if self.source_checker is None:
            raise RuntimeError("source checking is disabled")
        document: Document = load_document(path, article_id)
        text: str = '\n'.join(document.pages[:FIRST_PAGES_FOR_SOURCE])
        info: SourceInfo = await self.source_checker.check(document.metadata.get(DETECTED_DOI_KEY), text)
        return SourceLookup(info=info, first_pages_text=text)

    async def _confirm_source(self, lookup: SourceLookup, result: ArticleResult) -> SourceInfo:
        """Prefer the DOI the model reported after reading the article over the one detected in the PDF."""
        if self.source_checker is None or result.assessment is None or not result.assessment.doi:
            return lookup.info
        reported: str = normalize_doi(result.assessment.doi)
        if reported == lookup.info.doi:
            return lookup.info.model_copy(update={"is_doi_confirmed": True})
        return await self.source_checker.check(reported, lookup.first_pages_text, is_doi_trusted=True)

    def _screened_out_result(self, article_id: str, path: Path, info: SourceInfo,
                             rejection: SourceRejection) -> ArticleResult:
        return ArticleResult(
            article_id=article_id,
            file_path=str(path),
            file_sha256=compute_file_sha256(path),
            config_fingerprint=self.fingerprint,
            model='',
            processed_at=datetime.now(UTC).isoformat(timespec="seconds"),
            references_stripped=False,
            assessment=None,
            flags=source_flags(info),
            source=info,
            source_rejection=rejection
        )

    async def _assess_one(self, article_id: str, path: Path, summary: RunSummary) -> ArticleResult:
        lookup: SourceLookup | None = None
        if self.source_checker is not None:
            lookup = await self._lookup_source(article_id, path)
            rejection: SourceRejection | None = (
                screen_source(lookup.info, self.config.source_check) if lookup.info.is_doi_confirmed else None
            )
            if rejection is not None:
                summary.screened_out += 1
                return self._screened_out_result(article_id, path, lookup.info, rejection)

        result: ArticleResult = await self.assessor.assess(article_id, path)
        summary.record(result)
        update: dict[str, object] = {"config_fingerprint": self.fingerprint}
        if lookup is not None:
            info: SourceInfo = await self._confirm_source(lookup, result)
            update |= {"source": info, "flags": (*result.flags, *source_flags(info))}
        return result.model_copy(update=update)

    async def _assess_all(self, pending: dict[str, Path], summary: RunSummary) -> None:
        async with self.assessor:
            for article_id, path in pending.items():
                self._report(article_id, ArticleStatus.STARTED)
                try:
                    stored: ArticleResult = await self._assess_one(article_id, path, summary)
                except FatalLlmError:
                    raise
                except (ArticleProcessingError, DocumentError, LlmError) as e:
                    summary.errors[article_id] = str(e)
                    logger.error(f"{article_id}: {e}")
                    self._report(article_id, ArticleStatus.FAILED)
                    continue
                self.repository.save(stored)
                status: ArticleStatus = (
                    ArticleStatus(stored.assessment.decision.value)
                    if stored.assessment is not None
                    else ArticleStatus.REJECTED
                )
                self._report(article_id, status)

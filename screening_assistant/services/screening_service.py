"""Use case: assess all articles one by one and write the workbook."""

import logging
import sys
from collections.abc import Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from types import TracebackType
from typing import Protocol, Self

from mcp import Client, StdioServerParameters
from mcp.server.mcpserver import MCPServer

from screening_assistant.agent.article_agent import ArticleAgent
from screening_assistant.agent.toolbox import McpArticleTools
from screening_assistant.core.config import AppConfig
from screening_assistant.core.errors import ArticleProcessingError, DocumentError, FatalLlmError, LlmError
from screening_assistant.documents.document import discover_articles
from screening_assistant.domain.result import ArticleResult, RunSummary
from screening_assistant.llm.client import ChatClient
from screening_assistant.repositories.result_repository import (
    ResultRepository,
    compute_config_fingerprint,
    is_result_current,
)
from screening_assistant.services.workbook_service import save_workbook

logger: logging.Logger = logging.getLogger(__name__)

MCP_SERVER_MODULE: str = "screening_assistant.mcp_server"

McpTarget = StdioServerParameters | MCPServer


class ArticleAssessor(Protocol):
    """Assesses articles; used as an async context manager around a whole run."""

    async def __aenter__(self) -> Self: 
        ...

    async def __aexit__(self, exc_type: type[BaseException] | None, exc_value: BaseException | None, traceback: TracebackType | None) -> None: 
        ...

    async def assess(self, article_id: str, file_path: Path) -> ArticleResult:
        """Raises ArticleProcessingError / LlmError for this article, FatalLlmError for the whole run."""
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
        return await self._agent.assess(article_id, file_path)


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


class ScreeningService:
    def __init__(self, config: AppConfig, assessor: ArticleAssessor, repository: ResultRepository, on_progress: ProgressCallback | None = None) -> None:
        self.config: AppConfig = config
        self.assessor: ArticleAssessor = assessor
        self.repository: ResultRepository = repository
        self.on_progress: ProgressCallback | None = on_progress
        self.fingerprint: str = compute_config_fingerprint(config)

    def _report(self, article_id: str, status: ArticleStatus) -> None:
        if self.on_progress is not None:
            self.on_progress(article_id, status)

    async def run(self, options: RunOptions) -> RunSummary:
        """Assess every selected article sequentially, then (re)write the workbook from all stored results.

        Raises:
            FatalLlmError: A problem that would fail every article (bad key, unknown model, missing CLI);
                the workbook is still written.
        """
        summary = RunSummary(started_at=datetime.now())
        pending: dict[str, Path] = self._skip_cached(select_articles(self.config, options), options, summary)
        try:
            if pending:
                await self._assess_all(pending, summary)
        finally:
            save_workbook(self.config, self.repository, summary)
        return summary

    def _skip_cached(self, articles: dict[str, Path], options: RunOptions, summary: RunSummary) -> dict[str, Path]:
        pending: dict[str, Path] = {}
        for article_id, path in articles.items():
            if not options.should_force and is_result_current(self.repository, self.fingerprint, article_id, path):
                summary.from_cache += 1
                self._report(article_id, ArticleStatus.CACHED)
            else:
                pending[article_id] = path
        return pending

    async def _assess_all(self, pending: dict[str, Path], summary: RunSummary) -> None:
        async with self.assessor:
            for article_id, path in pending.items():
                self._report(article_id, ArticleStatus.STARTED)
                try:
                    result: ArticleResult = await self.assessor.assess(article_id, path)
                except FatalLlmError:
                    raise
                except (ArticleProcessingError, DocumentError, LlmError) as e:
                    summary.errors[article_id] = str(e)
                    logger.error(f"{article_id}: {e}")
                    self._report(article_id, ArticleStatus.FAILED)
                    continue
                stored: ArticleResult = result.model_copy(update={"config_fingerprint": self.fingerprint})
                self.repository.save(stored)
                summary.record(stored)
                self._report(article_id, ArticleStatus(stored.assessment.decision.value))
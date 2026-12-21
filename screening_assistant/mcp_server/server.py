"""MCP server giving agents access to the article PDFs and to quote verification."""

import argparse
import base64
import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import ParamSpec, TypeVar

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from screening_assistant.core.config import DEFAULT_QUOTE_THRESHOLD, AppConfig, ConfigFile, load_config
from screening_assistant.core.errors import DocumentError, ScreeningError
from screening_assistant.documents.document import Document
from screening_assistant.documents.pdf_trimmer import TrimmedPdf, prepare_pdf_for_model
from screening_assistant.documents.text_extractor import ExtractedText, extract_text
from screening_assistant.domain.article import ArticleInfo, ArticlePdf, ArticleText, QuoteVerification
from screening_assistant.mcp_server.article_store import ArticleStore, ServerSettings, server_settings_from_config
from screening_assistant.mcp_server.prescreen_server import create_prescreen_server
from screening_assistant.mcp_server.screening_tools import register_screening_tools
from screening_assistant.repositories.result_repository import JsonResultRepository, ResultRepository

SERVER_INSTRUCTIONS: str = "Access to the scientific article PDFs that are being screened."
SCREENING_SERVER_INSTRUCTIONS: str = (
    "Screening of scientific articles. Start with get_screening_instructions, read the article and submit "
    "the assessment with submit_assessment."
)

P = ParamSpec('P')
R = TypeVar('R')


def _expected_errors_as_tool_errors(func: Callable[P, R]) -> Callable[P, R]:
    """Report expected problems to the model as tool errors instead of logging them as server crashes."""

    @wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return func(*args, **kwargs)
        except DocumentError as e:
            raise ToolError(str(e)) from e

    return wrapper


def create_server(settings: ServerSettings, *, config: AppConfig | None = None, repository: ResultRepository | None = None) -> MCPServer:
    """Build the MCP server with the tools get_article, get_article_pdf, get_article_text and verify_quote.

    Args:
        settings: Where the articles are and how they are prepared.
        config: When given, the server runs in screening mode for Claude Code: it adds get_screening_instructions
            and submit_assessment and leaves out get_article_pdf and get_article_text (Claude Code gets the article
            with its task).
        repository: Result storage for screening mode; defaults to the JSON cache of the config.
    """
    store = ArticleStore(settings)
    server = MCPServer(name="articles", instructions=SERVER_INSTRUCTIONS if config is None else SCREENING_SERVER_INSTRUCTIONS)

    @server.tool()
    @_expected_errors_as_tool_errors
    def get_article(article_id: str) -> ArticleInfo:
        """Return the article's file name, page count, PDF metadata and whether it has a text layer."""
        document: Document = store.get(article_id).document
        return ArticleInfo(
            article_id=article_id,
            file_name=document.path.name,
            page_count=document.page_count,
            has_text=document.has_text,
            metadata=document.metadata
        )

    @_expected_errors_as_tool_errors
    def get_article_pdf(article_id: str) -> ArticlePdf:
        """Return the article PDF (base64) with the reference list removed when stripping is enabled."""
        path: Path = store.resolve_path(article_id)
        prepared: TrimmedPdf = prepare_pdf_for_model(path, remove_references=settings.should_strip_references)
        return ArticlePdf(
            article_id=article_id,
            file_name=path.name,
            data_base64=base64.b64encode(prepared.data).decode("ascii"),
            original_page_numbers=list(prepared.original_page_numbers),
            references_removed=prepared.references_removed
        )

    @_expected_errors_as_tool_errors
    def get_article_text(article_id: str) -> ArticleText:
        """Return the article as Markdown text with original page numbers, without the reference list when enabled."""
        path: Path = store.resolve_path(article_id)
        prepared: TrimmedPdf = prepare_pdf_for_model(path, remove_references=settings.should_strip_references)
        extracted: ExtractedText = extract_text(prepared, path.name)
        return ArticleText(
            article_id=article_id,
            file_name=path.name,
            text=extracted.text,
            original_page_numbers=list(extracted.original_page_numbers),
            references_removed=extracted.references_removed
        )

    @server.tool()
    @_expected_errors_as_tool_errors
    def verify_quote(article_id: str, quote: str) -> QuoteVerification:
        """Check whether a quote occurs verbatim (tolerating line breaks/hyphenation) in the article.

        Returns `is_verified`, a match `score` (0-100) and the `page` where it was found.
        """
        return store.get(article_id).quote_index.check(quote, settings.quote_threshold)

    if config is None:
        server.add_tool(get_article_pdf)
        server.add_tool(get_article_text)
    else:
        result_repository: ResultRepository = (
            repository if repository is not None else JsonResultRepository(config.resolved_cache_dir)
        )
        register_screening_tools(server, store, config, result_repository)
    return server


@dataclass(frozen=True)
class ServerLaunch:
    settings: ServerSettings
    config: AppConfig | None = None
    config_file: ConfigFile | None = None
    prescreen_candidate_id: str | None = None


def parse_arguments(argv: list[str]) -> ServerLaunch:
    """Parse the command line: either --config (screening mode) or --articles-dir with reading options.

    Raises:
        ConfigError: If --config points to an invalid config.json.
    """
    parser = argparse.ArgumentParser(description="MCP server with access to the articles being screened.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--articles-dir", type=Path)
    source.add_argument("--config", type=Path, help="config.json - enables screening mode for Claude Code")
    parser.add_argument("--prescreen", metavar="CANDIDATE_ID", help="with --config: only the research decision tool")
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--no-strip-references", action="store_true")
    parser.add_argument("--quote-threshold", type=float, default=DEFAULT_QUOTE_THRESHOLD)
    
    arguments: argparse.Namespace = parser.parse_args(argv)
    if arguments.config is not None:
        config_file: ConfigFile = load_config(arguments.config)
        config: AppConfig = config_file.screening
        return ServerLaunch(
            settings=server_settings_from_config(config),
            config=config,
            config_file=config_file,
            prescreen_candidate_id=arguments.prescreen
        )
    
    settings = ServerSettings(
        articles_dir=arguments.articles_dir.resolve(),
        is_recursive=arguments.recursive,
        should_strip_references=not arguments.no_strip_references,
        quote_threshold=arguments.quote_threshold
    )
    return ServerLaunch(settings=settings)


def main() -> None:
    """Entry point (stdio transport).

    `python -m screening_assistant.mcp_server --articles-dir ./articles` - tools for the built-in agent;
    `python -m screening_assistant.mcp_server --config config.json` - screening mode for Claude Code;
    the same with `--prescreen <candidate id>` - the decision tool of research mode for one Scopus record.
    """
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
    try:
        launch: ServerLaunch = parse_arguments(sys.argv[1:])
        server: MCPServer = (
            create_prescreen_server(launch.config_file, launch.prescreen_candidate_id)
            if launch.config_file is not None and launch.prescreen_candidate_id is not None
            else create_server(launch.settings, config=launch.config)
        )
    except ScreeningError as e:
        sys.exit(f"Cannot start the MCP server: {e}")
    server.run("stdio")
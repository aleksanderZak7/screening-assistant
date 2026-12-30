"""Command line interface - the composition root that wires config, LLM client, repository and MCP server."""

import asyncio
import io
import sys
from datetime import datetime
from pathlib import Path
from typing import Annotated

import httpx2
import typer
from rich.console import Console
from rich.table import Table

from screening_assistant.agent.prescreen import PRESCREEN_MODEL, has_criteria
from screening_assistant.core.config import (
    AppConfig,
    ConfigFile,
    LlmProvider,
    PrescreenConfig,
    ResearchConfig,
    load_config,
)
from screening_assistant.core.errors import ConfigError, ScreeningError
from screening_assistant.core.logging_setup import configure_logging
from screening_assistant.domain.candidate import Candidate, CandidateStatus, ResearchSummary
from screening_assistant.domain.result import RunSummary
from screening_assistant.llm.anthropic_client import AnthropicClient
from screening_assistant.llm.client import ChatClient, OpenAICompatibleClient
from screening_assistant.reporting.labels import ENGLISH_RESEARCH
from screening_assistant.repositories.candidate_repository import JsonCandidateRepository, research_cache_dir
from screening_assistant.repositories.result_repository import JsonResultRepository, ResultRepository
from screening_assistant.services.candidate_screener import CandidateScreener
from screening_assistant.services.claude_code_assessor import ClaudeCodeAssessor
from screening_assistant.services.claude_code_prescreener import ClaudeCodePrescreener
from screening_assistant.services.estimate_service import Estimate, estimate_run
from screening_assistant.services.pdf_downloader import OpenAlexDownloader
from screening_assistant.services.prescreener import ApiPrescreener, Prescreener, prescreen_llm_config
from screening_assistant.services.research_service import (
    DEFAULT_KEPT_LIMIT,
    ResearchOptions,
    ResearchService,
    ResearchStage,
)
from screening_assistant.services.screening_service import (
    AgentAssessor,
    ArticleAssessor,
    ArticleStatus,
    RunOptions,
    ScreeningService,
    build_server_parameters,
)
from screening_assistant.services.trim_service import TrimOutcome, default_trim_dir, export_trimmed_pdfs
from screening_assistant.services.workbook_service import rebuild_research_workbook, save_workbook
from screening_assistant.sources.checker import SourceChecker
from screening_assistant.sources.openalex import OpenAlexClient
from screening_assistant.sources.scopus_search import ScopusSearchClient

app = typer.Typer(add_completion=False, help="LLM agent (MCP) for merit-based screening of scientific articles.")
console = Console()

EXIT_USAGE_ERROR: int = 2
EXIT_INTERRUPTED: int = 130
CANDIDATE_STYLES: dict[CandidateStatus, str] = {
    CandidateStatus.SOURCE_CHECKED: "green",
    CandidateStatus.PRESCREENED: "green",
    CandidateStatus.DOWNLOADED: "green",
    CandidateStatus.ACCEPTED: "bold green",
    CandidateStatus.REJECTED: "red",
    CandidateStatus.EXCLUDED: "yellow",
    CandidateStatus.NO_PDF: "yellow",
    CandidateStatus.DOWNLOAD_FAILED: "red",
    CandidateStatus.SCREENED_OUT: "yellow",
    CandidateStatus.NO_DOI: "yellow"
}
STATUS_STYLES: dict[ArticleStatus, str] = {
    ArticleStatus.ACCEPTED: "[green]accepted[/green]",
    ArticleStatus.REJECTED: "[red]rejected[/red]",
    ArticleStatus.FAILED: "[red]error[/red]",
    ArticleStatus.CACHED: "[dim]cached[/dim]"
}


def _tolerate_unencodable_output() -> None:
    """Replace characters the console code page cannot show (e.g. cp1250 on Windows) instead of crashing."""
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="replace")


@app.callback()
def main() -> None:
    _tolerate_unencodable_output()


DEFAULT_CONFIG_PATH = Path("config.json")
ConfigArgument = Annotated[Path, 
                           typer.Argument(help="Path to config.json (default: config.json in the current folder)", exists=True, dir_okay=False)]


def _load_or_exit(config_path: Path) -> ConfigFile:
    try:
        return load_config(config_path)
    except ScreeningError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=EXIT_USAGE_ERROR) from e


def _load_screening_or_exit(config_path: Path) -> AppConfig:
    """The screening section for commands that read the PDF folder; in research mode that is only the temp folder."""
    config_file: ConfigFile = _load_or_exit(config_path)
    if config_file.research.enabled:
        console.print(
            "[yellow]Research mode is on, so this command only sees the PDFs waiting in the temp folder.[/yellow]"
        )
    return config_file.screening


def _print_progress(article_id: str, status: ArticleStatus) -> None:
    if status == ArticleStatus.STARTED:
        console.print(f"[bold]->[/bold] {article_id} ...")
    else:
        console.print(f"\t{STATUS_STYLES[status]}\t{article_id}")


def _print_summary(summary: RunSummary, output_file: Path) -> None:
    console.print(
        f"\nDone: {summary.processed} assessed, {summary.screened_out} rejected by the source filter, "
        f"{summary.from_cache} from cache, {len(summary.errors)} errors. "
        f"Tokens: {summary.prompt_tokens:,} in / {summary.completion_tokens:,} out."
    )
    for article_id, message in summary.errors.items():
        console.print(f"[red]\t{article_id}: {message}[/red]")
    if summary.stopped_reason:
        console.print(f"[yellow]Stopped: {summary.stopped_reason}. Run again to continue.[/yellow]")
    console.print(f"Workbook: [bold]{output_file}[/bold]")


def _build_assessor(config: AppConfig, config_path: Path, repository: ResultRepository) -> ArticleAssessor:
    """Pick the engine from llm.provider.

    Raises:
        ConfigError: If the OpenAI-compatible provider has no API key.
    """
    if config.llm.provider == LlmProvider.CLAUDE_CODE:
        return ClaudeCodeAssessor(config, config_path, repository)
    llm: ChatClient = (
        AnthropicClient(config.llm)
        if config.llm.provider == LlmProvider.ANTHROPIC
        else OpenAICompatibleClient(config.llm, config.llm.resolve_api_key())
    )
    return AgentAssessor(config, llm, build_server_parameters(config))


def _build_source_checker(config: AppConfig) -> SourceChecker | None:
    if not config.source_check.enabled:
        return None
    scopus_api_key: str | None = config.source_check.resolve_scopus_api_key()
    if scopus_api_key is None:
        console.print(
            "[yellow]No Scopus API key (screening.source_check.scopus_api_key in config.json or SCOPUS_API_KEY): "
            "sources are "
            "checked in Crossref only, without Scopus metrics.[/yellow]"
        )
    return SourceChecker(config.source_check, scopus_api_key)


def _print_candidate(candidate: Candidate, is_assessed_now: bool) -> None:
    text: str = ENGLISH_RESEARCH.status_texts[candidate.status]
    if candidate.status in (CandidateStatus.ACCEPTED, CandidateStatus.REJECTED) and not is_assessed_now:
        text += " (already assessed)"
    style: str = CANDIDATE_STYLES.get(candidate.status, "dim")
    console.print(f"\t[{style}]{text}[/{style}]\t{candidate.candidate_id}")


def _print_research_summary(summary: ResearchSummary, output_file: Path) -> None:
    source: str = "saved search" if summary.is_from_snapshot else "new search"
    console.print(
        f"\nScopus: {summary.total_results if summary.total_results is not None else '?'} results "
        f"({source}, {summary.searched_at or '-'}). Processed in this run: {summary.processed}."
    )
    for status, count in sorted(summary.status_counts.items()):
        console.print(f"\t{ENGLISH_RESEARCH.status_texts[status]}: {count}")
    if summary.prompt_tokens or summary.completion_tokens:
        console.print(f"Prescreening tokens: {summary.prompt_tokens:,} in / {summary.completion_tokens:,} out.")
    if summary.assessed:
        console.print(
            f"Full assessments in this run: {summary.assessed}. Tokens: {summary.assessment_prompt_tokens:,} in / "
            f"{summary.assessment_completion_tokens:,} out."
        )
    for candidate_id, message in summary.errors.items():
        console.print(f"[red]\t{candidate_id}: {message}[/red]")
    if summary.openalex_remaining_usd is not None:
        console.print(
            f"PDFs downloaded in this run: {summary.downloaded}. "
            f"OpenAlex budget left: ${summary.openalex_remaining_usd:.2f}."
        )
    console.print(
        f"Counted towards --limit in this run: [bold]{summary.kept}[/bold] of {summary.limit}. "
        f"This query so far: [bold]{summary.total_kept}[/bold]."
    )
    if summary.stopped_reason:
        console.print(f"[yellow]Stopped: {summary.stopped_reason}. Run again to continue.[/yellow]")
    elif summary.kept < summary.limit:
        console.print("[yellow]Scopus has no more results for this query.[/yellow]")
    console.print(f"Workbook: [bold]{output_file}[/bold]")


def _build_prescreener(config_file: ConfigFile, config_path: Path, repository: JsonCandidateRepository) -> Prescreener:
    """Pick the prescreening engine from screening.llm.provider (the model is fixed).

    Raises:
        ConfigError: If research.prescreen is empty or the provider cannot run the research model.
    """
    research: ResearchConfig = config_file.research
    screening: AppConfig = config_file.screening
    if not has_criteria(research.prescreen):
        raise ConfigError(
            "research.prescreen is empty: describe what to look for in context, accept and skip, or stop before "
            "this step with --stop-after search"
        )
    if screening.llm.provider == LlmProvider.CLAUDE_CODE:
        return ClaudeCodePrescreener(research, screening, config_path, repository)
    if screening.llm.provider == LlmProvider.ANTHROPIC:
        return ApiPrescreener(research, screening, AnthropicClient(prescreen_llm_config(screening.llm)))
    raise ConfigError(
        f"Prescreening uses {PRESCREEN_MODEL}, so screening.llm.provider must be 'anthropic' or 'claude_code' "
        f"(it is '{screening.llm.provider.value}'); --stop-after search works with any provider"
    )


async def _research(research: ResearchConfig, screening: AppConfig, scopus_api_key: str, repository: JsonCandidateRepository,
                    prescreener: Prescreener | None, openalex_api_key: str | None, screener: CandidateScreener, options: ResearchOptions) -> ResearchSummary:
    """Run the pipeline; without an OpenAlex key it ends before the download."""
    async with httpx2.AsyncClient(timeout=screening.source_check.timeout_seconds) as http:
        checker: SourceChecker | None = (
            SourceChecker(screening.source_check, scopus_api_key, http=http)
            if screening.source_check.enabled
            else None
        )
        downloader: OpenAlexDownloader | None = (
            OpenAlexDownloader(OpenAlexClient(http, openalex_api_key), screening.articles_dir, research.max_pdf_mb)
            if openalex_api_key is not None
            else None
        )
        service = ResearchService(
            research=research,
            screening=screening,
            searcher=ScopusSearchClient(http, scopus_api_key),
            repository=repository,
            source_checker=checker,
            prescreener=prescreener,
            downloader=downloader,
            screener=screener,
            on_progress=_print_candidate
        )
        return await service.run(options)


def _run_research(config_file: ConfigFile, config_path: Path, stop_after: ResearchStage | None,
                  options: ResearchOptions, *, should_force: bool) -> None:
    """Research mode: Scopus search, source check, prescreening, PDF download and full assessment."""
    research: ResearchConfig = config_file.research
    screening: AppConfig = config_file.screening
    scopus_api_key: str | None = screening.source_check.resolve_scopus_api_key()
    if scopus_api_key is None:
        console.print(
            "[red]Research mode needs a Scopus API key: screening.source_check.scopus_api_key in config.json or "
            "SCOPUS_API_KEY.[/red]"
        )
        raise typer.Exit(code=EXIT_USAGE_ERROR)
    repository = JsonCandidateRepository(research_cache_dir(screening.resolved_cache_dir))
    openalex_api_key: str | None = None
    if stop_after not in (ResearchStage.SEARCH, ResearchStage.PRESCREEN):
        openalex_api_key = research.resolve_openalex_api_key()
        if openalex_api_key is None:
            console.print(
                "[red]Downloading PDFs needs a free OpenAlex API key: research.openalex_api_key in config.json or "
                "OPENALEX_API_KEY; or stop before this step with --stop-after prescreen.[/red]"
            )
            raise typer.Exit(code=EXIT_USAGE_ERROR)
    results = JsonResultRepository(screening.resolved_cache_dir)
    prescreener: Prescreener | None = None
    assessor: ArticleAssessor | None = None
    try:
        if stop_after != ResearchStage.SEARCH:
            prescreener = _build_prescreener(config_file, config_path, repository)
        if stop_after is None:
            assessor = _build_assessor(screening, config_path, results)
    except ScreeningError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=EXIT_USAGE_ERROR) from e
    screener = CandidateScreener(screening, results, assessor, should_force=should_force)
    screening.articles_dir.mkdir(parents=True, exist_ok=True)
    console.print(f"Research: [bold]{research.query}[/bold] (--limit {options.limit})")
    if prescreener is not None:
        console.print(f"Prescreening: [bold]{PRESCREEN_MODEL}[/bold] ({screening.llm.provider.value})")
    if openalex_api_key is not None:
        console.print(f"PDFs: [bold]{screening.articles_dir}[/bold]")
    if assessor is not None:
        console.print(f"Full assessment: [bold]{screening.llm.model}[/bold] ({screening.llm.provider.value}, article as "
                      f"{screening.input.format.value})")
    try:
        summary: ResearchSummary = asyncio.run(
            _research(research, screening, scopus_api_key, repository, prescreener, openalex_api_key, screener, options)
        )
    except KeyboardInterrupt:
        console.print("[yellow]Interrupted - finished steps are stored; run again to continue.[/yellow]")
        raise typer.Exit(code=EXIT_INTERRUPTED) from None
    except ScreeningError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=EXIT_USAGE_ERROR) from e
    _print_research_summary(summary, research.output_file)
    if summary.stopped_reason or summary.errors:
        raise typer.Exit(code=1)


@app.command()
def run(config_path: ConfigArgument = DEFAULT_CONFIG_PATH,
        force: Annotated[bool, typer.Option("--force", help="Re-assess articles even if a stored result exists.")] = False,
        only: Annotated[list[str] | None, typer.Option("--only", help="Assess only this file (repeatable).")] = None,
        limit: Annotated[int | None, typer.Option("--limit", min=1, help=f"Assess at most N articles (default: all). Research mode: stop after N newly accepted articles, however many are assessed; with --stop-after, N new articles that pass the last step (default: {DEFAULT_KEPT_LIMIT}).")] = None,
        stop_after: Annotated[ResearchStage | None, typer.Option("--stop-after", help="Research mode: last step to run.")] = None,
        refresh_search: Annotated[bool, typer.Option("--refresh-search", help="Research mode: search Scopus again instead of reusing the saved search.")] = False,
        verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
    """Assess the articles one by one and add them to the Excel workbook."""
    configure_logging(console, is_verbose=verbose)
    config_file: ConfigFile = _load_or_exit(config_path)
    config: AppConfig = config_file.screening
    if config_file.research.enabled:
        options = ResearchOptions(
            should_refresh_search=refresh_search, limit=limit if limit is not None else DEFAULT_KEPT_LIMIT
        )
        if only:
            console.print("[yellow]--only is ignored in research mode: articles come from Scopus, not from a folder.[/yellow]")
        _run_research(config_file, config_path, stop_after, options, should_force=force)
        return
    repository = JsonResultRepository(config.resolved_cache_dir)
    
    try:
        assessor: ArticleAssessor = _build_assessor(config, config_path, repository)
    except ScreeningError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=EXIT_USAGE_ERROR) from e

    service = ScreeningService(
        config=config,
        assessor=assessor,
        repository=repository,
        on_progress=_print_progress,
        source_checker=_build_source_checker(config)
    )
    console.print(f"Articles: [bold]{config.articles_dir}[/bold]\tengine: [bold]{config.llm.provider.value}[/bold]\t"
                  f"model: [bold]{config.llm.model}[/bold]\tarticle as: [bold]{config.input.format.value}[/bold]")
    
    try:
        summary: RunSummary = asyncio.run(service.run(RunOptions(should_force=force, only=tuple(only or ()), limit=limit)))
        
    except KeyboardInterrupt:
        console.print("[yellow]Interrupted - finished articles are stored; run again to continue.[/yellow]")
        raise typer.Exit(code=EXIT_INTERRUPTED) from None
    except ScreeningError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=EXIT_USAGE_ERROR) from e

    _print_summary(summary, config.output_file)
    if summary.errors or summary.stopped_reason:
        raise typer.Exit(code=1)


@app.command("rebuild-excel")
def rebuild_excel(config_path: ConfigArgument = DEFAULT_CONFIG_PATH) -> None:
    """Rewrite the rows of the current articles from stored results without calling the LLM; other rows stay."""
    configure_logging(console)
    config_file: ConfigFile = _load_or_exit(config_path)
    config: AppConfig = config_file.screening
    repository = JsonResultRepository(config.resolved_cache_dir)
    written: Path | None
    if config_file.research.enabled:
        candidates = JsonCandidateRepository(research_cache_dir(config.resolved_cache_dir))
        written = rebuild_research_workbook(config_file.research, config, candidates, repository)
        if written is None:
            console.print("[yellow]Nothing stored for this Scopus query yet - use the run command first.[/yellow]")
            raise typer.Exit(code=EXIT_USAGE_ERROR)
    else:
        written = save_workbook(config, repository, RunSummary(started_at=datetime.now()), should_refresh=True)
    console.print(f"Workbook written: [bold]{written}[/bold]")


@app.command()
def estimate(config_path: ConfigArgument = DEFAULT_CONFIG_PATH) -> None:
    """Estimate token usage (and cost, if prices are configured) before running."""
    configure_logging(console)
    config: AppConfig = _load_screening_or_exit(config_path)
    result: Estimate = estimate_run(config)
    table = Table("Article", "Pages", "References removed", "~ input tokens")
    
    for item in result.articles:
        if item.error is not None:
            table.add_row(item.article_id, '-', '-', f"[red]{item.error}[/red]")
            continue
        
        references: str = "yes" if item.is_references_stripped else "[yellow]no[/yellow]"
        text_note: str = '' if item.has_text else " [yellow](scan - quotes cannot be verified)[/yellow]"
        table.add_row(item.article_id, str(item.page_count), references, f"{item.input_tokens:,}{text_note}")
        
    console.print(table)
    console.print(
        f"~ {result.input_tokens:,} input + {result.output_tokens:,} output tokens for one pass "
        f"(quote corrections add more)."
    )
    if result.cost is None:
        console.print(
            "[dim]Set screening.llm.price_per_million_input / _output in config.json to see a cost estimate.[/dim]"
        )
    else:
        console.print(f"Estimated cost: [bold]{result.cost:.2f}[/bold] (in the currency of the configured prices)")


@app.command("trim-pdfs")
def trim_pdfs(config_path: ConfigArgument = DEFAULT_CONFIG_PATH,
              output_dir: Annotated[Path | None, typer.Option("--output-dir", help="Default: <output folder>/trimmed_pdfs")] = None) -> None:
    """Save the articles as the LLM receives them (without the reference list): PDFs, in text mode also .md files."""
    configure_logging(console)
    config: AppConfig = _load_screening_or_exit(config_path)
    target_dir: Path = output_dir if output_dir is not None else default_trim_dir(config)
    
    outcomes: list[TrimOutcome] = export_trimmed_pdfs(config, target_dir)
    table = Table("Article", "References removed", "Kept original pages")
    for outcome in outcomes:
        if outcome.error is not None:
            table.add_row(outcome.article_id, '-', f"[red]{outcome.error}[/red]")
            continue
        removed: str = "yes" if outcome.is_references_removed else "[yellow]no heading found[/yellow]"
        table.add_row(outcome.article_id, removed, str(len(outcome.kept_pages)))
        
    console.print(table)
    console.print(f"Saved in: [bold]{target_dir}[/bold]")


@app.command("validate-config")
def validate_config(config_path: ConfigArgument = DEFAULT_CONFIG_PATH) -> None:
    """Check config.json and show what the agent will search for and extract."""
    config_file: ConfigFile = _load_or_exit(config_path)
    config: AppConfig = config_file.screening
    console.print(f"[green]Config OK[/green]: {config_path}")
    _print_research(config_file.research)
    console.print("[bold]Screening[/bold]")
    console.print(f"Articles dir: {config.articles_dir}")
    console.print(f"Output: {config.output_file}")
    
    endpoint: str = f" @ {config.llm.base_url}" if config.llm.base_url else ''
    console.print(f"Engine: {config.llm.provider.value}\tmodel: {config.llm.model}{endpoint}")
    console.print(f"Article format: {config.input.format.value}")
    rules = config.source_check
    if rules.enabled:
        has_key: bool = rules.resolve_scopus_api_key() is not None
        console.print(
            f"Source check: on (Scopus key: {'yes' if has_key else 'no'}); require peer review: "
            f"{rules.require_peer_reviewed}; min CiteScore percentile: {rules.min_citescore_percentile}; "
            f"reject unknown: {rules.reject_unknown}"
        )
    table = Table("Column", "Instruction")
    
    for column in config.columns:
        table.add_row(column.name, column.instruction)
    console.print(table)


def _print_research(research: ResearchConfig) -> None:
    if not research.enabled:
        console.print("[bold]Research[/bold]: off (screening the PDFs in screening.articles_dir)")
        return
    has_key: bool = research.resolve_openalex_api_key() is not None
    prescreen: PrescreenConfig = research.prescreen
    console.print("[bold]Research[/bold]: on (screening.articles_dir is replaced by the temp folder)")
    console.print(f"Scopus query: {research.query}")
    console.print(f"Max PDF size: {research.max_pdf_mb:g} MB")
    console.print(f"Output: {research.output_file}")
    console.print(f"OpenAlex key: {'yes' if has_key else 'no'}")
    console.print(
        f"Prescreen: context {'set' if prescreen.context.strip() else 'empty'}, {len(prescreen.accept)} accept "
        f"and {len(prescreen.skip)} skip rules; model: {PRESCREEN_MODEL}"
    )
"""Command line interface - the composition root that wires config, LLM client, repository and MCP server."""

import asyncio
import io
import sys
from datetime import datetime
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from screening_assistant.core.config import (
    AppConfig,
    ConfigFile,
    LlmProvider,
    PrescreenConfig,
    ResearchConfig,
    load_config,
)
from screening_assistant.core.errors import ScreeningError
from screening_assistant.core.logging_setup import configure_logging
from screening_assistant.domain.result import RunSummary
from screening_assistant.llm.anthropic_client import AnthropicClient
from screening_assistant.llm.client import ChatClient, OpenAICompatibleClient
from screening_assistant.repositories.result_repository import JsonResultRepository, ResultRepository
from screening_assistant.services.claude_code_assessor import ClaudeCodeAssessor
from screening_assistant.services.estimate_service import Estimate, estimate_run
from screening_assistant.services.screening_service import (
    AgentAssessor,
    ArticleAssessor,
    ArticleStatus,
    RunOptions,
    ScreeningService,
    build_server_parameters,
)
from screening_assistant.services.trim_service import TrimOutcome, default_trim_dir, export_trimmed_pdfs
from screening_assistant.services.workbook_service import save_workbook
from screening_assistant.sources.checker import SourceChecker

app = typer.Typer(add_completion=False, help="LLM agent (MCP) for merit-based screening of scientific articles.")
console = Console()

EXIT_USAGE_ERROR: int = 2
EXIT_INTERRUPTED: int = 130
STATUS_STYLES: dict[ArticleStatus, str] = {
    ArticleStatus.ACCEPTED: "[green]accepted[/green]",
    ArticleStatus.REJECTED: "[yellow]rejected[/yellow]",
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
    return _load_or_exit(config_path).screening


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


def _exit_if_research_enabled(research: ResearchConfig, articles_dir: Path) -> None:
    """Research mode is configured, but its pipeline (Scopus, prescreen, OpenAlex) is not implemented yet."""
    if not research.enabled:
        return
    articles_dir.mkdir(parents=True, exist_ok=True)
    console.print(
        f"[yellow]research.enabled is true: articles_dir is replaced by {articles_dir}, but the research pipeline "
        "(Scopus search, prescreening, OpenAlex download) is not implemented yet. Set research.enabled to false "
        "to screen the PDFs in screening.articles_dir.[/yellow]"
    )
    raise typer.Exit(code=EXIT_USAGE_ERROR)


@app.command()
def run(config_path: ConfigArgument = DEFAULT_CONFIG_PATH,
        force: Annotated[bool, typer.Option("--force", help="Re-assess articles even if a stored result exists.")] = False,
        only: Annotated[list[str] | None, typer.Option("--only", help="Assess only this file (repeatable).")] = None,
        limit: Annotated[int | None, typer.Option("--limit", help="Assess at most N articles.")] = None,
        verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
    """Assess the articles one by one and write the Excel workbook."""
    configure_logging(console, is_verbose=verbose)
    config_file: ConfigFile = _load_or_exit(config_path)
    config: AppConfig = config_file.screening
    _exit_if_research_enabled(config_file.research, config.articles_dir)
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
                  f"model: [bold]{config.llm.model}[/bold]")
    
    try:
        summary: RunSummary = asyncio.run(service.run(RunOptions(should_force=force, only=tuple(only or ()), limit=limit)))
        
    except KeyboardInterrupt:
        console.print("[yellow]Interrupted - finished articles are stored; run again to continue.[/yellow]")
        raise typer.Exit(code=EXIT_INTERRUPTED) from None
    except ScreeningError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=EXIT_USAGE_ERROR) from e

    _print_summary(summary, config.output_file)
    if summary.errors:
        raise typer.Exit(code=1)


@app.command("rebuild-excel")
def rebuild_excel(config_path: ConfigArgument = DEFAULT_CONFIG_PATH) -> None:
    """Rebuild the workbook from stored results without calling the LLM."""
    configure_logging(console)
    config: AppConfig = _load_screening_or_exit(config_path)
    repository = JsonResultRepository(config.resolved_cache_dir)
    written: Path = save_workbook(config, repository, RunSummary(started_at=datetime.now()))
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
    """Save copies of the PDFs exactly as the LLM receives them (without the reference list)."""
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
    console.print(f"Trimmed PDFs: [bold]{target_dir}[/bold]")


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
    console.print(f"Max results: {research.max_results}\tmax PDF size: {research.max_pdf_mb:g} MB")
    console.print(f"Output: {research.output_file}")
    console.print(f"OpenAlex key: {'yes' if has_key else 'no'}")
    console.print(
        f"Prescreen: context {'set' if prescreen.context.strip() else 'empty'}, {len(prescreen.accept)} accept "
        f"and {len(prescreen.skip)} skip rules"
    )

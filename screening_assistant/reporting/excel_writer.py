"""Writes the screening results into the 'accepted' and 'rejected' sheets of a new or an existing workbook."""

from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import PatternFill

from screening_assistant.core.config import AppConfig
from screening_assistant.domain.assessment import Assessment, ColumnValue, Decision, Quote
from screening_assistant.domain.result import ArticleResult, RunSummary
from screening_assistant.domain.source import SourceInfo, SourceRejection
from screening_assistant.reporting.labels import LABELS_BY_LANGUAGE, Labels, get_labels
from screening_assistant.reporting.sheet_updater import (
    GENERATED_AT,
    RUN_INFO_SHEET,
    CellValue,
    SheetUpdater,
    append_run_info,
    get_or_create_sheet,
    link_key,
    make_change_check,
    open_workbook,
    save_atomically,
)
from screening_assistant.sources.checker import screen_source
from screening_assistant.sources.crossref import normalize_doi

ACCEPTED_SHEET: str = "accepted"
REJECTED_SHEET: str = "rejected"

EXCEL_CELL_LIMIT: int = 32_000
FLAG_FILL = PatternFill("solid", fgColor="FFF2CC")
WIDE_COLUMN_WIDTH: int = 60
DEFAULT_COLUMN_WIDTH: int = 45
NARROW_COLUMN_WIDTH: int = 11

DOI_RESOLVER: str = "https://doi.org/"


def truncate(text: str) -> str:
    return text if len(text) <= EXCEL_CELL_LIMIT else f"{text[:EXCEL_CELL_LIMIT]} [...]"


def format_quotes(quotes: tuple[Quote, ...], labels: Labels) -> str:
    """One quote per line: „text” (s. 4), prefixed with a warning when it could not be verified."""
    lines: list[str] = []
    for quote in quotes:
        page: str = f" ({labels.page_abbreviation} {quote.page})" if quote.page else ''
        prefix: str = f"{labels.unverified}: " if quote.is_verified is False else ''
        lines.append(f"{prefix}„{quote.text.strip()}”{page}")
    return truncate('\n'.join(lines))


def format_verbatim(text: Quote | None, labels: Labels) -> str:
    """A field copied from the article (abstract, keywords), with a warning when it does not match the text."""
    if text is None:
        return ''
    prefix: str = f"{labels.unverified}:\n" if text.is_verified is False else ''
    return truncate(prefix + text.text.strip())


def build_headers(config: AppConfig, labels: Labels) -> list[str]:
    headers: list[str] = [
        labels.title, labels.abstract, labels.keywords, labels.agent_keywords,
        labels.publisher, labels.year, labels.doi, labels.summary
    ]
    if config.source_check.enabled:
        headers.extend(
            [labels.source_type, labels.source_venue, labels.peer_review, labels.citescore, labels.subject_ranks]
        )
    for column in config.columns:
        headers.extend([column.name, f"{column.name} – {labels.quotes_suffix}"])
    headers.extend([labels.rationale, labels.decision_quotes, labels.confidence, labels.flags, labels.file])
    return headers


def source_rejection(result: ArticleResult, config: AppConfig) -> SourceRejection | None:
    """The source-filter rule the article fails under the current config (rules may change after assessment)."""
    current: SourceRejection | None = screen_source(result.source, config.source_check)
    if current is None and result.assessment is None:
        # Rejected before assessment; it stays rejected until `run` assesses it.
        return result.source_rejection
    return current


def is_accepted(result: ArticleResult, config: AppConfig) -> bool:
    return (
        result.assessment is not None
        and result.assessment.decision == Decision.ACCEPTED
        and source_rejection(result, config) is None
    )


def result_title(result: ArticleResult) -> str:
    if result.assessment is not None:
        return result.assessment.title
    if result.source is not None and result.source.title:
        return result.source.title
    return Path(result.file_path).name


def source_cells(info: SourceInfo | None, labels: Labels) -> list[CellValue]:
    if info is None:
        return ['', '', '', '', '']
    citescore: str = f"{info.citescore:.1f} ({info.citescore_year})" if info.citescore is not None else ''
    return [
        info.work_type or '',
        info.scopus_title or info.venue or '',
        labels.describe_peer_review(info),
        citescore,
        '\n'.join(labels.describe_rank(rank) for rank in info.subject_ranks)
    ]


def _rationale(assessment: Assessment | None, rejection: SourceRejection | None, labels: Labels) -> str:
    parts: list[str] = []
    if rejection is not None:
        parts.append(f"{labels.source_filter}: {labels.describe_rejection(rejection)}")
    if assessment is not None:
        parts.append(assessment.decision_rationale)
    return '\n\n'.join(parts)


def build_row(result: ArticleResult, config: AppConfig, labels: Labels) -> list[CellValue]:
    assessment: Assessment | None = result.assessment
    source: SourceInfo | None = result.source
    if assessment is not None:
        # The PDF may be a preprint with an earlier year and no DOI, so the looked-up data comes first.
        confirmed: SourceInfo | None = source if source is not None and source.is_doi_confirmed else None
        year: str = str(confirmed.year) if confirmed and confirmed.year else assessment.year or ''
        doi: str = confirmed.doi if confirmed and confirmed.doi else assessment.doi or ''
        identity: list[CellValue] = [assessment.publisher, year, doi]
    else:
        identity = [
            source.venue or '' if source else '',
            str(source.year) if source and source.year else '',
            source.doi or '' if source else ''
        ]
    abstract: str = format_verbatim(assessment.abstract, labels) if assessment else ''
    keywords: str = format_verbatim(assessment.keywords, labels) if assessment else ''
    agent_keywords: str = '; '.join(assessment.agent_keywords) if assessment else ''
    
    summary: str = truncate(assessment.summary) if assessment else ''
    row: list[CellValue] = [result_title(result), abstract, keywords, agent_keywords, *identity, summary]
    
    if config.source_check.enabled:
        row.extend(source_cells(source, labels))
    for column in config.columns:
        value: ColumnValue | None = assessment.columns.get(column.name) if assessment else None
        row.append(truncate(value.description) if value else '')
        row.append(format_quotes(value.quotes, labels) if value else '')
        
    row.extend(
        [
            truncate(_rationale(assessment, source_rejection(result, config), labels)),
            format_quotes(assessment.decision_quotes, labels) if assessment else '',
            labels.confidence_values[assessment.confidence] if assessment else '',
            '\n'.join(labels.describe_flag(flag) for flag in result.flags),
            Path(result.file_path).name
        ]
    )
    return row


def _column_width(header: str, labels: Labels) -> int:
    if header.endswith(labels.quotes_suffix) or header in (labels.decision_quotes, labels.abstract):
        return WIDE_COLUMN_WIDTH
    if header in (labels.year, labels.doi, labels.confidence, labels.citescore, labels.source_type):
        return NARROW_COLUMN_WIDTH
    return DEFAULT_COLUMN_WIDTH


def _file_link(result: ArticleResult) -> str:
    path: Path = Path(result.file_path)
    doi: str | None = result.source.doi if result.source is not None else None
    # Research mode deletes the PDF after the assessment
    return f"{DOI_RESOLVER}{doi}" if doi and not path.exists() else path.resolve().as_uri()


def _result_keys(result: ArticleResult, base_dir: Path) -> list[str]:
    """How the article's row can be recognised: by its file or by its DOI."""
    keys: list[str] = [link_key(Path(result.file_path).resolve().as_uri(), base_dir)]
    doi: str | None = result.source.doi if result.source is not None else None
    if not doi and result.assessment is not None:
        doi = result.assessment.doi
    if doi:
        keys.append(link_key(f"{DOI_RESOLVER}{normalize_doi(doi)}", base_dir))
    return keys


def _index_results(updater: SheetUpdater, base_dir: Path) -> dict[str, int]:
    """Row of every article by its file link and by its DOI."""
    doi_column: int | None = updater.find_column({labels.doi for labels in LABELS_BY_LANGUAGE.values()})
    column: int | None = updater.find_column({labels.file for labels in LABELS_BY_LANGUAGE.values()})
    index: dict[str, int] = {}
    for row in updater.data_rows() if column is not None else ():
        cell = updater.sheet.cell(row=row, column=column) # type: ignore
        target: str | None = cell.hyperlink.target if cell.hyperlink is not None else None
        if target or cell.value:
            index.setdefault(link_key(target or str(cell.value), base_dir), row)
        doi: object = updater.sheet.cell(row=row, column=doi_column).value if doi_column is not None else None
        if doi:
            index.setdefault(link_key(f"{DOI_RESOLVER}{normalize_doi(str(doi))}", base_dir), row)
    return index


def _write_result(updater: SheetUpdater, result: ArticleResult, config: AppConfig, labels: Labels, row: int | None) -> int:
    values: list[CellValue] = build_row(result, config, labels)
    link: str = _file_link(result)
    if link.startswith(DOI_RESOLVER):
        values[-1] = link
    links: dict[str, str] = {labels.file: link}
    # Elsevier requires a displayed CiteScore to link to the title's Scopus page.
    if result.source is not None and result.source.scopus_url:
        links[labels.citescore] = result.source.scopus_url
    return updater.write(values, row=row, fill=FLAG_FILL if result.flags else None, links=links)


def update_results(workbook: Workbook, results: list[ArticleResult], config: AppConfig, labels: Labels, base_dir: Path,
                   is_changed: Callable[[str], bool]) -> int:
    """Add the articles missing from the accepted and rejected sheets and rewrite those assessed again.

    Args:
        workbook: The workbook to change.
        results: Results that must be in it.
        config: Current screening configuration.
        labels: Labels of the output language.
        base_dir: Folder of the workbook, for relative links.
        is_changed: Tells from a result's timestamp whether it is newer than the workbook.

    Returns:
        Number of articles in both sheets, those from earlier runs included.
    """
    headers: list[str] = build_headers(config, labels)
    updaters: dict[bool, SheetUpdater] = {
        accepted: SheetUpdater(get_or_create_sheet(workbook, name), headers, lambda header: _column_width(header, labels))
        for accepted, name in ((True, ACCEPTED_SHEET), (False, REJECTED_SHEET))
    }
    rows: dict[bool, dict[str, int]] = {accepted: _index_results(item, base_dir) for accepted, item in updaters.items()}

    for result in results:
        keys: list[str] = _result_keys(result, base_dir)
        # The first match wins, so a workbook with a duplicated row stays usable.
        found: tuple[bool, int] | None = next(
            ((accepted, index[key]) for accepted, index in rows.items() for key in keys if key in index), None
        )
        if found is not None and not is_changed(result.processed_at):
            continue
        target: bool = is_accepted(result, config)
        if found is not None and found[0] == target:
            _write_result(updaters[target], result, config, labels, found[1])
            continue
        row: int = _write_result(updaters[target], result, config, labels, None)
        rows[target] |= dict.fromkeys(keys, row)
        if found is not None:
            previous, old_row = found
            updaters[target].write_extra(row, updaters[previous].read_extra(old_row), DEFAULT_COLUMN_WIDTH)
            updaters[previous].remove(old_row)
            rows[previous] = {key: number for key, number in rows[previous].items() if number != old_row}
    total: int = sum(item.row_count for item in updaters.values())
    for item in updaters.values():
        item.finish()
    return total


def describe_source_check(config: AppConfig) -> str:
    rules = config.source_check
    if not rules.enabled:
        return "off"
    percentile: str = f"{rules.min_citescore_percentile:g}" if rules.min_citescore_percentile is not None else '-'
    return (
        f"require peer review: {rules.require_peer_reviewed}; min CiteScore percentile: {percentile}; "
        f"reject unknown: {rules.reject_unknown}"
    )


def project_rows(config: AppConfig) -> list[tuple[str, CellValue]]:
    """What the model was asked: the project, its criteria and the columns."""
    return [
        ("Topic", config.project.topic),
        ("Inclusion criteria", '\n'.join(config.project.inclusion_criteria)),
        ("Exclusion criteria", '\n'.join(config.project.exclusion_criteria)),
        *((f"Column: {column.name}", column.instruction) for column in config.columns)
    ]


def build_run_info(config: AppConfig, run: RunSummary, article_count: int) -> list[tuple[str, CellValue]]:
    return [
        (GENERATED_AT, datetime.now().isoformat(timespec="seconds")),
        ("Run started at", run.started_at.isoformat(timespec="seconds")),
        ("Model", config.llm.model),
        ("Engine", config.llm.provider.value),
        ("LLM base URL", config.llm.base_url or '-'),
        ("Article format", config.input.format.value),
        ("Articles directory", str(config.articles_dir)),
        ("Articles in workbook", article_count),
        ("Assessed in this run", run.processed),
        ("Taken from cache", run.from_cache),
        ("Rejected by the source filter (this run)", run.screened_out),
        ("Source check", describe_source_check(config)),
        ("Errors in this run", len(run.errors)),
        ("Prompt tokens (this run)", run.prompt_tokens),
        ("Completion tokens (this run)", run.completion_tokens),
        ("Stopped", run.stopped_reason or '-'),
        *project_rows(config),
        *((f"ERROR: {article_id}", message) for article_id, message in run.errors.items())
    ]


def write_workbook(existing: Path, output_file: Path, results: list[ArticleResult], config: AppConfig, run: RunSummary, *, should_refresh: bool = False) -> None:
    """Add the results to the accepted / rejected sheets and the run to _run_info; new rows are sorted by title."""
    labels: Labels = get_labels(config.output_language)
    ordered: list[ArticleResult] = sorted(results, key=lambda item: result_title(item).lower())
    workbook: Workbook = open_workbook(existing)
    is_changed: Callable[[str], bool] = make_change_check(workbook, should_refresh=should_refresh)
    count: int = update_results(workbook, ordered, config, labels, existing.parent, is_changed)
    append_run_info(get_or_create_sheet(workbook, RUN_INFO_SHEET), build_run_info(config, run, count))
    save_atomically(workbook, output_file)
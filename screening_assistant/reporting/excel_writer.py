"""Writes the screening results into one workbook with 'accepted' and 'rejected' sheets."""

from datetime import datetime
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet

from screening_assistant.core.config import AppConfig
from screening_assistant.domain.assessment import Assessment, ColumnValue, Decision, Quote
from screening_assistant.domain.result import ArticleResult, RunSummary
from screening_assistant.domain.source import SourceInfo, SourceRejection
from screening_assistant.reporting.labels import Labels, get_labels
from screening_assistant.sources.checker import screen_source

ACCEPTED_SHEET: str = "accepted"
REJECTED_SHEET: str = "rejected"
RUN_INFO_SHEET: str = "_run_info"

EXCEL_CELL_LIMIT: int = 32_000
HEADER_FILL = PatternFill("solid", fgColor="DDE5F0")
FLAG_FILL = PatternFill("solid", fgColor="FFF2CC")
LINK_FONT = Font(color="0563C1", underline="single")
WRAP = Alignment(wrap_text=True, vertical="top")
WIDE_COLUMN_WIDTH: int = 60
DEFAULT_COLUMN_WIDTH: int = 45
NARROW_COLUMN_WIDTH: int = 11
RUN_INFO_KEY_WIDTH: int = 32
RUN_INFO_VALUE_WIDTH: int = 100

DOI_RESOLVER: str = "https://doi.org/"

CellValue = str | int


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
        identity: list[CellValue] = [assessment.publisher, assessment.year or '', assessment.doi or '']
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


def style_header(sheet: Worksheet) -> None:
    for cell in sheet[1]:
        cell.font = Font(bold=True)
        cell.fill = HEADER_FILL
        cell.alignment = WRAP


def _append_result(sheet: Worksheet, result: ArticleResult, config: AppConfig, labels: Labels,
                   headers: list[str]) -> None:
    sheet.append(build_row(result, config, labels))
    row_cells = sheet[sheet.max_row]
    for cell in row_cells:
        cell.alignment = WRAP
        if result.flags:
            cell.fill = FLAG_FILL

    file_cell = row_cells[-1]
    path: Path = Path(result.file_path)
    doi: str | None = result.source.doi if result.source is not None else None
    if doi and not path.exists():
        # Research mode deletes the PDF after the assessment
        file_cell.value = f"{DOI_RESOLVER}{doi}"
        file_cell.hyperlink = file_cell.value # type: ignore
    else:
        file_cell.hyperlink = path.resolve().as_uri() # type: ignore
    file_cell.font = LINK_FONT
    # Elsevier requires a displayed CiteScore to link to the title's Scopus page.
    if labels.citescore in headers and result.source is not None and result.source.scopus_url:
        citescore_cell = row_cells[headers.index(labels.citescore)]
        citescore_cell.hyperlink = result.source.scopus_url # type: ignore
        citescore_cell.font = LINK_FONT


def fill_results_sheet(sheet: Worksheet, results: list[ArticleResult], config: AppConfig, labels: Labels) -> None:
    headers: list[str] = build_headers(config, labels)
    sheet.append(headers)
    style_header(sheet)
    for result in results:
        _append_result(sheet, result, config, labels, headers)
        
    for index, header in enumerate(headers, start=1):
        sheet.column_dimensions[get_column_letter(index)].width = _column_width(header, labels)
    sheet.freeze_panes = "B2"
    sheet.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{sheet.max_row}"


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


def fill_run_info_sheet(sheet: Worksheet, config: AppConfig, run: RunSummary, results: list[ArticleResult]) -> None:
    rows: list[tuple[str, CellValue]] = [
        ("Generated at", datetime.now().isoformat(timespec="seconds")),
        ("Run started at", run.started_at.isoformat(timespec="seconds")),
        ("Model", config.llm.model),
        ("Engine", config.llm.provider.value),
        ("LLM base URL", config.llm.base_url or '-'),
        ("Article format", config.input.format.value),
        ("Articles directory", str(config.articles_dir)),
        ("Articles in workbook", len(results)),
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
    for key, value in rows:
        sheet.append([key, value])
    for row in sheet.iter_rows():
        row[0].font = Font(bold=True)
        for cell in row:
            cell.alignment = WRAP
    sheet.column_dimensions['A'].width = RUN_INFO_KEY_WIDTH
    sheet.column_dimensions['B'].width = RUN_INFO_VALUE_WIDTH


def write_workbook(output_file: Path, results: list[ArticleResult], config: AppConfig, run: RunSummary) -> None:
    """Write accepted / rejected / _run_info sheets; rows are sorted by title."""
    labels: Labels = get_labels(config.output_language)
    ordered: list[ArticleResult] = sorted(results, key=lambda item: result_title(item).lower())
    workbook = Workbook()
    accepted_sheet: Worksheet = workbook.active # type: ignore
    accepted_sheet.title = ACCEPTED_SHEET
    
    fill_results_sheet(
        accepted_sheet, [r for r in ordered if is_accepted(r, config)], config, labels
    )
    
    fill_results_sheet(
        workbook.create_sheet(REJECTED_SHEET),
        [r for r in ordered if not is_accepted(r, config)],
        config,
        labels
    )
    
    fill_run_info_sheet(workbook.create_sheet(RUN_INFO_SHEET), config, run, results)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(output_file)
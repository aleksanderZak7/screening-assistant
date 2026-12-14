"""Writes the screening results into one workbook with 'accepted' and 'rejected' sheets."""

from datetime import datetime
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet

from screening_assistant.core.config import AppConfig
from screening_assistant.domain.assessment import ColumnValue, Decision, Quote
from screening_assistant.domain.result import ArticleResult, RunSummary
from screening_assistant.reporting.labels import Labels, get_labels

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

CellValue = str | int


def _truncate(text: str) -> str:
    return text if len(text) <= EXCEL_CELL_LIMIT else f"{text[:EXCEL_CELL_LIMIT]} [...]"


def format_quotes(quotes: tuple[Quote, ...], labels: Labels) -> str:
    """One quote per line: „text” (s. 4), prefixed with a warning when it could not be verified."""
    lines: list[str] = []
    for quote in quotes:
        page: str = f" ({labels.page_abbreviation} {quote.page})" if quote.page else ''
        prefix: str = f"{labels.unverified}: " if quote.is_verified is False else ''
        lines.append(f"{prefix}„{quote.text.strip()}”{page}")
    return _truncate('\n'.join(lines))


def build_headers(config: AppConfig, labels: Labels) -> list[str]:
    headers: list[str] = [labels.title, labels.publisher, labels.year, labels.doi, labels.summary]
    for column in config.columns:
        headers.extend([column.name, f"{column.name} – {labels.quotes_suffix}"])
    headers.extend([labels.rationale, labels.decision_quotes, labels.confidence, labels.flags, labels.file])
    return headers


def build_row(result: ArticleResult, config: AppConfig, labels: Labels) -> list[CellValue]:
    assessment = result.assessment
    row: list[CellValue] = [
        assessment.title,
        assessment.publisher,
        assessment.year or '',
        assessment.doi or '',
        _truncate(assessment.summary)
    ]
    for column in config.columns:
        value: ColumnValue | None = assessment.columns.get(column.name)
        row.append(_truncate(value.description) if value else '')
        row.append(format_quotes(value.quotes, labels) if value else '')
    row.extend(
        [
            _truncate(assessment.decision_rationale),
            format_quotes(assessment.decision_quotes, labels),
            labels.confidence_values[assessment.confidence],
            '\n'.join(labels.describe_flag(flag) for flag in result.flags),
            Path(result.file_path).name
        ]
    )
    return row


def _column_width(header: str, labels: Labels) -> int:
    if header.endswith(labels.quotes_suffix) or header == labels.decision_quotes:
        return WIDE_COLUMN_WIDTH
    if header in (labels.year, labels.doi, labels.confidence):
        return NARROW_COLUMN_WIDTH
    return DEFAULT_COLUMN_WIDTH


def _style_header(sheet: Worksheet) -> None:
    for cell in sheet[1]:
        cell.font = Font(bold=True)
        cell.fill = HEADER_FILL
        cell.alignment = WRAP


def _append_result(sheet: Worksheet, result: ArticleResult, config: AppConfig, labels: Labels) -> None:
    sheet.append(build_row(result, config, labels))
    row_cells = sheet[sheet.max_row]
    for cell in row_cells:
        cell.alignment = WRAP
        if result.flags:
            cell.fill = FLAG_FILL
            
    file_cell = row_cells[-1]
    file_cell.hyperlink = Path(result.file_path).resolve().as_uri() # type: ignore
    file_cell.font = LINK_FONT


def fill_results_sheet(sheet: Worksheet, results: list[ArticleResult], config: AppConfig, labels: Labels) -> None:
    headers: list[str] = build_headers(config, labels)
    sheet.append(headers)
    _style_header(sheet)
    for result in results:
        _append_result(sheet, result, config, labels)
        
    for index, header in enumerate(headers, start=1):
        sheet.column_dimensions[get_column_letter(index)].width = _column_width(header, labels)
    sheet.freeze_panes = "B2"
    sheet.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{sheet.max_row}"


def fill_run_info_sheet(sheet: Worksheet, config: AppConfig, run: RunSummary, results: list[ArticleResult]) -> None:
    rows: list[tuple[str, CellValue]] = [
        ("Generated at", datetime.now().isoformat(timespec="seconds")),
        ("Run started at", run.started_at.isoformat(timespec="seconds")),
        ("Model", config.llm.model),
        ("Engine", config.llm.provider.value),
        ("LLM base URL", config.llm.base_url or "-"),
        ("Articles directory", str(config.articles_dir)),
        ("Articles in workbook", len(results)),
        ("Assessed in this run", run.processed),
        ("Taken from cache", run.from_cache),
        ("Errors in this run", len(run.errors)),
        ("Prompt tokens (this run)", run.prompt_tokens),
        ("Completion tokens (this run)", run.completion_tokens),
        ("Topic", config.project.topic),
        ("Inclusion criteria", '\n'.join(config.project.inclusion_criteria)),
        ("Exclusion criteria", '\n'.join(config.project.exclusion_criteria)),
        *((f"Column: {column.name}", column.instruction) for column in config.columns),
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
    ordered: list[ArticleResult] = sorted(results, key=lambda item: item.assessment.title.lower())
    workbook = Workbook()
    accepted_sheet: Worksheet = workbook.active # type: ignore
    accepted_sheet.title = ACCEPTED_SHEET
    fill_results_sheet(
        accepted_sheet, [r for r in ordered if r.assessment.decision == Decision.ACCEPTED], config, labels
    )
    fill_results_sheet(
        workbook.create_sheet(REJECTED_SHEET),
        [r for r in ordered if r.assessment.decision == Decision.REJECTED],
        config,
        labels
    )
    fill_run_info_sheet(workbook.create_sheet(RUN_INFO_SHEET), config, run, results)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(output_file)
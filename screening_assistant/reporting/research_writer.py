"""Writes the research workbook: 'research' (one row per Scopus record), 'accepted', 'rejected' and '_run_info'."""

from datetime import datetime
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet

from screening_assistant.core.config import AppConfig, ResearchConfig
from screening_assistant.domain.candidate import Candidate, CandidateStatus, ResearchSummary, ScopusRecord
from screening_assistant.domain.download import PdfDownload
from screening_assistant.domain.prescreen import PrescreenDecision
from screening_assistant.domain.result import ArticleResult
from screening_assistant.domain.search_query import extract_search_keywords
from screening_assistant.domain.source import SourceInfo
from screening_assistant.reporting.excel_writer import (
    ACCEPTED_SHEET,
    DEFAULT_COLUMN_WIDTH,
    DOI_RESOLVER,
    FLAG_FILL,
    LINK_FONT,
    NARROW_COLUMN_WIDTH,
    REJECTED_SHEET,
    RUN_INFO_KEY_WIDTH,
    RUN_INFO_SHEET,
    RUN_INFO_VALUE_WIDTH,
    WIDE_COLUMN_WIDTH,
    WRAP,
    CellValue,
    describe_source_check,
    fill_results_sheet,
    is_accepted,
    project_rows,
    style_header,
    truncate,
)
from screening_assistant.reporting.labels import Labels, ResearchLabels, get_labels, get_research_labels

RESEARCH_SHEET: str = "research"
KEYWORD_JOINER: str = "; "
DROPPED_STATUSES: frozenset[CandidateStatus] = frozenset({CandidateStatus.SCREENED_OUT, CandidateStatus.EXCLUDED})


def build_research_headers(screening: AppConfig, labels: Labels, research_labels: ResearchLabels) -> list[str]:
    headers: list[str] = [
        labels.title, labels.year, labels.source_venue, research_labels.document_type, labels.doi,
        research_labels.open_access, research_labels.search_keywords, labels.keywords, labels.abstract,
        research_labels.status, research_labels.decision, research_labels.reason, research_labels.quotes,
        research_labels.flags, research_labels.pdf, research_labels.pdf_license
    ]
    if screening.source_check.enabled:
        headers.extend([labels.peer_review, labels.citescore, labels.subject_ranks, labels.source_filter])
    return headers


def _open_access(record: ScopusRecord, research_labels: ResearchLabels) -> str:
    if record.is_open_access is None:
        return ''
    return research_labels.yes if record.is_open_access else research_labels.no


def _decision_columns(decision: PrescreenDecision | None, labels: Labels,
                      research_labels: ResearchLabels) -> list[CellValue]:
    if decision is None:
        return ['', '', '', '']
    quotes: list[str] = []
    for quote in decision.quotes:
        prefix: str = '' if quote.is_verified else f"{labels.unverified}: "
        quotes.append(f"{prefix}„{quote.text.strip()}” ({research_labels.field_names[quote.field]})")
    return [
        str(decision.include),
        decision.reason,
        truncate('\n'.join(quotes)),
        '\n'.join(research_labels.flag_texts[flag] for flag in decision.flags)
    ]


def _download_columns(download: PdfDownload | None, research_labels: ResearchLabels) -> list[CellValue]:
    """The saved file (or why it was rejected) and how open the article is."""
    if download is None:
        return ['', '']
    lines: list[str] = []
    if download.failure is not None:
        lines.append(research_labels.failure_texts[download.failure])
    elif download.file_name is not None:
        lines.append(f"{download.file_name} ({download.page_count} {research_labels.pdf_pages})")
        if download.is_confirmed is None:
            lines.append(research_labels.pdf_no_text)
        elif not download.is_confirmed:
            lines.append(research_labels.pdf_unconfirmed)
    access: list[str] = [value for value in (download.open_access_status, download.license) if value]
    return ['\n'.join(lines), ', '.join(access)]


def _source_columns(info: SourceInfo | None, labels: Labels) -> list[CellValue]:
    if info is None:
        return ['', '', '']
    citescore: str = f"{info.citescore:.1f} ({info.citescore_year})" if info.citescore is not None else ''
    return [
        labels.describe_peer_review(info),
        citescore,
        '\n'.join(labels.describe_rank(rank) for rank in info.subject_ranks)
    ]


def build_research_row(candidate: Candidate, search_keywords: str, screening: AppConfig, labels: Labels,
                       research_labels: ResearchLabels) -> list[CellValue]:
    record: ScopusRecord = candidate.record
    row: list[CellValue] = [
        record.title,
        record.year or '',
        record.venue or '',
        record.document_type or '',
        record.doi or '',
        _open_access(record, research_labels),
        search_keywords,
        KEYWORD_JOINER.join(record.keywords),
        truncate(record.abstract or ''),
        research_labels.status_texts[candidate.status],
        *_decision_columns(candidate.prescreen, labels, research_labels),
        *_download_columns(candidate.download, research_labels)
    ]
    if screening.source_check.enabled:
        row.extend(_source_columns(candidate.source, labels))
        row.append(labels.describe_rejection(candidate.source_rejection) if candidate.source_rejection else '')
    return row


def _research_column_width(header: str, labels: Labels) -> int:
    if header == labels.abstract:
        return WIDE_COLUMN_WIDTH
    if header in (labels.year, labels.doi, labels.citescore):
        return NARROW_COLUMN_WIDTH
    return DEFAULT_COLUMN_WIDTH


def _link_cells(sheet: Worksheet, candidate: Candidate, headers: list[str], labels: Labels) -> None:
    cells = sheet[sheet.max_row]
    record: ScopusRecord = candidate.record
    links: list[tuple[str, str | None]] = [
        (labels.title, record.scopus_url),
        (labels.doi, f"{DOI_RESOLVER}{record.doi}" if record.doi else None)
    ]
    # Elsevier requires a displayed CiteScore to link to the title's Scopus page
    if labels.citescore in headers and candidate.source is not None:
        links.append((labels.citescore, candidate.source.scopus_url))
    for header, url in links:
        if url:
            cell = cells[headers.index(header)]
            cell.hyperlink = url # type: ignore
            cell.font = LINK_FONT


def fill_research_sheet(sheet: Worksheet, candidates: list[Candidate], query: str, screening: AppConfig,
                        labels: Labels, research_labels: ResearchLabels) -> None:
    search_keywords: str = extract_search_keywords(query)
    headers: list[str] = build_research_headers(screening, labels, research_labels)
    sheet.append(headers)
    style_header(sheet)
    for candidate in candidates:
        sheet.append(build_research_row(candidate, search_keywords, screening, labels, research_labels))
        for cell in sheet[sheet.max_row]:
            cell.alignment = WRAP
            if candidate.status in DROPPED_STATUSES:
                cell.fill = FLAG_FILL
        _link_cells(sheet, candidate, headers, labels)
    for index, header in enumerate(headers, start=1):
        sheet.column_dimensions[get_column_letter(index)].width = _research_column_width(header, labels)
    sheet.freeze_panes = "B2"
    sheet.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{sheet.max_row}"


def fill_research_run_info(sheet: Worksheet, research: ResearchConfig, screening: AppConfig,
                           summary: ResearchSummary, candidates: list[Candidate],
                           research_labels: ResearchLabels) -> None:
    rows: list[tuple[str, CellValue]] = [
        ("Generated at", datetime.now().isoformat(timespec="seconds")),
        ("Run started at", summary.started_at.isoformat(timespec="seconds")),
        ("Scopus query", research.query),
        ("Search keywords", extract_search_keywords(research.query)),
        ("Limit of kept articles (--limit)", summary.limit or '-'),
        ("Kept articles", summary.kept),
        ("Searched at", summary.searched_at or '-'),
        ("Results in Scopus", summary.total_results if summary.total_results is not None else '-'),
        ("Search reused from the saved snapshot", "yes" if summary.is_from_snapshot else "no"),
        ("Records in workbook", len(candidates)),
        ("Processed in this run", summary.processed),
        *(
            (f"Status: {research_labels.status_texts[status]}", count)
            for status, count in sorted(summary.status_counts.items())
        ),
        ("Source check", describe_source_check(screening)),
        ("Prescreen model", next((c.prescreen.model for c in candidates if c.prescreen is not None), '-')),
        ("Prescreen tokens in this run (in / out)", f"{summary.prompt_tokens:,} / {summary.completion_tokens:,}"),
        ("PDFs downloaded in this run", summary.downloaded),
        (
            "OpenAlex budget left (USD)",
            summary.openalex_remaining_usd if summary.openalex_remaining_usd is not None else '-' # type: ignore
        ),
        ("Assessment engine", f"{screening.llm.provider.value}, {screening.llm.model}"),
        ("Article format", screening.input.format.value),
        ("Assessed in this run", summary.assessed),
        (
            "Assessment tokens in this run (in / out)",
            f"{summary.assessment_prompt_tokens:,} / {summary.assessment_completion_tokens:,}"
        ),
        ("Stopped", summary.stopped_reason or '-'),
        *project_rows(screening),
        *((f"ERROR: {candidate_id}", message) for candidate_id, message in summary.errors.items())
    ]
    for key, value in rows:
        sheet.append([key, value])
    for row in sheet.iter_rows():
        row[0].font = Font(bold=True)
        for cell in row:
            cell.alignment = WRAP
    sheet.column_dimensions['A'].width = RUN_INFO_KEY_WIDTH
    sheet.column_dimensions['B'].width = RUN_INFO_VALUE_WIDTH


def write_research_workbook(output_file: Path, candidates: list[Candidate], results: list[ArticleResult],
                            research: ResearchConfig, screening: AppConfig, summary: ResearchSummary) -> None:
    """Write the research, accepted, rejected and _run_info sheets; rows keep the Scopus relevance order."""
    labels: Labels = get_labels(screening.output_language)
    research_labels: ResearchLabels = get_research_labels(screening.output_language)
    workbook = Workbook()
    research_sheet: Worksheet | None = workbook.active
    
    if research_sheet is None:
        raise ValueError("Workbook has no active sheet!")
    
    research_sheet.title = RESEARCH_SHEET
    fill_research_sheet(research_sheet, candidates, research.query, screening, labels, research_labels)
    fill_results_sheet(
        workbook.create_sheet(ACCEPTED_SHEET), [r for r in results if is_accepted(r, screening)], screening, labels
    )
    fill_results_sheet(
        workbook.create_sheet(REJECTED_SHEET), [r for r in results if not is_accepted(r, screening)], screening, labels
    )
    fill_research_run_info(
        workbook.create_sheet(RUN_INFO_SHEET), research, screening, summary, candidates, research_labels
    )
    output_file.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(output_file)
"""Writes a new or an existing research workbook: 'research' (one row per Scopus record), 'accepted', 'rejected' and '_run_info'."""

from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from openpyxl import Workbook

from screening_assistant.core.config import AppConfig, ResearchConfig
from screening_assistant.domain.candidate import Candidate, CandidateStatus, ResearchSummary, ScopusRecord
from screening_assistant.domain.download import PdfDownload
from screening_assistant.domain.prescreen import PrescreenDecision
from screening_assistant.domain.result import ArticleResult
from screening_assistant.domain.search_query import extract_search_keywords
from screening_assistant.domain.source import SourceInfo
from screening_assistant.reporting.excel_writer import (
    DEFAULT_COLUMN_WIDTH,
    DOI_RESOLVER,
    FLAG_FILL,
    LINK_FONT,
    NARROW_COLUMN_WIDTH,
    WIDE_COLUMN_WIDTH,
    describe_source_check,
    project_rows,
    truncate,
    update_results,
)
from screening_assistant.reporting.labels import (
    LABELS_BY_LANGUAGE,
    Labels,
    ResearchLabels,
    get_labels,
    get_research_labels,
)
from screening_assistant.reporting.sheet_updater import (
    GENERATED_AT,
    RUN_INFO_SHEET,
    CellValue,
    SheetUpdater,
    append_run_info,
    get_or_create_sheet,
    make_change_check,
    open_workbook,
    save_atomically,
)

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


def _candidate_links(candidate: Candidate, labels: Labels) -> dict[str, str]:
    record: ScopusRecord = candidate.record
    links: dict[str, str] = {}
    if record.scopus_url:
        links[labels.title] = record.scopus_url
    if record.doi:
        links[labels.doi] = f"{DOI_RESOLVER}{record.doi}"
    # Elsevier requires a displayed CiteScore to link to the title's Scopus page
    if candidate.source is not None and candidate.source.scopus_url:
        links[labels.citescore] = candidate.source.scopus_url
    return links


def _index_candidates(updater: SheetUpdater) -> dict[str, int]:
    """Row of every record by its DOI, or by its title when it has none."""
    doi_column: int | None = updater.find_column({labels.doi for labels in LABELS_BY_LANGUAGE.values()})
    title_column: int | None = updater.find_column({labels.title for labels in LABELS_BY_LANGUAGE.values()})
    index: dict[str, int] = {}
    for row in updater.data_rows():
        for column in (doi_column, title_column):
            value: object = updater.sheet.cell(row=row, column=column).value if column is not None else None
            if value:
                index.setdefault(str(value).strip().lower(), row)
                break
    return index


def update_research_sheet(workbook: Workbook, candidates: list[Candidate], query: str, screening: AppConfig, labels: Labels,
                          research_labels: ResearchLabels, is_changed: Callable[[str], bool]) -> int:
    """Add the records missing from the sheet, rewrite those that got further; returns the number of records in it."""
    search_keywords: str = extract_search_keywords(query)
    updater = SheetUpdater(
        get_or_create_sheet(workbook, RESEARCH_SHEET),
        build_research_headers(screening, labels, research_labels),
        lambda header: _research_column_width(header, labels)
    )
    rows: dict[str, int] = _index_candidates(updater)
    for candidate in candidates:
        row: int | None = rows.get((candidate.record.doi or candidate.record.title).strip().lower())
        if row is not None and not is_changed(candidate.updated_at):
            continue
        updater.write(
            build_research_row(candidate, search_keywords, screening, labels, research_labels),
            row=row,
            fill=FLAG_FILL if candidate.status in DROPPED_STATUSES else None,
            links=_candidate_links(candidate, labels),
            link_font=LINK_FONT
        )
    count: int = updater.row_count
    updater.finish()
    return count


def build_research_run_info(research: ResearchConfig, screening: AppConfig, summary: ResearchSummary,
                            candidates: list[Candidate], record_count: int,
                            research_labels: ResearchLabels) -> list[tuple[str, CellValue]]:
    return [
        (GENERATED_AT, datetime.now().isoformat(timespec="seconds")),
        ("Run started at", summary.started_at.isoformat(timespec="seconds")),
        ("Scopus query", research.query),
        ("Search keywords", extract_search_keywords(research.query)),
        ("Limit of kept articles (--limit)", summary.limit or '-'),
        ("Kept articles", summary.kept),
        ("Searched at", summary.searched_at or '-'),
        ("Results in Scopus", summary.total_results if summary.total_results is not None else '-'),
        ("Search reused from the saved snapshot", "yes" if summary.is_from_snapshot else "no"),
        ("Records in workbook", record_count),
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


def write_research_workbook(existing: Path, output_file: Path, candidates: list[Candidate], results: list[ArticleResult],
                            research: ResearchConfig, screening: AppConfig, summary: ResearchSummary, *,
                            should_refresh: bool = False) -> None:
    """Add records and results to the research, accepted and rejected sheets and the run to _run_info.

    New rows keep the Scopus relevance order; see write_workbook for the arguments shared with it.
    """
    labels: Labels = get_labels(screening.output_language)
    research_labels: ResearchLabels = get_research_labels(screening.output_language)
    workbook: Workbook = open_workbook(existing)
    is_changed: Callable[[str], bool] = make_change_check(workbook, should_refresh=should_refresh)
    count: int = update_research_sheet(
        workbook, candidates, research.query, screening, labels, research_labels, is_changed
    )
    update_results(workbook, results, screening, labels, existing.parent, is_changed)
    append_run_info(
        get_or_create_sheet(workbook, RUN_INFO_SHEET),
        build_research_run_info(research, screening, summary, candidates, count, research_labels)
    )
    save_atomically(workbook, output_file)

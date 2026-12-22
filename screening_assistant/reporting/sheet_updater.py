"""Adding rows to an existing workbook without touching what is already there."""

import os
from collections import Counter
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet

RUN_INFO_SHEET: str = "_run_info"
GENERATED_AT: str = "Generated at"
RUN_INFO_KEY_WIDTH: int = 32
RUN_INFO_VALUE_WIDTH: int = 100
HEADER_FILL = PatternFill("solid", fgColor="DDE5F0")
WRAP = Alignment(wrap_text=True, vertical="top")
FILE_URI: str = "file:///"
NETWORK_FILE_URI: str = "file://"
TEMPORARY_SUFFIX: str = ".tmp"

CellValue = str | int


def open_workbook(path: Path) -> Workbook:
    """The existing workbook, or an empty one without sheets."""
    if path.exists():
        return load_workbook(path, rich_text=True)
    workbook = Workbook()
    workbook.remove(workbook.worksheets[0])
    return workbook


def save_atomically(workbook: Workbook, path: Path) -> None:
    """Write next to the target and rename, so an interrupted save never damages the existing workbook."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path = path.with_name(f"{path.name}{TEMPORARY_SUFFIX}")
    try:
        workbook.save(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def get_or_create_sheet(workbook: Workbook, title: str) -> Worksheet:
    return workbook[title] if title in workbook.sheetnames else workbook.create_sheet(title) # type: ignore


def link_key(target: str, base_dir: Path) -> str:
    """One spelling for a link; Excel rewrites file links to relative paths when the user saves the workbook."""
    text: str = unquote(target.strip())
    lowered: str = text.lower()
    if lowered.startswith(("http://", "https://")):
        return lowered
    if lowered.startswith(FILE_URI):
        text = text[len(FILE_URI):]
    elif lowered.startswith(NETWORK_FILE_URI):
        text = f"//{text[len(NETWORK_FILE_URI):]}"
    path = Path(text.replace('\\', '/'))
    return os.path.normcase(os.path.normpath(path if path.is_absolute() else base_dir / path))


def last_row(sheet: Worksheet) -> int:
    """The last row with a value (formatted empty rows do not count); 0 for an empty sheet."""
    for number in range(sheet.max_row, 0, -1):
        if any(cell.value not in (None, '') for cell in sheet[number]):
            return number
    return 0


def read_last_written(workbook: Workbook) -> datetime | None:
    """When the program last wrote this workbook, from the _run_info sheet."""
    if RUN_INFO_SHEET not in workbook.sheetnames:
        return None
    written: list[datetime] = []
    for row in workbook[RUN_INFO_SHEET].iter_rows(max_col=2, values_only=True):
        if len(row) == 2 and str(row[0]) == GENERATED_AT:
            try:
                written.append(datetime.fromisoformat(str(row[1])))
            except ValueError:
                continue
    return max(written).astimezone() if written else None


def make_change_check(workbook: Workbook, *, should_refresh: bool) -> Callable[[str], bool]:
    """Whether something with this ISO timestamp is newer than the workbook (always true with should_refresh)."""
    last_written: datetime | None = read_last_written(workbook)

    def is_changed(timestamp: str) -> bool:
        if should_refresh:
            return True
        return last_written is not None and datetime.fromisoformat(timestamp).astimezone() >= last_written

    return is_changed


class SheetUpdater:
    """Finds, adds, replaces and removes rows of one sheet with a header row."""

    def __init__(self, sheet: Worksheet, headers: list[str], get_width: Callable[[str], int]) -> None:
        self.sheet: Worksheet = sheet
        self.headers: list[str] = headers
        is_new: bool = last_row(sheet) == 0
        self.columns: list[int] = self._match_columns(get_width)
        self._next_row: int = last_row(sheet) + 1
        self._removed: set[int] = set()
        if is_new:
            sheet.freeze_panes = "B2"

    def _existing_headers(self) -> list[str]:
        values: list[str] = [str(cell.value) if cell.value is not None else '' for cell in self.sheet[1]]
        while values and not values[-1]:
            values.pop()
        return values

    def _match_columns(self, get_width: Callable[[str], int]) -> list[int]:
        """Column number of every header; headers the sheet does not have yet are added on the right."""
        positions: dict[tuple[str, int], int] = {}
        seen: Counter[str] = Counter()
        existing: list[str] = self._existing_headers()
        for number, header in enumerate(existing, start=1):
            positions[(header, seen[header])] = number
            seen[header] += 1

        columns: list[int] = []
        used: Counter[str] = Counter()
        next_column: int = len(existing) + 1
        for header in self.headers:
            key: tuple[str, int] = (header, used[header])
            used[header] += 1
            if key not in positions:
                positions[key] = next_column
                self._add_header(next_column, header, get_width(header))
                next_column += 1
            columns.append(positions[key])
        return columns

    def _add_header(self, column: int, header: str, width: int) -> None:
        cell: Any = self.sheet.cell(row=1, column=column, value=header)
        cell.font = Font(bold=True)
        cell.fill = HEADER_FILL
        cell.alignment = WRAP
        self.sheet.column_dimensions[get_column_letter(column)].width = width

    def find_column(self, names: set[str]) -> int | None:
        """The first column with one of these headers (e.g. the same label in another language)."""
        for number, header in enumerate(self._existing_headers(), start=1):
            if header in names:
                return number
        return None

    def data_rows(self) -> range:
        return range(2, self._next_row)

    @property
    def row_count(self) -> int:
        return len(self.data_rows()) - len(self._removed)

    def write(self, values: list[CellValue], *, row: int | None = None, fill: PatternFill | None = None,
              links: dict[str, str] | None = None, link_font: Font | None = None) -> int:
        """Write our columns of a row (a new one by default); other columns of an existing row stay unchanged."""
        number: int = row if row is not None else self._next_row
        if row is None:
            self._next_row += 1
        for header, column, value in zip(self.headers, self.columns, values, strict=True):
            cell: Any = self.sheet.cell(row=number, column=column)
            cell.value = value
            cell.hyperlink = None
            cell.font = Font()
            cell.alignment = WRAP
            cell.fill = fill if fill is not None else PatternFill()
            url: str | None = links.get(header) if links is not None else None
            if url:
                cell.hyperlink = url
                # Setting a link must not replace the shown text.
                cell.value = value
                cell.font = link_font if link_font is not None else Font()
        return number

    def read_extra(self, row: int) -> dict[str, Any]:
        """Values of the columns the program did not write, e.g. the user's notes."""
        extra: dict[str, Any] = {}
        for number, header in enumerate(self._existing_headers(), start=1):
            value: Any = self.sheet.cell(row=row, column=number).value
            if header and number not in self.columns and value not in (None, ''):
                extra[header] = value
        return extra

    def write_extra(self, row: int, extra: dict[str, Any], default_width: int) -> None:
        for header, value in extra.items():
            column: int | None = self.find_column({header})
            if column is None:
                column = len(self._existing_headers()) + 1
                self._add_header(column, header, default_width)
            cell: Any = self.sheet.cell(row=row, column=column, value=value)
            cell.alignment = WRAP

    def remove(self, row: int) -> None:
        self._removed.add(row)

    def finish(self) -> None:
        """Delete the removed rows, then point links and the filter at the current cells."""
        for row in sorted(self._removed, reverse=True):
            self.sheet.delete_rows(row)
        if self._removed:
            for cells in self.sheet.iter_rows():
                for cell in cells:
                    if cell.hyperlink is not None:
                        cell.hyperlink.ref = cell.coordinate
        self._next_row -= len(self._removed)
        self._removed.clear()
        width: int = max(len(self._existing_headers()), 1)
        self.sheet.auto_filter.ref = f"A1:{get_column_letter(width)}{max(self._next_row - 1, 1)}"


def append_run_info(sheet: Worksheet, rows: list[tuple[str, CellValue]]) -> None:
    """Add this run below the earlier ones, separated by an empty row."""
    previous: int = last_row(sheet)
    start: int = previous + 2 if previous else 1
    for number, (key, value) in enumerate(rows, start=start):
        key_cell: Any = sheet.cell(row=number, column=1, value=key)
        value_cell: Any = sheet.cell(row=number, column=2, value=value)
        key_cell.font = Font(bold=True)
        key_cell.alignment = WRAP
        value_cell.alignment = WRAP
        
    sheet.column_dimensions['A'].width = RUN_INFO_KEY_WIDTH
    sheet.column_dimensions['B'].width = RUN_INFO_VALUE_WIDTH
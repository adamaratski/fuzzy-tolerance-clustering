"""Reading data files.

The files are delimited text: the separator (comma, semicolon or tab), a header row, a
column of object names, a column of class labels, a byte-order mark and decimal commas are
recognised without any options.
"""

from __future__ import annotations

from dataclasses import dataclass
from os import PathLike
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .tolerance import snap_levels

__all__ = ["Dataset", "Table", "load_data", "load_tolerance", "parse_data", "parse_table", "parse_tolerance"]

_MISSING = {"", "?", "na", "n/a", "nan", "null"}
_LABEL_COLUMNS = {"class", "label", "labels", "type", "species", "variety", "target", "category", "group"}
_SYMMETRY_TOLERANCE = 1e-9


@dataclass(frozen=True)
class Table:
    """A delimited text file split into cells."""

    header: tuple[str, ...] | None
    rows: tuple[tuple[str, ...], ...]
    separator: str
    source: str

    @property
    def column_count(self) -> int:
        return len(self.rows[0]) if self.rows else len(self.header or ())

    def column_name(self, column: int) -> str:
        if self.header is not None and self.header[column]:
            return self.header[column]
        return f"column {column + 1}"

    def try_number(self, cell: str) -> float | None:
        """The number written in a cell, or ``None`` when the cell is not a finite number."""
        return _try_number(cell, self.separator)

    def is_numeric_column(self, column: int) -> bool:
        """True when every cell of the column that is not missing is a number, and one is."""
        any_number = False
        for row in self.rows:
            if is_missing(row[column]):
                continue
            if self.try_number(row[column]) is None:
                return False
            any_number = True
        return any_number

    def number(self, row: int, column: int) -> float:
        """The number at a position; a ``ValueError`` gives the line and the column otherwise."""
        cell = self.rows[row][column]
        value = self.try_number(cell)
        if value is not None:
            return value
        line = row + 1 + (0 if self.header is None else 1)
        if is_missing(cell):
            raise ValueError(
                f"{self.source}: missing value at line {line}, {self.column_name(column)}. "
                "The algorithms need complete data: remove the object or impute the value."
            )
        raise ValueError(f"{self.source}: '{cell}' at line {line}, {self.column_name(column)} is not a number.")


@dataclass(frozen=True)
class Dataset:
    """Attribute data read from a file.

    ``labels`` holds for every object the index of its class in ``class_names``; both are
    ``None`` when the file has no column of class labels.
    """

    values: NDArray[np.float64]
    feature_names: tuple[str, ...]
    labels: NDArray[np.intp] | None = None
    class_names: tuple[str, ...] | None = None

    @property
    def has_labels(self) -> bool:
        return self.labels is not None


def is_missing(cell: str) -> bool:
    """True for an empty cell and for the usual marks of a missing value."""
    return cell.lower() in _MISSING


def parse_table(text: str, source: str = "input") -> Table:
    """Split delimited text into a table of cells."""
    if text.startswith("﻿"):
        text = text[1:]
    separator = _detect_separator(text)
    records = _split_records(text, separator)
    if not records:
        raise ValueError(f"{source}: the file is empty.")

    column_count = max(len(record) for record in records)
    # A separator at the end of every line yields an empty last column: such columns are dropped.
    while column_count > 1 and all(len(record) < column_count or record[column_count - 1] == "" for record in records):
        column_count -= 1
    rows = []
    for line, record in enumerate(records, start=1):
        if len(record) < column_count:
            raise ValueError(f"{source}: line {line} has {len(record)} cells, expected {column_count}.")
        rows.append(tuple(record[:column_count]))

    first_row_is_header = not any(_try_number(cell, separator) is not None for cell in rows[0])
    if first_row_is_header:
        return Table(rows[0], tuple(rows[1:]), separator, source)
    return Table(None, tuple(rows), separator, source)


def parse_data(text: str, source: str = "input") -> Dataset:
    """Attribute data from delimited text; see :func:`load_data`."""
    return _dataset(parse_table(text, source))


def load_data(path: str | PathLike[str]) -> Dataset:
    """Read attribute data: one object per row, one attribute per numeric column.

    A column of class labels is recognised by its header (``class``, ``label``, ``type``,
    ``species``, ``variety``, ``target``, ``category``, ``group``) or, failing that, as the
    first text column whose values repeat. A text column of distinct values holds the names
    of the objects and is ignored.
    """
    return _dataset(_read(path))


def parse_tolerance(text: str, source: str = "input") -> NDArray[np.float64]:
    """A fuzzy tolerance from delimited text; see :func:`load_tolerance`."""
    return _tolerance(parse_table(text, source))


def load_tolerance(path: str | PathLike[str]) -> NDArray[np.float64]:
    """Read a fuzzy tolerance given as a square matrix.

    A header row and a first column of object names are optional. The matrix must be
    symmetric with values in [0, 1]; its diagonal is set to one and the values that differ
    only by rounding noise are merged into one level.
    """
    return _tolerance(_read(path))


def _read(path: str | PathLike[str]) -> Table:
    file = Path(path)
    return parse_table(file.read_text(encoding="utf-8"), file.name)


def _dataset(table: Table) -> Dataset:
    if not table.rows:
        raise ValueError(f"{table.source}: the file contains no data rows.")
    object_count = len(table.rows)
    numeric = [table.is_numeric_column(column) for column in range(table.column_count)]

    # A column that is numeric except for a few cells is a damaged attribute, not a label.
    for column in range(table.column_count):
        if numeric[column]:
            continue
        numbers = sum(table.try_number(row[column]) is not None for row in table.rows)
        if 2 * numbers <= object_count:
            continue
        for row_index, row in enumerate(table.rows):
            if table.try_number(row[column]) is None and not is_missing(row[column]):
                table.number(row_index, column)  # raises with the position

    label_column = -1
    if table.header is not None:
        label_column = next((column for column, name in enumerate(table.header) if name.lower() in _LABEL_COLUMNS), -1)
    if label_column < 0:
        for column in range(table.column_count):
            if numeric[column]:
                continue
            distinct = len({row[column].lower() for row in table.rows})
            if distinct < object_count or object_count == 1:
                label_column = column
                break

    feature_columns = [column for column in range(table.column_count) if column != label_column and numeric[column]]
    if not feature_columns:
        raise ValueError(f"{table.source}: no numeric attribute column found.")
    values = np.array([[table.number(row, column) for column in feature_columns] for row in range(object_count)])
    feature_names = tuple(
        table.header[column] if table.header is not None and table.header[column] else f"x{position + 1}"
        for position, column in enumerate(feature_columns)
    )
    if label_column < 0:
        return Dataset(values, feature_names)

    class_index: dict[str, int] = {}
    class_names: list[str] = []
    labels = np.empty(object_count, dtype=np.intp)
    for row_index, row in enumerate(table.rows):
        name = row[label_column]
        if name.lower() not in class_index:
            class_index[name.lower()] = len(class_names)
            class_names.append(name)
        labels[row_index] = class_index[name.lower()]
    return Dataset(values, feature_names, labels, tuple(class_names))


def _tolerance(table: Table) -> NDArray[np.float64]:
    if not table.rows:
        raise ValueError(f"{table.source}: the file contains no data rows.")
    first_column = 0 if table.is_numeric_column(0) else 1  # a first column of object names
    size = len(table.rows)
    if table.column_count - first_column != size:
        raise ValueError(
            f"{table.source}: a square matrix is expected, found {size} rows and "
            f"{table.column_count - first_column} columns."
        )
    matrix = np.empty((size, size))
    for row in range(size):
        for column in range(size):
            value = table.number(row, column + first_column)
            if not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"{table.source}: value {value!r} at row {row + 1}, column {column + 1} lies outside "
                    "[0, 1]; a fuzzy tolerance matrix is expected."
                )
            matrix[row, column] = value
    asymmetry = np.abs(matrix - matrix.T)
    if asymmetry.max() > _SYMMETRY_TOLERANCE:
        row, column = sorted(np.argwhere(asymmetry > _SYMMETRY_TOLERANCE).tolist())[0]
        raise ValueError(f"{table.source}: the matrix is not symmetric at ({row + 1}, {column + 1}).")
    upper = np.triu(matrix, 1)
    matrix = upper + upper.T
    np.fill_diagonal(matrix, 1.0)
    return snap_levels(matrix)


def _try_number(cell: str, separator: str) -> float | None:
    if is_missing(cell):
        return None
    value = _parse_float(cell)
    if value is None and separator != "," and "," in cell and "." not in cell:
        value = _parse_float(cell.replace(",", "."))  # a decimal comma
    return value


def _parse_float(text: str) -> float | None:
    if "_" in text:  # Python accepts 1_000 as a number; a data file does not mean that
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return value if np.isfinite(value) else None


def _detect_separator(text: str) -> str:
    """The separator of the first line that has one; semicolons and tabs win over commas."""
    commas = semicolons = tabs = 0
    quoted = False
    for symbol in text:
        if symbol == '"':
            quoted = not quoted
        elif not quoted:
            if symbol == "\n" and commas + semicolons + tabs > 0:
                break
            if symbol == ",":
                commas += 1
            elif symbol == ";":
                semicolons += 1
            elif symbol == "\t":
                tabs += 1
    if semicolons > 0 and semicolons >= tabs:
        return ";"  # in "1,5;2,5" the commas are decimal commas
    if tabs > 0:
        return "\t"
    return ","


def _split_records(text: str, separator: str) -> list[list[str]]:
    records: list[list[str]] = []
    cells: list[str] = []
    cell: list[str] = []
    quoted = False
    cell_was_quoted = False

    def end_cell() -> None:
        nonlocal cell_was_quoted
        content = "".join(cell)
        cells.append(content if cell_was_quoted else content.strip())
        cell.clear()
        cell_was_quoted = False

    def end_record() -> None:
        end_cell()
        if len(cells) > 1 or cells[0]:
            records.append(list(cells))
        cells.clear()

    position = 0
    while position < len(text):
        symbol = text[position]
        if quoted:
            if symbol != '"':
                cell.append(symbol)
            elif position + 1 < len(text) and text[position + 1] == '"':
                cell.append('"')
                position += 1
            else:
                quoted = False
        elif symbol == '"' and not "".join(cell).strip():
            cell.clear()
            quoted = True
            cell_was_quoted = True
        elif symbol == separator:
            end_cell()
        elif symbol == "\n":
            end_record()
        elif symbol != "\r":
            cell.append(symbol)
        position += 1
    if cell or cells:
        end_record()
    return records

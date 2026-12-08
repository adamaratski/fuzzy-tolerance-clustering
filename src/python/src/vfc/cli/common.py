"""Helpers shared by the commands: exit codes, error reporting, number formats and output files."""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

__all__ = [
    "EXIT_CANCELLED",
    "EXIT_ERROR",
    "EXIT_NO_RESULT",
    "EXIT_OK",
    "EXIT_USAGE",
    "format_data_csv",
    "format_matrix_csv",
    "format_number",
    "full_path",
    "guarded",
    "parse_number_list",
    "report",
    "write_output",
]

EXIT_OK = 0
EXIT_USAGE = 1
"""The command line could not be parsed."""
EXIT_ERROR = 2
"""Invalid input or options, or a failure while reading or writing a file."""
EXIT_NO_RESULT = 3
"""The input is valid but no allotment exists."""
EXIT_CANCELLED = 130


def report(message: str) -> None:
    """Write one line to the standard error stream."""
    print(message, file=sys.stderr)


def full_path(path: str | Path) -> str:
    """The absolute form of a path, as it is named in messages."""
    return str(Path(path).absolute())


def guarded(body: Callable[[], int]) -> int:
    """Run a command body; an expected failure is reported on standard error with exit code 2.

    Invalid input or options, unreadable files and the failures of the library that mean "this
    input cannot be processed" are the expected ones; anything else is a bug and propagates.
    """
    try:
        return body()
    except KeyboardInterrupt:
        report("Cancelled.")
        return EXIT_CANCELLED
    except FileNotFoundError as error:
        report(f"Error: Could not find file '{full_path(error.filename)}'." if error.filename else f"Error: {error}")
        return EXIT_ERROR
    except (OSError, ValueError, RuntimeError, IndexError) as error:
        report(f"Error: {error}")
        return EXIT_ERROR


def format_number(value: float) -> str:
    """A number in its shortest form that reads back as the same value; whole numbers have no point."""
    text = repr(float(value))
    if text.endswith(".0"):
        text = text[:-2]
    return text.replace("e", "E")


def format_matrix_csv(matrix: ArrayLike) -> str:
    """A square matrix as comma-separated lines with full precision."""
    values = np.asarray(matrix, dtype=np.float64)
    return "".join(",".join(format_number(value) for value in row) + "\n" for row in values)


def format_data_csv(values: ArrayLike, column_names: Sequence[str]) -> str:
    """Attribute data as comma-separated lines under a header row."""
    table = np.asarray(values, dtype=np.float64)
    lines = [",".join(column_names)]
    lines.extend(",".join(format_number(value) for value in row) for row in table)
    return "\n".join(lines) + "\n"


def write_output(text: str, output: str | Path | None, description: str) -> None:
    """Write the text to the file, or to standard output when no file is given.

    The file is UTF-8 without a byte-order mark and has Unix line ends; a message on standard
    error names it.
    """
    if output is None:
        sys.stdout.write(text)
        return
    Path(output).write_text(text, encoding="utf-8", newline="\n")
    report(f"Wrote {description} to {full_path(output)}")


def parse_number_list(text: str, convert: Callable[[str], float], expectation: str) -> list[float]:
    """The numbers of a comma-separated list, empty cells skipped; ``expectation`` completes the error message."""
    cells = [cell.strip() for cell in text.split(",") if cell.strip()]
    try:
        return [convert(cell) for cell in cells]
    except ValueError:
        raise ValueError(f"{expectation}; found '{text}'.") from None

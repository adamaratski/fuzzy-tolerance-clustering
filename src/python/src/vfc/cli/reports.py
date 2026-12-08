"""Text and JSON reports shared by the commands for interval-valued data and preference relations."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from .common import write_output

__all__ = [
    "check_choice",
    "check_report_format",
    "emit_report",
    "format_numbers",
    "object_label",
    "object_list",
    "to_json",
]


def check_report_format(output_format: str) -> str:
    """The name of a report format (table or json) in lower case; any other name is an error."""
    name = output_format.lower()
    if name not in ("table", "json"):
        raise ValueError(f"Unknown format: '{output_format}'. Valid names: table, json")
    return name


def check_choice(value: str, valid: Sequence[str], what: str) -> str:
    """The value in lower case and trimmed; when it is not one of the valid names, an error says which names are."""
    name = value.lower().strip()
    if name not in valid:
        raise ValueError(f"Unknown {what}: '{name}'. Valid names: {', '.join(valid)}")
    return name


def object_label(names: Sequence[str] | None, object_index: int) -> str:
    """The label of an object: its name when the file has names, otherwise ``x`` and its number from 1."""
    if names is None:
        return f"x{object_index + 1}"
    return f"{object_index + 1} ({names[object_index]})"


def object_list(names: Sequence[str] | None, objects: Iterable[int]) -> str:
    """The labels of objects, separated by commas."""
    return ", ".join(object_label(names, object_index) for object_index in objects)


def format_numbers(values: Iterable[float]) -> str:
    """Numbers with four decimals in parentheses."""
    return "(" + ", ".join(f"{value:.4f}" for value in values) + ")"


def to_json(document: Any) -> str:
    """Indented JSON text."""
    return json.dumps(document, indent=2)


def emit_report(output_format: str, table: str, document: Callable[[], Any], output: str | Path | None) -> None:
    """Write the table, or the JSON document that ``document`` builds, to the output file or to standard output."""
    text = to_json(document()) if output_format == "json" else table
    write_output(text, output, "the report")

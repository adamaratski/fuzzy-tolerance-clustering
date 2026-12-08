"""The command-line tool ``vfc``: clustering, tolerance matrices, attribute reduction, inference and the analyses of
interval-valued data and of preference relations.

>>> from vfc.cli import main
>>> main(["cluster", "--algorithm", "dpafc", "--input", "datasets/sneath_sokal.csv"])  # doctest: +SKIP
0

Exit codes: 0 on success, 1 when the command line cannot be parsed, 2 for invalid input or options (the message
is written to the standard error stream), 3 when the input is valid but no allotment exists.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from typing import NoReturn

from .. import __version__
from . import cluster, infer, interval, matrix, preference, reduce, size
from .common import EXIT_USAGE

__all__ = ["build_parser", "main"]


class _UsageError(Exception):
    """The command line could not be parsed."""

    def __init__(self, message: str, parser: argparse.ArgumentParser) -> None:
        super().__init__(message)
        self.parser = parser


class _Parser(argparse.ArgumentParser):
    """An argument parser that reports a usage error to its caller instead of exiting, and takes no abbreviations."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        kwargs.setdefault("allow_abbrev", False)
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]

    def error(self, message: str) -> NoReturn:
        raise _UsageError(message, self)


def build_parser() -> argparse.ArgumentParser:
    """The parser of the program with all its commands."""
    parser = _Parser(prog="vfc", description="vfc — heuristic possibilistic clustering toolkit", add_help=False)
    parser.add_argument("-h", "-?", "--help", action="help", help="Show help and usage information")
    parser.add_argument("--version", action="version", version=__version__, help="Show version information")
    commands = parser.add_subparsers(dest="command", metavar="command", required=True)
    for module in (cluster, matrix, reduce, infer, size, interval, preference):
        module.register(commands)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the tool with the given arguments (default: those of the process) and return the exit code."""
    if argv is None:
        _use_utf8_streams()
        argv = sys.argv[1:]
    parser = build_parser()
    try:
        arguments = parser.parse_args(list(argv))
    except _UsageError as error:
        print(error.parser.format_usage(), end="", file=sys.stderr)
        print(f"{error.parser.prog}: error: {error}", file=sys.stderr)
        return EXIT_USAGE
    except SystemExit as stop:  # --help and --version
        return stop.code if isinstance(stop.code, int) else 0
    return arguments.handler(arguments)


def _use_utf8_streams() -> None:
    """Write UTF-8 to the console whatever its code page is, so that Greek letters and arrows survive."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")

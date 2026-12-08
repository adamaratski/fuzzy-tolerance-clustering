"""The ``infer`` command: evaluate a fuzzy inference system for one vector of input values."""

from __future__ import annotations

import argparse
import math
import sys

from ..inference import load_json
from .common import EXIT_OK, guarded

__all__ = ["register"]


def register(subparsers: argparse._SubParsersAction) -> None:
    """Add the ``infer`` command to the parser of the program."""
    parser = subparsers.add_parser(
        "infer",
        help="Evaluate a Mamdani, Takagi–Sugeno or classifier system for one input vector",
        add_help=False,
    )
    parser.add_argument("-h", "-?", "--help", action="help", help="Show help and usage information")
    parser.add_argument(
        "--system", required=True, help="Fuzzy inference system in JSON (as written by `cluster --rules`)"
    )
    parser.add_argument("--input", required=True, help="Comma-separated crisp input values, one per input variable")
    parser.set_defaults(handler=run)


def run(arguments: argparse.Namespace) -> int:
    """Run the ``infer`` command."""
    return guarded(lambda: _execute(arguments))


def _execute(arguments: argparse.Namespace) -> int:
    system = load_json(arguments.system)
    values = []
    for cell in arguments.input.split(","):
        cell = cell.strip()
        if not cell:
            continue
        try:
            values.append(float(cell))
        except ValueError:
            raise ValueError(f"The input string '{cell}' was not in a correct format.") from None

    result = system.evaluate(values)
    lines = [f"System: {system.kind.capitalize()}, {len(system.inputs)} inputs, {len(system.rules)} rules"]
    for position, strength in enumerate(result.firing, start=1):
        lines.append(f"  rule {position:<3} firing strength {strength:.4f}")
    for index, value in enumerate(result.outputs):
        name = system.outputs[index].name if index < len(system.outputs) else f"y{index + 1}"
        lines.append(f"  output {name} = {_number(value)}")
    if len(result.class_scores) > 0:
        lines.append("  class scores: " + ", ".join(_number(score) for score in result.class_scores))
        if result.ambiguous:
            lines.append("  decision: ambiguous (two or more classes share the best score)")
        elif result.predicted_class < 0:
            lines.append("  decision: none (no rule fired)")
        else:
            lines.append(f"  decision: class {result.predicted_class + 1}")
    sys.stdout.write("\n".join(lines) + "\n")
    return EXIT_OK


def _number(value: float) -> str:
    """A value with four decimals; a dash where no fired rule mentions the output."""
    return "—" if math.isnan(value) else f"{value:.4f}"

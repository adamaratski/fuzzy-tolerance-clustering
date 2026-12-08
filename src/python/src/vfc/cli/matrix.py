"""The ``matrix`` command: build the fuzzy tolerance of a data set, or the transitive closure of a tolerance."""

from __future__ import annotations

import argparse

from ..closure import max_min_closure
from ..io import load_data, load_tolerance
from ..tolerance import alpha_levels, build_tolerance
from .common import EXIT_OK, format_matrix_csv, guarded, write_output

__all__ = ["register"]


def register(subparsers: argparse._SubParsersAction) -> None:
    """Add the ``matrix`` command with its sub-commands ``build`` and ``closure`` to the parser of the program."""
    parser = subparsers.add_parser("matrix", help="Tolerance matrix operations", add_help=False)
    parser.add_argument("-h", "-?", "--help", action="help", help="Show help and usage information")
    commands = parser.add_subparsers(dest="matrix_command", metavar="{build,closure}", required=True)

    build = commands.add_parser("build", help="Build the fuzzy tolerance matrix T of a data set", add_help=False)
    build.add_argument("-h", "-?", "--help", action="help", help="Show help and usage information")
    build.add_argument("--input", required=True, help="CSV file with attribute data")
    build.add_argument(
        "--distance",
        help="Distance: euclidean | squared-euclidean | manhattan | chebyshev | minkowski | cosine | hamming "
        "[default: euclidean]",
    )
    build.add_argument("--normalize", help="Normalization: minmax | max | none [default: minmax]")
    build.add_argument(
        "--minkowski-p",
        type=float,
        dest="minkowski_p",
        help="Minkowski order p (used when --distance minkowski) [default: 3]",
    )
    build.add_argument(
        "--accuracy", type=float, help="Accuracy threshold ε: round the matrix to multiples of ε (e.g. 0.00001)"
    )
    build.add_argument("--output", help="Output CSV file. Default: stdout")
    build.set_defaults(handler=run_build)

    closure = commands.add_parser(
        "closure", help="Compute the max-min transitive closure of a tolerance matrix", add_help=False
    )
    closure.add_argument("-h", "-?", "--help", action="help", help="Show help and usage information")
    closure.add_argument("--input", required=True, help="CSV file with an n × n tolerance matrix")
    closure.add_argument("--output", help="Output CSV file. Default: stdout")
    closure.set_defaults(handler=run_closure)


def run_build(arguments: argparse.Namespace) -> int:
    """Run ``matrix build``: the fuzzy tolerance of attribute data as comma-separated lines."""

    def body() -> int:
        dataset = load_data(arguments.input)
        tolerance = build_tolerance(
            dataset.values,
            distance=arguments.distance or "euclidean",
            normalization=arguments.normalize or "minmax",
            accuracy=arguments.accuracy,
            minkowski_p=arguments.minkowski_p if arguments.minkowski_p is not None else 3.0,
        )
        size = tolerance.shape[0]
        write_output(format_matrix_csv(tolerance), arguments.output, f"the {size} × {size} tolerance matrix")
        return EXIT_OK

    return guarded(body)


def run_closure(arguments: argparse.Namespace) -> int:
    """Run ``matrix closure``: the max-min transitive closure of a tolerance matrix."""

    def body() -> int:
        closure = max_min_closure(load_tolerance(arguments.input))
        levels = alpha_levels(closure).size
        write_output(format_matrix_csv(closure), arguments.output, f"the transitive closure ({levels} levels)")
        return EXIT_OK

    return guarded(body)

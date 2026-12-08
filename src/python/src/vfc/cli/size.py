"""The commands ``size`` and ``bounds``: the maximal number of objects in a cluster and the numbers of clusters."""

from __future__ import annotations

import argparse
import sys

from ..io import load_data, load_tolerance
from ..tolerance import build_tolerance, normalize
from ..validation import cluster_count_bounds, least_max_size, select_max_size
from .common import EXIT_OK, guarded

__all__ = ["register"]

DEFAULT_MAX_NODES = 500_000_000


def register(subparsers: argparse._SubParsersAction) -> None:
    """Add the commands ``size`` and ``bounds`` to the parser of the program."""
    size = subparsers.add_parser(
        "size",
        help="Choose the maximal number u of objects in a fuzzy cluster with D-AFC(u) and a validity measure",
        add_help=False,
    )
    size.add_argument("-h", "-?", "--help", action="help", help="Show help and usage information")
    size.add_argument(
        "--input",
        required=True,
        help="CSV file with attribute data, or with a fuzzy tolerance matrix when --matrix is given",
    )
    size.add_argument("--matrix", action="store_true", help="The input file is a fuzzy tolerance matrix")
    size.add_argument(
        "--distance",
        help="Distance: euclidean | squared-euclidean | manhattan | chebyshev | minkowski | cosine | hamming "
        "[default: euclidean]",
    )
    size.add_argument("--normalize", help="Normalization: minmax | max | none [default: minmax]")
    size.add_argument("--accuracy", type=float, help="Accuracy threshold ε of the tolerance matrix")
    size.add_argument(
        "--from",
        type=int,
        dest="first",
        help="First value of u (default: the size of the smallest cluster of the principal allotment)",
    )
    size.add_argument("--to", type=int, dest="last", help="Last value of u (default: first + 5, at most n − 1)")
    size.add_argument("--measure", help="Validity measure that decides u*: lmf | qmf | msc [default: lmf]")
    size.add_argument("--criterion", help="Quality criterion: f1 | f2 [default: f1]")
    size.add_argument(
        "--max-nodes",
        type=int,
        dest="max_nodes",
        help="Node budget of each combination search [default: 500000000]",
    )
    size.set_defaults(handler=run_size)

    bounds = subparsers.add_parser(
        "bounds", help="Bounds of the set of potential numbers of fuzzy clusters", add_help=False
    )
    bounds.add_argument("-h", "-?", "--help", action="help", help="Show help and usage information")
    bounds.add_argument("--objects", required=True, type=int, help="Number of objects n")
    bounds.add_argument("--clusters", required=True, type=int, help="Number c of fully separated clusters found")
    bounds.add_argument("--alpha", required=True, type=float, help="Threshold α at which they were found")
    bounds.add_argument("--shape", help="Fuzzy number: triangular | gaussian [default: triangular]")
    bounds.set_defaults(handler=run_bounds)


def run_size(arguments: argparse.Namespace) -> int:
    """Run ``size``: D-AFC(u) for a range of u with the validity measures of every result and the optimal u*."""
    return guarded(lambda: _size(arguments))


def _size(arguments: argparse.Namespace) -> int:
    criterion = arguments.criterion or "f1"
    if arguments.matrix:
        tolerance = load_tolerance(arguments.input)
        least = least_max_size(tolerance, criterion=criterion)
    else:
        dataset = load_data(arguments.input)
        normalization = arguments.normalize or "minmax"
        tolerance = build_tolerance(
            dataset.values,
            distance=arguments.distance or "euclidean",
            normalization=normalization,
            accuracy=arguments.accuracy,
        )
        least = least_max_size(tolerance, data=normalize(dataset.values, normalization), criterion=criterion)

    first = arguments.first if arguments.first is not None else least
    if first is None:
        raise ValueError("The data have no principal allotment, so --from must be given.")
    last = arguments.last if arguments.last is not None else min(first + 5, tolerance.shape[0] - 1)
    measure = arguments.measure or "lmf"
    max_nodes = arguments.max_nodes if arguments.max_nodes is not None else DEFAULT_MAX_NODES
    selection = select_max_size(tolerance, first, last, measure=measure, criterion=criterion, max_nodes=max_nodes)

    lines = []
    if least is not None:
        lines.append(f"Smallest cluster of the principal allotment: {least} objects (u_min)")
    lines.append(f"{'u':<5} {'alpha':<10} {'w':<4} {'c':<4} {'V_LMF':<10} {'V_QMF':<10} {'V_MSC':<10} sizes")
    lines.append("-" * 78)
    for step in selection.steps:
        if step.allotment is None or step.measures is None:
            lines.append(f"{step.max_size:<5} no allotment")
            continue
        allotment, measures = step.allotment, step.measures
        sizes = ",".join(str(size) for size in allotment.sizes)
        lines.append(
            f"{step.max_size:<5} {allotment.alpha:<10.6f} {allotment.intersection_count:<4} "
            f"{allotment.cluster_count:<4} {measures.linear_fuzziness:<10.6f} {measures.quadratic_fuzziness:<10.6f} "
            f"{measures.separation_compactness:<10.6f} [{sizes}]{'  (tied typical points)' if step.tied else ''}"
        )
    lines.append("")
    if selection.optimal_max_size is not None:
        lines.append(
            f"Optimal maximal number of objects: u* = {selection.optimal_max_size} "
            f"(the {measure} measure is the same at u = {selection.optimal_max_size + 1})"
        )
    else:
        lines.append(f"No plateau of the {measure} measure in u = {first}..{last}; widen the range with --to.")
    sys.stdout.write("\n".join(lines) + "\n")
    if selection.budget_exhausted:
        sys.stderr.write(
            "Warning: a combination search stopped at its node budget; rows of the table may be incomplete.\n"
        )
    return EXIT_OK


def run_bounds(arguments: argparse.Namespace) -> int:
    """Run ``bounds``: the potential numbers of clusters around the number found."""
    return guarded(lambda: _bounds(arguments))


def _bounds(arguments: argparse.Namespace) -> int:
    shape = (arguments.shape or "triangular").lower()
    bounds = cluster_count_bounds(arguments.objects, arguments.clusters, arguments.alpha, shape)
    lines = [f"Potential numbers of clusters: {bounds.least} … {bounds.largest}"]
    for index, possibility in enumerate(bounds.possibility):
        lines.append(f"  c = {bounds.least + index:<4} possibility {possibility:.4f}")
    sys.stdout.write("\n".join(lines) + "\n")
    return EXIT_OK

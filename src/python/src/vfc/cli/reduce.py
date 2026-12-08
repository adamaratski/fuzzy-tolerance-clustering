"""The ``reduce`` command: attribute selection, or the reduction of large data through representatives."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ..applications import burillo_bustince_tolerance, cluster_large_data, reduce_attributes
from ..io import load_data
from .algorithms import AlgorithmOptions, check_options_apply, is_intuitionistic, run_on_tolerance
from .common import EXIT_ERROR, EXIT_NO_RESULT, EXIT_OK, format_data_csv, full_path, guarded, report, write_output
from .rendering import FORMATS, render

__all__ = ["register"]

DEFAULT_MAX_NODES = 500_000_000

_DISTANCE_OPTIONS = (("distance", "--distance"), ("normalize", "--normalize"))

# arguments that only the reduction of large data uses, in the order of the message about them
_LARGE_DATA_ONLY = (
    ("clusters", "--clusters"),
    ("alpha", "--alpha"),
    ("opening", "--opening"),
    ("intersections", "--intersections"),
    ("accuracy", "--accuracy"),
    ("representatives", "--representatives"),
    ("partition", "--partition"),
    ("no_reduce", "--no-reduce"),
    ("kmeans_normalization", "--kmeans-normalization"),
    ("kmeans_restarts", "--kmeans-restarts"),
    ("kmeans_seed", "--kmeans-seed"),
    ("min_size", "--min-size"),
    ("max_size", "--max-size"),
    ("max_nodes", "--max-nodes"),
    ("top", "--top"),
    ("format", "--format"),
)


def register(subparsers: argparse._SubParsersAction) -> None:
    """Add the ``reduce`` command to the parser of the program."""
    parser = subparsers.add_parser(
        "reduce",
        help="Attribute selection by clustering the attributes, or reduction of large data (--algorithm)",
        add_help=False,
    )
    parser.add_argument("-h", "-?", "--help", action="help", help="Show help and usage information")
    parser.add_argument(
        "--method",
        help="Attribute selection: method dpafc | dpafc-tc | dpafc-taga [default: dpafc]",
    )
    parser.add_argument("--input", required=True, help="CSV file with attribute data (objects in rows)")
    parser.add_argument(
        "--distance",
        help="Distance between attributes: euclidean | squared-euclidean | manhattan | chebyshev | minkowski | "
        "cosine | hamming [default: euclidean]",
    )
    parser.add_argument("--normalize", help="Normalization: minmax | max | none [default: minmax]")
    parser.add_argument("--criterion", help="Quality criterion: f1 | f2 [default: f1]")
    parser.add_argument(
        "--taga",
        help="Aggregation operator (dpafc-taga only, or a TAGA key with --algorithm): auto | max | min | mean | "
        "median | umedian | dmedian (default: auto)",
    )
    parser.add_argument(
        "--output",
        help="Attribute selection: output CSV with the selected attributes (default: only the selection is "
        "printed). With --algorithm: the report file (default: stdout)",
    )
    parser.add_argument(
        "--algorithm",
        help="Reduction of large data: cluster the objects through interval-valued representatives with this "
        "algorithm key (as in vfc cluster); without it the command selects attributes",
    )
    parser.add_argument("--clusters", type=int, help="--algorithm: number of clusters c")
    parser.add_argument("--alpha", type=float, help="--algorithm: threshold α")
    parser.add_argument(
        "--opening",
        help="--algorithm: transitive opening of the TO keys, complete-linkage (default) | single-linkage-order",
    )
    parser.add_argument(
        "--intersections",
        type=int,
        help="--algorithm: largest number w of objects in intersection areas",
    )
    parser.add_argument(
        "--min-size",
        type=int,
        dest="min_size",
        help="--algorithm: least number of representatives in a cluster [default: 1]",
    )
    parser.add_argument(
        "--max-size",
        type=int,
        dest="max_size",
        help="--algorithm: largest number of representatives in a cluster (0 = no bound) [default: 0]",
    )
    parser.add_argument(
        "--max-nodes",
        type=int,
        dest="max_nodes",
        help="--algorithm: node budget of the combination search [default: 500000000]",
    )
    parser.add_argument("--top", type=int, help="--algorithm: largest number of allotments reported [default: 200]")
    parser.add_argument(
        "--accuracy", type=float, help="--algorithm: accuracy threshold ε of the tolerance of the representatives"
    )
    parser.add_argument(
        "--representatives",
        type=int,
        help="--algorithm: number of representatives (default: the integer part of the square root of the number "
        "of objects)",
    )
    parser.add_argument(
        "--partition",
        help="--algorithm: file with a class label for every object (one per line) instead of k-means",
    )
    parser.add_argument(
        "--no-reduce",
        action="store_true",
        dest="no_reduce",
        help="--algorithm: switch the reduction off; every object is its own class",
    )
    parser.add_argument(
        "--kmeans-restarts",
        type=int,
        dest="kmeans_restarts",
        help="--algorithm: number of k-means++ seedings [default: 10]",
    )
    parser.add_argument(
        "--kmeans-seed",
        type=int,
        dest="kmeans_seed",
        help="--algorithm: seed of the k-means++ seeding [default: 0]",
    )
    parser.add_argument(
        "--kmeans-normalization",
        dest="kmeans_normalization",
        help="--algorithm: normalisation of the data before k-means, none (default) | minmax | max",
    )
    parser.add_argument("--format", help="--algorithm: output format table | json | csv [default: table]")
    parser.set_defaults(handler=run)


def run(arguments: argparse.Namespace) -> int:
    """Run the ``reduce`` command; the exit code is 0, 2 for invalid input, 3 when nothing could be clustered."""
    if arguments.algorithm is not None:
        if arguments.method is not None:
            report("Error: --method selects attributes and cannot be combined with --algorithm.")
            return EXIT_ERROR
        return guarded(lambda: _reduce_large_data(arguments))

    stray = [name for dest, name in _LARGE_DATA_ONLY if _is_given(getattr(arguments, dest))]
    if stray:
        report(f"Error: {', '.join(stray)}: these options need --algorithm (reduction of large data).")
        return EXIT_ERROR
    return guarded(lambda: _select_attributes(arguments))


def _is_given(value: object) -> bool:
    return value is not None and value is not False


# --- attribute selection ------------------------------------------------------------------------------------------


def _select_attributes(arguments: argparse.Namespace) -> int:
    dataset = load_data(arguments.input)
    method = arguments.method or "dpafc"
    if arguments.taga is not None and "taga" not in method.lower():
        raise ValueError(f"--taga does not apply to the method '{method}'.")
    reduction = reduce_attributes(
        dataset.values,
        method,
        distance=arguments.distance or "euclidean",
        normalization=arguments.normalize or "minmax",
        criterion=arguments.criterion or "f1",
        operator=arguments.taga or "auto",
    )
    names = dataset.feature_names
    chosen = ", ".join(f"{names[index]} (column {index + 1})" for index in reduction.selected)
    sys.stdout.write(f"Selected {len(reduction.selected)} of {dataset.values.shape[1]} attributes: {chosen}\n")
    if arguments.output is not None:
        rows, columns = reduction.data.shape
        write_output(
            format_data_csv(reduction.data, [names[index] for index in reduction.selected]),
            arguments.output,
            f"the reduced data ({rows} × {columns})",
        )
    return EXIT_OK


# --- reduction of large data --------------------------------------------------------------------------------------


def _reduce_large_data(arguments: argparse.Namespace) -> int:
    """Cluster the objects through interval-valued representatives.

    The objects are partitioned into classes, every class becomes an interval vector, the interval vectors are
    clustered by the chosen algorithm, and every object takes the memberships of its class.
    """
    output_format = (arguments.format or "table").lower()
    if output_format not in FORMATS:
        raise ValueError(f"Unknown format: '{arguments.format}'. Valid names: {', '.join(FORMATS)}")
    rejected = [name for dest, name in _DISTANCE_OPTIONS if getattr(arguments, dest)]
    if rejected:
        raise ValueError(
            f"{', '.join(rejected)}: these options do not apply to the reduction of large data "
            "(the tolerance of the representatives is built from their bounds; use --kmeans-normalization for the "
            "partition)."
        )
    algorithm = arguments.algorithm
    if is_intuitionistic(algorithm):
        raise ValueError(
            f"{algorithm}: the intuitionistic algorithms need intuitionistic fuzzy data; "
            "the reduction produces interval-valued objects."
        )
    no_reduce = arguments.no_reduce
    representatives = arguments.representatives
    restarts = arguments.kmeans_restarts if arguments.kmeans_restarts is not None else 10
    if no_reduce and (representatives is not None or arguments.partition is not None):
        raise ValueError("--no-reduce cannot be combined with --representatives or --partition.")
    if representatives is not None and arguments.partition is not None:
        raise ValueError("--representatives cannot be combined with --partition (the partition fixes the classes).")
    if representatives is not None and representatives < 2:
        raise ValueError("--representatives must be at least 2.")
    if restarts < 1:
        raise ValueError("--kmeans-restarts must be at least 1.")
    options = AlgorithmOptions(
        criterion=arguments.criterion or "f1",
        accuracy=arguments.accuracy,
        clusters=arguments.clusters,
        alpha=arguments.alpha,
        taga=arguments.taga,
        intersections=arguments.intersections,
        min_size=arguments.min_size if arguments.min_size is not None else 1,
        max_size=arguments.max_size if arguments.max_size is not None else 0,
        max_nodes=arguments.max_nodes if arguments.max_nodes is not None else DEFAULT_MAX_NODES,
        top=arguments.top if arguments.top is not None else 200,
        opening=arguments.opening,
    )
    check_options_apply(algorithm, options)

    dataset = load_data(arguments.input)
    if dataset.class_names is not None:
        report(f"Labels detected: {len(dataset.class_names)} classes [{', '.join(dataset.class_names)}]")
    partition_normalization = (arguments.kmeans_normalization or "none").lower().strip()
    if partition_normalization not in ("none", "minmax", "max"):
        raise ValueError(f"Unknown normalisation: '{partition_normalization}'. Valid names: none, minmax, max")
    object_count = dataset.values.shape[0]
    partition = None if arguments.partition is None else _read_partition(arguments.partition, object_count)
    if representatives is not None and representatives > object_count:
        raise ValueError(f"--representatives {representatives} exceeds the number of objects ({object_count}).")

    accuracy = options.accuracy
    result = cluster_large_data(
        dataset.values,
        lambda tolerance: run_on_tolerance(algorithm, tolerance, options),
        reduce=not no_reduce,
        representatives=representatives,
        partition=partition,
        partition_normalization=partition_normalization,
        restarts=restarts,
        seed=arguments.kmeans_seed if arguments.kmeans_seed is not None else 0,
        representative_tolerance=None
        if accuracy is None
        else lambda lower, upper: burillo_bustince_tolerance(lower, upper, accuracy=accuracy),
    )

    stats = result.ranking.stats
    if stats.budget_exhausted:
        report(
            f"Warning: the combination search stopped after {stats.nodes_visited:,} nodes (the node budget). "
            "The allotments below are the best found so far; raise --max-nodes or restrict the search."
        )

    representative_count = result.representatives.count
    if no_reduce:
        description = f"Representatives: {representative_count} (no reduction: every object is its own class)"
    else:
        description = f"Representatives: {representative_count} interval-valued objects for {object_count} objects"
        if partition is not None:
            description += " (partition from file)"

    if len(result.ranking) == 0:
        report(description)
        report(
            "Fewer than two representatives: nothing to cluster."
            if representative_count < 2
            else "No allotment exists for the given parameters."
        )
        return EXIT_NO_RESULT

    rendered = render(output_format, algorithm, result.ranking, dataset, stats)
    if output_format == "table":
        rendered = description + "\n\n" + rendered
    elif output_format == "json":
        document = json.loads(rendered)
        document["reduction"] = {
            "representatives": representative_count,
            "objects": object_count,
            "reduced": not no_reduce,
        }
        rendered = json.dumps(document, indent=2)
    else:
        report(description)

    if arguments.output is not None:
        Path(arguments.output).write_text(rendered, encoding="utf-8", newline="\n")
        report(f"Wrote {len(result.ranking)} result(s) to {full_path(arguments.output)}")
    else:
        sys.stdout.write(rendered)
    return EXIT_OK


def _read_partition(path: str, object_count: int) -> NDArray[np.intp]:
    """One class label per object, one per line (the first cell of the line).

    A first line that is not a number is a header. Labels may be numbers or names; the classes are numbered in
    the order of their first object.
    """
    lines = [line for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    labels: list[str] = []
    for line_index, line in enumerate(lines):
        cell = re.split(r"[,;\t]", line)[0].strip().strip('"')
        if line_index == 0 and len(lines) == object_count + 1 and not _is_number(cell):
            continue
        labels.append(cell)
    if len(labels) != object_count:
        raise ValueError(f"{Path(path).name}: {len(labels)} labels for {object_count} objects.")
    class_of_label: dict[str, int] = {}
    return np.array([class_of_label.setdefault(label, len(class_of_label)) for label in labels], dtype=np.intp)


def _is_number(text: str) -> bool:
    try:
        float(text)
        return True
    except ValueError:
        return False

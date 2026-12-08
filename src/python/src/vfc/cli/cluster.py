"""The ``cluster`` command: run a fuzzy clustering algorithm on a data file and report the allotments."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .. import inference
from ..io import Dataset, load_data, load_tolerance
from ..results import Ranking
from ..tolerance import build_tolerance, normalize
from .algorithms import (
    AlgorithmOptions,
    check_options_apply,
    is_intuitionistic,
    is_reduction,
    normalize_key,
    parse_label,
    run_intuitionistic,
    run_on_attributes,
    run_on_tolerance,
)
from .common import EXIT_NO_RESULT, EXIT_OK, full_path, guarded, report
from .rendering import FORMATS, render
from .special_inputs import SpecialInputOptions, check_special_options
from .special_inputs import build_tolerance as build_special_tolerance

__all__ = ["register"]

# argument name of the parser -> option name; an option counts as given when it differs from its parse default
_OPTION_NAMES = {
    "algorithm": "--algorithm",
    "input": "--input",
    "matrix": "--matrix",
    "clusters": "--clusters",
    "alpha": "--alpha",
    "distance": "--distance",
    "normalize": "--normalize",
    "minkowski_p": "--minkowski-p",
    "accuracy": "--accuracy",
    "taga": "--taga",
    "criterion": "--criterion",
    "intersections": "--intersections",
    "min_size": "--min-size",
    "max_size": "--max-size",
    "max_nodes": "--max-nodes",
    "top": "--top",
    "rules": "--rules",
    "output": "--output",
    "format": "--format",
    "nonmembership": "--nonmembership",
    "scan_order": "--scan-order",
    "ifs_measure": "--ifs-measure",
    "opening": "--opening",
    "label": "--label",
    "ps_rule": "--ps-rule",
    "interval": "--interval",
    "fuzzy_numbers": "--fuzzy-numbers",
    "three_way": "--three-way",
    "asymmetric": "--asymmetric",
    "interval_measure": "--interval-measure",
    "lam": "--lambda",
    "interval_scaling": "--interval-scaling",
    "shape_left": "--shape-left",
    "shape_right": "--shape-right",
    "object_column": "--object-column",
    "situation_column": "--situation-column",
    "keep_self_similarity": "--keep-self-similarity",
    "symmetrize": "--symmetrize",
    "proximity": "--proximity",
}


def register(subparsers: argparse._SubParsersAction) -> None:
    """Add the ``cluster`` command to the parser of the program."""
    parser = subparsers.add_parser("cluster", help="Run a fuzzy clustering algorithm", add_help=False)
    parser.add_argument("-h", "-?", "--help", action="help", help="Show help and usage information")
    parser.add_argument(
        "--algorithm",
        required=True,
        help="Algorithm: dafc | dafc-u | dpafc | dafc-tc | dafc-tc-alpha | dpafc-tc | dafc-taga | dafc-taga-alpha | "
        "dpafc-taga | hafc-tc | hafc-taga | dpafc-dr | dpafc-tc-dr | dpafc-taga-dr | dafc-to | dafc-to-alpha | "
        "dpafc-to | dafc-ps | dpaifc | daifc | dpaifc-tc | daifc-ps (intuitionistic fuzzy data)",
    )
    parser.add_argument(
        "--input",
        required=True,
        help="CSV file with attribute data (objects in rows); with --matrix an n × n fuzzy tolerance matrix; with "
        "--interval interval-valued data; with --fuzzy-numbers fuzzy-number data; with --three-way long-format "
        "three-way data; with --asymmetric a square asymmetric proximity matrix",
    )
    parser.add_argument(
        "--matrix",
        action="store_true",
        help="The input file is a fuzzy tolerance matrix (values in [0, 1], symmetric), not attribute data",
    )
    parser.add_argument(
        "--clusters",
        type=int,
        help="Number of clusters c (dafc, daifc, dafc-ps, daifc-ps: required; dafc-tc: optional)",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        help="Threshold α in [0, 1] (dafc: search this level only; dafc-tc-alpha, dafc-taga-alpha, dafc-to-alpha: "
        "least admissible threshold)",
    )
    parser.add_argument(
        "--distance",
        help="Distance: euclidean | squared-euclidean | manhattan | chebyshev | minkowski | cosine | hamming "
        "[default: euclidean]",
    )
    parser.add_argument("--normalize", help="Normalization: minmax | max | none [default: minmax]")
    parser.add_argument(
        "--minkowski-p",
        type=float,
        dest="minkowski_p",
        help="Minkowski order p (used when --distance minkowski) [default: 3]",
    )
    parser.add_argument(
        "--accuracy",
        type=float,
        help="Accuracy threshold ε: round the tolerance matrix to multiples of ε before building levels (e.g. 0.00001)",
    )
    parser.add_argument(
        "--taga",
        help="Aggregation operator of the TAGA algorithms: auto | max | min | mean | median | umedian | dmedian "
        "(default: auto — the operator whose approximation is nearest to T)",
    )
    parser.add_argument("--criterion", help="Quality criterion: f1 | f2 [default: f1]")
    parser.add_argument(
        "--intersections",
        type=int,
        help="Largest number w of objects in intersection areas (dpafc: default 0; dafc, dafc-u: default is the "
        "automatic rule w = 0, 1, …)",
    )
    parser.add_argument(
        "--min-size", type=int, dest="min_size", help="Least number of objects in a cluster [default: 1]"
    )
    parser.add_argument(
        "--max-size",
        type=int,
        dest="max_size",
        help="Largest number of objects in a cluster (0 = no bound); the parameter u of dafc-u [default: 0]",
    )
    parser.add_argument(
        "--max-nodes",
        type=int,
        dest="max_nodes",
        help="Node budget of the combination search; a warning is printed when it is spent [default: 500000000]",
    )
    parser.add_argument("--top", type=int, help="Largest number of allotments reported, best first [default: 200]")
    parser.add_argument(
        "--rules",
        help="Write the fuzzy inference system generated from the best allotment (JSON, readable by `vfc infer`)",
    )
    parser.add_argument("--output", help="Output file. Default: stdout")
    parser.add_argument("--format", help="Output format: table | json | csv [default: table]")
    parser.add_argument(
        "--nonmembership",
        help="Intuitionistic algorithms: CSV file with the non-membership matrix; --input is then the membership "
        "matrix. Without it --input is intuitionistic attribute data (columns in pairs: membership, non-membership)",
    )
    parser.add_argument(
        "--scan-order",
        dest="scan_order",
        help="Intuitionistic algorithms: order of the scan over the threshold pairs, beta-inner (default) | "
        "beta-outer; order-free examines all pairs and returns the best allotment among the least number of "
        "clusters (dpaifc, dpaifc-tc)",
    )
    parser.add_argument(
        "--ifs-measure",
        dest="ifs_measure",
        help="Intuitionistic algorithms on attribute data: similarity measure, hamming (default) | euclidean",
    )
    parser.add_argument(
        "--opening",
        help="TO algorithms: how the transitive opening is computed, complete-linkage (default) | single-linkage-order",
    )
    parser.add_argument(
        "--label",
        action="append",
        help="Algorithms with partial supervision (dafc-ps, daifc-ps): a labelled object as object:y or, for "
        "intuitionistic data, object:y:f (objects numbered from 1); repeat the option for every labelled object; "
        "append @k to put several objects into class k",
    )
    parser.add_argument(
        "--ps-rule",
        dest="ps_rule",
        help="daifc-ps: when the intersection bound is raised, step10 (default, as printed) | full-scan",
    )
    parser.add_argument(
        "--interval",
        action="store_true",
        help="The input file is interval-valued data: columns name_lo, name_hi for every attribute",
    )
    parser.add_argument(
        "--fuzzy-numbers",
        action="store_true",
        dest="fuzzy_numbers",
        help="The input file is fuzzy-number data: columns name_m, name_a, name_b (triangular), name_ml, name_mr, "
        "name_a, name_b (trapezoidal) or name_m, name_sigma (Gaussian)",
    )
    parser.add_argument(
        "--three-way",
        action="store_true",
        dest="three_way",
        help="The input file is long-format three-way data: one row per object and situation",
    )
    parser.add_argument(
        "--asymmetric",
        action="store_true",
        help="The input file is a square asymmetric proximity matrix (non-negative entries)",
    )
    parser.add_argument(
        "--interval-measure",
        dest="interval_measure",
        help="--interval: sqeuclid (default) | euclid | bb | hausdorff | juyuan | sqeuclid-matching | euclid-matching",
    )
    parser.add_argument(
        "--lambda",
        type=float,
        dest="lam",
        help="--interval with juyuan: exponent λ ≥ 1 (default 2)",
    )
    parser.add_argument(
        "--interval-scaling",
        dest="interval_scaling",
        help="--interval: scaling of the bounds, minmax (default) | max | none",
    )
    parser.add_argument(
        "--shape-left",
        type=float,
        dest="shape_left",
        help="--fuzzy-numbers: shape integral l of the left shape function (default 0.5, linear)",
    )
    parser.add_argument(
        "--shape-right",
        type=float,
        dest="shape_right",
        help="--fuzzy-numbers: shape integral r of the right shape function (default 0.5, linear)",
    )
    parser.add_argument(
        "--object-column",
        dest="object_column",
        help="--three-way: name of the column with the object identifier (default: the first column)",
    )
    parser.add_argument(
        "--situation-column",
        dest="situation_column",
        help="--three-way: name of the column with the situation (default: the second column)",
    )
    parser.add_argument(
        "--keep-self-similarity",
        action="store_true",
        dest="keep_self_similarity",
        help="--three-way: keep 1 − d(x_i, x_i) on the diagonal of the tolerance instead of 1",
    )
    parser.add_argument("--symmetrize", help="--asymmetric: quasi-equivalence (default) | likeness")
    parser.add_argument("--proximity", help="--asymmetric: auto (default) | dissimilarity | similarity")
    parser.set_defaults(handler=run)


def run(arguments: argparse.Namespace) -> int:
    """Run the ``cluster`` command; the exit code is 0 for an allotment, 2 for invalid input, 3 for none."""
    return guarded(lambda: _execute(arguments))


def _execute(arguments: argparse.Namespace) -> int:
    output_format = (arguments.format or "table").lower()
    if output_format not in FORMATS:
        raise ValueError(f"Unknown format: '{arguments.format}'. Valid names: {', '.join(FORMATS)}")
    given = frozenset(
        name
        for dest, name in _OPTION_NAMES.items()
        if getattr(arguments, dest) is not None and getattr(arguments, dest) is not False
    )
    matrix_build_options = [
        name for name in ("--distance", "--normalize", "--minkowski-p", "--accuracy") if name in given
    ]
    special = SpecialInputOptions(
        interval=arguments.interval,
        fuzzy_numbers=arguments.fuzzy_numbers,
        three_way=arguments.three_way,
        asymmetric=arguments.asymmetric,
        interval_measure=arguments.interval_measure,
        lam=arguments.lam,
        interval_scaling=arguments.interval_scaling,
        shape_left=arguments.shape_left,
        shape_right=arguments.shape_right,
        object_column=arguments.object_column,
        situation_column=arguments.situation_column,
        keep_self_similarity=arguments.keep_self_similarity,
        symmetrize=arguments.symmetrize,
        proximity=arguments.proximity,
        given_options=given,
    )
    algorithm = arguments.algorithm
    top = arguments.top if arguments.top is not None else 200
    check_special_options(
        algorithm,
        arguments.accuracy,
        special,
        matrix=arguments.matrix,
        has_nonmembership=arguments.nonmembership is not None,
        has_rules=arguments.rules is not None,
    )
    if arguments.matrix and matrix_build_options:
        raise ValueError(
            f"{', '.join(matrix_build_options)}: such options say how a tolerance matrix is built from "
            "attribute data and cannot be combined with --matrix."
        )
    if arguments.matrix and arguments.rules is not None:
        raise ValueError("--rules needs attribute data: fuzzy rules are built on the attributes, not on a relation.")
    if top < 1:
        raise ValueError("--top must be at least 1.")

    intuitionistic = is_intuitionistic(algorithm)
    if intuitionistic:
        if arguments.matrix:
            raise ValueError(
                "An intuitionistic fuzzy tolerance is given as two matrices: --input <membership> "
                "--nonmembership <non-membership> (without --matrix)."
            )
        if matrix_build_options:
            raise ValueError(
                f"{', '.join(matrix_build_options)}: such options do not apply to intuitionistic fuzzy data; "
                "the tolerance of intuitionistic attribute data is built with --ifs-measure."
            )
        if arguments.rules is not None:
            raise ValueError("--rules is not available for the intuitionistic algorithms.")
        if arguments.nonmembership is not None and arguments.ifs_measure is not None:
            raise ValueError(
                "--ifs-measure builds a tolerance from attribute data and cannot be combined with --nonmembership."
            )
    elif arguments.nonmembership is not None:
        raise ValueError("--nonmembership applies to the intuitionistic algorithms only (dpaifc, daifc, dpaifc-tc).")

    options = _options(arguments)
    check_options_apply(algorithm, options)

    dataset: Dataset | None = None
    if intuitionistic:
        ranking = run_intuitionistic(algorithm, arguments.input, arguments.nonmembership, options)
    elif special.any:
        ranking = run_on_tolerance(algorithm, build_special_tolerance(arguments.input, options, special), options)
    elif arguments.matrix:
        ranking = run_on_tolerance(algorithm, load_tolerance(arguments.input), options)
    else:
        dataset = load_data(arguments.input)
        if dataset.class_names is not None:
            report(f"Labels detected: {len(dataset.class_names)} classes [{', '.join(dataset.class_names)}]")
        ranking = _run_on_dataset(algorithm, dataset, options)

    stats = ranking.stats
    if stats.budget_exhausted:
        report(
            f"Warning: the combination search stopped after {stats.nodes_visited:,} nodes (the node budget). "
            "The allotments below are the best found so far, not necessarily the best that exist; "
            "raise --max-nodes or restrict the search (--alpha, --accuracy, --min-size)."
        )
    if len(ranking) == 0:
        report(
            "No allotment was found before the node budget was spent."
            if stats.budget_exhausted
            else "No allotment exists for the given parameters."
        )
        return EXIT_NO_RESULT

    rendered = render(output_format, algorithm, ranking, dataset, stats)
    if arguments.output is not None:
        Path(arguments.output).write_text(rendered, encoding="utf-8", newline="\n")
        report(f"Wrote {len(ranking)} result(s) to {full_path(arguments.output)}")
    else:
        sys.stdout.write(rendered)

    if arguments.rules is not None and dataset is not None:
        # one rule per cluster of the best allotment
        system = inference.extract_rules(ranking[0], dataset.values)
        inference.save_json(system, arguments.rules)
        report(f"Wrote the inference system ({len(system.rules)} rules) to {full_path(arguments.rules)}")
    return EXIT_OK


def _run_on_dataset(algorithm: str, dataset: Dataset, options: AlgorithmOptions) -> Ranking:
    key = normalize_key(algorithm)
    if is_reduction(key):
        return run_on_attributes(key, dataset.values, options)
    tolerance = build_tolerance(
        dataset.values,
        distance=options.distance,
        normalization=options.normalization,
        accuracy=options.accuracy,
        minkowski_p=options.minkowski_p,
    )
    return run_on_tolerance(key, tolerance, options, normalize(dataset.values, options.normalization))


def _options(arguments: argparse.Namespace) -> AlgorithmOptions:
    return AlgorithmOptions(
        distance=arguments.distance or "euclidean",
        normalization=arguments.normalize or "minmax",
        minkowski_p=arguments.minkowski_p if arguments.minkowski_p is not None else 3.0,
        accuracy=arguments.accuracy,
        clusters=arguments.clusters,
        alpha=arguments.alpha,
        taga=arguments.taga,
        criterion=arguments.criterion or "f1",
        intersections=arguments.intersections,
        min_size=arguments.min_size if arguments.min_size is not None else 1,
        max_size=arguments.max_size if arguments.max_size is not None else 0,
        max_nodes=arguments.max_nodes,
        top=arguments.top if arguments.top is not None else 200,
        scan_order=arguments.scan_order,
        intuitionistic_measure=arguments.ifs_measure,
        opening=arguments.opening,
        labels=tuple(parse_label(text) for text in arguments.label or ()),
        supervision_rule=arguments.ps_rule,
    )

"""The commands for interval-valued data: ``interval-stability``, ``interval-structure`` and ``project-paths``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..uncertain import (
    BoundClustering,
    IntervalData,
    StableStructure,
    interval_stability,
    load_interval_data,
    plausible_cluster_counts,
    select_from_structure,
    stable_structure,
)
from .common import EXIT_NO_RESULT, EXIT_OK, guarded, parse_number_list, report
from .reports import check_choice, check_report_format, emit_report, format_numbers, object_label, object_list

__all__ = ["register"]

_SCALINGS = ("minmax", "max", "none")
_BOUND_NORMALIZATIONS = ("separate", "joint")
_LEAPS = ("ratio", "difference")
_S_NORMS = ("max", "maximum", "probsum", "probabilistic-sum", "boundedsum", "bounded-sum")
_VALIDITY_MEASURES = ("qmf", "lmf", "msc")
_VALIDITY_DIRECTIONS = ("max", "min")
_SELECTION_RULES = ("density", "lmf", "linear", "qmf", "quadratic")


@dataclass(frozen=True)
class StructureOptions:
    """The options of the stable-structure technique, as the commands give them to the library."""

    measure: str
    lam: float
    scaling: str
    norm: str
    bound_normalization: str
    leap: str
    validity: str
    validity_direction: str
    cluster_counts: tuple[int, ...] | None


def register(subparsers: argparse._SubParsersAction) -> None:
    """Add the three commands for interval-valued data to the parser of the program."""
    stability = subparsers.add_parser(
        "interval-stability",
        help="Type of the clustering structure of interval-valued data and the plausible numbers of clusters",
        add_help=False,
    )
    _add_input(stability)
    _add_bound_options(stability)
    _add_output(stability)
    stability.set_defaults(handler=run_stability)

    structure = subparsers.add_parser(
        "interval-structure",
        help="Stable clustering structure of interval-valued data (stable-structure technique)",
        add_help=False,
    )
    _add_structure_options(structure)
    _add_output(structure)
    structure.set_defaults(handler=run_structure)

    paths = subparsers.add_parser(
        "project-paths",
        help="Select the paths of a project network with interval-valued durations",
        add_help=False,
    )
    _add_structure_options(paths)
    paths.add_argument(
        "--select", help="Rule that selects the clusters: density (default) | lmf | qmf [default: density]"
    )
    _add_output(paths)
    paths.set_defaults(handler=run_paths)


def _add_input(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("-h", "-?", "--help", action="help", help="Show help and usage information")
    parser.add_argument(
        "--input",
        required=True,
        help="CSV file with interval-valued data (columns name_lo, name_hi)",
    )


def _add_bound_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--bound-normalization",
        dest="bound_normalization",
        help="Normalisation of the matrices of lower and upper bounds: separate (default) | joint [default: separate]",
    )
    parser.add_argument(
        "--interval-scaling",
        dest="interval_scaling",
        help="Scaling of the bounds: minmax | max | none [default: minmax]",
    )
    parser.add_argument(
        "--leap",
        help="Form of the leap heuristic of D-AFC-TC: ratio (default) | difference [default: ratio]",
    )
    parser.add_argument(
        "--snorm",
        help="S-norm that combines the fuzzy numbers of clusters: max | probsum | boundedsum [default: max]",
    )


def _add_output(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output", help="Output file. Default: stdout")
    parser.add_argument("--format", help="Output format: table | json [default: table]")


def _add_structure_options(parser: argparse.ArgumentParser) -> None:
    _add_input(parser)
    parser.add_argument(
        "--interval-measure",
        dest="interval_measure",
        help="Interval measure: sqeuclid (default) | euclid | bb | hausdorff | juyuan | sqeuclid-matching | "
        "euclid-matching",
    )
    parser.add_argument(
        "--lambda",
        type=float,
        dest="lam",
        help="Exponent λ ≥ 1 of the Ju–Yuan measure [default: 2]",
    )
    parser.add_argument(
        "--interval-scaling",
        dest="interval_scaling",
        help="Scaling of the bounds: minmax | max | none [default: minmax]",
    )
    parser.add_argument(
        "--snorm",
        help="S-norm that combines the fuzzy numbers of clusters: max | probsum | boundedsum [default: max]",
    )
    parser.add_argument(
        "--bound-normalization",
        dest="bound_normalization",
        help="Normalisation of the matrices of lower and upper bounds: separate (default) | joint [default: separate]",
    )
    parser.add_argument(
        "--leap",
        help="Form of the leap heuristic of D-AFC-TC: ratio (default) | difference [default: ratio]",
    )
    parser.add_argument(
        "--validity",
        help="Validity measure that selects the number of clusters: qmf (default) | lmf | msc [default: qmf]",
    )
    parser.add_argument(
        "--validity-direction",
        dest="validity_direction",
        help="Select the largest (max, default) or the smallest (min) value of the validity measure [default: max]",
    )
    parser.add_argument(
        "--clusters",
        help="Numbers of clusters to try, for example 2,3,4 (default: the plausible numbers of the stability analysis)",
    )


# --- interval-stability -------------------------------------------------------------------------------------------


def run_stability(arguments: argparse.Namespace) -> int:
    """Run ``interval-stability``: the type of the clustering structure and the plausible numbers of clusters."""
    return guarded(lambda: _stability(arguments))


def _stability(arguments: argparse.Namespace) -> int:
    output_format = check_report_format(arguments.format or "table")
    bound_normalization = check_choice(
        arguments.bound_normalization or "separate", _BOUND_NORMALIZATIONS, "bound normalisation"
    )
    scaling = check_choice(arguments.interval_scaling or "minmax", _SCALINGS, "scaling")
    leap = check_choice(arguments.leap or "ratio", _LEAPS, "leap form")
    snorm_name = arguments.snorm or "max"
    snorm = check_choice(snorm_name, _S_NORMS, "S-norm")

    data = load_interval_data(arguments.input)
    stability = interval_stability(data, bound_normalization=bound_normalization, scaling=scaling, leap=leap)
    plausible = plausible_cluster_counts(stability, data.object_count, norm=snorm)

    names = data.object_names
    lines = [
        f"Objects: {data.object_count}, attributes: {data.attribute_count} (objects are numbered from 1)",
        f"Structure: {stability.structure}",
    ]
    _append_bound(lines, "Lower bounds", stability.lower, names)
    _append_bound(lines, "Upper bounds", stability.upper, names)
    lines.append("")
    lines.append(f"Possibility of the number of clusters ({snorm_name} S-norm):")
    for cluster_count, possibility in plausible.possibility.items():
        lines.append(f"  c = {cluster_count:<4} {possibility:.4f}")
    lines.append(f"Cut level: {plausible.level:.6f}")
    lines.append(f"Plausible numbers of clusters: {{{', '.join(str(count) for count in plausible.counts)}}}")

    def document() -> dict[str, Any]:
        return {
            "objects": data.object_count,
            "attributes": data.attribute_count,
            "structure": stability.structure,
            "lower": _bound_document(stability.lower, names),
            "upper": _bound_document(stability.upper, names),
            "possibility": [
                {"clusterCount": cluster_count, "possibility": possibility}
                for cluster_count, possibility in plausible.possibility.items()
            ],
            "level": plausible.level,
            "plausibleCounts": list(plausible.counts),
        }

    emit_report(output_format, "\n".join(lines) + "\n", document, arguments.output)
    return EXIT_OK


def _append_bound(lines: list[str], title: str, bound: BoundClustering, names: Sequence[str] | None) -> None:
    lines.append(f"{title}: threshold {bound.alpha:.6f}, {bound.cluster_count} clusters")
    for cluster, members in enumerate(bound.allotment.clusters):
        prototype = format_numbers(bound.prototypes[cluster])
        lines.append(f"  class {cluster + 1}: {object_list(names, members)}; prototype {prototype}")


def _bound_document(bound: BoundClustering, names: Sequence[str] | None) -> dict[str, Any]:
    return {
        "threshold": bound.alpha,
        "clusterCount": bound.cluster_count,
        "classes": [
            {
                "members": [member + 1 for member in members],
                "names": None if names is None else [names[member] for member in members],
                "prototype": list(bound.prototypes[cluster]),
            }
            for cluster, members in enumerate(bound.allotment.clusters)
        ],
    }


# --- interval-structure and project-paths -------------------------------------------------------------------------


def _structure_options(arguments: argparse.Namespace) -> StructureOptions:
    direction = arguments.validity_direction or "max"
    if direction.lower() not in _VALIDITY_DIRECTIONS:
        raise ValueError(f"Unknown validity direction: '{direction.lower()}'. Valid names: max, min")
    validity = (arguments.validity or "qmf").lower()
    if validity not in _VALIDITY_MEASURES:
        raise ValueError(f"Unknown validity measure: '{validity}'. Valid names: qmf, lmf, msc")
    scaling = check_choice(arguments.interval_scaling or "minmax", _SCALINGS, "scaling")
    norm = check_choice(arguments.snorm or "max", _S_NORMS, "S-norm")
    bound_normalization = check_choice(
        arguments.bound_normalization or "separate", _BOUND_NORMALIZATIONS, "bound normalisation"
    )
    leap = check_choice(arguments.leap or "ratio", _LEAPS, "leap form")
    counts = None
    if arguments.clusters is not None:
        expectation = "--clusters expects whole numbers separated by commas, for example 2,3,4"
        counts = tuple(int(count) for count in parse_number_list(arguments.clusters, int, expectation))
    return StructureOptions(
        measure=arguments.interval_measure or "sqeuclid",
        lam=arguments.lam if arguments.lam is not None else 2.0,
        scaling=scaling,
        norm=norm,
        bound_normalization=bound_normalization,
        leap=leap,
        validity=validity,
        validity_direction=direction.lower(),
        cluster_counts=counts,
    )


def _run_structure(data: IntervalData, options: StructureOptions) -> StableStructure:
    return stable_structure(
        data,
        measure=options.measure,
        lam=options.lam,
        scaling=options.scaling,
        norm=options.norm,
        bound_normalization=options.bound_normalization,
        leap=options.leap,
        validity=options.validity,
        validity_direction=options.validity_direction,
        cluster_counts=options.cluster_counts,
    )


def _append_structure(lines: list[str], structure: StableStructure, names: Sequence[str] | None, validity: str) -> None:
    """The candidates, one row each, then the selected allotment."""
    if structure.stability is not None and structure.plausible is not None:
        stability = structure.stability
        lines.append(
            f"Structure of the matrices of bounds: {stability.structure}"
            f" (lower: c = {stability.lower.cluster_count} at {stability.lower.alpha:.6f}; "
            f"upper: c = {stability.upper.cluster_count} at {stability.upper.alpha:.6f})"
        )
        lines.append(
            f"Plausible numbers of clusters: {{{', '.join(str(count) for count in structure.plausible.counts)}}}"
        )
    else:
        lines.append("Numbers of clusters given with --clusters.")
    lines.append("")
    lines.append(f"{'c':<4} {'alpha':<10} {'criterion':<10} {'V_' + validity.upper():<10} {'unique':<7} admissible")
    lines.append("-" * 56)
    for candidate in structure.candidates:
        allotment = candidate.allotment
        if allotment is None or candidate.validity is None:
            lines.append(f"{candidate.cluster_count:<4} no allotment")
            continue
        unique = "yes" if candidate.is_unique else "no"
        admissible = "yes" if candidate.is_admissible else "no"
        lines.append(
            f"{candidate.cluster_count:<4} {allotment.alpha:<10.6f} {allotment.score:<10.4f} "
            f"{candidate.validity:<10.4f} {unique:<7} {admissible}"
        )
    lines.append("")
    selected = structure.selected
    if selected is None:
        lines.append("No admissible number of clusters: the maximiser of the criterion is not unique for any of them.")
        return
    lines.append(
        f"Selected allotment: c = {selected.cluster_count}, alpha = {selected.alpha:.6f}, "
        f"{selected.criterion} = {selected.score:.4f}"
    )
    for cluster in range(selected.cluster_count):
        lines.append(
            f"  Cluster {cluster + 1} (typical point {object_label(names, selected.centers[cluster])}): "
            f"{object_list(names, selected.clusters[cluster])}"
        )


def _structure_document(structure: StableStructure, names: Sequence[str] | None) -> dict[str, Any]:
    selected = structure.selected
    return {
        "structure": None if structure.stability is None else structure.stability.structure,
        "plausibleCounts": None if structure.plausible is None else list(structure.plausible.counts),
        "candidates": [
            {
                "clusterCount": candidate.cluster_count,
                "threshold": None if candidate.allotment is None else candidate.allotment.alpha,
                "criterion": None if candidate.allotment is None else candidate.allotment.score,
                "validity": candidate.validity,
                "unique": candidate.is_unique,
                "admissible": candidate.is_admissible,
            }
            for candidate in structure.candidates
        ],
        "selected": None
        if selected is None
        else {
            "clusterCount": selected.cluster_count,
            "threshold": selected.alpha,
            "criterion": selected.score,
            "clusters": [
                {
                    "typicalPoint": selected.centers[cluster] + 1,
                    "members": [member + 1 for member in members],
                    "names": None if names is None else [names[member] for member in members],
                }
                for cluster, members in enumerate(selected.clusters)
            ],
        },
    }


def run_structure(arguments: argparse.Namespace) -> int:
    """Run ``interval-structure``: the stable-structure technique for interval-valued data."""
    return guarded(lambda: _structure(arguments))


def _structure(arguments: argparse.Namespace) -> int:
    output_format = check_report_format(arguments.format or "table")
    options = _structure_options(arguments)
    data = load_interval_data(arguments.input)
    structure = _run_structure(data, options)

    lines = [f"Objects: {data.object_count}, attributes: {data.attribute_count} (objects are numbered from 1)"]
    _append_structure(lines, structure, data.object_names, options.validity)
    emit_report(
        output_format,
        "\n".join(lines) + "\n",
        lambda: _structure_document(structure, data.object_names),
        arguments.output,
    )
    return EXIT_NO_RESULT if structure.selected is None else EXIT_OK


def run_paths(arguments: argparse.Namespace) -> int:
    """Run ``project-paths``: a minimal subset of the paths of a project network with interval-valued durations."""
    return guarded(lambda: _paths(arguments))


def _paths(arguments: argparse.Namespace) -> int:
    output_format = check_report_format(arguments.format or "table")
    options = _structure_options(arguments)
    rule_name = arguments.select or "density"
    if rule_name.lower().strip() not in _SELECTION_RULES:
        raise ValueError(f"Unknown selection rule: '{rule_name}'. Valid names: density, lmf, qmf")
    data = load_interval_data(arguments.input)
    structure = _run_structure(data, options)
    if structure.selected is None:
        report("No admissible allotment of the paths was found.")
        return EXIT_NO_RESULT
    selection = select_from_structure(structure, rule_name)
    allotment = selection.allotment
    names = data.object_names

    lines = [f"Paths: {data.object_count}, activities: {data.attribute_count} (paths are numbered from 1)"]
    _append_structure(lines, structure, names, options.validity)
    lines.append("")
    lines.append(f"{'Cluster':<8} {'I_L':<10} {'I_Q':<10} {'D':<10} Paths")
    for cluster, indices in enumerate(selection.indices):
        lines.append(
            f"{cluster + 1:<8} {indices.linear_fuzziness:<10.4f} {indices.quadratic_fuzziness:<10.4f} "
            f"{indices.density:<10.4f} {object_list(names, allotment.clusters[cluster])}"
        )
    lines.append("")
    selected_clusters = ", ".join(str(cluster + 1) for cluster in selection.selected_clusters)
    lines.append(f"Rule: {rule_name}. Selected clusters: {selected_clusters}")
    lines.append(f"Selected paths: {object_list(names, selection.selected_paths)}")

    def document() -> dict[str, Any]:
        return {
            "structure": _structure_document(structure, names),
            "rule": rule_name,
            "indices": [
                {
                    "cluster": cluster + 1,
                    "linearFuzziness": indices.linear_fuzziness,
                    "quadraticFuzziness": indices.quadratic_fuzziness,
                    "density": indices.density,
                }
                for cluster, indices in enumerate(selection.indices)
            ],
            "selectedClusters": [cluster + 1 for cluster in selection.selected_clusters],
            "selectedPaths": [path + 1 for path in selection.selected_paths],
        }

    emit_report(output_format, "\n".join(lines) + "\n", document, arguments.output)
    return EXIT_OK

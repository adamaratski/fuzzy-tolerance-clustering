"""The ``preference`` command: the most representative fuzzy preference relations of a group of experts."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from ..applications import (
    aggregated_non_dominated_set,
    analyze_preferences,
    load_preference_relations,
    rank_alternatives,
)
from .common import EXIT_OK, guarded, parse_number_list
from .reports import check_report_format, emit_report

__all__ = ["register"]

DEFAULT_TIE_TOLERANCE = 1e-12


def register(subparsers: argparse._SubParsersAction) -> None:
    """Add the ``preference`` command to the parser of the program."""
    parser = subparsers.add_parser(
        "preference",
        help="Select the most representative fuzzy preference relations and the best alternatives",
        add_help=False,
    )
    parser.add_argument("-h", "-?", "--help", action="help", help="Show help and usage information")
    parser.add_argument(
        "--input",
        required=True,
        help="CSV file with the preference relations: header expert,alternative,a_1,…,a_n; n rows per expert",
    )
    parser.add_argument(
        "--weights",
        help="Weights of the relations, one per relation of the file in its order, for the aggregation when several "
        "relations are selected (default: equal; renormalised over the selected relations)",
    )
    parser.add_argument(
        "--tie-tolerance",
        type=float,
        dest="tie_tolerance",
        help="Values that differ by no more than this are equal [default: 1E-12]",
    )
    parser.add_argument("--output", help="Output file. Default: stdout")
    parser.add_argument("--format", help="Output format: table | json [default: table]")
    parser.set_defaults(handler=run)


def run(arguments: argparse.Namespace) -> int:
    """Run the ``preference`` command."""
    return guarded(lambda: _execute(arguments))


def _execute(arguments: argparse.Namespace) -> int:
    output_format = check_report_format(arguments.format or "table")
    tolerance = arguments.tie_tolerance if arguments.tie_tolerance is not None else DEFAULT_TIE_TOLERANCE
    if not tolerance >= 0.0:
        raise ValueError("--tie-tolerance must not be negative.")

    relations = load_preference_relations(arguments.input)
    result = analyze_preferences(relations, tie_tolerance=tolerance)

    non_dominated = result.non_dominated
    ranking = result.ranking
    best = result.best_alternatives
    acceptance = result.acceptance_degree
    if arguments.weights is not None:
        all_weights = _parse_weights(arguments.weights, relations.expert_count)
        selected_weights = [all_weights[expert] for expert in result.selected_relations]
        total = sum(selected_weights)
        if not total > 0.0:
            raise ValueError("The weights of the selected relations sum to zero.")
        non_dominated = aggregated_non_dominated_set(
            [relations.relation(expert) for expert in result.selected_relations],
            [weight / total for weight in selected_weights],
        )
        ranking = rank_alternatives(non_dominated, tolerance)
        acceptance = float(non_dominated.max())
        best = tuple(
            alternative
            for alternative in range(len(non_dominated))
            if non_dominated[alternative] >= acceptance - tolerance
        )

    experts = list(relations.expert_names or ())
    alternatives = list(relations.alternative_names or ())
    lines = [f"Relations: {relations.expert_count}, alternatives: {relations.alternative_count}", ""]
    lines.append("Kuzmin distances:")
    _append_matrix(lines, result.distances, experts, 3)
    lines.append("Tolerance of the relations:")
    _append_matrix(lines, result.tolerance, experts, 4)

    allotment = result.allotment
    if allotment is not None and allotment.cluster_count > 0:
        lines.append(
            f"Allotment of the relations: c = {allotment.cluster_count}, alpha = {allotment.alpha:.4f}, "
            f"{allotment.criterion} = {allotment.score:.4f}"
        )
        for cluster, members in enumerate(allotment.clusters):
            names = ", ".join(experts[member] for member in members)
            typical = experts[allotment.centers[cluster]]
            lines.append(f"  Cluster {cluster + 1}: {{{names}}}, typical relation {typical}")
        if result.allotment_tie is not None:
            lines.append(f"Note: {result.allotment_tie}")
    else:
        lines.append("No allotment of the relations; every relation is a candidate.")
    lines.append("")
    lines.append("Index of fuzziness of every relation:")
    for expert, name in enumerate(experts):
        typical = "  (typical)" if expert in result.typical_relations else ""
        lines.append(f"  {name:<10} {result.fuzziness_indices[expert]:.4f}{typical}")
    lines.append(f"Selected relation(s): {', '.join(experts[expert] for expert in result.selected_relations)}")
    lines.append("")
    lines.append("Non-dominated set:")
    for alternative, name in enumerate(alternatives):
        lines.append(f"  {name:<10} {non_dominated[alternative]:.4f}")
    lines.append(f"Ranking: {' > '.join(alternatives[alternative] for alternative in ranking)}")
    lines.append(
        f"Best alternative(s): {', '.join(alternatives[alternative] for alternative in best)} "
        f"with degree {acceptance:.4f}"
    )

    def document() -> dict[str, Any]:
        return {
            "experts": experts,
            "alternatives": alternatives,
            "distances": np.asarray(result.distances).tolist(),
            "tolerance": np.asarray(result.tolerance).tolist(),
            "allotment": None
            if allotment is None or allotment.cluster_count == 0
            else {
                "clusterCount": allotment.cluster_count,
                "alpha": allotment.alpha,
                "clusters": [
                    {
                        "relations": [experts[member] for member in members],
                        "typicalRelation": experts[allotment.centers[cluster]],
                    }
                    for cluster, members in enumerate(allotment.clusters)
                ],
                "tie": result.allotment_tie,
            },
            "typicalRelations": [experts[expert] for expert in result.typical_relations],
            "fuzzinessIndices": [
                {"relation": name, "index": float(result.fuzziness_indices[expert])}
                for expert, name in enumerate(experts)
            ],
            "selectedRelations": [experts[expert] for expert in result.selected_relations],
            "nonDominated": [
                {"alternative": name, "degree": float(non_dominated[alternative])}
                for alternative, name in enumerate(alternatives)
            ],
            "ranking": [alternatives[alternative] for alternative in ranking],
            "bestAlternatives": [alternatives[alternative] for alternative in best],
            "acceptanceDegree": acceptance,
        }

    emit_report(output_format, "\n".join(lines) + "\n", document, arguments.output)
    return EXIT_OK


def _parse_weights(text: str, expected: int) -> list[float]:
    values = parse_number_list(text, float, "--weights expects numbers separated by commas")
    if len(values) != expected:
        raise ValueError(f"--weights: {len(values)} weights for {expected} relations.")
    if any(not value >= 0.0 for value in values):
        raise ValueError("--weights: the weights must not be negative.")
    return values


def _append_matrix(lines: list[str], values: ArrayLike, names: Sequence[str], decimals: int) -> None:
    """A square matrix with a header row of names; the columns are eight characters wide."""
    table = np.asarray(values, dtype=np.float64)
    lines.append(f"{'':<8}" + "".join(f" {name:<8}" for name in names))
    for row, name in enumerate(names):
        lines.append(f"{name:<8}" + "".join(f" {value:<8.{decimals}f}" for value in table[row]))
    lines.append("")

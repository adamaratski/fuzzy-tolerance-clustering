"""The reports of a clustering run: a table, JSON and CSV."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from ..io import Dataset
from ..results import Allotment, Ranking, SearchStats
from ..validation import ExternalValidation, allotment_measures, external_validation

__all__ = ["FORMATS", "render", "render_json"]

FORMATS = ("table", "json", "csv")
_MAX_ROWS = 20


def render(
    output_format: str,
    algorithm: str,
    ranking: Ranking,
    dataset: Dataset | None,
    stats: SearchStats | None = None,
) -> str:
    """The allotments of a run in the chosen format.

    When the data file has class labels the best allotment is compared with them; for a hierarchy
    every level is.
    """
    stats = stats if stats is not None else ranking.stats
    allotments = list(ranking)
    hierarchy = algorithm.strip().lower().startswith("hafc-")
    labelled = dataset is not None and dataset.labels is not None and dataset.class_names is not None

    validation: ExternalValidation | None = None
    level_validations: list[ExternalValidation] | None = None
    if labelled and not hierarchy:
        validation = _validate(allotments[0], dataset)
    if labelled and hierarchy:
        level_validations = [_validate(level, dataset) for level in allotments]

    if output_format == "json":
        return render_json(allotments, validation, level_validations, stats)
    if output_format == "csv":
        return _render_csv(allotments)
    return _render_hierarchy(allotments) if hierarchy else _render_table(allotments, validation, stats)


def render_json(
    allotments: Sequence[Allotment],
    validation: ExternalValidation | None,
    level_validations: Sequence[ExternalValidation] | None,
    stats: SearchStats,
) -> str:
    """The allotments, the statistics of the search and the external validation as indented JSON."""
    results = []
    for index, allotment in enumerate(allotments):
        result: dict[str, Any] = {
            "clusterCount": allotment.cluster_count,
            "alpha": allotment.alpha,
            "score": allotment.score,
            "distTiebreaker": allotment.tiebreaker,
            "criterion": allotment.criterion,
            "centers": list(allotment.centers),
            "clusters": [list(members) for members in allotment.clusters],
        }
        if level_validations is not None:
            result["validation"] = _validation_dto(level_validations[index])
        if allotment.beta is not None:
            result["beta"] = allotment.beta
            result["intersectionBound"] = allotment.intersection_bound
        else:
            measures = allotment_measures(allotment)
            result["measures"] = {
                "linearFuzziness": measures.linear_fuzziness,
                "quadraticFuzziness": measures.quadratic_fuzziness,
                "separationCompactness": measures.separation_compactness,
            }
        results.append(result)

    document: dict[str, Any] = {
        "results": results,
        "search": {"nodesVisited": stats.nodes_visited, "budgetExhausted": stats.budget_exhausted},
    }
    if stats.admissible_pairs:
        frontier = sorted((pair for pair in stats.admissible_pairs if pair.on_frontier), key=lambda pair: pair.alpha)
        document["thresholds"] = {
            "admissiblePairs": len(stats.admissible_pairs),
            "frontier": [
                {"alpha": pair.alpha, "beta": pair.beta, "clusterCount": pair.cluster_count} for pair in frontier
            ],
        }
    if validation is not None:
        document["validation"] = _validation_dto(validation)
    return json.dumps(document, indent=2)


def _validate(allotment: Allotment, dataset: Dataset | None) -> ExternalValidation:
    assert dataset is not None and dataset.labels is not None
    return external_validation(allotment, dataset.labels, dataset.class_names)


def _validation_dto(validation: ExternalValidation) -> dict[str, Any]:
    return {
        "purity": validation.purity,
        "randIndex": validation.rand_index,
        "adjustedRandIndex": validation.adjusted_rand_index,
        "nmi": validation.normalized_mutual_information,
        "fowlkesMallows": validation.fowlkes_mallows,
        "clusterMajority": list(validation.majority_name),
    }


def _render_table(allotments: Sequence[Allotment], validation: ExternalValidation | None, stats: SearchStats) -> str:
    lines: list[str] = []
    has_tiebreaker = any(allotment.tiebreaker is not None for allotment in allotments)
    criterion_name = allotments[0].criterion
    has_beta = allotments[0].beta is not None
    beta_header = f"{'Beta':<8} " if has_beta else ""
    tiebreaker_header = f"{'Dist↓':<8} " if has_tiebreaker else ""
    lines.append(
        f"{'#':<4} {'c':<4} {'Alpha':<8} {beta_header}{criterion_name:<10} {tiebreaker_header}"
        "Centers                  Sizes"
    )
    lines.append("-" * ((88 if has_tiebreaker else 80) + (9 if has_beta else 0)))

    for rank, allotment in enumerate(allotments, start=1):
        centers = ",".join(str(center) for center in allotment.centers)
        sizes = ",".join(str(size) for size in allotment.sizes)
        tiebreaker_column = ""
        if has_tiebreaker:
            tiebreaker_text = f"{allotment.tiebreaker:.4f}" if allotment.tiebreaker is not None else "—"
            tiebreaker_column = f"{tiebreaker_text:<8} "
        beta_column = f"{allotment.beta:<8.4f} " if has_beta and allotment.beta is not None else ""
        lines.append(
            f"{rank:<4} {allotment.cluster_count:<4} {allotment.alpha:<8.4f} {beta_column}{allotment.score:<10.4f} "
            f"{tiebreaker_column}{centers:<25} [{sizes}]"
        )
        if rank >= _MAX_ROWS and len(allotments) > _MAX_ROWS:
            lines.append(f"  ... ({len(allotments) - _MAX_ROWS} more; use --format json or csv for all)")
            break

    best = allotments[0]
    summary = f"Best: c={best.cluster_count}, α={best.alpha:.4f}, "
    if best.beta is not None:
        summary += f"β={best.beta:.4f}, "
    if best.intersection_bound is not None:
        summary += f"w={best.intersection_bound}, "
    summary += f"{criterion_name}={best.score:.4f}"
    if best.tiebreaker is not None:
        summary += f", Dist↓={best.tiebreaker:.4f}"
    if best.intersection_count > 0:
        summary += f", objects in intersections: {best.intersection_count}"
    lines.append("")
    lines.append(summary)
    for index, members in enumerate(best.clusters):
        majority = f"  [{validation.majority_name[index]}]" if validation is not None else ""
        member_list = ",".join(str(member) for member in members)
        lines.append(f"  Cluster {index + 1} (center={best.centers[index]}){majority}: [{member_list}]")

    frontier = sorted((pair for pair in stats.admissible_pairs if pair.on_frontier), key=lambda pair: pair.alpha)
    if frontier:
        # order-free definition: the loosest admissible pairs; either scan order stops at one of them
        lines.append("")
        lines.append(f"Admissible pairs of thresholds: {len(stats.admissible_pairs)}. The loosest of them (α, β) → c:")
        lines.extend(f"  ({pair.alpha:.4f}, {pair.beta:.4f}) → {pair.cluster_count}" for pair in frontier)
        lines.append("The thresholds of an allotment are its least membership and its largest non-membership degree.")

    if has_beta:
        # the original algorithms require a unique maximiser of the criterion
        tie = Ranking(allotments).describe_tie()
        if tie is not None:
            lines.append("")
            lines.append(f"Note: {tie}")
    else:
        measures = allotment_measures(best)
        lines.append("")
        lines.append("Validity measures of the best allotment:")
        lines.append(f"  Linear fuzziness V_LMF          {measures.linear_fuzziness:.6f}")
        lines.append(f"  Quadratic fuzziness V_QMF       {measures.quadratic_fuzziness:.6f}")
        lines.append(f"  Separation and compactness V_MSC {measures.separation_compactness:.6f}")

    if validation is not None:
        lines.append("")
        lines.append("External validation (best result vs ground truth):")
        lines.append(f"  Purity              {validation.purity:.4f}")
        lines.append(f"  Rand Index          {validation.rand_index:.4f}")
        lines.append(f"  Adjusted Rand Index {validation.adjusted_rand_index:.4f}")
        lines.append(f"  NMI                 {validation.normalized_mutual_information:.4f}")
        lines.append(f"  Fowlkes-Mallows     {validation.fowlkes_mallows:.4f}")
    return "\n".join(lines) + "\n"


def _render_hierarchy(levels: Sequence[Allotment]) -> str:
    """The levels of a hierarchy, coarse to fine: threshold, number of clusters, sizes, typical points."""
    criterion_name = levels[0].criterion
    lines = [
        f"Hierarchy: {len(levels)} levels, from {levels[0].cluster_count} to {levels[-1].cluster_count} clusters",
        f"{'Level':<6} {'Alpha':<10} {'c':<5} {criterion_name:<10} Sizes (typical points)",
        "-" * 80,
    ]
    for position, level in enumerate(levels, start=1):
        if level.cluster_count <= 12:
            clusters = " ".join(f"{size}({center})" for size, center in zip(level.sizes, level.centers, strict=True))
        else:
            clusters = " ".join(str(size) for size in sorted(level.sizes, reverse=True)[:12]) + " …"
        lines.append(f"{position:<6} {level.alpha:<10.6f} {level.cluster_count:<5} {level.score:<10.4f} {clusters}")
    return "\n".join(lines) + "\n"


def _render_csv(allotments: Sequence[Allotment]) -> str:
    has_tiebreaker = any(allotment.tiebreaker is not None for allotment in allotments)
    has_beta = any(allotment.beta is not None for allotment in allotments)
    beta_header = "beta," if has_beta else ""
    lines = [
        f"rank,c,alpha,{beta_header}score,dist_tiebreaker,centers,sizes"
        if has_tiebreaker
        else f"rank,c,alpha,{beta_header}score,centers,sizes"
    ]
    for rank, allotment in enumerate(allotments, start=1):
        beta_field = ""
        if has_beta:
            beta_field = f"{allotment.beta:.6f}," if allotment.beta is not None else ","
        tiebreaker_field = ""
        if has_tiebreaker:
            tiebreaker_field = f",{allotment.tiebreaker:.6f}" if allotment.tiebreaker is not None else ","
        centers = ";".join(str(center) for center in allotment.centers)
        sizes = ";".join(str(size) for size in allotment.sizes)
        lines.append(
            f"{rank},{allotment.cluster_count},{allotment.alpha:.6f},{beta_field}{allotment.score:.6f}"
            f'{tiebreaker_field},"{centers}","{sizes}"'
        )
    return "\n".join(lines) + "\n"

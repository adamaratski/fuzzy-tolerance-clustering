"""Clustering with partial supervision.

A few objects are labelled: each of them must belong to a cluster with at least a given
membership degree, and labelled objects of one class must fall into one cluster. The
algorithms D-AFC-PS(c) and D-AIFC-PS(c) construct the allotment under these conditions; a
partially supervised fuzzy c-means and the classification by typical points complete the
module.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .criteria import Criterion
from .intuitionistic import (
    DEFAULT_MAX_NODES as INTUITIONISTIC_MAX_NODES,
)
from .intuitionistic import (
    IntuitionisticTolerance,
    _allotments,
    _check_cluster_count,
    _initial_allotment,
    _scan_order,
    _threshold_pairs,
)
from .relational import DEFAULT_MAX_NODES, DEFAULT_MAX_RESULTS, dafc
from .results import Allotment, Ranking, SearchStats
from .tolerance import LEVEL_TOLERANCE, Distance, as_tolerance, build_tolerance, normalize

__all__ = [
    "Label",
    "SupervisedPartition",
    "TypicalPointClassification",
    "assign_classes",
    "classify_by_typical_points",
    "dafc_ps",
    "daifc_ps",
    "supervised_fuzzy_c_means",
]

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Label:
    """A labelled object.

    ``membership`` is the least membership degree the object must have in its cluster.
    ``nonmembership``, for intuitionistic data, is the largest non-membership degree it may
    have there. Labelled objects with the same ``class_index`` must fall into one cluster;
    an object without one is a class of its own.
    """

    object_index: int
    membership: float = 1.0
    nonmembership: float | None = None
    class_index: int | None = None


@dataclass(frozen=True, eq=False)
class SupervisedPartition:
    """Result of the partially supervised fuzzy c-means."""

    membership: FloatArray = field(repr=False)
    """Membership degrees, objects by clusters; every row sums to one."""
    prototypes: FloatArray = field(repr=False)
    """Prototypes of the clusters, clusters by attributes."""
    assignment: NDArray[np.intp] = field(repr=False)
    """For every object the cluster of its largest membership."""
    iterations: int
    converged: bool


@dataclass(frozen=True, eq=False)
class TypicalPointClassification:
    """An allotment, its typical points taken as labels, and the partition they lead to."""

    allotment: Allotment
    labels: tuple[Label, ...]
    partition: SupervisedPartition


def dafc_ps(
    tolerance: ArrayLike,
    clusters: int,
    labels: Sequence[Label],
    *,
    intersections: float | None = None,
    min_size: int = 1,
    max_size: int | None = None,
    criterion: str | Criterion = "f1",
    max_results: int = DEFAULT_MAX_RESULTS,
    max_nodes: int = DEFAULT_MAX_NODES,
) -> Ranking:
    """D-AFC-PS(c): the allotment among a given number of clusters with labelled objects.

    It is D-AFC(c) on the allotments that respect the labels: every class of labelled
    objects lies in a cluster of its own, each object with at least its membership degree.
    The other parameters are those of :func:`vfc.dafc`.
    """
    relation = as_tolerance(tolerance, reflexive=False)
    for label in labels:
        if not 0.0 < label.membership <= 1.0:
            raise ValueError(
                f"The membership degree of the labelled object x{label.object_index + 1} "
                f"must lie in (0, 1]; got {label.membership}."
            )
        if label.nonmembership is not None:
            raise ValueError("D-AFC-PS(c) takes a membership degree only; non-membership is for D-AIFC-PS(c).")
    classes = _group(labels, clusters, relation.shape[0])

    def consistent(centers: tuple[int, ...], member_sets: tuple[tuple[int, ...], ...]) -> bool:
        def fits(class_index: int, cluster: int) -> bool:
            members = member_sets[cluster]
            for position in classes[class_index]:
                label = labels[position]
                found = bisect_left(members, label.object_index)
                if found == len(members) or members[found] != label.object_index:
                    return False
                if not _at_least(relation[centers[cluster], label.object_index], label.membership):
                    return False
            return True

        return _assign(len(classes), len(centers), fits) is not None

    return dafc(
        relation,
        clusters,
        intersections=intersections,
        min_size=min_size,
        max_size=max_size,
        criterion=criterion,
        max_results=max_results,
        max_nodes=max_nodes,
        accept=consistent,
    )


def daifc_ps(
    relation: IntuitionisticTolerance,
    clusters: int,
    labels: Sequence[Label],
    *,
    scan_order: str = "beta-inner",
    rule: str = "step10",
    max_nodes: int = INTUITIONISTIC_MAX_NODES,
    max_results: int = DEFAULT_MAX_RESULTS,
) -> Ranking:
    """D-AIFC-PS(c): the allotment among intuitionistic fuzzy clusters with labelled objects.

    Every label needs a membership degree in (0, 1] and a non-membership degree in [0, 1)
    whose sum does not exceed one.

    ``rule`` says when two clusters may share one more object. With ``step10`` (default) the
    first pair of thresholds that has an allotment among ``clusters`` fully separated
    clusters is the pair of the result, and the bound grows there while none of its
    allotments respects the labels. With ``full-scan`` the bound grows only after all pairs
    were tried, as in D-AIFC(c).
    """
    for label in labels:
        opposite = label.nonmembership
        correct = (
            opposite is not None
            and 0.0 < label.membership <= 1.0
            and 0.0 <= opposite < 1.0
            and label.membership + opposite <= 1.0 + LEVEL_TOLERANCE
        )
        if not correct:
            raise ValueError(
                f"The conditions of classification are incorrect: the labelled object "
                f"x{label.object_index + 1} has y = {label.membership}, f = {opposite}; "
                "y must lie in (0, 1], f in [0, 1), and y + f ≤ 1."
            )
    object_count = relation.size
    _check_cluster_count(clusters, object_count)
    order = _scan_order(scan_order)
    if order == "order-free":
        raise ValueError(
            "The order-free definition is available for D-PAIFC and D-PAIFC-TC; "
            "D-AIFC-PS(c) scans the pairs of thresholds in the order beta-inner or beta-outer."
        )
    rule_key = rule.strip().lower() or "step10"
    if rule_key not in ("step10", "full-scan"):
        raise ValueError(f"Unknown rule for the intersection bound: '{rule}'. Valid names: step10, full-scan")
    _group(labels, clusters, object_count)
    stats = SearchStats()

    def consistent(found: Sequence[Allotment]) -> list[Allotment]:
        return [allotment for allotment in found if assign_classes(allotment, labels) is not None][:max_results]

    def search(initial: list, bound: int, alpha: float, beta: float) -> tuple[list[Allotment], bool]:
        # the labels are checked after the search, so the search must not truncate
        return _allotments(relation, initial, clusters, bound, alpha, beta, max_nodes, None, stats)

    if rule_key == "full-scan":
        for bound in range(object_count + 1):
            for alpha, beta in _threshold_pairs(relation, order):
                initial = _initial_allotment(relation, alpha, beta)
                if initial is None:
                    continue
                found, exhausted = search(initial, bound, alpha, beta)
                kept = consistent(found)
                if kept or exhausted:
                    return Ranking(kept, stats)
        return Ranking((), stats)

    for alpha, beta in _threshold_pairs(relation, order):
        initial = _initial_allotment(relation, alpha, beta)
        if initial is None:
            continue
        found, exhausted = search(initial, 0, alpha, beta)
        if exhausted:
            return Ranking(consistent(found), stats)
        if not found:
            continue
        bound = 0
        while True:
            kept = consistent(found)
            if kept or exhausted:
                return Ranking(kept, stats)
            if bound >= object_count - clusters:
                return Ranking((), stats)  # no solution
            bound += 1
            found, exhausted = search(initial, bound, alpha, beta)
    return Ranking((), stats)


def assign_classes(allotment: Allotment, labels: Sequence[Label]) -> tuple[int, ...] | None:
    """The cluster of every class of labelled objects, or ``None`` when the labels are not respected.

    The classes are numbered in the order of their first labelled object. For an
    intuitionistic allotment the non-membership degrees of the labels are checked as well.
    """
    classes = _group(labels, allotment.cluster_count, allotment.object_count)
    intuitionistic = any(label.nonmembership is not None for label in labels)
    if intuitionistic and allotment.nonmembership is None:
        raise ValueError("The allotment carries no non-membership degrees; it is not intuitionistic.")

    def fits(class_index: int, cluster: int) -> bool:
        for position in classes[class_index]:
            label = labels[position]
            degree = allotment.membership[label.object_index, cluster]
            if intuitionistic:
                assert allotment.nonmembership is not None and label.nonmembership is not None
                if label.object_index not in allotment.clusters[cluster]:
                    return False
                if not _at_least(degree, label.membership):
                    return False
                if allotment.nonmembership[label.object_index, cluster] > label.nonmembership + LEVEL_TOLERANCE:
                    return False
            elif not (degree > 0.0 and _at_least(degree, label.membership)):
                return False
        return True

    return _assign(len(classes), allotment.cluster_count, fits)


def supervised_fuzzy_c_means(
    data: ArrayLike,
    clusters: int,
    labels: Sequence[Label],
    *,
    weighting: str = "plain",
    max_iterations: int = 1000,
    tolerance: float = 1e-9,
) -> SupervisedPartition:
    """Partially supervised fuzzy c-means with squared Euclidean distances.

    Every cluster needs at least one labelled object; ``class_index`` of a label is the
    number of its cluster (by default its position in ``labels``). The prototypes start at
    the means of the labelled objects. ``weighting="balanced"`` weighs the supervision by
    the ratio of unlabelled to labelled objects; ``"plain"`` gives it weight one.
    """
    values = np.asarray(data, dtype=np.float64)
    object_count = values.shape[0]
    _check_cluster_count(clusters, object_count)
    weighting_key = weighting.strip().lower()
    if weighting_key not in ("plain", "balanced"):
        raise ValueError(f"Unknown weighting: '{weighting}'. Valid names: plain, balanced")

    supervised = np.zeros(object_count, dtype=bool)
    given = np.zeros((object_count, clusters))
    labelled_per_cluster = np.zeros(clusters, dtype=np.intp)
    cluster_of_label = []
    for position, label in enumerate(labels):
        cluster = position if label.class_index is None else label.class_index
        if not 0 <= label.object_index < object_count:
            raise ValueError(
                f"Labelled object number {label.object_index + 1} lies outside the set of {object_count} objects."
            )
        if not 0 <= cluster < clusters:
            raise ValueError(
                f"The class of the labelled object x{label.object_index + 1} must be a cluster number "
                f"0 … {clusters - 1}; got {cluster}."
            )
        if supervised[label.object_index]:
            raise ValueError(f"Object x{label.object_index + 1} is labelled more than once.")
        if not 0.0 < label.membership <= 1.0:
            raise ValueError(
                f"The membership degree of the labelled object x{label.object_index + 1} must lie in (0, 1]."
            )
        supervised[label.object_index] = True
        given[label.object_index, cluster] = label.membership
        labelled_per_cluster[cluster] += 1
        cluster_of_label.append(cluster)
    for cluster in range(clusters):
        if labelled_per_cluster[cluster] == 0:
            raise ValueError(f"Cluster {cluster} has no labelled object; every cluster needs one.")

    labelled_count = len(labels)
    if weighting_key == "plain" or labelled_count == object_count:
        ratio = 1.0
    else:
        ratio = (object_count - labelled_count) / labelled_count

    prototypes = np.zeros((clusters, values.shape[1]))
    for label, cluster in zip(labels, cluster_of_label, strict=True):
        prototypes[cluster] += values[label.object_index] / labelled_per_cluster[cluster]

    iteration = 0
    converged = False
    while iteration < max_iterations and not converged:
        iteration += 1
        membership = _fcm_membership(values, prototypes, given, ratio)
        converged = True
        weights = membership * membership + ratio * (membership - given) * (membership - given)
        for cluster in range(clusters):
            weight_total = float(np.cumsum(weights[:, cluster])[-1])
            if weight_total <= 0.0:
                continue  # no weight: the prototype stays where it is
            moved = np.cumsum(weights[:, cluster, None] * values, axis=0)[-1] / weight_total
            if (np.abs(moved - prototypes[cluster]) > tolerance).any():
                converged = False
            prototypes[cluster] = moved

    membership = _fcm_membership(values, prototypes, given, ratio)
    return SupervisedPartition(membership, prototypes, membership.argmax(axis=1), iteration, converged)


def classify_by_typical_points(
    data: ArrayLike,
    clusters: int | None = None,
    *,
    distance: str | Distance = "euclidean",
    normalization: str = "minmax",
    accuracy: float | None = None,
    first_step: Callable[[FloatArray], Sequence[Allotment]] | None = None,
    weighting: str = "plain",
    max_iterations: int = 1000,
    tolerance: float = 1e-9,
) -> TypicalPointClassification | None:
    """Classification in two steps: an allotment, then a fuzzy partition seeded by its typical points.

    The first step constructs an allotment of the tolerance of the data, by default with
    D-AFC(c) for the given number of clusters; ``first_step`` replaces it by any function
    from a tolerance to a ranking. The typical points of the best allotment, each with full
    membership in its cluster, are the labels of the partially supervised fuzzy c-means that
    runs on the normalised data. ``None`` is returned when the first step finds no allotment.
    """
    relation = build_tolerance(data, distance=distance, normalization=normalization, accuracy=accuracy)
    if first_step is None:
        if clusters is None:
            raise ValueError("Give the number of clusters or the first step.")
        cluster_count = clusters

        def first_step(tolerance_matrix: FloatArray) -> Sequence[Allotment]:
            return dafc(tolerance_matrix, cluster_count)

    allotments = first_step(relation)
    if len(allotments) == 0:
        return None
    allotment = allotments[0]
    labels = tuple(Label(center, 1.0, class_index=cluster) for cluster, center in enumerate(allotment.centers))
    partition = supervised_fuzzy_c_means(
        normalize(data, normalization),
        allotment.cluster_count,
        labels,
        weighting=weighting,
        max_iterations=max_iterations,
        tolerance=tolerance,
    )
    return TypicalPointClassification(allotment, labels, partition)


def _fcm_membership(values: FloatArray, prototypes: FloatArray, given: FloatArray, ratio: float) -> FloatArray:
    cluster_count = prototypes.shape[0]
    difference = values[:, None, :] - prototypes[None, :, :]
    squared_distance = np.cumsum(difference * difference, axis=2)[:, :, -1]
    at_prototype = squared_distance == 0.0
    coincident = at_prototype.sum(axis=1)

    # the unsupervised share: 1 / Σ_k d²_l / d²_k, or an equal split among coincident prototypes
    with np.errstate(divide="ignore", invalid="ignore"):
        denominator = np.zeros_like(squared_distance)
        for other in range(cluster_count):
            denominator += squared_distance / squared_distance[:, other, None]
        share = 1.0 / denominator
    split = np.where(at_prototype, 1.0 / np.maximum(coincident, 1)[:, None], 0.0)
    share = np.where((coincident > 0)[:, None], split, share)

    given_total = np.cumsum(given, axis=1)[:, -1]
    free = 1.0 + ratio * (1.0 - given_total)
    return (free[:, None] * share + ratio * given) / (1.0 + ratio)


def _group(labels: Sequence[Label], cluster_count: int, object_count: int) -> list[list[int]]:
    """Positions of the labels grouped into classes, in the order of their first label."""
    if len(labels) == 0:
        raise ValueError("Partial supervision needs at least one labelled object.")
    seen: set[int] = set()
    groups: list[list[int]] = []
    group_of_class: dict[int, int] = {}
    for position, label in enumerate(labels):
        if not 0 <= label.object_index < object_count:
            raise ValueError(
                f"Labelled object number {label.object_index + 1} lies outside the set of {object_count} objects."
            )
        if label.object_index in seen:
            raise ValueError(f"Object x{label.object_index + 1} is labelled more than once.")
        seen.add(label.object_index)
        if label.class_index is not None and label.class_index in group_of_class:
            groups[group_of_class[label.class_index]].append(position)
            continue
        if label.class_index is not None:
            group_of_class[label.class_index] = len(groups)
        groups.append([position])
    if len(groups) > cluster_count:
        raise ValueError(
            f"The labelled objects form {len(groups)} classes, more than the number of clusters c = {cluster_count}."
        )
    return groups


def _assign(class_count: int, cluster_count: int, fits: Callable[[int, int], bool]) -> tuple[int, ...] | None:
    """The first assignment of the classes to distinct clusters that fit, in lexicographic order."""
    assignment = [0] * class_count
    used = [False] * cluster_count

    def extend(class_index: int) -> bool:
        if class_index == class_count:
            return True
        for cluster in range(cluster_count):
            if used[cluster] or not fits(class_index, cluster):
                continue
            used[cluster] = True
            assignment[class_index] = cluster
            if extend(class_index + 1):
                return True
            used[cluster] = False
        return False

    return tuple(assignment) if extend(0) else None


def _at_least(degree: float, bound: float) -> bool:
    return bool(degree >= bound - LEVEL_TOLERANCE)

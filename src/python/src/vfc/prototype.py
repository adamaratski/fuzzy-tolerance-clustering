"""Algorithms that work on a fuzzy equivalence built from the tolerance.

The tolerance is first replaced by a transitive relation: its closure (TC), a transitive
approximation (TAGA) or a transitive opening (TO). Every level of such a relation splits
the objects into classes, so an allotment of a level is fixed up to the choice of the
typical point of every class, and no combination search is needed.

All functions take the fuzzy tolerance. ``data``, when given, must hold the attribute data
*as they were normalised for the tolerance* (``vfc.normalize``); they are used only to break
ties between typical points by the distance to the centre of the class.
"""

from __future__ import annotations

import heapq
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .closure import max_min_closure, transitive_opening
from .criteria import Criterion, resolve_criterion
from .results import Allotment, Ranking
from .taga import transitive_approximation
from .tolerance import LEVEL_TOLERANCE, alpha_levels, as_tolerance, leap_level

__all__ = [
    "DendrogramNode",
    "Hierarchy",
    "allotments_of_level",
    "alpha_classes",
    "dafc_taga",
    "dafc_tc",
    "dafc_to",
    "dpafc_taga",
    "dpafc_tc",
    "dpafc_to",
    "hafc_taga",
    "hafc_tc",
]

FloatArray = NDArray[np.float64]
DEFAULT_MAX_RESULTS = 200


@dataclass(frozen=True)
class DendrogramNode:
    """A node of the tree of a hierarchy: a set of objects at a level, with its parts."""

    alpha: float
    objects: tuple[int, ...]
    children: tuple[DendrogramNode, ...] = ()


@dataclass(frozen=True)
class Hierarchy:
    """The best allotment of every level of a fuzzy equivalence, from coarse to fine."""

    levels: tuple[Allotment, ...]
    root: DendrogramNode


def alpha_classes(equivalence: ArrayLike, alpha: float) -> list[tuple[int, ...]]:
    """Classes of a fuzzy equivalence at a level, each ascending, ordered by their first object."""
    relation = np.asarray(equivalence, dtype=np.float64)
    assigned = np.zeros(relation.shape[0], dtype=bool)
    classes = []
    for first_member in range(relation.shape[0]):
        if assigned[first_member]:
            continue
        members = np.flatnonzero(relation[first_member] >= alpha)
        assigned[members] = True
        classes.append(tuple(members.tolist()))
    return classes


def allotments_of_level(
    equivalence: ArrayLike,
    alpha: float,
    *,
    data: ArrayLike | None = None,
    min_size: int = 1,
    max_size: int | None = None,
    criterion: str | Criterion = "f1",
    max_results: int = DEFAULT_MAX_RESULTS,
) -> Ranking:
    """Allotments of one level of a fuzzy equivalence, best first.

    The clusters are the classes of the level; the allotments differ in the typical points.
    In every class the objects are ranked by the mean membership they give as a typical
    point, then by the distance to the centre of the class when ``data`` are given, then by
    their number. The ranking is empty when the level has a single class or a class breaks
    the bounds on the size.
    """
    relation = np.asarray(equivalence, dtype=np.float64)
    normalized = None if data is None else _as_normalized(data, relation.shape[0])
    _check_sizes(min_size, max_size, max_results)
    return Ranking(_solve(relation, alpha, resolve_criterion(criterion), min_size, max_size, normalized, max_results))


def dafc_tc(
    tolerance: ArrayLike,
    *,
    data: ArrayLike | None = None,
    clusters: int | None = None,
    alpha: float | None = None,
    min_size: int = 1,
    max_size: int | None = None,
    criterion: str | Criterion = "f1",
    max_results: int = DEFAULT_MAX_RESULTS,
) -> Ranking:
    """D-AFC-TC: the allotment at the level of the transitive closure chosen by the leap heuristic.

    With ``clusters`` the levels of the closure that have exactly that many classes are
    taken instead. With ``alpha`` (the algorithm D-AFC-TC(α)) the threshold must not lie
    below this value: when the leap heuristic chooses a lower level, it is applied again to
    the levels that are not below ``alpha``.
    """
    equivalence = max_min_closure(as_tolerance(tolerance, reflexive=False))
    if clusters is not None:
        if alpha is not None:
            raise ValueError("Give either the number of clusters or the least threshold, not both.")
        return _with_cluster_count(equivalence, clusters, data, min_size, max_size, criterion, max_results)
    return _at_leap(equivalence, "difference", alpha, data, min_size, max_size, criterion, max_results)


def dpafc_tc(
    tolerance: ArrayLike,
    *,
    data: ArrayLike | None = None,
    min_size: int = 1,
    max_size: int | None = None,
    criterion: str | Criterion = "f1",
    max_results: int = DEFAULT_MAX_RESULTS,
) -> Ranking:
    """D-PAFC-TC: the principal allotment, at the lowest level of the closure that has one."""
    equivalence = max_min_closure(as_tolerance(tolerance, reflexive=False))
    return _first_admissible(equivalence, data, min_size, max_size, criterion, max_results)


def dafc_taga(
    tolerance: ArrayLike,
    *,
    data: ArrayLike | None = None,
    operator: str = "auto",
    alpha: float | None = None,
    min_size: int = 1,
    max_size: int | None = None,
    criterion: str | Criterion = "f1",
    max_results: int = DEFAULT_MAX_RESULTS,
) -> Ranking:
    """D-AFC-TAGA: as D-AFC-TC, on a transitive approximation of the tolerance.

    ``operator`` names the aggregation operator (see :func:`vfc.transitive_approximation`).
    The leap is measured as a ratio of neighbouring levels. ``alpha`` is the least threshold
    of D-AFC-TAGA(α).
    """
    equivalence = transitive_approximation(as_tolerance(tolerance, reflexive=False), operator).relation
    return _at_leap(equivalence, "ratio", alpha, data, min_size, max_size, criterion, max_results)


def dpafc_taga(
    tolerance: ArrayLike,
    *,
    data: ArrayLike | None = None,
    operator: str = "auto",
    min_size: int = 1,
    max_size: int | None = None,
    criterion: str | Criterion = "f1",
    max_results: int = DEFAULT_MAX_RESULTS,
) -> Ranking:
    """D-PAFC-TAGA: the principal allotment on a transitive approximation of the tolerance."""
    equivalence = transitive_approximation(as_tolerance(tolerance, reflexive=False), operator).relation
    return _first_admissible(equivalence, data, min_size, max_size, criterion, max_results)


def dafc_to(
    tolerance: ArrayLike,
    *,
    data: ArrayLike | None = None,
    method: str = "complete-linkage",
    alpha: float | None = None,
    leap: str = "ratio",
    min_size: int = 1,
    max_size: int | None = None,
    criterion: str | Criterion = "f1",
    max_results: int = DEFAULT_MAX_RESULTS,
) -> Ranking:
    """D-AFC-TO: as D-AFC-TC, on a transitive opening of the tolerance.

    ``method`` names the construction of the opening (see :func:`vfc.transitive_opening`).
    ``alpha`` is the least threshold of D-AFC-TO(α).
    """
    equivalence = transitive_opening(as_tolerance(tolerance, reflexive=False), method)
    return _at_leap(equivalence, leap, alpha, data, min_size, max_size, criterion, max_results)


def dpafc_to(
    tolerance: ArrayLike,
    *,
    data: ArrayLike | None = None,
    method: str = "complete-linkage",
    min_size: int = 1,
    max_size: int | None = None,
    criterion: str | Criterion = "f1",
    max_results: int = DEFAULT_MAX_RESULTS,
) -> Ranking:
    """D-PAFC-TO: the principal allotment on a transitive opening of the tolerance."""
    equivalence = transitive_opening(as_tolerance(tolerance, reflexive=False), method)
    return _first_admissible(equivalence, data, min_size, max_size, criterion, max_results)


def hafc_tc(
    tolerance: ArrayLike,
    *,
    data: ArrayLike | None = None,
    min_size: int = 1,
    criterion: str | Criterion = "f1",
) -> Hierarchy:
    """H-AFC-TC: the best allotment of every level of the transitive closure."""
    equivalence = max_min_closure(as_tolerance(tolerance, reflexive=False))
    return _hierarchy(equivalence, data, min_size, criterion)


def hafc_taga(
    tolerance: ArrayLike,
    *,
    data: ArrayLike | None = None,
    operator: str = "auto",
    min_size: int = 1,
    criterion: str | Criterion = "f1",
) -> Hierarchy:
    """H-AFC-TAGA: the best allotment of every level of a transitive approximation."""
    equivalence = transitive_approximation(as_tolerance(tolerance, reflexive=False), operator).relation
    return _hierarchy(equivalence, data, min_size, criterion)


def _at_leap(
    equivalence: FloatArray,
    form: str,
    least_alpha: float | None,
    data: ArrayLike | None,
    min_size: int,
    max_size: int | None,
    criterion: str | Criterion,
    max_results: int,
) -> Ranking:
    levels = alpha_levels(equivalence)
    threshold = leap_level(levels, form)
    if threshold is not None and least_alpha is not None and threshold < least_alpha:
        threshold = leap_level(levels[levels >= least_alpha], form)
    if threshold is None:
        return Ranking()
    return allotments_of_level(
        equivalence,
        threshold,
        data=data,
        min_size=min_size,
        max_size=max_size,
        criterion=criterion,
        max_results=max_results,
    )


def _first_admissible(
    equivalence: FloatArray,
    data: ArrayLike | None,
    min_size: int,
    max_size: int | None,
    criterion: str | Criterion,
    max_results: int,
) -> Ranking:
    for level in alpha_levels(equivalence)[::-1]:
        found = allotments_of_level(
            equivalence,
            float(level),
            data=data,
            min_size=min_size,
            max_size=max_size,
            criterion=criterion,
            max_results=max_results,
        )
        if found:
            return found
    return Ranking()


def _with_cluster_count(
    equivalence: FloatArray,
    cluster_count: int,
    data: ArrayLike | None,
    min_size: int,
    max_size: int | None,
    criterion: str | Criterion,
    max_results: int,
) -> Ranking:
    if cluster_count < 2:
        raise ValueError("The number of clusters must be at least 2.")
    found: list[Allotment] = []
    for level in alpha_levels(equivalence)[::-1]:
        class_count = len(alpha_classes(equivalence, float(level)))
        if class_count < cluster_count:
            continue
        if class_count > cluster_count:
            break
        found.extend(
            allotments_of_level(
                equivalence,
                float(level),
                data=data,
                min_size=min_size,
                max_size=max_size,
                criterion=criterion,
                max_results=max_results,
            )
        )
    found.sort(key=Allotment.sort_key)
    return Ranking(found[:max_results])


def _hierarchy(equivalence: FloatArray, data: ArrayLike | None, min_size: int, criterion: str | Criterion) -> Hierarchy:
    levels = []
    for level in alpha_levels(equivalence)[::-1]:  # coarse to fine
        best = allotments_of_level(
            equivalence, float(level), data=data, min_size=min_size, criterion=criterion, max_results=1
        )
        if best:
            levels.append(best[0])
    return Hierarchy(tuple(levels), _dendrogram(levels, equivalence.shape[0]))


def _dendrogram(levels: Sequence[Allotment], object_count: int) -> DendrogramNode:
    if not levels:
        return DendrogramNode(0.0, tuple(range(object_count)))
    # From the finest level up: the clusters of a level take as children the clusters of the
    # finer level that they contain, and are themselves gathered under one node of the level.
    previous: DendrogramNode | None = None
    for level in reversed(levels):
        nodes = []
        for members in level.clusters:
            inside = set(members)
            children = (
                ()
                if previous is None
                else tuple(child for child in previous.children if inside.intersection(child.objects))
            )
            nodes.append(DendrogramNode(level.alpha, members, children))
        covered = tuple(sorted({member for members in level.clusters for member in members}))
        previous = DendrogramNode(level.alpha, covered, tuple(nodes))
    assert previous is not None
    return previous


def _solve(
    equivalence: FloatArray,
    alpha: float,
    criterion: Criterion,
    min_size: int,
    max_size: int | None,
    normalized: FloatArray | None,
    max_results: int,
) -> list[Allotment]:
    classes = alpha_classes(equivalence, alpha)
    if len(classes) < 2:
        return []
    if any(len(members) < min_size or (max_size is not None and len(members) > max_size) for members in classes):
        return []
    ranked = [_rank_typical_points(equivalence, members, normalized) for members in classes]
    class_count = len(classes)

    # Best-first enumeration of the product of the ranked lists. A state is a tuple of
    # positions; its successors advance one position at or after the one advanced last, which
    # generates every tuple exactly once, and the key never improves along a step.
    start = (0,) * class_count
    queue = [(_selection_key(ranked, start), start, 0)]
    allotments: list[Allotment] = []
    while queue and len(allotments) < max_results:
        key, positions, last_advanced = heapq.heappop(queue)
        allotments.append(_assemble(equivalence, alpha, classes, ranked, positions, key, criterion, normalized))
        for class_index in range(last_advanced, class_count):
            if positions[class_index] + 1 >= len(ranked[class_index]):
                continue
            successor = (*positions[:class_index], positions[class_index] + 1, *positions[class_index + 1 :])
            heapq.heappush(queue, (_selection_key(ranked, successor), successor, class_index))
    return allotments


def _rank_typical_points(
    equivalence: FloatArray, members: tuple[int, ...], normalized: FloatArray | None
) -> list[tuple[int, float, float]]:
    """Candidates (object, contribution, distance) of a class, the best typical point first."""
    index = list(members)
    # running sums add from left to right, as the criterion does for a single cluster
    contributions = np.cumsum(equivalence[np.ix_(index, index)], axis=1)[:, -1] / len(index)
    contributions = _merge_ties(contributions, largest_wins=True)
    if normalized is None:
        distances = np.zeros(len(index))
    else:
        rows = normalized[index]
        centroid = np.cumsum(rows, axis=0)[-1] / len(index)
        difference = rows - centroid
        distances = np.sqrt(np.cumsum(difference * difference, axis=1)[:, -1])
        distances = _merge_ties(distances, largest_wins=False)
    candidates = [
        (member, float(contribution), float(distance))
        for member, contribution, distance in zip(index, contributions, distances, strict=True)
    ]
    candidates.sort(key=lambda candidate: (-candidate[1], candidate[2], candidate[0]))
    return candidates


def _merge_ties(values: FloatArray, *, largest_wins: bool) -> FloatArray:
    """Replace values that differ only by rounding noise by one value of their group."""
    order = np.argsort(values, kind="stable")
    ordered = values[order]
    starts_group = np.concatenate(([True], np.diff(ordered) > LEVEL_TOLERANCE))
    group = np.cumsum(starts_group) - 1
    if largest_wins:
        last_of_group = np.flatnonzero(np.concatenate((starts_group[1:], [True])))
        canonical = ordered[last_of_group][group]
    else:
        canonical = ordered[starts_group][group]
    merged = np.empty_like(values)
    merged[order] = canonical
    return merged


def _selection_key(
    ranked: Sequence[Sequence[tuple[int, float, float]]], positions: tuple[int, ...]
) -> tuple[float, float, tuple[int, ...]]:
    contribution_sum = distance_sum = 0.0
    centers = []
    for candidates, position in zip(ranked, positions, strict=True):
        center, contribution, distance = candidates[position]
        contribution_sum += contribution
        distance_sum += distance
        centers.append(center)
    return (-contribution_sum, distance_sum, tuple(sorted(centers)))


def _assemble(
    equivalence: FloatArray,
    alpha: float,
    classes: Sequence[tuple[int, ...]],
    ranked: Sequence[Sequence[tuple[int, float, float]]],
    positions: tuple[int, ...],
    key: tuple[float, float, tuple[int, ...]],
    criterion: Criterion,
    normalized: FloatArray | None,
) -> Allotment:
    # the clusters are listed by ascending typical point, as the relational algorithms list them
    pairs = sorted(
        (candidates[position][0], members)
        for candidates, position, members in zip(ranked, positions, classes, strict=True)
    )
    centers = tuple(center for center, _ in pairs)
    clusters = tuple(members for _, members in pairs)
    membership = np.zeros((equivalence.shape[0], len(centers)))
    for cluster, (center, members) in enumerate(pairs):
        index = list(members)
        membership[index, cluster] = equivalence[center, index]
    score = criterion.combine(-key[0], len(centers), alpha)
    tiebreaker = None if normalized is None else key[1]
    return Allotment(alpha, centers, clusters, membership, score, criterion.name, tiebreaker)


def _as_normalized(data: ArrayLike, object_count: int) -> FloatArray:
    values = np.asarray(data, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != object_count:
        raise ValueError(
            f"The attribute data must have one row per object: {object_count} rows expected, "
            f"got an array of shape {values.shape}."
        )
    return values


def _check_sizes(min_size: int, max_size: int | None, max_results: int) -> None:
    if min_size < 1:
        raise ValueError("The least number of objects in a cluster must be at least 1.")
    if max_size is not None and max_size < 1:
        raise ValueError("The largest number of objects in a cluster must be at least 1.")
    if max_results < 1:
        raise ValueError("At least one allotment must be asked for.")

"""Relational algorithms: the input is a fuzzy tolerance.

``dafc`` constructs the allotment among a given number of clusters, ``dpafc`` the principal
allotment, whose number of clusters is found, and ``dafc_u`` the allotment for a given
largest number of objects in a cluster.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .criteria import Criterion, resolve_criterion
from .results import Allotment, Ranking, SearchStats
from .search import UNBOUNDED, Admissible, SearchSettings, level_powers, scan_levels, search_level
from .tolerance import alpha_levels, as_tolerance

__all__ = ["UNBOUNDED", "dafc", "dafc_u", "dpafc"]

DEFAULT_MAX_NODES = 500_000_000
DEFAULT_MAX_RESULTS = 200
_LEVELS_PER_BLOCK = 256


def dafc(
    tolerance: ArrayLike,
    clusters: int,
    *,
    alpha: float | None = None,
    intersections: float | None = None,
    min_size: int = 1,
    max_size: int | None = None,
    criterion: str | Criterion = "f1",
    max_results: int = DEFAULT_MAX_RESULTS,
    max_nodes: int = DEFAULT_MAX_NODES,
    accept: Admissible | None = None,
) -> Ranking:
    """D-AFC(c): the allotment among a given number of fuzzy clusters.

    Every level of the tolerance is searched for allotments among exactly ``clusters``
    clusters, and the allotments found are ranked by the criterion.

    Parameters
    ----------
    tolerance:
        A fuzzy tolerance: a symmetric matrix with values in [0, 1].
    clusters:
        The number of clusters ``c``, at least 2.
    alpha:
        Restricts the search to one level: the nearest level of the tolerance that does not
        exceed this value.
    intersections:
        The largest number ``w`` of objects that may belong to more than one cluster. By
        default the search starts from fully separated clusters (``w = 0``) and admits one
        more shared object at a time only while no allotment among ``c`` clusters exists.
        ``UNBOUNDED`` drops the limit.
    min_size, max_size:
        Bounds on the number of objects in a cluster; ``max_size=None`` means no upper bound.
    criterion:
        ``"f1"`` (default), ``"f2"`` or a :class:`~vfc.criteria.Criterion`.
    max_results:
        The largest number of allotments returned.
    max_nodes:
        Node budget of the search. When it is spent the search stops and
        ``ranking.stats.budget_exhausted`` is set: the result may then be incomplete.
    accept:
        An extra condition ``accept(centers, clusters)`` that an allotment must satisfy.

    Returns
    -------
    Ranking
        The allotments, best first; empty when none exists.
    """
    relation = as_tolerance(tolerance, reflexive=False)
    if clusters < 2:
        raise ValueError("The number of clusters must be at least 2.")
    if alpha is not None and not 0.0 <= alpha <= 1.0:
        raise ValueError("The threshold α must lie in [0, 1].")
    settings = _settings(min_size, max_size, criterion, max_results, max_nodes, accept)
    bound = _check_bound(intersections)
    stats = SearchStats()
    object_count = relation.shape[0]
    if clusters > object_count:
        return Ranking((), stats)

    levels = alpha_levels(relation)
    if alpha is not None:
        levels = np.array([_nearest_level(levels, alpha)])
    for current in _bounds_to_try(bound, object_count):
        found = scan_levels(relation, levels, clusters, current, settings, stats)
        if found or stats.budget_exhausted:
            return Ranking(found, stats)
    return Ranking((), stats)


def dpafc(
    tolerance: ArrayLike,
    *,
    intersections: float = 0,
    min_size: int = 1,
    max_size: int | None = None,
    criterion: str | Criterion = "f1",
    max_results: int = DEFAULT_MAX_RESULTS,
    max_nodes: int = DEFAULT_MAX_NODES,
) -> Ranking:
    """D-PAFC: the principal allotment among fuzzy clusters; the number of clusters is found.

    The levels of the tolerance are scanned upwards. Levels at which the neighbourhood of
    some object is still the whole set are skipped. At the first remaining level that admits
    an allotment the least number of clusters is taken, and the allotments among that many
    clusters are returned, best first. With fully separated clusters (``intersections=0``,
    the default) the first of them is the principal allotment.

    The parameters are those of :func:`dafc`; ``intersections`` is a fixed bound here, a
    non-negative integer or ``UNBOUNDED``.
    """
    relation = as_tolerance(tolerance, reflexive=False)
    settings = _settings(min_size, max_size, criterion, max_results, max_nodes, None)
    bound = _check_bound(intersections)
    return Ranking(*_principal(relation, 0 if bound is None else bound, settings, SearchStats()))


def dafc_u(
    tolerance: ArrayLike,
    max_size: int,
    *,
    intersections: float | None = None,
    min_size: int = 1,
    criterion: str | Criterion = "f1",
    max_results: int = DEFAULT_MAX_RESULTS,
    max_nodes: int = DEFAULT_MAX_NODES,
) -> Ranking:
    """D-AFC(u): the allotment for a given largest number ``u`` of objects in a cluster.

    The principal allotment under the bound ``max_size`` on the clusters is constructed. By
    default the clusters are fully separated, and one more shared object at a time is
    admitted only while no allotment exists.
    """
    relation = as_tolerance(tolerance, reflexive=False)
    object_count = relation.shape[0]
    if not 1 <= max_size < object_count:
        raise ValueError(
            f"The largest number of objects in a cluster must satisfy 1 ≤ u < n = {object_count}; got {max_size}."
        )
    settings = _settings(min_size, max_size, criterion, max_results, max_nodes, None)
    stats = SearchStats()
    for current in _bounds_to_try(_check_bound(intersections), object_count):
        found, stats = _principal(relation, current, settings, stats)
        if found or stats.budget_exhausted:
            return Ranking(found, stats)
    return Ranking((), stats)


def _principal(
    relation: NDArray[np.float64], bound: float, settings: SearchSettings, stats: SearchStats
) -> tuple[list[Allotment], SearchStats]:
    object_count = relation.shape[0]
    if object_count < 2:
        return [], stats
    largest_size = object_count if settings.max_size is None else settings.max_size
    ascending = alpha_levels(relation)[::-1]
    sorted_rows = np.sort(relation, axis=1)

    for start in range(0, ascending.size, _LEVELS_PER_BLOCK):
        block = ascending[start : start + _LEVELS_PER_BLOCK]
        block_powers = level_powers(sorted_rows, block)
        for position in range(block.size):
            powers = block_powers[position]
            if (powers == object_count).any():
                continue  # the whole set is still one cluster at this level
            sizes = np.sort(powers[(powers >= settings.min_size) & (powers <= largest_size)])
            if sizes.size < 2:
                continue
            # The c largest candidate clusters must cover all objects, and the c smallest
            # must not exceed them by more than the admitted number of shared objects.
            covering = np.flatnonzero(np.cumsum(sizes[::-1]) >= object_count)
            if covering.size == 0:
                continue
            least_count = max(2, int(covering[0]) + 1)
            largest_count = int(np.searchsorted(np.cumsum(sizes) - object_count, bound, side="right"))
            for cluster_count in range(least_count, largest_count + 1):
                found = search_level(relation, float(block[position]), cluster_count, bound, settings, stats)
                if found:
                    return found, stats
                if stats.budget_exhausted:
                    # A search cut short proves nothing about this level: going on would
                    # return a wrong principal allotment.
                    return [], stats
    return [], stats


def _settings(
    min_size: int,
    max_size: int | None,
    criterion: str | Criterion,
    max_results: int,
    max_nodes: int,
    accept: Admissible | None,
) -> SearchSettings:
    if min_size < 1:
        raise ValueError("The least number of objects in a cluster must be at least 1.")
    if max_size is not None and max_size < 1:
        raise ValueError("The largest number of objects in a cluster must be at least 1.")
    if max_results < 1:
        raise ValueError("At least one allotment must be asked for.")
    if max_nodes < 1:
        raise ValueError("The node budget must be positive.")
    return SearchSettings(min_size, max_size, resolve_criterion(criterion), max_results, max_nodes, accept)


def _check_bound(intersections: float | None) -> float | None:
    if intersections is None or intersections == UNBOUNDED:
        return intersections
    if intersections < 0 or not float(intersections).is_integer():
        raise ValueError("The intersection bound w must be a non-negative integer or UNBOUNDED.")
    return int(intersections)


def _bounds_to_try(bound: float | None, object_count: int) -> list[float]:
    return list(range(object_count + 1)) if bound is None else [bound]


def _nearest_level(descending_levels: NDArray[np.float64], alpha: float) -> float:
    """The nearest level that does not exceed ``alpha``; the lowest level when there is none."""
    not_above = descending_levels[descending_levels <= alpha]
    if not_above.size > 0 and not_above[0] > 0.0:
        return float(not_above[0])
    return float(descending_levels[-1]) if descending_levels.size > 0 else alpha

"""Attribute reduction: selecting representative attributes by clustering the attributes.

Every attribute (column) of the data is treated as an object, a fuzzy tolerance between the
attributes is built, and D-PAFC finds groups of similar attributes. One attribute is kept of
every group: the one with the greatest total similarity to the other attributes of its group.
The data are then projected onto the kept attributes. The groups are found on the tolerance
itself (``dpafc``), on its transitive closure (``dpafc-tc``) or on its transitive
approximation (``dpafc-taga``).

>>> reduction = reduce_attributes(data, "dpafc-tc")
>>> reduction.selected
(0, 3)
>>> clustering = reduce_and_cluster(data, "dpafc-tc")
>>> clustering.ranking.best
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..closure import max_min_closure
from ..criteria import Criterion
from ..relational import DEFAULT_MAX_NODES, DEFAULT_MAX_RESULTS, dpafc
from ..results import Allotment, Ranking
from ..taga import transitive_approximation
from ..tolerance import Distance, build_tolerance

__all__ = ["REDUCTION_METHODS", "AttributeReduction", "ReducedClustering", "reduce_and_cluster", "reduce_attributes"]

FloatArray = NDArray[np.float64]

REDUCTION_METHODS = ("dpafc", "dpafc-tc", "dpafc-taga")
"""The relations on which groups of attributes are searched: the tolerance, its closure, its approximation."""


@dataclass(frozen=True, eq=False)
class AttributeReduction:
    """The result of an attribute reduction.

    ``data`` holds the objects projected onto the attributes ``selected`` (0-based column
    indices of the original data, one per group of similar attributes, in the order of the
    groups). ``allotment`` is the allotment of the attributes among the groups, or ``None``
    when the attributes admit no allotment, in which case all attributes are kept.
    """

    data: FloatArray
    selected: tuple[int, ...]
    allotment: Allotment | None = None

    @property
    def attribute_count(self) -> int:
        """Number of attributes kept."""
        return len(self.selected)


@dataclass(frozen=True)
class ReducedClustering:
    """The objects clustered on the attributes that remain after a reduction."""

    reduction: AttributeReduction
    ranking: Ranking


def reduce_attributes(
    data: ArrayLike,
    method: str = "dpafc",
    *,
    distance: str | Distance = "euclidean",
    normalization: str = "minmax",
    accuracy: float | None = None,
    operator: str = "auto",
    criterion: str | Criterion = "f1",
    min_size: int = 1,
    minkowski_p: float = 3.0,
) -> AttributeReduction:
    """Select representative attributes by clustering the attributes with D-PAFC.

    Parameters
    ----------
    data:
        Attribute data, one row per object.
    method:
        ``"dpafc"`` clusters the tolerance of the attributes, ``"dpafc-tc"`` its transitive
        closure and ``"dpafc-taga"`` its transitive approximation. The names with the suffix
        ``-dr`` are accepted as well.
    distance, normalization, accuracy, minkowski_p:
        How the tolerance of the attributes is built (see :func:`vfc.build_tolerance`); the
        attributes are the objects of that tolerance.
    operator:
        The aggregation operator of ``dpafc-taga`` (see :func:`vfc.transitive_approximation`).
    criterion:
        ``"f1"`` or ``"f2"``, or a :class:`~vfc.criteria.Criterion`.
    min_size:
        The least number of attributes in a group.

    Returns
    -------
    AttributeReduction
        The reduced data and the selected attributes. When D-PAFC finds no allotment of the
        attributes (for example when there is a single attribute) all attributes are selected.
    """
    key = _method_key(method)
    if key != "dpafc-taga" and operator.strip().lower() not in ("", "auto"):
        raise ValueError(f"The aggregation operator '{operator}' applies only to the method dpafc-taga.")
    values = np.array(data, dtype=np.float64)
    tolerance = build_tolerance(
        values.T if values.ndim == 2 else values,
        distance=distance,
        normalization=normalization,
        accuracy=accuracy,
        minkowski_p=minkowski_p,
    )
    if key == "dpafc-tc":
        relation = max_min_closure(tolerance)
    elif key == "dpafc-taga":
        relation = transitive_approximation(tolerance, operator).relation
    else:
        relation = tolerance

    best = dpafc(relation, min_size=min_size, criterion=criterion).best
    if best is None:
        return AttributeReduction(values, tuple(range(values.shape[1])), None)
    selected = tuple(_representative(relation, members) for members in best.clusters)
    return AttributeReduction(values[:, list(selected)], selected, best)


def reduce_and_cluster(
    data: ArrayLike,
    method: str = "dpafc",
    *,
    distance: str | Distance = "euclidean",
    normalization: str = "minmax",
    accuracy: float | None = None,
    operator: str = "auto",
    criterion: str | Criterion = "f1",
    attribute_min_size: int = 1,
    min_size: int = 1,
    max_size: int | None = None,
    max_results: int = DEFAULT_MAX_RESULTS,
    max_nodes: int = DEFAULT_MAX_NODES,
    minkowski_p: float = 3.0,
) -> ReducedClustering:
    """Reduce the attributes, then cluster the objects on the remaining attributes with D-PAFC.

    The attributes are reduced by :func:`reduce_attributes` (``attribute_min_size`` is its
    ``min_size``); the tolerance of the objects is then built from the reduced data with the
    same ``distance``, ``normalization`` and ``accuracy``, and :func:`vfc.dpafc` finds the
    principal allotment with fully separated clusters of ``min_size`` to ``max_size`` objects.
    """
    reduction = reduce_attributes(
        data,
        method,
        distance=distance,
        normalization=normalization,
        accuracy=accuracy,
        operator=operator,
        criterion=criterion,
        min_size=attribute_min_size,
        minkowski_p=minkowski_p,
    )
    tolerance = build_tolerance(
        reduction.data, distance=distance, normalization=normalization, accuracy=accuracy, minkowski_p=minkowski_p
    )
    ranking = dpafc(
        tolerance,
        min_size=min_size,
        max_size=max_size,
        criterion=criterion,
        max_results=max_results,
        max_nodes=max_nodes,
    )
    return ReducedClustering(reduction, ranking)


def _method_key(method: str) -> str:
    key = method.strip().lower()
    key = key.removesuffix("-dr")
    if key not in REDUCTION_METHODS:
        raise ValueError(f"Unknown reduction method: '{method}'. Valid names: {', '.join(REDUCTION_METHODS)}")
    return key


def _representative(relation: FloatArray, members: tuple[int, ...]) -> int:
    """The member with the greatest total similarity to the others; the first one on a tie."""
    if len(members) == 1:
        return members[0]
    best = members[0]
    best_score = -sys.float_info.max
    for attribute in members:
        score = 0.0
        for other in members:
            if other != attribute:
                score += relation[attribute, other]
        if score > best_score:
            best_score = score
            best = attribute
    return best

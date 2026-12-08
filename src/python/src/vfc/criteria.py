"""Criteria that rank the allotments of one class of solutions.

Both criteria of the approach are sums over the clusters of one and the same term, the
mean membership of a cluster, combined in different ways. A criterion is therefore given by
that combination; the term of a cluster depends only on its typical point and its objects
and is computed once for every candidate cluster of a level.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

__all__ = ["F1", "F2", "Criterion", "mean_membership", "resolve_criterion"]


def mean_membership(tolerance: NDArray[np.float64], center: int, members: Sequence[int]) -> float:
    """Mean similarity of the objects of a cluster to its typical point."""
    if len(members) == 0:
        return 0.0
    row = tolerance[center]
    total = 0.0
    for member in members:  # a plain left-to-right sum keeps the value reproducible
        total += float(row[member])
    return total / len(members)


@dataclass(frozen=True)
class Criterion:
    """A criterion of the form ``combine(sum of the cluster terms, c, α)``; larger is better."""

    name: str
    combine: Callable[[float, int, float], float]

    def evaluate(
        self,
        tolerance: NDArray[np.float64],
        centers: Sequence[int],
        clusters: Sequence[Sequence[int]],
        alpha: float,
    ) -> float:
        """Value of the criterion for an allotment given by typical points and clusters."""
        total = 0.0
        for center, members in zip(centers, clusters, strict=True):
            total += mean_membership(tolerance, center, members)
        return self.combine(total, len(centers), alpha)


F1 = Criterion("F1", lambda total, cluster_count, alpha: total - alpha * cluster_count)
"""Sum of the mean memberships of the clusters minus ``α·c``."""

F2 = Criterion("F2", lambda total, cluster_count, alpha: total / cluster_count if cluster_count else 0.0)
"""Mean over the clusters of their mean memberships."""

_BY_NAME = {"f1": F1, "f2": F2}


def resolve_criterion(criterion: str | Criterion) -> Criterion:
    """The criterion for a name (``f1`` or ``f2``), or the given criterion itself."""
    if isinstance(criterion, Criterion):
        return criterion
    found = _BY_NAME.get(criterion.strip().lower())
    if found is None:
        raise ValueError(f"Unknown criterion: '{criterion}'. Valid names: f1, f2")
    return found

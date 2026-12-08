"""Results of the clustering algorithms."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import overload

import numpy as np
from numpy.typing import NDArray

__all__ = ["Allotment", "Ranking", "SearchStats", "ThresholdPair"]


@dataclass(frozen=True, eq=False)
class Allotment:
    """An allotment of the objects among fuzzy clusters at one threshold.

    Objects and clusters are numbered from zero. ``centers[l]`` is the typical point of
    cluster ``l`` and ``clusters[l]`` the ascending indices of its objects; an object may
    belong to several clusters. ``membership[i, l]`` is the similarity of object ``i`` to the
    typical point of cluster ``l`` when the object belongs to the cluster, and zero otherwise.
    """

    alpha: float
    centers: tuple[int, ...]
    clusters: tuple[tuple[int, ...], ...]
    membership: NDArray[np.float64] = field(repr=False)
    score: float
    criterion: str
    tiebreaker: float | None = None
    """Sum of the distances from the typical points to the centres of their clusters; the
    smaller, the more compact the allotment. Set by the algorithms that work on a closure."""
    beta: float | None = None
    """Intuitionistic algorithms: the threshold on the non-membership degrees."""
    nonmembership: NDArray[np.float64] | None = field(default=None, repr=False)
    """Intuitionistic algorithms: non-membership degrees, objects by clusters."""
    intersection_bound: int | None = None
    """Intuitionistic algorithms: the bound on shared objects under which the allotment was built."""

    @property
    def cluster_count(self) -> int:
        return len(self.centers)

    @property
    def object_count(self) -> int:
        return int(self.membership.shape[0])

    @property
    def sizes(self) -> tuple[int, ...]:
        """Number of objects of every cluster."""
        return tuple(len(members) for members in self.clusters)

    @property
    def intersection_count(self) -> int:
        """Number of objects that belong to more than one cluster."""
        return int((self._coverage() > 1).sum())

    @property
    def labels(self) -> NDArray[np.intp]:
        """Hard assignment: for every object the cluster where its membership is largest.

        An object of an intersection area goes to the first of its clusters with the largest
        membership. An object that belongs to no cluster gets ``-1``.
        """
        best = np.full(self.object_count, -np.inf)
        labels = np.full(self.object_count, -1, dtype=np.intp)
        for cluster, members in enumerate(self.clusters):
            for member in members:
                degree = self.membership[member, cluster]
                if degree > best[member]:
                    best[member] = degree
                    labels[member] = cluster
        return labels

    def has_same_clusters(self, other: Allotment) -> bool:
        """True when both allotments consist of the same sets of objects.

        The typical points, and so the membership degrees, may differ.
        """
        return sorted(self.clusters) == sorted(other.clusters)

    def sort_key(self) -> tuple[float, float, float, int, tuple[int, ...]]:
        """Key of the total order of allotments, best first.

        A larger value of the criterion comes first, then a smaller tie-breaker, a higher
        threshold, fewer clusters and, last, the smaller indices of the typical points.
        """
        tiebreaker = 0.0 if self.tiebreaker is None else self.tiebreaker
        return (-self.score, tiebreaker, -self.alpha, self.cluster_count, self.centers)

    def _coverage(self) -> NDArray[np.intp]:
        coverage = np.zeros(self.object_count, dtype=np.intp)
        for members in self.clusters:
            coverage[list(members)] += 1
        return coverage


@dataclass(frozen=True)
class ThresholdPair:
    """A pair of thresholds of an intuitionistic fuzzy tolerance that admits an allotment.

    ``on_frontier`` is true when no other such pair is at least as loose in both thresholds.
    """

    alpha: float
    beta: float
    cluster_count: int
    on_frontier: bool


@dataclass
class SearchStats:
    """What a combination search did.

    When ``budget_exhausted`` is true the search was cut short by its node budget: the
    allotments returned are the best found so far, not necessarily the best that exist.
    """

    nodes_visited: int = 0
    budget_exhausted: bool = False
    levels_total: int = 0
    levels_searched: int = 0
    admissible_pairs: tuple[ThresholdPair, ...] = ()
    """Order-free intuitionistic search only: the pairs of thresholds at which a fully
    separated allotment exists."""


class Ranking(Sequence[Allotment]):
    """Allotments of one class of solutions, best first, with the statistics of the search.

    It behaves as a read-only sequence: ``ranking[0]`` is the best allotment, and an empty
    ranking, which is false in a condition, means that no allotment exists.
    """

    def __init__(self, allotments: Sequence[Allotment] = (), stats: SearchStats | None = None) -> None:
        self._allotments = tuple(allotments)
        self.stats = stats if stats is not None else SearchStats()

    @overload
    def __getitem__(self, index: int) -> Allotment: ...
    @overload
    def __getitem__(self, index: slice) -> tuple[Allotment, ...]: ...
    def __getitem__(self, index: int | slice) -> Allotment | tuple[Allotment, ...]:
        return self._allotments[index]

    def __len__(self) -> int:
        return len(self._allotments)

    def __iter__(self) -> Iterator[Allotment]:
        return iter(self._allotments)

    def __repr__(self) -> str:
        return f"Ranking({len(self._allotments)} allotments, {self.stats})"

    @property
    def best(self) -> Allotment | None:
        """The best allotment, or ``None`` when there is none."""
        return self._allotments[0] if self._allotments else None

    def describe_tie(self) -> str | None:
        """A sentence about the allotments that share the best value of the criterion; ``None`` without a tie."""
        if len(self) < 2:
            return None
        best = self[0]
        tied = [
            allotment
            for allotment in self
            if allotment.cluster_count == best.cluster_count
            and allotment.score == best.score
            and allotment.tiebreaker == best.tiebreaker
        ]
        if len(tied) < 2:
            return None
        if all(best.has_same_clusters(allotment) for allotment in tied):
            return (
                f"{len(tied)} choices of typical points share the largest value of the criterion; "
                "the clusters are the same."
            )
        return f"{len(tied)} allotments share the largest value of the criterion; the result is not unique."

    @property
    def is_unique(self) -> bool:
        """False when several allotments share the best value of the criterion and tie-breaker."""
        if len(self._allotments) < 2:
            return True
        best, runner_up = self._allotments[0], self._allotments[1]
        return (best.score, best.tiebreaker) != (runner_up.score, runner_up.tiebreaker)

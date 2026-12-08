"""Combination search of the D-AFC family at one level of a fuzzy tolerance.

At a threshold α every object generates a candidate cluster, its α-neighbourhood. The search
looks for ``c`` candidates whose clusters cover all objects, share at most ``w`` objects and
do not contain each other's typical points. Sets of objects are kept as Python integers
used as bit sets, so a union, an intersection and a count are single operations.

The module is internal: the public algorithms are in :mod:`vfc.relational`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .criteria import Criterion, mean_membership
from .results import Allotment, SearchStats

__all__ = ["UNBOUNDED", "Admissible", "SearchSettings", "level_powers", "scan_levels", "search_level"]

UNBOUNDED = math.inf
"""Intersection bound that drops the limit on shared objects."""

Admissible = Callable[[tuple[int, ...], tuple[tuple[int, ...], ...]], bool]
"""An extra condition on an allotment, given its typical points and clusters."""

_LEVELS_PER_BLOCK = 2048


@dataclass(frozen=True)
class SearchSettings:
    """What is fixed for all levels of one run."""

    min_size: int
    max_size: int | None
    criterion: Criterion
    max_results: int
    max_nodes: int
    accept: Admissible | None = None

    def largest_size(self, object_count: int, cluster_count: int) -> int:
        bound = object_count if self.max_size is None else self.max_size
        return min(bound, object_count - cluster_count + 1)


class _Budget:
    """Node budget of one scan: a guard against a search that would never end."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.used = 0
        self.exhausted = False


class _Collector:
    """Keeps the best ``capacity`` entries under the total order of allotments."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.entries: list[tuple[tuple, float, tuple[int, ...], tuple[tuple[int, ...], ...]]] = []
        self.worst_kept: tuple | None = None

    def add(self, key: tuple, score: float, centers: tuple[int, ...], clusters: tuple[tuple[int, ...], ...]) -> None:
        if self.worst_kept is not None and key > self.worst_kept:
            return
        self.entries.append((key, score, centers, clusters))
        if len(self.entries) >= 2 * self.capacity + 64:
            self._trim()

    def _trim(self) -> None:
        self.entries.sort(key=lambda entry: entry[0])
        del self.entries[self.capacity :]
        if len(self.entries) == self.capacity:
            self.worst_kept = self.entries[-1][0]

    def drain(self) -> list[tuple[tuple, float, tuple[int, ...], tuple[tuple[int, ...], ...]]]:
        self._trim()
        return self.entries


def level_powers(sorted_rows: NDArray[np.float64], alphas: NDArray[np.float64]) -> NDArray[np.int64]:
    """Sizes of the α-neighbourhoods of all objects at several thresholds.

    ``sorted_rows`` holds every row of the relation in ascending order; the result has one
    row per threshold and one column per object.
    """
    object_count = sorted_rows.shape[0]
    powers = np.empty((alphas.size, object_count), dtype=np.int64)
    for index in range(object_count):
        powers[:, index] = object_count - np.searchsorted(sorted_rows[index], alphas, side="left")
    return powers


def scan_levels(
    tolerance: NDArray[np.float64],
    alphas: NDArray[np.float64],
    cluster_count: int,
    bound: float,
    settings: SearchSettings,
    stats: SearchStats,
) -> list[Allotment]:
    """Best allotments among ``cluster_count`` clusters over the given levels."""
    object_count = tolerance.shape[0]
    sorted_rows = np.sort(tolerance, axis=1)
    largest_size = settings.largest_size(object_count, cluster_count)
    collector = _Collector(settings.max_results)
    budget = _Budget(settings.max_nodes)
    searched = 0

    for start in range(0, alphas.size, _LEVELS_PER_BLOCK):
        block = alphas[start : start + _LEVELS_PER_BLOCK]
        powers = level_powers(sorted_rows, block)
        candidate = (powers >= settings.min_size) & (powers <= largest_size)
        strongest = np.where(candidate, powers, 0).max(axis=1)
        feasible = (candidate.sum(axis=1) >= cluster_count) & (strongest * cluster_count >= object_count)
        if bound != UNBOUNDED:
            weakest = np.where(candidate, powers, object_count + 1).min(axis=1)
            feasible &= weakest * cluster_count - object_count <= bound
        for position in np.flatnonzero(feasible):
            if budget.exhausted:
                break
            level = _Level.create(tolerance, float(block[position]), powers[position], cluster_count, bound, settings)
            if level is None:
                continue
            searched += 1
            level.search(collector, budget)

    stats.nodes_visited += budget.used
    stats.budget_exhausted |= budget.exhausted
    stats.levels_total += int(alphas.size)
    stats.levels_searched += searched
    return _assemble(tolerance, collector, settings.criterion)


def search_level(
    tolerance: NDArray[np.float64],
    alpha: float,
    cluster_count: int,
    bound: float,
    settings: SearchSettings,
    stats: SearchStats,
) -> list[Allotment]:
    """Best allotments among ``cluster_count`` clusters at one threshold."""
    powers = (tolerance >= alpha).sum(axis=1)
    collector = _Collector(settings.max_results)
    budget = _Budget(settings.max_nodes)
    level = _Level.create(tolerance, alpha, powers, cluster_count, bound, settings)
    if level is not None:
        level.search(collector, budget)
    stats.nodes_visited += budget.used
    stats.budget_exhausted |= budget.exhausted
    stats.levels_total += 1
    stats.levels_searched += 0 if level is None else 1
    return _assemble(tolerance, collector, settings.criterion)


class _Level:
    """One threshold with the candidate clusters that pass the structural tests."""

    def __init__(
        self,
        tolerance: NDArray[np.float64],
        alpha: float,
        candidates: NDArray[np.intp],
        powers: list[int],
        cluster_count: int,
        bound: float,
        settings: SearchSettings,
    ) -> None:
        self.tolerance = tolerance
        self.alpha = alpha
        self.candidates = candidates
        self.powers = powers
        self.cluster_count = cluster_count
        self.bound = bound
        self.settings = settings

    @staticmethod
    def create(
        tolerance: NDArray[np.float64],
        alpha: float,
        all_powers: NDArray[np.integer],
        cluster_count: int,
        bound: float,
        settings: SearchSettings,
    ) -> _Level | None:
        """The level, or ``None`` when it cannot hold an allotment for the given bound."""
        object_count = tolerance.shape[0]
        largest_size = settings.largest_size(object_count, cluster_count)
        candidates = np.flatnonzero((all_powers >= settings.min_size) & (all_powers <= largest_size))
        if candidates.size < cluster_count:
            return None
        powers = [int(power) for power in all_powers[candidates]]
        if max(powers) * cluster_count < object_count:
            return None  # even the largest candidate clusters cannot cover all objects
        if bound != UNBOUNDED:
            if min(powers) * cluster_count - object_count > bound:
                return None  # every choice of clusters shares more objects than admitted
            if not _power_sum_feasible(powers, object_count, cluster_count, int(bound)):
                return None
        return _Level(tolerance, alpha, candidates, powers, cluster_count, bound, settings)

    def search(self, collector: _Collector, budget: _Budget) -> None:
        tolerance, alpha, settings = self.tolerance, self.alpha, self.settings
        candidates, powers, cluster_count = self.candidates, self.powers, self.cluster_count
        object_count = tolerance.shape[0]
        candidate_count = len(powers)
        bounded = self.bound != UNBOUNDED
        bound = int(self.bound) if bounded else 0

        in_cluster = tolerance[candidates] >= alpha  # candidates by objects
        cuts = _rows_as_bitsets(in_cluster)
        everything = (1 << object_count) - 1

        # Two candidates clash when they cannot be typical points together: one lies in the
        # cluster of the other, or, for fully separated clusters, their clusters meet at all.
        if bounded and bound == 0:
            counts = in_cluster.astype(np.int32)
            clashes = (counts @ counts.T) > 0
        else:
            clashes = in_cluster[:, candidates].copy()
        np.fill_diagonal(clashes, True)
        compatible = [~clash for clash in _rows_as_bitsets(clashes)]

        suffix_largest = [0] * (candidate_count + 1)
        for position in range(candidate_count - 1, -1, -1):
            suffix_largest[position] = max(powers[position], suffix_largest[position + 1])

        # reachable[position][picks]: the sums of the powers of `picks` candidates taken from
        # `position` onwards, as a bit set. The powers of the clusters of an allotment add up
        # to a value in [n, n + (c − 1)·w].
        largest_sum = min(object_count + (cluster_count - 1) * bound, cluster_count * object_count)
        reachable: list[list[int]] | None = None
        if bounded:
            sum_mask = (1 << (largest_sum + 1)) - 1
            row = [1] + [0] * (cluster_count - 1)
            reachable = [row]
            for position in range(candidate_count - 1, -1, -1):
                shifted = [1] + [
                    row[picks] | ((row[picks - 1] << powers[position]) & sum_mask) for picks in range(1, cluster_count)
                ]
                reachable.append(shifted)
                row = shifted
            reachable.reverse()

        members_of: list[tuple[int, ...] | None] = [None] * candidate_count
        term_of: list[float | None] = [None] * candidate_count
        criterion, accept = settings.criterion, settings.accept
        chosen = [0] * cluster_count

        def record() -> None:
            centers = tuple(int(candidates[position]) for position in chosen)
            clusters = []
            total = 0.0
            for position in chosen:
                members = members_of[position]
                if members is None:
                    members = members_of[position] = tuple(np.flatnonzero(in_cluster[position]).tolist())
                clusters.append(members)
            cluster_sets = tuple(clusters)
            if accept is not None and not accept(centers, cluster_sets):
                return
            for position in chosen:
                term = term_of[position]
                if term is None:
                    term = term_of[position] = mean_membership(
                        tolerance, int(candidates[position]), members_of[position]
                    )
                total += term
            score = criterion.combine(total, cluster_count, alpha)
            collector.add((-score, -alpha, cluster_count, centers), score, centers, cluster_sets)

        def descend(depth: int, first: int, covered: int, shared: int, power_sum: int, available: int) -> None:
            if budget.used >= budget.limit:
                budget.exhausted = True
                return
            budget.used += 1
            remaining = cluster_count - depth
            last_start = candidate_count - remaining
            covered_count = covered.bit_count()
            pending = (available >> first) << first
            while pending:
                lowest = pending & -pending
                pending ^= lowest
                position = lowest.bit_length() - 1
                if position > last_start:
                    return
                if covered_count + remaining * suffix_largest[position] < object_count:
                    return  # the largest remaining clusters cannot complete the cover
                new_sum = power_sum + powers[position]
                if reachable is not None:
                    if new_sum > largest_sum:
                        continue
                    least = max(0, object_count - new_sum)
                    window = (1 << (largest_sum - new_sum - least + 1)) - 1
                    if not (reachable[position + 1][remaining - 1] >> least) & window:
                        continue
                cut = cuts[position]
                new_shared = shared | (covered & cut)
                if bounded and new_shared.bit_count() > bound:
                    continue
                chosen[depth] = position
                if remaining == 1:
                    if covered | cut == everything:
                        record()
                elif not budget.exhausted:
                    descend(
                        depth + 1,
                        position + 1,
                        covered | cut,
                        new_shared,
                        new_sum,
                        available & compatible[position],
                    )

        descend(0, 0, 0, 0, 0, (1 << candidate_count) - 1)


def _power_sum_feasible(powers: Sequence[int], object_count: int, cluster_count: int, bound: int) -> bool:
    """True when some ``cluster_count`` of the powers add up to a value in [n, n + (c − 1)·w]."""
    largest_sum = min(object_count + (cluster_count - 1) * bound, cluster_count * object_count)
    sum_mask = (1 << (largest_sum + 1)) - 1
    reachable = [1] + [0] * cluster_count
    occurrences: dict[int, int] = {}
    for power in powers:
        if occurrences.get(power, 0) == cluster_count:
            continue  # more copies of one power than clusters change nothing
        occurrences[power] = occurrences.get(power, 0) + 1
        for picks in range(cluster_count, 0, -1):
            reachable[picks] |= (reachable[picks - 1] << power) & sum_mask
    return reachable[cluster_count] >> object_count != 0


def _rows_as_bitsets(rows: NDArray[np.bool_]) -> list[int]:
    """Every row of a boolean matrix as an integer whose bit ``j`` is the entry of column ``j``."""
    packed = np.packbits(rows, axis=1, bitorder="little")
    return [int.from_bytes(row.tobytes(), "little") for row in packed]


def _assemble(tolerance: NDArray[np.float64], collector: _Collector, criterion: Criterion) -> list[Allotment]:
    object_count = tolerance.shape[0]
    allotments = []
    for key, score, centers, clusters in collector.drain():
        membership = np.zeros((object_count, len(centers)))
        for cluster, (center, members) in enumerate(zip(centers, clusters, strict=True)):
            index = list(members)
            membership[index, cluster] = tolerance[center, index]
        allotments.append(Allotment(-key[1], centers, clusters, membership, score, criterion.name))
    return allotments

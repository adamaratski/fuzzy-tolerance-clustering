"""Clustering of large data sets through interval-valued representatives.

A large data set is first partitioned into about √n classes by k-means. Every class becomes
one interval-valued object: for each attribute the interval from the smallest to the largest
value among the members of the class. A fuzzy tolerance between these intervals is built (by
default the complement of the normalised Euclidean distance of Burillo and Bustince), a
relational algorithm clusters it, and every original object takes the memberships of the
interval vector of its class.

>>> result = cluster_large_data(data, lambda tolerance: vfc.dafc(tolerance, 3))
>>> result.representatives.count
12
>>> result.best.clusters
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..results import Allotment, Ranking
from ..tolerance import normalize, quantize, snap_levels

__all__ = [
    "IntervalRepresentatives",
    "LargeDataResult",
    "build_representatives",
    "burillo_bustince_tolerance",
    "carry_to_objects",
    "cluster_large_data",
    "kmeans_partition",
    "reduce_to_representatives",
    "representative_count",
]

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.intp]
Clusterer = Callable[[FloatArray], Ranking]
"""A relational algorithm as a function of the fuzzy tolerance, such as ``lambda tolerance: vfc.dafc(tolerance, 3)``."""
ToleranceBuilder = Callable[[FloatArray, FloatArray], FloatArray]
"""Builds the tolerance between interval-valued objects from the matrices of their lower and upper bounds."""

_ZERO_RANGE = 1e-12
_PARTITION_NORMALIZATIONS = ("none", "minmax", "max")


@dataclass(frozen=True, eq=False)
class IntervalRepresentatives:
    """The interval-valued objects that stand for the classes of a partition.

    ``class_of_object[i]`` is the 0-based class of object ``i`` and ``class_members[c]`` the
    ascending objects of class ``c``. ``lower`` and ``upper`` hold, one row per class, the
    smallest and the largest value of every attribute among the members of the class.
    """

    class_of_object: IntArray
    class_members: tuple[tuple[int, ...], ...]
    lower: FloatArray
    upper: FloatArray

    @property
    def count(self) -> int:
        """Number of interval-valued objects, that is of classes."""
        return len(self.class_members)


@dataclass(frozen=True, eq=False)
class LargeDataResult:
    """The result of clustering a large data set through interval-valued representatives.

    ``tolerance`` is the fuzzy tolerance between the interval-valued objects that was
    clustered, ``representative_ranking`` the allotments of those objects as the algorithm
    ranked them, and ``ranking`` the same allotments carried over to the original objects, in
    the same order. ``ranking`` is empty when there are fewer than two representatives or the
    algorithm finds no allotment.
    """

    representatives: IntervalRepresentatives
    tolerance: FloatArray
    representative_ranking: Ranking
    ranking: Ranking

    @property
    def best(self) -> Allotment | None:
        """The best allotment of the original objects, or ``None`` when there is none."""
        return self.ranking.best


def representative_count(object_count: int) -> int:
    """The number of interval-valued objects for ``object_count`` objects: the integer part of its square root."""
    if object_count < 0:
        raise ValueError("The number of objects must not be negative.")
    return math.isqrt(object_count)


def kmeans_partition(
    data: ArrayLike,
    class_count: int,
    *,
    restarts: int = 10,
    seed: int = 0,
    max_iterations: int = 300,
) -> IntArray:
    """Hard partition of the objects (rows) by k-means with k-means++ seeding.

    The distance is the squared Euclidean distance on the data as given. Each of the
    ``restarts`` seedings draws from a pseudo-random sequence started at ``seed``, runs Lloyd's
    iteration for at most ``max_iterations`` steps, and the partition with the smallest
    within-class sum of squares is kept (the earlier one when sums are equal). The result is
    reproducible: the same data, class count, seed and restarts always give the same partition.
    Ties in the assignment go to the class with the smaller index.

    Returns the class of every object. The classes are numbered in the order of their first
    object, so equal partitions are returned as equal arrays. Fewer than ``class_count``
    classes are returned only when the data have fewer distinct objects.
    """
    values = np.asarray(data, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"Attribute data must be a table of objects by attributes, got shape {values.shape}.")
    object_count = values.shape[0]
    if object_count == 0:
        return np.zeros(0, dtype=np.intp)
    if not 1 <= class_count <= object_count:
        raise ValueError(f"The number of classes must lie in [1, {object_count}]; got {class_count}.")
    if restarts < 1:
        raise ValueError("At least one restart is needed.")
    if max_iterations < 1:
        raise ValueError("At least one iteration is needed.")
    if not np.isfinite(values).all():
        raise ValueError("Attribute data must be finite: remove or impute the missing values.")

    generator = _SeededSequence(seed)
    best_labels: IntArray | None = None
    best_sum_of_squares = math.inf
    for _restart in range(restarts):
        centres = _seed_centres(values, class_count, generator)
        labels = _iterate(values, centres, max_iterations)
        sum_of_squares = float(np.cumsum(_squared_distances(values, centres[labels]))[-1])
        if sum_of_squares < best_sum_of_squares:
            best_sum_of_squares = sum_of_squares
            best_labels = labels
    assert best_labels is not None
    return _canonical(best_labels)


def build_representatives(data: ArrayLike, class_of_object: ArrayLike) -> IntervalRepresentatives:
    """The interval vector [min, max] of every attribute over the members of every class.

    The classes are numbered 0, 1, ...; every number up to the largest must occur.
    """
    values = np.asarray(data, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"Attribute data must be a table of objects by attributes, got shape {values.shape}.")
    labels = np.asarray(class_of_object, dtype=np.intp).ravel()
    if labels.size != values.shape[0]:
        raise ValueError(f"The partition has {labels.size} entries for {values.shape[0]} objects.")
    attribute_count = values.shape[1]
    if values.shape[0] == 0:
        empty = np.zeros((0, attribute_count))
        return IntervalRepresentatives(labels.copy(), (), empty, empty.copy())
    if (labels < 0).any():
        raise ValueError("Class indices must be non-negative.")

    class_count = int(labels.max()) + 1
    members = [np.flatnonzero(labels == class_index) for class_index in range(class_count)]
    for class_index, class_members in enumerate(members):
        if class_members.size == 0:
            raise ValueError(f"Class {class_index} of the partition has no objects.")
    lower = np.empty((class_count, attribute_count))
    upper = np.empty((class_count, attribute_count))
    for class_index, class_members in enumerate(members):
        lower[class_index] = values[class_members].min(axis=0)
        upper[class_index] = values[class_members].max(axis=0)
    return IntervalRepresentatives(
        labels.copy(), tuple(tuple(class_members.tolist()) for class_members in members), lower, upper
    )


def reduce_to_representatives(
    data: ArrayLike,
    *,
    reduce: bool = True,
    representatives: int | None = None,
    partition: ArrayLike | None = None,
    partition_normalization: str = "none",
    restarts: int = 10,
    seed: int = 0,
    max_iterations: int = 300,
) -> IntervalRepresentatives:
    """The partition of the objects and the interval-valued object of every class.

    The partition is ``partition`` when given (any integer labels; the classes are
    renumbered in the order of their first object) and otherwise the k-means partition into
    ``representatives`` classes, by default the integer part of the square root of the
    number of objects. ``partition_normalization`` (``none``, ``minmax`` or ``max``) is
    applied to the data before k-means only. With ``reduce=False`` every object is its own
    class, so the intervals are degenerate.
    """
    values = np.asarray(data, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"Attribute data must be a table of objects by attributes, got shape {values.shape}.")
    object_count = values.shape[0]
    if not reduce:
        labels = np.arange(object_count, dtype=np.intp)
    elif partition is not None:
        labels = _canonical(np.asarray(partition, dtype=np.int64).ravel())
    elif object_count == 0:
        labels = np.zeros(0, dtype=np.intp)
    else:
        key = partition_normalization.strip().lower()
        if key not in _PARTITION_NORMALIZATIONS:
            raise ValueError(
                f"Unknown normalisation: '{partition_normalization}'. "
                f"Valid names: {', '.join(_PARTITION_NORMALIZATIONS)}"
            )
        class_count = representative_count(object_count) if representatives is None else representatives
        labels = kmeans_partition(
            normalize(values, key),
            min(max(class_count, 1), object_count),
            restarts=restarts,
            seed=seed,
            max_iterations=max_iterations,
        )
    return build_representatives(values, labels)


def burillo_bustince_tolerance(lower: ArrayLike, upper: ArrayLike, *, accuracy: float | None = None) -> FloatArray:
    """Tolerance between interval-valued objects: one minus their normalised Euclidean distance.

    The distance is that of Burillo and Bustince,
    ``d = sqrt(sum over attributes of ((lower_i - lower_j)² + (upper_i - upper_j)²) / (2m))``,
    on bounds normalised attribute by attribute jointly over the objects and both bounds. For
    degenerate intervals the tolerance equals that of the min-max normalised point data with
    the Euclidean distance. Values that differ by rounding noise only are merged into one level;
    with ``accuracy`` they are rounded to its multiples instead (see :func:`vfc.quantize`).
    """
    lower_bounds = np.asarray(lower, dtype=np.float64)
    upper_bounds = np.asarray(upper, dtype=np.float64)
    if lower_bounds.shape != upper_bounds.shape or lower_bounds.ndim != 2:
        raise ValueError("The matrices of lower and upper bounds must be tables of the same shape.")
    object_count, attribute_count = lower_bounds.shape

    smallest = np.minimum(lower_bounds, upper_bounds).min(axis=0) if object_count else np.zeros(attribute_count)
    largest = np.maximum(lower_bounds, upper_bounds).max(axis=0) if object_count else np.zeros(attribute_count)
    span = largest - smallest
    flat = span < _ZERO_RANGE
    safe = np.where(flat, 1.0, span)
    normalized_lower = np.where(flat, 0.0, (lower_bounds - smallest) / safe)
    normalized_upper = np.where(flat, 0.0, (upper_bounds - smallest) / safe)

    tolerance = np.eye(object_count)
    for row in range(object_count):
        lower_difference = normalized_lower[row] - normalized_lower[row + 1 :]
        upper_difference = normalized_upper[row] - normalized_upper[row + 1 :]
        squares = lower_difference * lower_difference + upper_difference * upper_difference
        if attribute_count == 0:
            distance = np.zeros(squares.shape[0])
        else:
            # a running sum adds the attributes from left to right
            distance = np.sqrt(np.cumsum(squares, axis=1)[:, -1] / (2.0 * attribute_count))
        similarity = np.clip(1.0 - distance, 0.0, 1.0)
        tolerance[row, row + 1 :] = similarity
        tolerance[row + 1 :, row] = similarity
    tolerance = snap_levels(tolerance)
    return tolerance if accuracy is None else quantize(tolerance, accuracy)


def cluster_large_data(
    data: ArrayLike,
    cluster: Clusterer,
    *,
    reduce: bool = True,
    representatives: int | None = None,
    partition: ArrayLike | None = None,
    partition_normalization: str = "none",
    restarts: int = 10,
    seed: int = 0,
    max_iterations: int = 300,
    representative_tolerance: ToleranceBuilder | None = None,
) -> LargeDataResult:
    """Cluster a large data set through interval-valued representatives.

    The objects are partitioned and replaced by interval-valued objects (see
    :func:`reduce_to_representatives`, which takes the same options), the tolerance between
    them is built, ``cluster`` turns that tolerance into a :class:`~vfc.Ranking` of
    allotments, and each allotment is carried over to the original objects (see
    :func:`carry_to_objects`).

    Parameters
    ----------
    cluster:
        The algorithm: a function from a fuzzy tolerance to a ranking, for example
        ``lambda tolerance: vfc.dafc(tolerance, 3)``. It is not called when there are fewer
        than two representatives.
    representative_tolerance:
        A function from the matrices of lower and upper bounds to the tolerance between the
        interval-valued objects. By default :func:`burillo_bustince_tolerance`.

    With ``reduce=False`` every object is its own class, and the result is that of the
    algorithm applied to the objects themselves.
    """
    values = np.asarray(data, dtype=np.float64)
    reduced = reduce_to_representatives(
        values,
        reduce=reduce,
        representatives=representatives,
        partition=partition,
        partition_normalization=partition_normalization,
        restarts=restarts,
        seed=seed,
        max_iterations=max_iterations,
    )
    build = burillo_bustince_tolerance if representative_tolerance is None else representative_tolerance
    tolerance = np.array(build(reduced.lower, reduced.upper), dtype=np.float64)
    representative_ranking = Ranking() if reduced.count < 2 else cluster(tolerance)
    normalized = normalize(values, "minmax") if representative_ranking else values
    carried = [_carry(normalized, reduced, allotment) for allotment in representative_ranking]
    return LargeDataResult(reduced, tolerance, representative_ranking, Ranking(carried, representative_ranking.stats))


def carry_to_objects(data: ArrayLike, representatives: IntervalRepresentatives, allotment: Allotment) -> Allotment:
    """Carry an allotment of the interval-valued objects over to the original objects.

    An object belongs to a cluster with the membership of its class, and the clusters consist
    of the members of their classes. The typical point of a cluster is the member of the
    typical class that is nearest (Euclidean, min-max normalised data) to the midpoint of the
    box of the class, the one with the smaller index on a tie; for a class of one object it is
    that object. Everything else (threshold, score, criterion) is kept.
    """
    values = np.asarray(data, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != representatives.class_of_object.size:
        raise ValueError("The data do not match the partition of the representatives.")
    return _carry(normalize(values, "minmax"), representatives, allotment)


def _carry(normalized: FloatArray, representatives: IntervalRepresentatives, allotment: Allotment) -> Allotment:
    class_of_object = representatives.class_of_object
    clusters = tuple(
        tuple(sorted(member for class_index in classes for member in representatives.class_members[class_index]))
        for classes in allotment.clusters
    )
    centers = tuple(
        _nearest_to_midpoint(normalized, representatives.class_members[class_index])
        for class_index in allotment.centers
    )
    nonmembership = None if allotment.nonmembership is None else allotment.nonmembership[class_of_object]
    return replace(
        allotment,
        centers=centers,
        clusters=clusters,
        membership=allotment.membership[class_of_object],
        nonmembership=nonmembership,
    )


def _nearest_to_midpoint(normalized: FloatArray, members: Sequence[int]) -> int:
    if len(members) == 1:
        return members[0]
    points = normalized[list(members)]
    midpoint = (points.min(axis=0) + points.max(axis=0)) / 2.0
    difference = points - midpoint
    distance = np.cumsum(difference * difference, axis=1)[:, -1]
    return members[int(distance.argmin())]


class _SeededSequence:
    """The pseudo-random sequence of k-means++ seeding: Knuth's subtractive generator.

    It is a fixed algorithm (55 state words, seeded from ``161803398``), written out here so that a
    seed gives the same partition on every platform and with every version of the libraries,
    which the generators of ``numpy`` do not promise.
    """

    _MODULUS = 2**31 - 1
    _SEED = 161803398

    def __init__(self, seed: int) -> None:
        modulus = self._MODULUS
        state = [0] * 56
        subtraction = modulus if seed == -(2**31) else abs(seed)
        value = self._SEED - subtraction
        state[55] = value
        previous = 1
        position = 0
        for _step in range(1, 55):
            position += 21
            if position >= 55:
                position -= 55
            state[position] = previous
            previous = value - previous
            if previous < 0:
                previous += modulus
            value = state[position]
        for _sweep in range(4):
            for index in range(1, 56):
                offset = index + 30
                if offset >= 55:
                    offset -= 55
                state[index] -= state[1 + offset]
                if state[index] < 0:
                    state[index] += modulus
        self._state = state
        self._first = 0
        self._second = 21

    def _internal_sample(self) -> int:
        first = self._first + 1
        if first >= 56:
            first = 1
        second = self._second + 1
        if second >= 56:
            second = 1
        result = self._state[first] - self._state[second]
        if result == self._MODULUS:
            result -= 1
        if result < 0:
            result += self._MODULUS
        self._state[first] = result
        self._first = first
        self._second = second
        return result

    def next_double(self) -> float:
        """The next value in [0, 1)."""
        return self._internal_sample() * (1.0 / self._MODULUS)

    def next_below(self, bound: int) -> int:
        """The next integer in [0, bound)."""
        return int(self.next_double() * bound)


def _squared_distances(points: FloatArray, centres: FloatArray) -> FloatArray:
    """Squared Euclidean distance of every row of ``points`` to the matching row (or the single row) of ``centres``."""
    difference = points - centres
    # a running sum adds the attributes from left to right
    return np.cumsum(difference * difference, axis=1)[:, -1]


def _seed_centres(values: FloatArray, class_count: int, generator: _SeededSequence) -> FloatArray:
    """k-means++ seeding: each further centre is drawn with probability proportional to D²."""
    object_count = values.shape[0]
    chosen = [generator.next_below(object_count)]
    nearest = _squared_distances(values, values[chosen[0]][None, :])
    while len(chosen) < class_count:
        total = float(np.cumsum(nearest)[-1])
        next_object = -1
        if total > 0.0:
            target = generator.next_double() * total
            positive = nearest > 0.0
            accumulated = np.cumsum(np.where(positive, nearest, 0.0))
            reached = np.flatnonzero(positive & (accumulated > target))
            next_object = int(reached[0]) if reached.size else int(np.flatnonzero(positive)[-1])
        if next_object < 0:  # every object coincides with a centre: take the first object not chosen
            next_object = next(index for index in range(object_count) if index not in chosen)
        chosen.append(next_object)
        nearest = np.minimum(nearest, _squared_distances(values, values[next_object][None, :]))
    return values[chosen].copy()


def _iterate(values: FloatArray, centres: FloatArray, max_iterations: int) -> IntArray:
    """Lloyd's iteration; the centres are updated in place."""
    object_count = values.shape[0]
    class_count = centres.shape[0]
    labels = np.full(object_count, -1, dtype=np.intp)
    for _iteration in range(max_iterations):
        to_centres = np.stack([_squared_distances(values, centre[None, :]) for centre in centres], axis=1)
        assigned = to_centres.argmin(axis=1)  # the first of the nearest centres
        changed = bool((assigned != labels).any())
        labels = assigned.astype(np.intp)

        # An empty class takes the object farthest from its own centre (ties: smaller index),
        # provided that object does not leave its class empty.
        sizes = np.bincount(labels, minlength=class_count)
        for class_index in range(class_count):
            if sizes[class_index] > 0:
                continue
            distance = _squared_distances(values, centres[labels])
            distance = np.where(sizes[labels] >= 2, distance, 0.0)
            farthest = int(distance.argmax())
            if distance[farthest] <= 0.0:  # all objects coincide with their centres
                continue
            sizes[labels[farthest]] -= 1
            labels[farthest] = class_index
            sizes[class_index] = 1
            changed = True

        if not changed:
            break
        for class_index in range(class_count):
            if sizes[class_index] == 0:
                continue
            members = values[labels == class_index]
            # a running sum adds the members in the order of the objects
            centres[class_index] = np.cumsum(members, axis=0)[-1] / sizes[class_index]
    return labels


def _canonical(labels: NDArray[np.integer]) -> IntArray:
    """Renumber the classes in the order of their first object."""
    numbering: dict[int, int] = {}
    result = np.empty(labels.size, dtype=np.intp)
    for object_index, label in enumerate(labels.tolist()):
        result[object_index] = numbering.setdefault(label, len(numbering))
    return result

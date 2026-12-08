"""Transitive approximation of a fuzzy tolerance by an aggregation operator (TAGA).

The approximation is a fuzzy equivalence built from the tolerance level by level: the
objects linked at the current largest level form a group, the values inside the group are
replaced by one aggregated value, and so are the values that join an outside object to the
group. The operator decides how far the result moves from the tolerance: the maximum gives
the transitive closure, the minimum the coarsest result, the means lie in between.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .tolerance import LEVEL_TOLERANCE, snap_levels

__all__ = ["OPERATORS", "TransitiveApproximation", "relation_distance", "transitive_approximation"]

FloatArray = NDArray[np.float64]
Aggregate = Callable[[FloatArray], FloatArray]
"""Aggregates every row of a table of values sorted in ascending order."""


def _mean(sorted_rows: FloatArray) -> FloatArray:
    # a running sum adds the values from left to right, which keeps the result reproducible
    return np.cumsum(sorted_rows, axis=1)[:, -1] / sorted_rows.shape[1]


def _median(sorted_rows: FloatArray) -> FloatArray:
    count = sorted_rows.shape[1]
    if count % 2 == 1:
        return sorted_rows[:, count // 2]
    return (sorted_rows[:, count // 2 - 1] + sorted_rows[:, count // 2]) / 2.0


OPERATORS: dict[str, Aggregate] = {
    "max": lambda sorted_rows: sorted_rows[:, -1],
    "min": lambda sorted_rows: sorted_rows[:, 0],
    "mean": _mean,
    "median": _median,
    "umedian": lambda sorted_rows: sorted_rows[:, sorted_rows.shape[1] // 2],
    "dmedian": lambda sorted_rows: sorted_rows[:, (sorted_rows.shape[1] - 1) // 2],
}
"""The aggregation operators by name, in the order in which ``auto`` tries them."""

_ALIASES = {
    "maximum": "max",
    "minimum": "min",
    "uppermedian": "umedian",
    "lowermedian": "dmedian",
    "automatic": "auto",
    "": "auto",
}


@dataclass(frozen=True)
class TransitiveApproximation:
    """A transitive approximation of a tolerance."""

    relation: FloatArray = field(repr=False)
    operator: str
    """Name of the operator that built the approximation."""
    distance: float
    """Distance of the approximation from the tolerance; see :func:`relation_distance`."""


def relation_distance(first: ArrayLike, second: ArrayLike) -> float:
    """Sum of the absolute differences of two relations over all ordered pairs of objects."""
    first_values = np.asarray(first, dtype=np.float64)
    second_values = np.asarray(second, dtype=np.float64)
    if first_values.shape != second_values.shape:
        raise ValueError("The relations have different sizes.")
    upper = np.triu_indices(first_values.shape[0], 1)
    differences = np.abs(first_values[upper] - second_values[upper])
    return 2.0 * float(np.cumsum(differences)[-1]) if differences.size else 0.0


def transitive_approximation(
    tolerance: ArrayLike,
    operator: str = "auto",
    *,
    tie_tolerance: float = LEVEL_TOLERANCE,
) -> TransitiveApproximation:
    """Transitive approximation of a fuzzy tolerance.

    ``operator`` is ``max``, ``min``, ``mean``, ``median``, ``umedian`` (upper median),
    ``dmedian`` (lower median) or ``auto``: the operator whose approximation is nearest to
    the tolerance, the earlier one in that list when two are equally near.
    """
    if tie_tolerance < 0.0:
        raise ValueError("The tie tolerance must not be negative.")
    values = np.array(tolerance, dtype=np.float64)
    key = operator.strip().lower()
    key = _ALIASES.get(key, key)
    if key != "auto":
        if key not in OPERATORS:
            raise ValueError(
                f"Unknown TAGA operator: '{operator}'. Valid names: auto, max, min, mean, median, umedian, dmedian"
            )
        relation = _approximate(values, OPERATORS[key], tie_tolerance)
        return TransitiveApproximation(relation, key, relation_distance(values, relation))

    best: TransitiveApproximation | None = None
    for name, aggregate in OPERATORS.items():
        relation = _approximate(values, aggregate, tie_tolerance)
        distance = relation_distance(values, relation)
        if best is None or distance < best.distance - tie_tolerance:
            best = TransitiveApproximation(relation, name, distance)
    assert best is not None
    return best


def _approximate(tolerance: FloatArray, aggregate: Aggregate, tie_tolerance: float) -> FloatArray:
    object_count = tolerance.shape[0]
    relation = tolerance.copy()
    # is_open[second, first] for first < second: the value of the pair is not final yet
    is_open = np.tril(np.ones((object_count, object_count), dtype=bool), -1)
    open_count = object_count * (object_count - 1) // 2
    iteration_limit = 50 * object_count * object_count + 1000
    iteration = 0

    while open_count > 0:
        if iteration > iteration_limit:
            raise RuntimeError("The transitive approximation did not terminate.")
        iteration += 1

        # 1. the level λ and the seed: the first open pair with the largest value, the pairs
        #    being read by their second object and then by their first
        seed = int(np.where(is_open, relation, -np.inf).argmax())
        seed_second, seed_first = divmod(seed, object_count)
        level = relation[seed_first, seed_second]

        # 2. the group: everything linked to the seed through values equal to λ
        in_group = np.zeros(object_count, dtype=bool)
        in_group[[seed_first, seed_second]] = True
        frontier = [seed_first, seed_second]
        while frontier:
            linked = (np.abs(relation[frontier] - level) <= tie_tolerance).any(axis=0) & ~in_group
            in_group |= linked
            frontier = np.flatnonzero(linked).tolist()
        group = np.flatnonzero(in_group)

        # 3. aggregate the values not above λ inside the group
        first_position, second_position = np.triu_indices(group.size, 1)
        firsts, seconds = group[first_position], group[second_position]
        inside = relation[firsts, seconds]
        kept = inside <= level + tie_tolerance
        firsts, seconds = firsts[kept], seconds[kept]
        aggregated = float(aggregate(np.sort(inside[kept])[None, :])[0])
        if tie_tolerance > 0.0 and abs(aggregated - level) <= tie_tolerance:
            aggregated = level
        relation[firsts, seconds] = relation[seconds, firsts] = aggregated
        if aggregated != level:
            continue  # the pairs stay open at their new common value

        # 4. close the pairs and give every admissible outside object one value towards the group
        open_count -= int(is_open[seconds, firsts].sum())
        is_open[seconds, firsts] = False
        outside = np.flatnonzero(~in_group)
        if outside.size:
            towards_group = np.sort(relation[np.ix_(outside, group)], axis=1)
            admissible = towards_group[:, -1] <= level + tie_tolerance
            if admissible.any():
                common = aggregate(towards_group[admissible])
                rows = outside[admissible]
                relation[np.ix_(rows, group)] = common[:, None]
                relation[np.ix_(group, rows)] = common[None, :]

    return snap_levels(relation, tie_tolerance) if tie_tolerance > 0.0 else relation

"""Fuzzy tolerance relations: construction from attribute data, levels, the leap heuristic.

A fuzzy tolerance is kept as a plain square ``numpy`` array of ``float64`` with values in
[0, 1], a unit diagonal and symmetric entries. The functions of this module never modify
their arguments; each returns a new array.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "LEVEL_TOLERANCE",
    "Distance",
    "alpha_levels",
    "as_tolerance",
    "build_tolerance",
    "leap_level",
    "normalize",
    "pairwise_distances",
    "quantize",
    "snap_levels",
]

LEVEL_TOLERANCE = 1e-12
"""Values of a relation that differ by no more than this are one level."""

FloatArray = NDArray[np.float64]
Distance = Callable[[FloatArray, FloatArray], float]
"""A user-supplied distance between two objects; it must return a value in [0, 1]."""

_ZERO_RANGE = 1e-12
_SYMMETRY_TOLERANCE = 1e-9
_PAIRWISE_CELLS_PER_BLOCK = 4_000_000


def normalize(data: ArrayLike, method: str = "minmax") -> FloatArray:
    """Normalise every attribute (column) of the data.

    ``minmax`` maps a column onto [0, 1]; ``max`` divides it by its largest magnitude;
    ``none`` leaves the data as they are. A constant column becomes a column of zeros.
    """
    values = _as_data(data)
    key = method.strip().lower()
    if key == "none":
        return values.copy()
    if key == "max":
        largest = np.abs(values).max(axis=0)
        safe = np.where(largest < _ZERO_RANGE, 1.0, largest)
        return np.where(largest < _ZERO_RANGE, 0.0, values / safe)
    if key == "minmax":
        least = values.min(axis=0)
        span = values.max(axis=0) - least
        safe = np.where(span < _ZERO_RANGE, 1.0, span)
        return np.where(span < _ZERO_RANGE, 0.0, (values - least) / safe)
    raise ValueError(f"Unknown normalisation: '{method}'. Valid names: minmax, max, none")


def pairwise_distances(
    data: ArrayLike,
    distance: str | Distance = "euclidean",
    *,
    minkowski_p: float = 3.0,
) -> FloatArray:
    """Matrix of normalised distances between the rows of the data.

    Every named distance is scaled by the number of attributes, so that data normalised
    onto [0, 1] give distances in [0, 1]: ``euclidean`` is the root of the mean squared
    difference, ``squared-euclidean`` the mean squared difference, ``hamming`` and
    ``manhattan`` the mean absolute difference, ``chebyshev`` the largest absolute
    difference, ``minkowski`` the power mean of order ``minkowski_p``, ``cosine`` one minus
    the cosine of the angle between the objects.
    """
    values = _as_data(data)
    object_count, attribute_count = values.shape
    if callable(distance):
        result = np.zeros((object_count, object_count))
        for first in range(object_count):
            for second in range(first + 1, object_count):
                result[first, second] = result[second, first] = distance(values[first], values[second])
        return result

    key = distance.strip().lower()
    if key in ("squared", "euclidean2"):
        key = "squared-euclidean"
    if key == "cosine":
        return _cosine_distances(values)
    if key == "minkowski" and not minkowski_p > 0:
        raise ValueError("The order of the Minkowski distance must be positive.")
    if key not in ("euclidean", "squared-euclidean", "hamming", "manhattan", "chebyshev", "minkowski"):
        raise ValueError(
            f"Unknown distance: '{distance}'. Valid names: euclidean, squared-euclidean, "
            "hamming, manhattan, chebyshev, minkowski, cosine"
        )

    result = np.empty((object_count, object_count))
    block = max(1, _PAIRWISE_CELLS_PER_BLOCK // max(1, object_count * attribute_count))
    for start in range(0, object_count, block):
        difference = np.abs(values[start : start + block, None, :] - values[None, :, :])
        if key == "euclidean":
            part = np.sqrt((difference * difference).sum(axis=2)) / np.sqrt(attribute_count)
        elif key == "squared-euclidean":
            part = (difference * difference).sum(axis=2) / attribute_count
        elif key in ("hamming", "manhattan"):
            part = difference.sum(axis=2) / attribute_count
        elif key == "chebyshev":
            part = difference.max(axis=2)
        else:
            part = ((difference**minkowski_p).sum(axis=2) / attribute_count) ** (1.0 / minkowski_p)
        result[start : start + block] = part
    if key in ("euclidean", "squared-euclidean", "minkowski"):
        np.clip(result, 0.0, 1.0, out=result)
    return result


def build_tolerance(
    data: ArrayLike,
    *,
    distance: str | Distance = "euclidean",
    normalization: str = "minmax",
    accuracy: float | None = None,
    minkowski_p: float = 3.0,
) -> FloatArray:
    """Fuzzy tolerance of the objects (rows) of attribute data: ``T = 1 - d``.

    The attributes are normalised first. With an ``accuracy`` threshold the values of the
    relation are rounded to its multiples (see :func:`quantize`); without it the values that
    differ only by rounding noise are merged into one level (see :func:`snap_levels`).
    """
    normalized = normalize(data, normalization)
    tolerance = np.clip(1.0 - pairwise_distances(normalized, distance, minkowski_p=minkowski_p), 0.0, 1.0)
    upper = np.triu(tolerance, 1)
    tolerance = upper + upper.T
    np.fill_diagonal(tolerance, 1.0)
    if accuracy is not None:
        return quantize(tolerance, accuracy)
    return snap_levels(tolerance)


def as_tolerance(relation: ArrayLike, *, reflexive: bool = True) -> FloatArray:
    """Check that an array is a fuzzy tolerance and return it as ``float64``.

    The relation must be square, with values in [0, 1], symmetric and, unless
    ``reflexive=False``, with a unit diagonal; a ``ValueError`` names the first condition
    that fails. The array is not altered.
    """
    tolerance = np.array(relation, dtype=np.float64)
    if tolerance.ndim != 2 or tolerance.shape[0] != tolerance.shape[1]:
        raise ValueError(f"A square matrix is expected, got an array of shape {tolerance.shape}.")
    if tolerance.size == 0:
        raise ValueError("The relation is empty.")
    if not np.isfinite(tolerance).all() or tolerance.min() < 0.0 or tolerance.max() > 1.0:
        raise ValueError("The values of a fuzzy tolerance must lie in [0, 1].")
    asymmetry = np.abs(tolerance - tolerance.T)
    if asymmetry.max() > _SYMMETRY_TOLERANCE:
        row, column = np.unravel_index(int(asymmetry.argmax()), asymmetry.shape)
        raise ValueError(f"The relation is not symmetric at ({row + 1}, {column + 1}).")
    if reflexive and np.abs(np.diagonal(tolerance) - 1.0).max() > _SYMMETRY_TOLERANCE:
        raise ValueError("The relation is not reflexive: its diagonal must consist of ones.")
    return tolerance


def quantize(tolerance: ArrayLike, accuracy: float) -> FloatArray:
    """Round the values of a relation to multiples of the accuracy threshold.

    Halves are rounded away from zero. The diagonal is left as it is.
    """
    if not 0.0 < accuracy <= 1.0:
        raise ValueError("The accuracy threshold must lie in (0, 1].")
    values = np.array(tolerance, dtype=np.float64)
    scaled = values / accuracy
    steps = np.floor(scaled)
    steps += scaled - steps >= 0.5
    result = np.clip(steps * accuracy, 0.0, 1.0)
    np.fill_diagonal(result, np.diagonal(values))
    return result


def snap_levels(tolerance: ArrayLike, level_tolerance: float = LEVEL_TOLERANCE) -> FloatArray:
    """Merge the values of a relation that differ only by rounding noise.

    The off-diagonal values are sorted; neighbours that are no further apart than
    ``level_tolerance`` belong to one group, and every value of a group is replaced by the
    smallest one. A chain of close values is therefore one level.
    """
    values = np.array(tolerance, dtype=np.float64)
    size = values.shape[0]
    if level_tolerance <= 0.0 or size < 2:
        return values
    distinct = np.unique(values[np.triu_indices(size, 1)])
    if distinct.size < 2:
        return values
    starts_group = np.concatenate(([True], np.diff(distinct) > level_tolerance))
    if starts_group.all():
        return values
    representative = distinct[starts_group][np.cumsum(starts_group) - 1]
    position = np.minimum(np.searchsorted(distinct, values), distinct.size - 1)
    return np.where(distinct[position] == values, representative[position], values)


def alpha_levels(tolerance: ArrayLike) -> FloatArray:
    """Distinct values of a relation strictly between 0 and 1, in descending order."""
    values = np.asarray(tolerance, dtype=np.float64)
    upper = values[np.triu_indices(values.shape[0], 1)]
    return np.unique(upper[(upper > 0.0) & (upper < 1.0)])[::-1].copy()


def leap_level(
    levels: ArrayLike,
    form: Literal["difference", "ratio"] = "difference",
) -> float | None:
    """Threshold chosen by the leap heuristic from the levels of a relation.

    The levels may come in any order. The largest leap between neighbouring levels is found
    (as a difference, or as one minus the ratio of the lower level to the upper one) and the
    upper level of that leap is returned; of equal leaps the lowest one wins. ``None`` is
    returned when there are no levels.
    """
    if form not in ("difference", "ratio"):
        raise ValueError(f"Unknown form of the leap: '{form}'. Valid names: difference, ratio")
    ascending = np.sort(np.asarray(levels, dtype=np.float64).ravel())
    if ascending.size == 0:
        return None
    if ascending.size == 1:
        return float(ascending[0])
    largest_leap = -np.inf
    best = 1
    for index in range(1, ascending.size):
        if form == "difference":
            leap = ascending[index] - ascending[index - 1]
        else:
            leap = 1.0 - ascending[index - 1] / ascending[index]
        if leap > largest_leap + LEVEL_TOLERANCE:
            largest_leap = leap
            best = index
    return float(ascending[best])


def _as_data(data: ArrayLike) -> FloatArray:
    values = np.asarray(data, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError(
            f"Attribute data must be a non-empty table of objects by attributes, got shape {values.shape}."
        )
    if not np.isfinite(values).all():
        raise ValueError("Attribute data must be finite: remove or impute the missing values.")
    return values


def _cosine_distances(values: FloatArray) -> FloatArray:
    norms = np.sqrt((values * values).sum(axis=1))
    degenerate = norms < _ZERO_RANGE
    safe = np.where(degenerate, 1.0, norms)
    similarity = (values @ values.T) / np.outer(safe, safe)
    result = np.clip(1.0 - similarity, 0.0, 1.0)
    result[degenerate, :] = 0.0
    result[:, degenerate] = 0.0
    return result

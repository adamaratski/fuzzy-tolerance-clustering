"""Fuzzy operators: triangular norms and conorms, implication and defuzzification.

Every operator is chosen by name. A triangular norm (t-norm) is the fuzzy AND, a triangular
conorm (s-norm) the fuzzy OR and the aggregation of rule outputs. The norms, like the
implication, work on single numbers and on arrays of degrees alike.

>>> t_norm("product", 0.5, 0.4)
0.2
>>> s_norm("probabilistic-sum", 0.5, 0.5)
0.75
>>> grid = np.linspace(0.0, 1.0, 101)
>>> defuzzify("centroid", grid, np.minimum(grid, 1.0 - grid))
0.5
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "DEFUZZIFICATIONS",
    "IMPLICATIONS",
    "S_NORMS",
    "T_NORMS",
    "defuzzify",
    "dual_s_norm",
    "implication",
    "s_norm",
    "t_norm",
]

T_NORMS = ("minimum", "product", "lukasiewicz", "einstein", "drastic")
"""Names of the t-norms: ``min(a, b)``, ``a*b``, ``max(0, a + b - 1)``, ``ab / (2 - (a + b - ab))`` and
the drastic norm (``b`` if ``a = 1``, ``a`` if ``b = 1``, otherwise 0)."""

S_NORMS = ("maximum", "probabilistic-sum", "bounded-sum", "einstein", "drastic")
"""Names of the s-norms: ``max(a, b)``, ``a + b - ab``, ``min(1, a + b)``, ``(a + b) / (1 + ab)`` and
the drastic conorm (``b`` if ``a = 0``, ``a`` if ``b = 0``, otherwise 1)."""

IMPLICATIONS = ("minimum", "product")
"""Names of the implications of a Mamdani rule: clipping the consequent at the firing strength
(``min``) or scaling it by the firing strength (``product``)."""

DEFUZZIFICATIONS = ("centroid", "bisector", "mean-of-maximum", "smallest-of-maximum", "largest-of-maximum")
"""Names of the defuzzification methods of a sampled output set."""

_MAXIMUM_TOLERANCE = 1e-12

_Operator = Callable[[Any, Any], Any]

_T_NORM_FUNCTIONS: dict[str, _Operator] = {
    "minimum": np.minimum,
    "product": np.multiply,
    "lukasiewicz": lambda left, right: np.maximum(0.0, left + right - 1.0),
    "einstein": lambda left, right: left * right / (2.0 - (left + right - left * right)),
    "drastic": lambda left, right: np.where(left == 1, right, np.where(right == 1, left, 0.0)),
}

_S_NORM_FUNCTIONS: dict[str, _Operator] = {
    "maximum": np.maximum,
    "probabilistic-sum": lambda left, right: left + right - left * right,
    "bounded-sum": lambda left, right: np.minimum(1.0, left + right),
    "einstein": lambda left, right: (left + right) / (1.0 + left * right),
    "drastic": lambda left, right: np.where(left == 0, right, np.where(right == 0, left, 1.0)),
}

_IMPLICATION_FUNCTIONS: dict[str, _Operator] = {
    "minimum": np.minimum,
    "product": np.multiply,
}

_DUAL_S_NORMS = {
    "minimum": "maximum",
    "product": "probabilistic-sum",
    "lukasiewicz": "bounded-sum",
    "einstein": "einstein",
    "drastic": "drastic",
}


def _check_name(name: str, valid: tuple[str, ...], what: str) -> None:
    if name not in valid:
        raise ValueError(f"Unknown {what}: '{name}'. Valid names: {', '.join(valid)}")


def _apply(function: _Operator, left: ArrayLike, right: ArrayLike) -> float | NDArray[np.float64]:
    result = np.asarray(function(np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)))
    return float(result) if result.ndim == 0 else result


def t_norm(name: str, left: ArrayLike, right: ArrayLike) -> float | NDArray[np.float64]:
    """The t-norm ``name`` of two degrees (or two arrays of degrees)."""
    _check_name(name, T_NORMS, "t-norm")
    return _apply(_T_NORM_FUNCTIONS[name], left, right)


def s_norm(name: str, left: ArrayLike, right: ArrayLike) -> float | NDArray[np.float64]:
    """The s-norm ``name`` of two degrees (or two arrays of degrees)."""
    _check_name(name, S_NORMS, "s-norm")
    return _apply(_S_NORM_FUNCTIONS[name], left, right)


def implication(name: str, firing: ArrayLike, membership: ArrayLike) -> float | NDArray[np.float64]:
    """The consequent set shaped by a firing strength: the implication ``name`` of the firing
    strength and the degrees of membership of the consequent."""
    _check_name(name, IMPLICATIONS, "implication")
    return _apply(_IMPLICATION_FUNCTIONS[name], firing, membership)


def dual_s_norm(name: str) -> str:
    """The name of the s-norm dual to the t-norm ``name``: ``S(a, b) = 1 - T(1 - a, 1 - b)``."""
    _check_name(name, T_NORMS, "t-norm")
    return _DUAL_S_NORMS[name]


def defuzzify(method: str, grid: ArrayLike, memberships: ArrayLike) -> float:
    """Defuzzify a sampled membership function ``memberships[k] = mu(grid[k])``.

    ``grid`` is increasing and uniformly spaced. The result is NaN when the function is zero
    everywhere (no rule fired). The centroid is the centre of gravity, the bisector the point
    that halves the area, and the mean, smallest and largest of maximum are taken over the
    points where the function attains its height.
    """
    _check_name(method, DEFUZZIFICATIONS, "defuzzification method")
    points = np.asarray(grid, dtype=np.float64)
    degrees = np.asarray(memberships, dtype=np.float64)
    if points.shape != degrees.shape or points.ndim != 1:
        raise ValueError("The grid and the memberships must be one-dimensional arrays of the same length.")
    if points.size == 0:
        return float("nan")
    height = float(degrees.max())
    if not height > 0:
        return float("nan")
    if method == "centroid":
        return _centroid(points, degrees)
    if method == "bisector":
        return _bisector(points, degrees)
    plateau = np.flatnonzero(degrees >= height - _MAXIMUM_TOLERANCE)
    if method == "smallest-of-maximum":
        return float(points[plateau[0]])
    if method == "largest-of-maximum":
        return float(points[plateau[-1]])
    return float(np.sum(points[plateau]) / plateau.size)


def _segment_areas(points: NDArray[np.float64], degrees: NDArray[np.float64]) -> NDArray[np.float64]:
    """Areas of the trapezoids under the sampled function between consecutive grid points."""
    return np.diff(points) * (degrees[1:] + degrees[:-1]) / 2


def _centroid(points: NDArray[np.float64], degrees: NDArray[np.float64]) -> float:
    # trapezoidal rule for the integrals of y*mu and mu; exact for a piecewise linear function at its break points
    steps = np.diff(points)
    area = float(np.sum(steps * (degrees[1:] + degrees[:-1]) / 2))
    moment = float(np.sum(steps * (points[1:] * degrees[1:] + points[:-1] * degrees[:-1]) / 2))
    return moment / area if area > 0 else float(points[np.argmax(degrees)])


def _bisector(points: NDArray[np.float64], degrees: NDArray[np.float64]) -> float:
    areas = _segment_areas(points, degrees)
    total = float(np.sum(areas))
    if total <= 0:
        return float(points[np.argmax(degrees)])
    before = np.concatenate(([0.0], np.cumsum(areas)[:-1]))
    reached = np.flatnonzero(before + areas >= total / 2)
    if reached.size == 0:
        return float(points[-1])
    segment = int(reached[0])
    fraction = (total / 2 - before[segment]) / areas[segment] if areas[segment] > 0 else 0.0
    return float(points[segment] + fraction * (points[segment + 1] - points[segment]))

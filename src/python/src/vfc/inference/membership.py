"""Membership functions of linguistic terms.

A membership function maps a real number to a degree of membership between 0 and 1. Three
shapes are available: triangular ``(left_foot, apex, right_foot)``, trapezoidal
``(left_foot, left_shoulder, right_shoulder, right_foot)`` and Gaussian ``(center, sigma)``.
All of them are immutable, convex and normal (they reach 1), and all of them evaluate a
single number as well as a whole array of numbers.

>>> function = Triangular(0.0, 2.0, 6.0)
>>> function.evaluate(1.0)
0.5
>>> function.evaluate(np.array([0.0, 2.0, 3.0]))
array([0.  , 1.  , 0.75])
>>> function.alpha_cut(0.5)
(1.0, 4.0)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "SHAPES",
    "Gaussian",
    "MembershipFunction",
    "Trapezoidal",
    "Triangular",
]

SHAPES = ("triangular", "trapezoidal", "gaussian")
"""Names of the shapes of membership functions."""


def _unwrap(result: NDArray[np.float64]) -> float | NDArray[np.float64]:
    """A plain float for a zero-dimensional result, the array otherwise."""
    return float(result) if result.ndim == 0 else result


def _check_finite(values: Sequence[float], description: str) -> None:
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"{description}: the parameters must be finite numbers, got {tuple(values)}.")


class MembershipFunction:
    """A membership function of a linguistic term: the common interface of the three shapes.

    Instances are immutable; a changed copy comes from :meth:`with_parameters`.
    """

    shape: ClassVar[str]
    """Name of the shape: ``triangular``, ``trapezoidal`` or ``gaussian``."""

    parameter_names: ClassVar[tuple[str, ...]]
    """Names of :attr:`parameters` in the usual notation."""

    def evaluate(self, values: ArrayLike) -> float | NDArray[np.float64]:
        """The degree of membership of a number, or of every number of an array."""
        raise NotImplementedError

    @property
    def parameters(self) -> tuple[float, ...]:
        """The parameters in their canonical order."""
        raise NotImplementedError

    @property
    def support(self) -> tuple[float, float]:
        """The interval outside which the degree of membership is, numerically, zero."""
        raise NotImplementedError

    @property
    def core_center(self) -> float:
        """The middle of the set where the degree of membership is 1."""
        raise NotImplementedError

    @property
    def area(self) -> float:
        """The area under the function: the continuous analogue of the cardinality of a fuzzy set."""
        raise NotImplementedError

    def alpha_cut(self, alpha: float) -> tuple[float, float]:
        """The interval of the numbers whose degree of membership is at least ``alpha``.

        ``alpha`` must lie in ``(0, 1]``. Every shape is convex and normal, so the cut is a
        non-empty closed interval.
        """
        if not 0 < alpha <= 1:
            raise ValueError(f"alpha must lie in (0, 1], got {alpha}.")
        return self._alpha_cut(alpha)

    def with_parameters(self, values: Sequence[float]) -> MembershipFunction:
        """A copy with new parameter values.

        The values are repaired so that the shape stays valid, not rejected: the break points
        are sorted and a Gaussian gets a positive sigma. The number of values must match
        :attr:`parameters`.
        """
        values = tuple(float(value) for value in values)
        if len(values) != len(self.parameter_names):
            raise ValueError(f"{len(self.parameter_names)} parameters expected, got {len(values)}.")
        _check_finite(values, f"{self.shape} membership function")
        return self._repaired(values)

    def with_parameter(self, index: int, value: float) -> MembershipFunction:
        """Same as :meth:`with_parameters` with the parameter at ``index`` replaced."""
        values = list(self.parameters)
        values[index] = float(value)
        return self.with_parameters(values)

    def _alpha_cut(self, alpha: float) -> tuple[float, float]:
        raise NotImplementedError

    def _repaired(self, values: tuple[float, ...]) -> MembershipFunction:
        raise NotImplementedError


@dataclass(frozen=True)
class Triangular(MembershipFunction):
    """Triangular function with feet ``left_foot <= right_foot`` and apex between them.

    A side with its foot at the apex is vertical: the degree at the apex is 1.
    """

    left_foot: float
    apex: float
    right_foot: float

    shape: ClassVar[str] = "triangular"
    parameter_names: ClassVar[tuple[str, ...]] = ("a", "b", "c")

    def __post_init__(self) -> None:
        _check_finite(self.parameters, "Triangular membership function")
        if not self.left_foot <= self.apex <= self.right_foot:
            raise ValueError(
                "Triangular membership function needs left_foot <= apex <= right_foot, "
                f"got {self.left_foot}, {self.apex}, {self.right_foot}."
            )

    def evaluate(self, values: ArrayLike) -> float | NDArray[np.float64]:
        points = np.asarray(values, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            rising = (points - self.left_foot) / (self.apex - self.left_foot)
            falling = (self.right_foot - points) / (self.right_foot - self.apex)
        degrees = np.where(points < self.apex, rising, falling)
        degrees = np.where(points == self.apex, 1.0, degrees)
        degrees = np.where((points < self.left_foot) | (points > self.right_foot), 0.0, degrees)
        return _unwrap(degrees)

    @property
    def parameters(self) -> tuple[float, ...]:
        return (self.left_foot, self.apex, self.right_foot)

    @property
    def support(self) -> tuple[float, float]:
        return (self.left_foot, self.right_foot)

    @property
    def core_center(self) -> float:
        return self.apex

    @property
    def area(self) -> float:
        return (self.right_foot - self.left_foot) / 2

    def _alpha_cut(self, alpha: float) -> tuple[float, float]:
        return (
            self.left_foot + alpha * (self.apex - self.left_foot),
            self.right_foot - alpha * (self.right_foot - self.apex),
        )

    def _repaired(self, values: tuple[float, ...]) -> Triangular:
        return Triangular(*sorted(values))


@dataclass(frozen=True)
class Trapezoidal(MembershipFunction):
    """Trapezoidal function: rises on ``[left_foot, left_shoulder]``, equals 1 up to
    ``right_shoulder`` and falls to zero at ``right_foot``."""

    left_foot: float
    left_shoulder: float
    right_shoulder: float
    right_foot: float

    shape: ClassVar[str] = "trapezoidal"
    parameter_names: ClassVar[tuple[str, ...]] = ("a", "b", "c", "d")

    def __post_init__(self) -> None:
        _check_finite(self.parameters, "Trapezoidal membership function")
        if not self.left_foot <= self.left_shoulder <= self.right_shoulder <= self.right_foot:
            raise ValueError(
                "Trapezoidal membership function needs left_foot <= left_shoulder <= right_shoulder <= right_foot, "
                f"got {self.parameters}."
            )

    def evaluate(self, values: ArrayLike) -> float | NDArray[np.float64]:
        points = np.asarray(values, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            rising = (points - self.left_foot) / (self.left_shoulder - self.left_foot)
            falling = (self.right_foot - points) / (self.right_foot - self.right_shoulder)
        degrees = np.where(points < self.left_shoulder, rising, falling)
        degrees = np.where((points >= self.left_shoulder) & (points <= self.right_shoulder), 1.0, degrees)
        degrees = np.where((points < self.left_foot) | (points > self.right_foot), 0.0, degrees)
        return _unwrap(degrees)

    @property
    def parameters(self) -> tuple[float, ...]:
        return (self.left_foot, self.left_shoulder, self.right_shoulder, self.right_foot)

    @property
    def support(self) -> tuple[float, float]:
        return (self.left_foot, self.right_foot)

    @property
    def core_center(self) -> float:
        return (self.left_shoulder + self.right_shoulder) / 2

    @property
    def area(self) -> float:
        return ((self.right_foot - self.left_foot) + (self.right_shoulder - self.left_shoulder)) / 2

    def _alpha_cut(self, alpha: float) -> tuple[float, float]:
        return (
            self.left_foot + alpha * (self.left_shoulder - self.left_foot),
            self.right_foot - alpha * (self.right_foot - self.right_shoulder),
        )

    def _repaired(self, values: tuple[float, ...]) -> Trapezoidal:
        return Trapezoidal(*sorted(values))


@dataclass(frozen=True)
class Gaussian(MembershipFunction):
    """Gaussian function ``exp(-(x - center)^2 / (2 sigma^2))`` with a positive ``sigma``."""

    center: float
    sigma: float

    shape: ClassVar[str] = "gaussian"
    parameter_names: ClassVar[tuple[str, ...]] = ("c", "σ")
    MIN_SIGMA: ClassVar[float] = 1e-9
    """The smallest admissible sigma: :meth:`with_parameters` clamps a smaller one to it."""

    def __post_init__(self) -> None:
        _check_finite(self.parameters, "Gaussian membership function")
        if not self.sigma > 0:
            raise ValueError(f"Gaussian membership function needs sigma > 0, got {self.sigma}.")

    def evaluate(self, values: ArrayLike) -> float | NDArray[np.float64]:
        standardized = (np.asarray(values, dtype=np.float64) - self.center) / self.sigma
        return _unwrap(np.exp(-0.5 * standardized * standardized))

    @property
    def parameters(self) -> tuple[float, ...]:
        return (self.center, self.sigma)

    @property
    def support(self) -> tuple[float, float]:
        return (self.center - 4 * self.sigma, self.center + 4 * self.sigma)

    @property
    def core_center(self) -> float:
        return self.center

    @property
    def area(self) -> float:
        return self.sigma * math.sqrt(2 * math.pi)

    def _alpha_cut(self, alpha: float) -> tuple[float, float]:
        half_width = self.sigma * math.sqrt(-2 * math.log(alpha))
        return (self.center - half_width, self.center + half_width)

    def _repaired(self, values: tuple[float, ...]) -> Gaussian:
        return Gaussian(values[0], max(abs(values[1]), self.MIN_SIGMA))

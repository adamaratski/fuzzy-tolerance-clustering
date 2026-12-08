"""Asymmetric proximity data: a square matrix of non-negative, not necessarily symmetric values.

Such data are dominance relations, communication flows or perception data. A fuzzy tolerance is
obtained from them in three steps: the matrix is divided by its largest entry; the result is
turned into a weak fuzzy preference relation ``R`` (complemented when its entries are
dissimilarities, kept when they are similarities); and ``R`` is symmetrised into a fuzzy
quasi-equivalence or a fuzzy likeness relation.
"""

from __future__ import annotations

from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ..io import Table, parse_table
from ..tolerance import quantize, snap_levels

__all__ = [
    "ASYMMETRIC_METHODS",
    "PROXIMITY_KINDS",
    "AsymmetricMethod",
    "AsymmetricProximity",
    "ProximityKind",
    "asymmetric_tolerance",
    "load_asymmetric",
    "normalize_proximity",
    "parse_asymmetric",
    "weak_preference",
]

AsymmetricMethod = Literal["quasi-equivalence", "likeness"]
ProximityKind = Literal["auto", "dissimilarity", "similarity"]
FloatArray = NDArray[np.float64]

ASYMMETRIC_METHODS: tuple[str, ...] = ("quasi-equivalence", "likeness")
"""Names of the symmetrisations of a weak preference relation."""

PROXIMITY_KINDS: tuple[str, ...] = ("auto", "dissimilarity", "similarity")
"""Names of the readings of the entries of the matrix."""

_DIAGONAL_TOLERANCE = 1e-12


@dataclass(frozen=True, eq=False)
class AsymmetricProximity:
    """A square matrix of finite, non-negative proximities with optional object names.

    Without names the objects are called ``x1``, ``x2``, ….
    """

    matrix: FloatArray
    object_names: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        matrix = np.array(self.matrix, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError(f"A non-empty square matrix is expected, got an array of shape {matrix.shape}.")
        invalid = ~np.isfinite(matrix) | (matrix < 0.0)
        if invalid.any():
            row, column = np.argwhere(invalid)[0]
            raise ValueError(
                f"Value at row {row + 1}, column {column + 1}: the entries must be finite and non-negative."
            )
        matrix.setflags(write=False)
        names = self.object_names
        if names is None:
            names = tuple(f"x{position}" for position in range(1, matrix.shape[0] + 1))
        else:
            names = tuple(names)
            if len(names) != matrix.shape[0]:
                raise ValueError("One name per object is expected.")
        object.__setattr__(self, "matrix", matrix)
        object.__setattr__(self, "object_names", names)

    @property
    def size(self) -> int:
        return int(self.matrix.shape[0])

    @property
    def is_antireflexive(self) -> bool:
        """True when every diagonal entry is zero: the normalised matrix is a fuzzy intolerance."""
        return bool((np.diagonal(self.matrix) == 0.0).all())


def normalize_proximity(data: AsymmetricProximity) -> FloatArray:
    """The matrix divided by its largest entry; a zero matrix stays zero."""
    largest = float(data.matrix.max())
    if largest > 0.0:
        return data.matrix / largest
    return np.zeros_like(data.matrix)


def weak_preference(data: AsymmetricProximity, kind: str = "auto") -> FloatArray:
    """The weak fuzzy preference relation ``R`` of the normalised matrix ``A``.

    ``dissimilarity`` complements the matrix, ``R = 1 - A``, and ``similarity`` keeps it,
    ``R = A``, whatever the diagonal. With ``auto`` an antireflexive matrix (zero diagonal) is
    complemented and a matrix with a unit normalised diagonal is kept; any other diagonal is
    ambiguous and a ``RuntimeError`` asks for an explicit kind.
    """
    key = kind.strip().lower()
    if key not in PROXIMITY_KINDS:
        raise ValueError(f"Unknown proximity kind: '{kind}'. Valid names: {', '.join(PROXIMITY_KINDS)}")
    normalized = normalize_proximity(data)
    if key == "auto":
        if data.is_antireflexive:
            complement = True
        elif (np.abs(np.diagonal(normalized) - 1.0) <= _DIAGONAL_TOLERANCE).all():
            complement = False
        else:
            raise RuntimeError(
                "The matrix is neither antireflexive (zero diagonal) nor reflexive (diagonal equal to "
                "the maximum); state whether its entries are dissimilarities or similarities."
            )
    else:
        complement = key == "dissimilarity"
    return 1.0 - normalized if complement else normalized


def asymmetric_tolerance(
    data: AsymmetricProximity,
    *,
    method: str = "quasi-equivalence",
    kind: str = "auto",
    accuracy: float | None = None,
) -> FloatArray:
    """Fuzzy tolerance of asymmetric proximities, built from the weak preference relation ``R``.

    ``quasi-equivalence`` gives ``Q = min(R[i, j], R[j, i])`` and ``likeness`` gives
    ``L = max(min(1 - R[i, j], 1 - R[j, i]), min(R[i, j], R[j, i]))``; ``kind`` tells how ``R``
    is read from the matrix (see :func:`weak_preference`). The diagonal is one. With an
    ``accuracy`` threshold the values are rounded to its multiples (see :func:`vfc.quantize`);
    without it the values that differ only by rounding noise are merged into one level (see
    :func:`vfc.snap_levels`).
    """
    method_key = method.strip().lower()
    if method_key not in ASYMMETRIC_METHODS:
        raise ValueError(f"Unknown symmetrization: '{method}'. Valid names: {', '.join(ASYMMETRIC_METHODS)}")
    preference = weak_preference(data, kind)
    forward = preference
    backward = preference.T
    both = np.minimum(forward, backward)
    if method_key == "quasi-equivalence":
        symmetric = both
    else:
        symmetric = np.maximum(np.minimum(1.0 - forward, 1.0 - backward), both)
    upper = np.triu(symmetric, 1)
    tolerance = upper + upper.T
    np.fill_diagonal(tolerance, 1.0)
    if accuracy is not None:
        return quantize(tolerance, accuracy)
    return snap_levels(tolerance)


def load_asymmetric(path: str | PathLike[str]) -> AsymmetricProximity:
    """Read a square matrix of non-negative proximities from a delimited text file.

    A header row and a first column of object names are recognised and skipped (the names are
    kept). Unlike a fuzzy tolerance the matrix need not be symmetric and its values need not
    lie in [0, 1].
    """
    file = Path(path)
    return parse_asymmetric(file.read_text(encoding="utf-8"), file.name)


def parse_asymmetric(text: str, source: str = "input") -> AsymmetricProximity:
    """An asymmetric proximity matrix from delimited text; see :func:`load_asymmetric`."""
    return _from_table(parse_table(text, source))


def _from_table(table: Table) -> AsymmetricProximity:
    if not table.rows:
        raise ValueError(f"{table.source}: the file contains no data rows.")
    first_column = 0 if table.is_numeric_column(0) else 1  # a first column of object names
    size = len(table.rows)
    if table.column_count - first_column != size:
        raise ValueError(
            f"{table.source}: a square matrix is expected, found {size} rows and "
            f"{table.column_count - first_column} columns."
        )
    matrix = np.empty((size, size))
    for row in range(size):
        for column in range(size):
            value = table.number(row, column + first_column)
            if value < 0.0:
                raise ValueError(
                    f"{table.source}: value {value!r} at row {row + 1}, column {column + 1} is negative; "
                    "proximities must be non-negative."
                )
            matrix[row, column] = value
    if first_column == 1:
        names: tuple[str, ...] | None = tuple(row[0] for row in table.rows)
    else:
        names = table.header
    return AsymmetricProximity(matrix, names)

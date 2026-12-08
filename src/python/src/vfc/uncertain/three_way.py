"""Three-way data: objects described by attributes observed in several situations.

The data are an array of objects by attributes by situations (for example time points). After
normalisation every object is a matrix of attributes by situations of membership values; the
generalised distances compare every situation of one object with every situation of the other,
and the fuzzy tolerance is the complement of such a distance.
"""

from __future__ import annotations

from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ..io import Table, parse_table
from ..tolerance import normalize, quantize, snap_levels

__all__ = [
    "THREE_WAY_DISTANCES",
    "ThreeWayData",
    "ThreeWayDistance",
    "load_three_way_data",
    "normalize_three_way",
    "parse_three_way_data",
    "three_way_distances",
    "three_way_tolerance",
]

ThreeWayDistance = Literal["hamming", "euclidean", "squared-euclidean"]
FloatArray = NDArray[np.float64]

THREE_WAY_DISTANCES: tuple[str, ...] = ("hamming", "euclidean", "squared-euclidean")
"""Names of the generalised distances."""

_CELLS_PER_BLOCK = 4_000_000


@dataclass(frozen=True, eq=False)
class ThreeWayData:
    """Three-way data: ``values[object, attribute, situation]``.

    The values must be finite. Names are optional: without them the objects are called ``x1``,
    ``x2``, …, the attributes ``a1``, … and the situations ``s1``, ….
    """

    values: FloatArray
    object_names: tuple[str, ...] | None = None
    attribute_names: tuple[str, ...] | None = None
    situation_names: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        values = np.array(self.values, dtype=np.float64)
        if values.ndim != 3:
            raise ValueError(
                f"Three-way data must be an array of objects by attributes by situations, got shape {values.shape}."
            )
        if 0 in values.shape:
            raise ValueError("Three-way data need at least one object, one attribute and one situation.")
        if not np.isfinite(values).all():
            object_index, attribute, situation = np.argwhere(~np.isfinite(values))[0]
            raise ValueError(
                f"Object {object_index + 1}, attribute {attribute + 1}, situation {situation + 1}: "
                "the value must be finite."
            )
        values.setflags(write=False)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "object_names", _check_names(self.object_names, values.shape[0], "object", "x"))
        object.__setattr__(
            self, "attribute_names", _check_names(self.attribute_names, values.shape[1], "attribute", "a")
        )
        object.__setattr__(
            self, "situation_names", _check_names(self.situation_names, values.shape[2], "situation", "s")
        )

    @property
    def object_count(self) -> int:
        return int(self.values.shape[0])

    @property
    def attribute_count(self) -> int:
        return int(self.values.shape[1])

    @property
    def situation_count(self) -> int:
        return int(self.values.shape[2])


def _check_names(names: tuple[str, ...] | None, count: int, what: str, prefix: str) -> tuple[str, ...]:
    if names is None:
        return tuple(f"{prefix}{position}" for position in range(1, count + 1))
    names = tuple(names)
    if len(names) != count:
        raise ValueError(f"One name per {what} is expected.")
    return names


def normalize_three_way(data: ThreeWayData, method: str = "minmax") -> ThreeWayData:
    """The data normalised attribute by attribute, over all objects and all situations jointly.

    ``minmax`` maps an attribute onto [0, 1], ``max`` divides it by its largest magnitude and
    ``none`` leaves the data as they are (see :func:`vfc.normalize`). The normalisation is
    applied to the table of ``objects x situations`` rows by attributes.
    """
    object_count, attribute_count, situation_count = data.values.shape
    stacked = data.values.transpose(0, 2, 1).reshape(object_count * situation_count, attribute_count)
    normalized = normalize(stacked, method)
    values = normalized.reshape(object_count, situation_count, attribute_count).transpose(0, 2, 1)
    return ThreeWayData(values, data.object_names, data.attribute_names, data.situation_names)


def three_way_distances(data: ThreeWayData, distance: str = "squared-euclidean") -> FloatArray:
    """Matrix of the generalised distances between the objects, on the values as they are.

    The distance of two objects is the mean over the attributes of the mean over all pairs of
    situations (one of each object) of the absolute difference (``hamming``) or of its square
    (``squared-euclidean``); ``euclidean`` is the root of the latter. The data should be
    normalised first. The distance of an object to itself is not zero when its values differ
    between situations, so the diagonal need not be zero.
    """
    key = _distance_key(distance)
    object_count, attribute_count, situation_count = data.values.shape
    pair_count = situation_count * situation_count
    values = data.values
    result = np.empty((object_count, object_count))
    block = max(1, _CELLS_PER_BLOCK // max(1, object_count * attribute_count * pair_count))
    for start in range(0, object_count, block):
        difference = values[start : start + block, None, :, :, None] - values[None, :, :, None, :]
        terms = np.abs(difference) if key == "hamming" else difference * difference
        # the sums run over the pairs of situations, then over the attributes, in order
        per_attribute = np.cumsum(terms.reshape(terms.shape[0], object_count, attribute_count, pair_count), axis=3)[
            ..., -1
        ]
        per_attribute = per_attribute / float(pair_count)
        result[start : start + block] = np.cumsum(per_attribute, axis=2)[..., -1] / attribute_count
    # one value for a pair: the sums of (i, k) and (k, i) run over the terms in another order
    upper = np.triu(result)
    result = upper + np.triu(upper, 1).T
    return np.sqrt(result) if key == "euclidean" else result


def three_way_tolerance(
    data: ThreeWayData,
    *,
    normalization: str = "minmax",
    distance: str = "squared-euclidean",
    keep_self_similarity: bool = False,
    accuracy: float | None = None,
) -> FloatArray:
    """Fuzzy tolerance of three-way data: ``T = 1 - d``, a generalised distance complemented.

    The data are normalised (see :func:`normalize_three_way`) and the distance (``hamming``,
    ``euclidean`` or ``squared-euclidean``; see :func:`three_way_distances`) is subtracted
    from one and clamped to [0, 1]. The diagonal is one, so that the result is a fuzzy tolerance;
    with ``keep_self_similarity`` it holds ``1 - d(x, x)`` instead, which is below one for an
    object whose values change between situations. With an ``accuracy`` threshold the values are
    rounded to its multiples (see :func:`vfc.quantize`); without it the values that differ only
    by rounding noise are merged into one level (see :func:`vfc.snap_levels`).
    """
    key = _distance_key(distance)
    normalized = normalize_three_way(data, normalization)
    tolerance = np.clip(1.0 - three_way_distances(normalized, key), 0.0, 1.0)
    if not keep_self_similarity:
        np.fill_diagonal(tolerance, 1.0)
    if accuracy is not None:
        return quantize(tolerance, accuracy)
    return snap_levels(tolerance)


def _distance_key(distance: str) -> str:
    key = distance.strip().lower()
    if key not in THREE_WAY_DISTANCES:
        raise ValueError(
            f"Unknown distance of three-way data: '{distance}'. Valid names: {', '.join(THREE_WAY_DISTANCES)}"
        )
    return key


def load_three_way_data(
    path: str | PathLike[str],
    *,
    object_column: str | None = None,
    situation_column: str | None = None,
) -> ThreeWayData:
    """Read three-way data from a delimited text file in the long format.

    The file has a header row and one row per object and situation: a column with the object
    identifier, a column with the situation and one numeric column per attribute. By default the
    first column identifies the object and the second the situation; other columns can be named
    (the case of the names is ignored). Objects and situations keep the order of their first
    appearance, and every object must have exactly one row for every situation.
    """
    file = Path(path)
    return parse_three_way_data(
        file.read_text(encoding="utf-8"),
        file.name,
        object_column=object_column,
        situation_column=situation_column,
    )


def parse_three_way_data(
    text: str,
    source: str = "input",
    *,
    object_column: str | None = None,
    situation_column: str | None = None,
) -> ThreeWayData:
    """Three-way data from delimited text; see :func:`load_three_way_data`."""
    return _from_table(parse_table(text, source), object_column, situation_column)


def _from_table(table: Table, object_column: str | None, situation_column: str | None) -> ThreeWayData:
    if table.header is None:
        raise ValueError(f"{table.source}: three-way data need a header row (object, situation, attributes).")
    if not table.rows:
        raise ValueError(f"{table.source}: the file contains no data rows.")
    if table.column_count < 3:
        raise ValueError(
            f"{table.source}: an object column, a situation column and at least one attribute column are expected."
        )

    object_index_column = _find_column(table, object_column, 0)
    situation_index_column = _find_column(table, situation_column, 0 if object_index_column == 1 else 1)
    if object_index_column == situation_index_column:
        raise ValueError(f"{table.source}: the object and the situation column must differ.")

    attribute_columns = [
        column for column in range(table.column_count) if column not in (object_index_column, situation_index_column)
    ]
    for column in attribute_columns:
        if not table.is_numeric_column(column):
            raise ValueError(f"{table.source}: attribute column {table.column_name(column)} is not numeric.")

    object_position: dict[str, int] = {}
    situation_position: dict[str, int] = {}
    for row in table.rows:
        object_position.setdefault(row[object_index_column], len(object_position))
        situation_position.setdefault(row[situation_index_column], len(situation_position))

    object_count, situation_count = len(object_position), len(situation_position)
    values = np.zeros((object_count, len(attribute_columns), situation_count))
    seen = np.zeros((object_count, situation_count), dtype=bool)
    for row_index, row in enumerate(table.rows):
        object_index = object_position[row[object_index_column]]
        situation = situation_position[row[situation_index_column]]
        if seen[object_index, situation]:
            raise ValueError(
                f"{table.source}: object {row[object_index_column]} has two rows for situation "
                f"{row[situation_index_column]}."
            )
        seen[object_index, situation] = True
        for attribute, column in enumerate(attribute_columns):
            values[object_index, attribute, situation] = table.number(row_index, column)

    object_names = tuple(object_position)
    situation_names = tuple(situation_position)
    missing = np.argwhere(~seen)
    if missing.size:
        object_index, situation = missing[0]
        raise ValueError(
            f"{table.source}: object {object_names[object_index]} has no row for situation "
            f"{situation_names[situation]}; every object must be observed in every situation."
        )
    attribute_names = tuple(table.header[column] for column in attribute_columns)
    return ThreeWayData(values, object_names, attribute_names, situation_names)


def _find_column(table: Table, name: str | None, fallback: int) -> int:
    if name is None:
        return fallback
    assert table.header is not None
    for column in range(table.column_count):
        if table.header[column].lower() == name.lower():
            return column
    raise ValueError(f"{table.source}: there is no column named {name}.")

"""Fuzzy-number data: objects described by triangular, trapezoidal or Gaussian fuzzy numbers.

Every object is a vector of fuzzy numbers, all of one kind. The parameters of one value are

* ``fuzzy-number``: ``(m, a, b)``, the modal value and the left and right spreads (LR-type; with
  the shape integrals one half it is a triangular number);
* ``fuzzy-interval``: ``(ml, mr, a, b)``, the two ends of the core and the spreads (LR-type; with
  the shape integrals one half it is a trapezoidal interval);
* ``gaussian``: ``(m, sigma)``, the mean and the width.

The fuzzy tolerance of such data is one minus the dissimilarity of the objects divided by its
largest value; the dissimilarity of two objects is the mean of the squared distances between
their components (no square root is taken).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..io import Table, parse_table
from ..tolerance import quantize, snap_levels

__all__ = [
    "FUZZY_NUMBER_KINDS",
    "LINEAR_SHAPE_INTEGRAL",
    "FuzzyNumberData",
    "FuzzyNumberKind",
    "dissimilarities",
    "dissimilarity",
    "fuzzy_number_tolerance",
    "gaussian_squared",
    "left_right_interval_squared",
    "left_right_squared",
    "load_fuzzy_number_data",
    "parameter_count",
    "parameter_suffixes",
    "parse_fuzzy_number_data",
    "squared_component_distance",
    "squared_distance",
    "triangular_squared",
]

FuzzyNumberKind = Literal["fuzzy-number", "fuzzy-interval", "gaussian"]
FloatArray = NDArray[np.float64]

FUZZY_NUMBER_KINDS: tuple[str, ...] = ("fuzzy-number", "fuzzy-interval", "gaussian")
"""The kinds of fuzzy values, in the order of the declaration of the data."""

LINEAR_SHAPE_INTEGRAL = 0.5
"""The shape integral of the linear shape max(0, 1 - u): triangular and trapezoidal values."""

_SUFFIXES: dict[str, tuple[str, ...]] = {
    "fuzzy-number": ("m", "a", "b"),
    "fuzzy-interval": ("ml", "mr", "a", "b"),
    "gaussian": ("m", "sigma"),
}
_KNOWN_SUFFIXES = ("ml", "mr", "m", "a", "b", "sigma")
_CELLS_PER_BLOCK = 2_000_000


def parameter_count(kind: str) -> int:
    """Number of parameters of one fuzzy value of the kind: 3, 4 or 2."""
    return len(parameter_suffixes(kind))


def parameter_suffixes(kind: str) -> tuple[str, ...]:
    """Column suffixes of the parameters of the kind, in the order of the parameters."""
    if kind not in _SUFFIXES:
        raise ValueError(f"Unknown kind of fuzzy numbers: '{kind}'. Valid names: {', '.join(FUZZY_NUMBER_KINDS)}")
    return _SUFFIXES[kind]


@dataclass(frozen=True, eq=False)
class FuzzyNumberData:
    """Fuzzy-number data of objects by attributes.

    ``parameters`` is an array indexed ``[object, attribute, parameter]`` whose parameters are in
    the order given by :func:`parameter_suffixes`. The values are checked on creation: they must
    be finite, spreads and widths must not be negative and the lower end of a core must not
    exceed its upper end. Without names the attributes are called ``a1``, ``a2``, … and the
    objects have no names (``object_names`` is ``None``).
    """

    kind: str
    parameters: FloatArray
    attribute_names: tuple[str, ...] | None = None
    object_names: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        count = parameter_count(self.kind)
        parameters = np.array(self.parameters, dtype=np.float64)
        if parameters.ndim != 3:
            raise ValueError(
                "The parameters must be an array of objects by attributes by parameters, "
                f"got an array of shape {parameters.shape}."
            )
        if parameters.shape[2] != count:
            raise ValueError(f"A {self.kind} value has {count} parameters; the table has {parameters.shape[2]}.")
        if parameters.shape[0] == 0 or parameters.shape[1] == 0:
            raise ValueError("Fuzzy data need at least one object and one attribute.")
        _check_values(self.kind, parameters)
        parameters.setflags(write=False)

        attribute_names = self.attribute_names
        if attribute_names is None:
            attribute_names = tuple(f"a{position}" for position in range(1, parameters.shape[1] + 1))
        else:
            attribute_names = tuple(attribute_names)
            if len(attribute_names) != parameters.shape[1]:
                raise ValueError("One name per attribute is expected.")
        object_names = self.object_names
        if object_names is not None:
            object_names = tuple(object_names)
            if len(object_names) != parameters.shape[0]:
                raise ValueError("One name per object is expected.")
        object.__setattr__(self, "parameters", parameters)
        object.__setattr__(self, "attribute_names", attribute_names)
        object.__setattr__(self, "object_names", object_names)

    @property
    def object_count(self) -> int:
        return int(self.parameters.shape[0])

    @property
    def attribute_count(self) -> int:
        return int(self.parameters.shape[1])

    @property
    def parameter_count(self) -> int:
        return int(self.parameters.shape[2])


def _check_values(kind: str, parameters: FloatArray) -> None:
    not_finite = ~np.isfinite(parameters).all(axis=2)
    if kind == "fuzzy-number":
        invalid = (parameters[:, :, 1] < 0.0) | (parameters[:, :, 2] < 0.0)
    elif kind == "fuzzy-interval":
        core_reversed = parameters[:, :, 0] > parameters[:, :, 1]
        invalid = core_reversed | (parameters[:, :, 2] < 0.0) | (parameters[:, :, 3] < 0.0)
    else:
        invalid = parameters[:, :, 1] < 0.0
    broken = not_finite | invalid
    if not broken.any():
        return
    object_index, attribute = np.unravel_index(int(broken.argmax()), broken.shape)
    where = f"Object {object_index + 1}, attribute {attribute + 1}"
    if not_finite[object_index, attribute]:
        raise ValueError(f"{where}: the parameters must be finite.")
    if kind == "gaussian":
        raise ValueError(f"{where}: the width σ must not be negative.")
    if kind == "fuzzy-interval" and parameters[object_index, attribute, 0] > parameters[object_index, attribute, 1]:
        raise ValueError(f"{where}: the lower end of the core exceeds the upper end.")
    raise ValueError(f"{where}: the spreads a and b must not be negative.")


def left_right_squared(
    modal_first: ArrayLike,
    left_spread_first: ArrayLike,
    right_spread_first: ArrayLike,
    modal_second: ArrayLike,
    left_spread_second: ArrayLike,
    right_spread_second: ArrayLike,
    left: float = LINEAR_SHAPE_INTEGRAL,
    right: float = LINEAR_SHAPE_INTEGRAL,
) -> FloatArray:
    """Squared distance between LR-type fuzzy numbers ``(m, a, b)``.

    ``d² = (m₁ - m₂)² + [(m₁ - l·a₁) - (m₂ - l·a₂)]² + [(m₁ + r·b₁) - (m₂ + r·b₂)]²`` where ``l``
    and ``r`` are the shape integrals of the left and the right shape function. The arguments
    may be arrays that broadcast against each other.
    """
    modal_difference = np.subtract(modal_first, modal_second)
    left_difference = np.subtract(
        np.subtract(modal_first, left * np.asarray(left_spread_first, dtype=np.float64)),
        np.subtract(modal_second, left * np.asarray(left_spread_second, dtype=np.float64)),
    )
    right_difference = np.subtract(
        np.add(modal_first, right * np.asarray(right_spread_first, dtype=np.float64)),
        np.add(modal_second, right * np.asarray(right_spread_second, dtype=np.float64)),
    )
    return modal_difference * modal_difference + left_difference * left_difference + right_difference * right_difference


def triangular_squared(
    modal_first: ArrayLike,
    left_spread_first: ArrayLike,
    right_spread_first: ArrayLike,
    modal_second: ArrayLike,
    left_spread_second: ArrayLike,
    right_spread_second: ArrayLike,
) -> FloatArray:
    """Squared distance of Yang and Ko between triangular fuzzy numbers ``(m, a, b)``.

    ``d² = (m₁ - m₂)² + [(m₁ - m₂) - ½(a₁ - a₂)]² + [(m₁ - m₂) + ½(b₁ - b₂)]²``.
    """
    return left_right_squared(
        modal_first,
        left_spread_first,
        right_spread_first,
        modal_second,
        left_spread_second,
        right_spread_second,
        LINEAR_SHAPE_INTEGRAL,
        LINEAR_SHAPE_INTEGRAL,
    )


def left_right_interval_squared(
    lower_modal_first: ArrayLike,
    upper_modal_first: ArrayLike,
    left_spread_first: ArrayLike,
    right_spread_first: ArrayLike,
    lower_modal_second: ArrayLike,
    upper_modal_second: ArrayLike,
    left_spread_second: ArrayLike,
    right_spread_second: ArrayLike,
    left: float = LINEAR_SHAPE_INTEGRAL,
    right: float = LINEAR_SHAPE_INTEGRAL,
) -> FloatArray:
    """Squared distance between LR-type fuzzy intervals ``(ml, mr, a, b)``.

    ``d² = (ml₁ - ml₂)² + (mr₁ - mr₂)² + [(ml₁ - l·a₁) - (ml₂ - l·a₂)]² + [(mr₁ + r·b₁) - (mr₂ + r·b₂)]²``;
    with ``l = r = 1/2`` it is the distance between trapezoidal intervals.
    """
    lower_difference = np.subtract(lower_modal_first, lower_modal_second)
    upper_difference = np.subtract(upper_modal_first, upper_modal_second)
    left_difference = np.subtract(
        np.subtract(lower_modal_first, left * np.asarray(left_spread_first, dtype=np.float64)),
        np.subtract(lower_modal_second, left * np.asarray(left_spread_second, dtype=np.float64)),
    )
    right_difference = np.subtract(
        np.add(upper_modal_first, right * np.asarray(right_spread_first, dtype=np.float64)),
        np.add(upper_modal_second, right * np.asarray(right_spread_second, dtype=np.float64)),
    )
    return (
        lower_difference * lower_difference
        + upper_difference * upper_difference
        + left_difference * left_difference
        + right_difference * right_difference
    )


def gaussian_squared(
    mean_first: ArrayLike, width_first: ArrayLike, mean_second: ArrayLike, width_second: ArrayLike
) -> FloatArray:
    """Squared distance between Gaussian fuzzy numbers ``(m, σ)``: ``d² = 3(m₁ - m₂)² + (π/2)(σ₁ - σ₂)²``."""
    mean_difference = np.subtract(mean_first, mean_second)
    width_difference = np.subtract(width_first, width_second)
    return 3.0 * mean_difference * mean_difference + math.pi / 2.0 * width_difference * width_difference


def squared_distance(
    kind: str,
    first: ArrayLike,
    second: ArrayLike,
    *,
    left: float = LINEAR_SHAPE_INTEGRAL,
    right: float = LINEAR_SHAPE_INTEGRAL,
) -> FloatArray:
    """Squared distance between fuzzy values of the kind, by the formula of that kind.

    The last axis of ``first`` and ``second`` holds the parameters of the values (in the order of
    :func:`parameter_suffixes`); the other axes broadcast against each other. The shape integrals
    ``left`` and ``right`` apply to LR-type values and are not used for Gaussian ones.
    """
    count = parameter_count(kind)
    first_values = np.asarray(first, dtype=np.float64)
    second_values = np.asarray(second, dtype=np.float64)
    if first_values.shape[-1] != count or second_values.shape[-1] != count:
        raise ValueError(f"A {kind} value has {count} parameters.")
    if kind == "fuzzy-number":
        return left_right_squared(
            *(first_values[..., position] for position in range(3)),
            *(second_values[..., position] for position in range(3)),
            left,
            right,
        )
    if kind == "fuzzy-interval":
        return left_right_interval_squared(
            *(first_values[..., position] for position in range(4)),
            *(second_values[..., position] for position in range(4)),
            left,
            right,
        )
    return gaussian_squared(first_values[..., 0], first_values[..., 1], second_values[..., 0], second_values[..., 1])


def squared_component_distance(
    data: FuzzyNumberData,
    first_object: int,
    second_object: int,
    attribute: int,
    *,
    left: float = LINEAR_SHAPE_INTEGRAL,
    right: float = LINEAR_SHAPE_INTEGRAL,
) -> float:
    """Squared distance between one attribute of two objects (indices from zero)."""
    return float(
        squared_distance(
            data.kind,
            data.parameters[first_object, attribute],
            data.parameters[second_object, attribute],
            left=left,
            right=right,
        )
    )


def dissimilarity(
    data: FuzzyNumberData,
    first_object: int,
    second_object: int,
    *,
    left: float = LINEAR_SHAPE_INTEGRAL,
    right: float = LINEAR_SHAPE_INTEGRAL,
) -> float:
    """Dissimilarity of two objects: the mean of the squared distances of their components."""
    total = 0.0
    for attribute in range(data.attribute_count):
        total += squared_component_distance(data, first_object, second_object, attribute, left=left, right=right)
    return total / data.attribute_count


def dissimilarities(
    data: FuzzyNumberData,
    *,
    left: float = LINEAR_SHAPE_INTEGRAL,
    right: float = LINEAR_SHAPE_INTEGRAL,
) -> FloatArray:
    """Matrix of the dissimilarities of all pairs of objects, before any normalisation.

    The diagonal is zero. ``left`` and ``right`` are the shape integrals of the left and the
    right shape function (one half for triangular and trapezoidal values).
    """
    _check_shape_integral(left, "left")
    _check_shape_integral(right, "right")
    object_count, attribute_count = data.object_count, data.attribute_count
    total = np.zeros((object_count, object_count))
    block = max(1, _CELLS_PER_BLOCK // max(1, object_count * data.parameter_count))
    for attribute in range(attribute_count):
        values = data.parameters[:, attribute, :]
        for start in range(0, object_count, block):
            part = squared_distance(
                data.kind, values[start : start + block, None, :], values[None, :, :], left=left, right=right
            )
            total[start : start + block] += part  # adds the attributes in their order
    upper = np.triu(total / attribute_count, 1)
    return upper + upper.T


def _check_shape_integral(value: float, name: str) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"The shape integral '{name}' must be a finite non-negative number.")


def fuzzy_number_tolerance(
    data: FuzzyNumberData,
    *,
    left: float = LINEAR_SHAPE_INTEGRAL,
    right: float = LINEAR_SHAPE_INTEGRAL,
    accuracy: float | None = None,
) -> FloatArray:
    """Fuzzy tolerance of fuzzy-number data: ``T = 1 - D / max D``.

    ``D`` is the matrix of :func:`dissimilarities`. With an ``accuracy`` threshold the values of
    the relation are rounded to its multiples (see :func:`vfc.quantize`); without it the values
    that differ only by rounding noise are merged into one level (see :func:`vfc.snap_levels`).
    """
    matrix = dissimilarities(data, left=left, right=right)
    largest = float(matrix.max())
    object_count = data.object_count
    similarity = np.ones((object_count, object_count))
    if largest > 0.0:
        similarity = np.clip(1.0 - matrix / largest, 0.0, 1.0)
    upper = np.triu(similarity, 1)
    tolerance = upper + upper.T
    np.fill_diagonal(tolerance, 1.0)
    if accuracy is not None:
        return quantize(tolerance, accuracy)
    return snap_levels(tolerance)


def load_fuzzy_number_data(path: str | PathLike[str]) -> FuzzyNumberData:
    """Read fuzzy-number data from a delimited text file with a header row, one object per row.

    Every attribute takes several columns named ``name_suffix``: ``name_m, name_a, name_b`` for
    fuzzy numbers, ``name_ml, name_mr, name_a, name_b`` for fuzzy intervals and
    ``name_m, name_sigma`` for Gaussian numbers. The columns of an attribute may stand in any
    order; the attributes keep the order of their first column, and all of them must be of one
    kind. A column whose name has none of these suffixes is not an attribute; the first text
    column of that kind gives the names of the objects.
    """
    file = Path(path)
    return parse_fuzzy_number_data(file.read_text(encoding="utf-8"), file.name)


def parse_fuzzy_number_data(text: str, source: str = "input") -> FuzzyNumberData:
    """Fuzzy-number data from delimited text; see :func:`load_fuzzy_number_data`."""
    return _from_table(parse_table(text, source))


def _from_table(table: Table) -> FuzzyNumberData:
    suffix_hint = "_m, _a, _b (fuzzy numbers), _ml, _mr, _a, _b (fuzzy intervals) or _m, _sigma (Gaussian numbers)"
    if table.header is None:
        raise ValueError(
            f"{table.source}: fuzzy data need a header row whose column names carry the suffixes {suffix_hint}."
        )
    if not table.rows:
        raise ValueError(f"{table.source}: the file contains no data rows.")

    attribute_order: list[str] = []  # in the order of first appearance, as written there
    columns_of_attribute: dict[str, dict[str, int]] = {}  # keyed by the lower-case name of the attribute
    name_column = -1
    for column in range(table.column_count):
        header = table.header[column]
        separator = header.rfind("_")
        suffix = header[separator + 1 :].lower() if separator > 0 else ""
        if separator <= 0 or suffix not in _KNOWN_SUFFIXES:
            if name_column < 0 and not table.is_numeric_column(column):
                name_column = column
            continue
        attribute = header[:separator]
        key = attribute.lower()
        if key not in columns_of_attribute:
            columns_of_attribute[key] = {}
            attribute_order.append(attribute)
        if suffix in columns_of_attribute[key]:
            raise ValueError(f"{table.source}: the column {header} appears twice.")
        columns_of_attribute[key][suffix] = column
    if not attribute_order:
        raise ValueError(f"{table.source}: no fuzzy attribute found; the column names need the suffixes {suffix_hint}.")

    kind: str | None = None
    for attribute in attribute_order:
        present = set(columns_of_attribute[attribute.lower()])
        attribute_kind = next(
            (candidate for candidate in FUZZY_NUMBER_KINDS if present == set(_SUFFIXES[candidate])), None
        )
        if attribute_kind is None:
            written = ", ".join(f"{attribute}_{suffix}" for suffix in sorted(present))
            raise ValueError(
                f"{table.source}: attribute {attribute} has the columns {written}; "
                "expected _m, _a, _b or _ml, _mr, _a, _b or _m, _sigma."
            )
        if kind is not None and kind != attribute_kind:
            raise ValueError(
                f"{table.source}: all attributes must be fuzzy values of one kind; "
                f"{attribute} is a {attribute_kind}, the first attribute a {kind}."
            )
        kind = attribute_kind

    assert kind is not None
    suffixes = _SUFFIXES[kind]
    parameters = np.empty((len(table.rows), len(attribute_order), len(suffixes)))
    for attribute_position, attribute in enumerate(attribute_order):
        columns = columns_of_attribute[attribute.lower()]
        for parameter_position, suffix in enumerate(suffixes):
            for row in range(len(table.rows)):
                parameters[row, attribute_position, parameter_position] = table.number(row, columns[suffix])

    object_names = None if name_column < 0 else tuple(row[name_column] for row in table.rows)
    try:
        return FuzzyNumberData(kind, parameters, tuple(attribute_order), object_names)
    except ValueError as error:
        raise ValueError(f"{table.source}: {error}") from error

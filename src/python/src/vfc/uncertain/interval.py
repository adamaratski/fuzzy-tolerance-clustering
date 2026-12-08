"""Interval-valued data: reading, fuzzy tolerances, stability of the clustering structure.

Every object of interval-valued data is described on every attribute by a closed interval
``[lower, upper]``. Such data can be read as two ordinary attribute tables, the table of lower
bounds and the table of upper bounds; clustering both with the same algorithm tells how stable
the clustering structure of the data is. The stable structure technique builds one allotment of
the objects that does not depend on that stability: the plausible numbers of clusters come from
the two tables, the fuzzy tolerance comes from the intervals themselves, and the number of
clusters is chosen by a validity measure.

>>> data = load_interval_data("oils.csv")
>>> tolerance = interval_tolerance(data, "squared-euclidean")
>>> structure = stable_structure(data)
>>> structure.selected.clusters
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..closure import max_min_closure
from ..criteria import Criterion
from ..io import parse_table
from ..prototype import allotments_of_level
from ..relational import dafc
from ..results import Allotment
from ..tolerance import Distance, alpha_levels, build_tolerance, leap_level, normalize, snap_levels
from ..validation import ClusterIndices, allotment_measures

__all__ = [
    "INTERVAL_MEASURES",
    "BoundClustering",
    "ClusterCountCandidate",
    "IntervalData",
    "IntervalStability",
    "PlausibleClusterCounts",
    "ProjectPathSelection",
    "StableStructure",
    "classify_structure",
    "evaluate_cluster_count",
    "interval_stability",
    "interval_tolerance",
    "load_interval_data",
    "normalize_interval_bounds",
    "normalize_interval_data",
    "parse_interval_data",
    "plausible_cluster_counts",
    "select_from_structure",
    "select_project_paths",
    "stable_structure",
]

FloatArray = NDArray[np.float64]
Clusterer = Callable[[FloatArray], Iterable[Allotment]]
"""A prototype-based algorithm for the stability analysis: it takes a table of objects by
attributes and returns allotments, the best first."""

INTERVAL_MEASURES = (
    "burillo-bustince",
    "hausdorff",
    "ju-yuan",
    "squared-euclidean",
    "euclidean",
    "squared-euclidean-matching",
    "euclidean-matching",
)
"""Names of the measures between interval-valued objects accepted by :func:`interval_tolerance`."""

_MEASURE_ALIASES = {
    "bb": "burillo-bustince",
    "juyuan": "ju-yuan",
    "sqeuclid": "squared-euclidean",
    "euclid": "euclidean",
    "sqeuclid-matching": "squared-euclidean-matching",
    "euclid-matching": "euclidean-matching",
}
_CROSS_BOUND_MEASURES = ("squared-euclidean", "euclidean")
_SCALINGS = ("minmax", "max", "none")
_BOUND_NORMALIZATIONS = ("separate", "joint")
_LEAPS = ("difference", "ratio")
_VALIDITY_MEASURES = ("qmf", "lmf", "msc")
_VALIDITY_DIRECTIONS = ("max", "min")
_STRUCTURES = ("stable", "quasi-stable", "unstable")
_S_NORMS = {
    "max": "max",
    "maximum": "max",
    "probsum": "probsum",
    "probabilistic-sum": "probsum",
    "boundedsum": "boundedsum",
    "bounded-sum": "boundedsum",
}
_SELECTION_RULES = {"density": "density", "lmf": "lmf", "linear": "lmf", "qmf": "qmf", "quadratic": "qmf"}
_LOWER_SUFFIXES = ("_lo", "_min", "_lower")
_TIE_TOLERANCE = 1e-12
_PLAUSIBILITY_TOLERANCE = 1e-12


@dataclass(frozen=True, eq=False)
class IntervalData:
    """Interval-valued attribute data: a closed interval on every attribute of every object.

    ``lower`` and ``upper`` are tables of objects by attributes with ``lower <= upper``
    everywhere; the arrays are copied and made read-only. ``attribute_names`` defaults to
    ``a1, a2, …``; ``object_names`` is optional.
    """

    lower: FloatArray
    upper: FloatArray
    attribute_names: tuple[str, ...] | None = None
    object_names: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        lower = np.array(self.lower, dtype=np.float64)
        upper = np.array(self.upper, dtype=np.float64)
        if lower.ndim != 2 or lower.shape[0] == 0 or lower.shape[1] == 0:
            raise ValueError(
                f"Interval data must be a non-empty table of objects by attributes, got shape {lower.shape}."
            )
        if upper.shape != lower.shape:
            raise ValueError("The tables of lower and upper bounds must have the same shape.")
        invalid = ~(np.isfinite(lower) & np.isfinite(upper))
        if invalid.any():
            row, attribute = np.argwhere(invalid)[0]
            raise ValueError(f"Object {row + 1}, attribute {attribute + 1}: the bounds must be finite numbers.")
        reversed_bounds = lower > upper
        if reversed_bounds.any():
            row, attribute = np.argwhere(reversed_bounds)[0]
            raise ValueError(f"Object {row + 1}, attribute {attribute + 1}: the lower bound exceeds the upper bound.")
        object_count, attribute_count = lower.shape
        if self.attribute_names is None:
            attribute_names = tuple(f"a{position}" for position in range(1, attribute_count + 1))
        else:
            attribute_names = tuple(self.attribute_names)
            if len(attribute_names) != attribute_count:
                raise ValueError("One name per attribute is expected.")
        object_names = None if self.object_names is None else tuple(self.object_names)
        if object_names is not None and len(object_names) != object_count:
            raise ValueError("One name per object is expected.")
        lower.setflags(write=False)
        upper.setflags(write=False)
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)
        object.__setattr__(self, "attribute_names", attribute_names)
        object.__setattr__(self, "object_names", object_names)

    @property
    def object_count(self) -> int:
        return int(self.lower.shape[0])

    @property
    def attribute_count(self) -> int:
        return int(self.lower.shape[1])

    @property
    def midpoints(self) -> FloatArray:
        """The table of the midpoints ``(lower + upper) / 2`` of the intervals."""
        return 0.5 * (self.lower + self.upper)

    @property
    def is_degenerate(self) -> bool:
        """True when every interval is a single point."""
        return bool((self.lower == self.upper).all())


def normalize_interval_data(data: IntervalData, scaling: str = "minmax") -> IntervalData:
    """Normalise the bounds attribute by attribute, jointly over the objects and both bounds.

    ``minmax`` maps the bounds of an attribute onto [0, 1] with the smallest lower and the
    largest upper bound as the extremes; ``max`` divides them by the largest magnitude; ``none``
    returns the data unchanged. The order of the bounds is kept, so the result is again interval
    data. An attribute that takes a single value becomes zero.
    """
    key = _check_scaling(scaling)
    if key == "none":
        return data
    object_count = data.object_count
    scaled = normalize(np.vstack([data.lower, data.upper]), key)
    return IntervalData(scaled[:object_count], scaled[object_count:], data.attribute_names, data.object_names)


def normalize_interval_bounds(data: IntervalData, scaling: str = "minmax") -> tuple[FloatArray, FloatArray]:
    """Normalise the table of lower bounds and the table of upper bounds, each on its own.

    The lower bounds are scaled with the extremes of the lower bounds of the attribute, the
    upper bounds with those of the upper bounds. A scaled lower bound may exceed the scaled
    upper bound, so the result is returned as two plain tables, not as interval data.
    """
    key = _check_scaling(scaling)
    return normalize(data.lower, key), normalize(data.upper, key)


def parse_interval_data(text: str, source: str = "input") -> IntervalData:
    """Interval data from delimited text; see :func:`load_interval_data`."""
    table = parse_table(text, source)
    if not table.rows:
        raise ValueError(f"{source}: the file contains no data rows.")
    numeric_columns = [column for column in range(table.column_count) if table.is_numeric_column(column)]
    if not numeric_columns or len(numeric_columns) % 2 != 0:
        raise ValueError(
            f"{source}: interval data need an even number of numeric columns "
            f"(lower and upper bound of every attribute); found {len(numeric_columns)}."
        )
    object_count = len(table.rows)
    attribute_count = len(numeric_columns) // 2
    lower = np.empty((object_count, attribute_count))
    upper = np.empty((object_count, attribute_count))
    names = []
    for attribute in range(attribute_count):
        lower_column = numeric_columns[2 * attribute]
        upper_column = numeric_columns[2 * attribute + 1]
        header = "" if table.header is None else table.header[lower_column]
        name = f"a{attribute + 1}" if not header else _strip_lower_suffix(header)
        names.append(name)
        for row in range(object_count):
            lower[row, attribute] = table.number(row, lower_column)
            upper[row, attribute] = table.number(row, upper_column)
            if lower[row, attribute] > upper[row, attribute]:
                line = row + 1 + (0 if table.header is None else 1)
                raise ValueError(f"{source}: line {line}, attribute '{name}': the lower bound exceeds the upper bound.")
    name_column = next((column for column in range(table.column_count) if column not in numeric_columns), -1)
    object_names = None if name_column < 0 else tuple(row[name_column] for row in table.rows)
    return IntervalData(lower, upper, tuple(names), object_names)


def load_interval_data(path: str | PathLike[str]) -> IntervalData:
    """Read interval-valued data from a delimited text file.

    The numeric columns come in pairs: the lower and the upper bound of the first attribute,
    then of the second, and so on, for example ``name,gravity_lo,gravity_hi,iodine_lo,iodine_hi``.
    The first text column, if any, holds the object names; other text columns are ignored. With
    a header, the name of an attribute is the header of its lower-bound column without a
    trailing ``_lo`` (``_min``, ``_lower``).
    """
    file = Path(path)
    return parse_interval_data(file.read_text(encoding="utf-8"), file.name)


def interval_tolerance(
    data: IntervalData,
    measure: str = "squared-euclidean",
    *,
    lam: float = 2.0,
    scaling: str = "minmax",
) -> FloatArray:
    """The fuzzy tolerance of interval-valued data: ``T = 1 - d`` for a distance, ``T = s`` for a similarity.

    The bounds are first normalised jointly (see :func:`normalize_interval_data`; use
    ``scaling="none"`` for data already in [0, 1]); μ⁻ and μ⁺ below are the normalised bounds and
    ``m`` is the number of attributes. The measure is one of

    * ``burillo-bustince`` (``bb``): ``d = ((1/2m)·Σ [(Δμ⁻)² + (Δμ⁺)²])^½``;
    * ``hausdorff``: ``d = ((1/m)·Σ max{(Δμ⁻)², (Δμ⁺)²})^½``;
    * ``ju-yuan`` (``juyuan``): the similarity ``1 - ((1/m)·Σ |Δ midpoint|^λ)^(1/λ)`` with ``λ = lam ≥ 1``;
    * ``squared-euclidean`` (``sqeuclid``): ``d = (1/m)·Σ ¼·Σ over all four pairs of bounds of the squared difference``,
      every bound of one object being compared with every bound of the other;
    * ``euclidean`` (``euclid``): the square root of the previous one;
    * ``squared-euclidean-matching`` (``sqeuclid-matching``) and ``euclidean-matching``
      (``euclid-matching``): the same with matching bounds only, ``¼·[(Δμ⁻)² + (Δμ⁺)²]``.

    The two cross-bound measures are not zero on the diagonal, ``d(x, x) = (1/2m)·Σ (μ⁺ - μ⁻)²``,
    so the diagonal of their tolerance is ``1 - d(x, x)`` and not 1; the other tolerances are
    reflexive. Values that differ only by rounding noise are merged into one level.
    """
    name = _parse_measure(measure)
    if name == "ju-yuan" and not (lam >= 1.0 and math.isfinite(lam)):
        raise ValueError("The exponent λ of the Ju–Yuan measure must satisfy 1 ≤ λ < ∞.")
    normalized = normalize_interval_data(data, scaling)
    lower, upper = normalized.lower, normalized.upper
    attribute_count = normalized.attribute_count
    total = np.zeros((normalized.object_count, normalized.object_count))
    for attribute in range(attribute_count):  # summed attribute by attribute, as a plain loop would
        low, high = lower[:, attribute], upper[:, attribute]
        lower_difference = low[:, None] - low[None, :]
        upper_difference = high[:, None] - high[None, :]
        if name == "burillo-bustince":
            total += lower_difference * lower_difference + upper_difference * upper_difference
        elif name == "hausdorff":
            total += np.maximum(lower_difference * lower_difference, upper_difference * upper_difference)
        elif name == "ju-yuan":
            midpoint = 0.5 * (low + high)
            total += np.power(np.abs(midpoint[:, None] - midpoint[None, :]), lam)
        elif name in _CROSS_BOUND_MEASURES:
            lower_to_upper = low[:, None] - high[None, :]
            upper_to_lower = high[:, None] - low[None, :]
            total += 0.25 * (
                lower_difference * lower_difference
                + lower_to_upper * lower_to_upper
                + upper_to_lower * upper_to_lower
                + upper_difference * upper_difference
            )
        else:
            total += 0.25 * (lower_difference * lower_difference + upper_difference * upper_difference)

    if name == "burillo-bustince":
        similarity = 1.0 - np.sqrt(total / (2.0 * attribute_count))
    elif name == "ju-yuan":
        similarity = 1.0 - np.power(total / attribute_count, 1.0 / lam)
    elif name in ("squared-euclidean", "squared-euclidean-matching"):
        similarity = 1.0 - total / attribute_count
    else:
        similarity = 1.0 - np.sqrt(total / attribute_count)
    similarity = np.clip(similarity, 0.0, 1.0)
    if name not in _CROSS_BOUND_MEASURES:
        np.fill_diagonal(similarity, 1.0)
    upper_part = np.triu(similarity, 1)
    tolerance = upper_part + upper_part.T + np.diag(np.diagonal(similarity))
    return snap_levels(tolerance)


@dataclass(frozen=True, eq=False)
class BoundClustering:
    """The clustering of one table of bounds.

    ``bound`` is ``"lower"`` or ``"upper"``. ``prototypes[l]`` is the prototype of cluster
    ``l`` of the allotment: the mean of the bounds of its objects, in the units of the data.
    """

    bound: str
    allotment: Allotment
    prototypes: tuple[tuple[float, ...], ...]

    @property
    def cluster_count(self) -> int:
        return self.allotment.cluster_count

    @property
    def alpha(self) -> float:
        return self.allotment.alpha


@dataclass(frozen=True, eq=False)
class IntervalStability:
    """The type of clustering structure of interval-valued data and the clusterings it was decided from.

    ``structure`` is ``"stable"`` (the numbers of clusters and the prototypes of the two tables
    of bounds agree), ``"quasi-stable"`` (only the numbers agree) or ``"unstable"``.
    """

    structure: str
    lower: BoundClustering
    upper: BoundClustering

    @property
    def bounds(self) -> tuple[BoundClustering, BoundClustering]:
        return (self.lower, self.upper)


def interval_stability(
    data: IntervalData,
    *,
    bound_normalization: str = "separate",
    scaling: str = "minmax",
    distance: str | Distance = "squared-euclidean",
    leap: str = "ratio",
    criterion: str | Criterion = "f1",
    clusterer: Clusterer | None = None,
    prototype_tolerance: float = 1e-9,
) -> IntervalStability:
    """Classify the clustering structure of interval-valued data as stable, quasi-stable or unstable.

    The table of lower bounds and the table of upper bounds are normalised and clustered by the
    same algorithm, D-AFC-TC by default: the tolerance ``1 - distance``, its max-min transitive
    closure, the level chosen by the leap heuristic and the best allotment of that level.

    Parameters
    ----------
    data:
        The interval data.
    bound_normalization:
        ``"separate"`` (default) normalises each table of bounds on its own, ``"joint"``
        normalises both jointly by the formula of :func:`normalize_interval_data`.
    scaling:
        ``"minmax"`` (default), ``"max"`` or ``"none"``.
    distance:
        A named distance of :func:`vfc.pairwise_distances` or a function of two objects.
    leap:
        Form of the leap heuristic: ``"ratio"`` (default) or ``"difference"``.
    criterion:
        ``"f1"`` (default), ``"f2"`` or a :class:`~vfc.criteria.Criterion`.
    clusterer:
        Another algorithm instead of D-AFC-TC. It receives each table of bounds as normalised
        here, must not normalise it again (use ``scaling="none"`` if it normalises itself) and
        returns allotments; the first is taken. ``distance``, ``leap`` and ``criterion`` are
        then unused.
    prototype_tolerance:
        Prototypes whose coordinates differ by no more than this are the same.

    Raises
    ------
    RuntimeError
        When the algorithm finds no allotment for one of the tables.
    """
    joint = _check_name(bound_normalization, _BOUND_NORMALIZATIONS, "bound normalisation")
    leap_name = _check_name(leap, _LEAPS, "form of the leap")
    if joint == "joint":
        jointly = normalize_interval_data(data, scaling)
        lower_table, upper_table = jointly.lower, jointly.upper
    else:
        lower_table, upper_table = normalize_interval_bounds(data, scaling)
    clustering = {
        bound: _cluster_bound(bound, normalized, original, distance, leap_name, criterion, clusterer)
        for bound, normalized, original in (
            ("lower", lower_table, data.lower),
            ("upper", upper_table, data.upper),
        )
    }
    lower, upper = clustering["lower"], clustering["upper"]
    return IntervalStability(classify_structure(lower, upper, prototype_tolerance), lower, upper)


def classify_structure(lower: BoundClustering, upper: BoundClustering, prototype_tolerance: float = 1e-9) -> str:
    """The type of structure of two clusterings: ``"stable"``, ``"quasi-stable"`` or ``"unstable"``."""
    if lower.cluster_count != upper.cluster_count:
        return "unstable"
    if _same_prototypes(lower.prototypes, upper.prototypes, prototype_tolerance):
        return "stable"
    return "quasi-stable"


def _cluster_bound(
    bound: str,
    normalized: FloatArray,
    original: FloatArray,
    distance: str | Distance,
    leap: str,
    criterion: str | Criterion,
    clusterer: Clusterer | None,
) -> BoundClustering:
    if clusterer is not None:
        allotment = next(iter(clusterer(normalized)), None)
    else:
        allotment = _dafc_tc(normalized, distance, leap, criterion)
    if allotment is None:
        raise RuntimeError(f"The algorithm found no allotment for the matrix of {bound} bounds.")
    return BoundClustering(bound, allotment, _prototypes(allotment, original))


def _dafc_tc(
    normalized: FloatArray, distance: str | Distance, leap: str, criterion: str | Criterion
) -> Allotment | None:
    tolerance = build_tolerance(normalized, distance=distance, normalization="none")
    closure = max_min_closure(tolerance)
    level = leap_level(alpha_levels(closure), "ratio" if leap == "ratio" else "difference")
    if level is None:
        return None
    return allotments_of_level(closure, level, data=normalized, criterion=criterion, max_results=1).best


def _prototypes(allotment: Allotment, table: FloatArray) -> tuple[tuple[float, ...], ...]:
    prototypes = []
    for members in allotment.clusters:
        # a running sum from the first member to the last, as a loop would add them
        total = np.cumsum(table[list(members)], axis=0)[-1]
        prototypes.append(tuple(float(value) for value in total / len(members)))
    return tuple(prototypes)


def _same_prototypes(first: Sequence[Sequence[float]], second: Sequence[Sequence[float]], tolerance: float) -> bool:
    """True when every prototype of one list equals a distinct prototype of the other."""
    if len(first) != len(second):
        return False
    used = [False] * len(second)
    for prototype in first:
        match = -1
        for candidate, other in enumerate(second):
            if used[candidate]:
                continue
            if all(abs(left - right) <= tolerance for left, right in zip(prototype, other, strict=True)):
                match = candidate
                break
        if match < 0:
            return False
        used[match] = True
    return True


@dataclass(frozen=True)
class PlausibleClusterCounts:
    """The set of most possible numbers of fuzzy clusters.

    ``possibility[c]`` is the possibility of ``c`` clusters for ``c = 2, …, n - 1``; ``level``
    is the cut level, the least threshold of the clusterings; ``counts`` are the numbers of
    clusters whose possibility reaches the level, ascending.
    """

    possibility: dict[int, float]
    level: float
    counts: tuple[int, ...]


def plausible_cluster_counts(
    clusterings: IntervalStability | Sequence[tuple[int, float]],
    object_count: int | None = None,
    *,
    norm: str = "max",
) -> PlausibleClusterCounts:
    """The numbers of clusters that the clusterings of the tables of bounds make plausible.

    ``clusterings`` is the result of :func:`interval_stability` or a sequence of pairs
    ``(number of clusters, threshold)``, one per table; ``object_count`` is then required. The
    distinct numbers ``c`` found become triangular fuzzy numbers ``(c, c - 1, n - c)``, so that
    their membership at 1 and ``n`` is zero; they are restricted to the integers
    ``2, …, n - 1``, combined by the S-norm and cut at the least threshold of the clusterings.

    ``norm`` is ``"max"`` (default), ``"probsum"`` (``p + q - p·q``) or ``"boundedsum"``
    (``min(1, p + q)``).
    """
    s_norm = _S_NORMS.get(norm.strip().lower())
    if s_norm is None:
        raise ValueError(f"Unknown S-norm: '{norm}'. Valid names: max, probsum, boundedsum")
    if isinstance(clusterings, IntervalStability):
        pairs = [(bound.cluster_count, bound.alpha) for bound in clusterings.bounds]
        if object_count is None:
            object_count = clusterings.lower.allotment.object_count
    else:
        pairs = [(int(count), float(alpha)) for count, alpha in clusterings]
        if object_count is None:
            raise ValueError("The number of objects is required when the clusterings are given as pairs.")
    if not pairs:
        raise ValueError("At least one clustering is needed.")
    if object_count < 3:
        raise ValueError("At least three objects are needed.")

    distinct_counts = sorted({count for count, _ in pairs})
    level = min(alpha for _, alpha in pairs)
    possibility: dict[int, float] = {}
    for candidate in range(2, object_count):
        combined = 0.0
        for mean in distinct_counts:
            combined = _combine(combined, _triangular(candidate, mean, mean - 1, object_count - mean), s_norm)
        possibility[candidate] = combined
    counts = tuple(candidate for candidate, value in possibility.items() if value >= level - _PLAUSIBILITY_TOLERANCE)
    return PlausibleClusterCounts(possibility, level, counts)


def _triangular(value: float, mean: float, left_spread: float, right_spread: float) -> float:
    """Membership of ``value`` in the triangular LR number ``(mean, left_spread, right_spread)``."""
    if value == mean:
        return 1.0
    if value < mean:
        return 0.0 if left_spread <= 0.0 else max(0.0, 1.0 - (mean - value) / left_spread)
    return 0.0 if right_spread <= 0.0 else max(0.0, 1.0 - (value - mean) / right_spread)


def _combine(first: float, second: float, s_norm: str) -> float:
    if s_norm == "max":
        return max(first, second)
    if s_norm == "probsum":
        return first + second - first * second
    return min(1.0, first + second)


@dataclass(frozen=True, eq=False)
class ClusterCountCandidate:
    """D-AFC(c) for one number of clusters.

    ``allotment`` is the best allotment, ``None`` when none exists; ``is_unique`` is false when
    several allotments share the largest value of the criterion; ``validity`` is the value of
    the validity measure of the best allotment.
    """

    cluster_count: int
    allotment: Allotment | None
    is_unique: bool
    validity: float | None

    @property
    def is_admissible(self) -> bool:
        """Whether the candidate takes part in the choice of the number of clusters."""
        return self.allotment is not None and self.is_unique


@dataclass(frozen=True, eq=False)
class StableStructure:
    """Result of the stable structure technique.

    ``stability`` and ``plausible`` are the analysis of the tables of bounds; both are ``None``
    when the numbers of clusters were given. ``tolerance`` is the fuzzy tolerance of the
    intervals, ``candidates`` D-AFC(c) for every number tried, ascending, and ``selected`` the
    allotment among the chosen number of clusters, ``None`` when no number is admissible.
    """

    stability: IntervalStability | None
    plausible: PlausibleClusterCounts | None
    tolerance: FloatArray
    candidates: tuple[ClusterCountCandidate, ...]
    selected: Allotment | None


def evaluate_cluster_count(
    tolerance: ArrayLike,
    cluster_count: int,
    *,
    criterion: str | Criterion = "f1",
    validity: str = "qmf",
) -> ClusterCountCandidate:
    """D-AFC(c) on the tolerance, all levels, with the uniqueness of the best value and its validity.

    The allotments among ``cluster_count`` clusters are searched at every level, admitting
    shared objects only while no allotment exists (see :func:`vfc.dafc`). The best allotment
    is unique when the next one has a value of the criterion that differs by more than 1e-12.
    ``validity`` is ``"qmf"``, ``"lmf"`` or ``"msc"``.
    """
    validity_name = _check_name(validity, _VALIDITY_MEASURES, "validity measure")
    ranking = dafc(tolerance, cluster_count, criterion=criterion)
    best = ranking.best
    if best is None:
        return ClusterCountCandidate(cluster_count, None, False, None)
    unique = len(ranking) < 2 or abs(ranking[1].score - best.score) > _TIE_TOLERANCE
    return ClusterCountCandidate(cluster_count, best, unique, allotment_measures(best).value(validity_name))


def stable_structure(
    data: IntervalData,
    *,
    measure: str = "squared-euclidean",
    lam: float = 2.0,
    scaling: str = "minmax",
    norm: str = "max",
    bound_normalization: str = "separate",
    leap: str = "ratio",
    stability: IntervalStability | None = None,
    validity: str = "qmf",
    validity_direction: str = "max",
    cluster_counts: Iterable[int] | None = None,
    criterion: str | Criterion = "f1",
) -> StableStructure:
    """The stable clustering structure of interval-valued data.

    1. The plausible numbers of clusters are found from the clusterings of the tables of lower
       and upper bounds (:func:`interval_stability`, :func:`plausible_cluster_counts`), or
       ``cluster_counts`` are tried instead.
    2. The fuzzy tolerance of the intervals is built (:func:`interval_tolerance`).
    3. D-AFC(c) is run on it for every number ``c``. The numbers for which the best allotment is
       not unique are discarded, and the one with the largest (or, with
       ``validity_direction="min"``, the smallest) value of the validity measure is selected;
       a tie goes to the smaller number of clusters.

    Parameters
    ----------
    measure, lam, scaling:
        As in :func:`interval_tolerance`; ``scaling`` also normalises the tables of bounds.
    norm:
        S-norm of :func:`plausible_cluster_counts`.
    bound_normalization, leap:
        As in :func:`interval_stability`.
    stability:
        A stability analysis made beforehand (to use another distance or algorithm); the
        arguments ``bound_normalization`` and ``leap`` are then unused.
    validity:
        The validity measure that selects ``c``: ``"qmf"`` (default), ``"lmf"`` or ``"msc"``.
    validity_direction:
        ``"max"`` (default) or ``"min"``.
    cluster_counts:
        Numbers of clusters to try instead of the plausible ones.
    criterion:
        Criterion of D-AFC(c): ``"f1"`` (default), ``"f2"`` or a :class:`~vfc.criteria.Criterion`.
    """
    validity_name = _check_name(validity, _VALIDITY_MEASURES, "validity measure")
    direction = _check_name(validity_direction, _VALIDITY_DIRECTIONS, "validity direction")
    _parse_measure(measure)
    analysis = None
    plausible = None
    if cluster_counts is not None:
        counts = tuple(sorted(set(cluster_counts)))
    else:
        analysis = (
            stability
            if stability is not None
            else interval_stability(data, bound_normalization=bound_normalization, scaling=scaling, leap=leap)
        )
        plausible = plausible_cluster_counts(analysis, data.object_count, norm=norm)
        counts = plausible.counts

    tolerance = interval_tolerance(data, measure, lam=lam, scaling=scaling)
    candidates = tuple(
        evaluate_cluster_count(tolerance, count, criterion=criterion, validity=validity_name) for count in counts
    )
    best: ClusterCountCandidate | None = None
    for candidate in candidates:  # ascending in c, so the smaller number wins a tie
        if not candidate.is_admissible:
            continue
        if best is None:
            best = candidate
            continue
        assert candidate.validity is not None and best.validity is not None
        difference = candidate.validity - best.validity
        if difference > _TIE_TOLERANCE if direction == "max" else difference < -_TIE_TOLERANCE:
            best = candidate
    return StableStructure(analysis, plausible, tolerance, candidates, None if best is None else best.allotment)


@dataclass(frozen=True, eq=False)
class ProjectPathSelection:
    """The paths of a project network selected from a stable clustering structure.

    ``indices`` are the indices of fuzziness and the density of every cluster of the selected
    allotment, ``selected_clusters`` the clusters kept and ``selected_paths`` their typical
    points, ascending (all numbered from zero).
    """

    structure: StableStructure
    indices: tuple[ClusterIndices, ...]
    selected_clusters: tuple[int, ...]
    selected_paths: tuple[int, ...]

    @property
    def allotment(self) -> Allotment:
        """The allotment of the paths that the selection was made from."""
        assert self.structure.selected is not None
        return self.structure.selected


def select_project_paths(
    paths: IntervalData,
    *,
    rule: str = "density",
    measure: str = "squared-euclidean",
    lam: float = 2.0,
    scaling: str = "minmax",
    norm: str = "max",
    bound_normalization: str = "separate",
    leap: str = "ratio",
    stability: IntervalStability | None = None,
    validity: str = "qmf",
    validity_direction: str = "max",
    cluster_counts: Iterable[int] | None = None,
    criterion: str | Criterion = "f1",
) -> ProjectPathSelection:
    """Select a minimal subset of the paths of a project network with interval-valued durations.

    Every path of the minimised network is an interval-valued object whose attributes are the
    activities: the duration interval of an activity on the path, ``[0, 0]`` for an activity
    not on it. The stable clustering structure of the paths is built (:func:`stable_structure`
    with the same arguments), the density and the indices of fuzziness of every cluster are
    computed, and the clusters chosen by ``rule`` are kept: ``"density"`` (default) the clusters
    of the largest density, ``"lmf"`` of the smallest linear index of fuzziness, ``"qmf"`` of the
    smallest quadratic index. The typical points of those clusters are the selected paths.

    Raises
    ------
    RuntimeError
        When no allotment of the paths is admissible.
    """
    _check_rule(rule)
    structure = stable_structure(
        paths,
        measure=measure,
        lam=lam,
        scaling=scaling,
        norm=norm,
        bound_normalization=bound_normalization,
        leap=leap,
        stability=stability,
        validity=validity,
        validity_direction=validity_direction,
        cluster_counts=cluster_counts,
        criterion=criterion,
    )
    if structure.selected is None:
        raise RuntimeError("No admissible allotment of the paths was found.")
    return select_from_structure(structure, rule)


def select_from_structure(structure: StableStructure, rule: str = "density") -> ProjectPathSelection:
    """Select the paths from a stable structure that was built beforehand; see :func:`select_project_paths`."""
    key = _check_rule(rule)
    allotment = structure.selected
    if allotment is None:
        raise ValueError("The structure has no selected allotment.")
    indices = allotment_measures(allotment).clusters
    if key == "density":
        keys = [-cluster.density for cluster in indices]
    elif key == "lmf":
        keys = [cluster.linear_fuzziness for cluster in indices]
    else:
        keys = [cluster.quadratic_fuzziness for cluster in indices]
    best_key = min(keys)
    selected_clusters = tuple(cluster for cluster, value in enumerate(keys) if value <= best_key + _TIE_TOLERANCE)
    selected_paths = tuple(sorted(allotment.centers[cluster] for cluster in selected_clusters))
    return ProjectPathSelection(structure, indices, selected_clusters, selected_paths)


def _check_rule(rule: str) -> str:
    found = _SELECTION_RULES.get(rule.strip().lower())
    if found is None:
        raise ValueError(f"Unknown selection rule: '{rule}'. Valid names: density, lmf, qmf")
    return found


def _check_name(name: str, valid: Sequence[str], what: str) -> str:
    key = name.strip().lower()
    if key not in valid:
        raise ValueError(f"Unknown {what}: '{name}'. Valid names: {', '.join(valid)}")
    return key


def _check_scaling(scaling: str) -> str:
    return _check_name(scaling, _SCALINGS, "scaling")


def _parse_measure(measure: str) -> str:
    key = measure.strip().lower()
    key = _MEASURE_ALIASES.get(key, key)
    if key not in INTERVAL_MEASURES:
        raise ValueError(
            f"Unknown interval measure: '{measure}'. Valid names: bb, hausdorff, juyuan, sqeuclid, euclid, "
            "sqeuclid-matching, euclid-matching"
        )
    return key


def _strip_lower_suffix(header: str) -> str:
    for suffix in _LOWER_SUFFIXES:
        if header.lower().endswith(suffix):
            return header[: -len(suffix)]
    return header

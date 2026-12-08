"""Fuzzy preference relations of a group of experts: the most representative relations and the best alternatives.

Every expert states a weak fuzzy preference relation on the same alternatives: the entry in row ``i`` and
column ``j`` is the degree to which alternative ``i`` is considered at least as good as alternative ``j``.
The analysis proceeds in five steps:

1. the Kuzmin distances between the relations of the experts;
2. the fuzzy tolerance between the relations, one minus the distance divided by the largest distance;
3. the principal allotment of the relations (by default D-PAFC); the typical points of its clusters are the
   representative relations;
4. the modified linear index of fuzziness of every representative relation; the smallest index selects the
   relation (all of them on a tie);
5. Orlovsky's non-domination method applied to the selected relation or relations, which ranks the alternatives.

>>> relations = load_preference_relations("preference_six_relations.csv")
>>> analysis = analyze_preferences(relations)
>>> analysis.best_alternatives
(2,)

The one-file format has a header row ``expert,alternative,a_1,...,a_n`` that names the alternatives; every expert
contributes ``n`` rows ``expert name, alternative name, mu(a_i, a_1), ..., mu(a_i, a_n)``, where the second cell
names the first argument ``a_i``. The rows of an expert may come in any order; the experts are kept in the order
of their first row.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..io import Table, parse_table
from ..relational import dpafc
from ..results import Allotment, Ranking
from ..tolerance import LEVEL_TOLERANCE, snap_levels

__all__ = [
    "PreferenceAnalysis",
    "PreferenceRelations",
    "aggregated_non_dominated_set",
    "analyze_preferences",
    "kuzmin_distance",
    "kuzmin_distances",
    "linear_index_of_fuzziness",
    "load_preference_matrices",
    "load_preference_relations",
    "non_dominated_set",
    "parse_preference_relations",
    "rank_alternatives",
    "relation_tolerance",
]

FloatArray = NDArray[np.float64]
Clusterer = Callable[[FloatArray], Ranking]

_WEIGHT_SUM_TOLERANCE = 1e-9


@dataclass(frozen=True, eq=False)
class PreferenceRelations:
    """Fuzzy preference relations of several experts on the same finite set of alternatives.

    ``relations[expert, first, second]`` is the degree in [0, 1] to which the expert considers the alternative
    ``first`` at least as good as the alternative ``second``. Missing names are generated: ``R1``, ``R2``, ... for
    the experts and ``a1``, ``a2``, ... for the alternatives. The array is copied and made read-only.
    """

    relations: FloatArray
    expert_names: tuple[str, ...] | None = None
    alternative_names: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        relations = np.array(self.relations, dtype=np.float64)
        if relations.ndim != 3 or relations.shape[0] == 0 or relations.shape[1] == 0:
            raise ValueError(
                "An array of experts by alternatives by alternatives with at least one of each is expected, "
                f"got an array of shape {relations.shape}."
            )
        expert_count, size = relations.shape[0], relations.shape[1]
        if relations.shape[2] != size:
            raise ValueError(f"Every relation must be a square matrix, got relations of shape {relations.shape[1:]}.")
        outside = ~((relations >= 0.0) & (relations <= 1.0))
        if outside.any():
            expert, row, column = np.argwhere(outside)[0]
            raise ValueError(
                f"Relation {expert + 1}: value {relations[expert, row, column]!r} at ({row + 1}, {column + 1}) "
                "lies outside [0, 1]."
            )
        relations.setflags(write=False)

        expert_names = self.expert_names
        if expert_names is None:
            expert_names = tuple(f"R{position}" for position in range(1, expert_count + 1))
        else:
            expert_names = tuple(expert_names)
            if len(expert_names) != expert_count:
                raise ValueError(f"{len(expert_names)} expert names for {expert_count} relations.")
        alternative_names = self.alternative_names
        if alternative_names is None:
            alternative_names = tuple(f"a{position}" for position in range(1, size + 1))
        else:
            alternative_names = tuple(alternative_names)
            if len(alternative_names) != size:
                raise ValueError(f"{len(alternative_names)} alternative names for {size} alternatives.")
        object.__setattr__(self, "relations", relations)
        object.__setattr__(self, "expert_names", expert_names)
        object.__setattr__(self, "alternative_names", alternative_names)

    @property
    def expert_count(self) -> int:
        return int(self.relations.shape[0])

    @property
    def alternative_count(self) -> int:
        return int(self.relations.shape[1])

    def relation(self, expert: int) -> FloatArray:
        """A writable copy of the matrix of one expert, indexed by the first and the second argument."""
        return np.array(self.relations[expert])

    def is_reflexive(self, expert: int) -> bool:
        """True when every alternative is preferred to itself with degree one (a weak preference relation)."""
        return bool((np.diagonal(self.relations[expert]) == 1.0).all())

    def select(self, experts: Sequence[int]) -> PreferenceRelations:
        """The relations of the given experts, in the given order, as a new set."""
        chosen = list(experts)
        return PreferenceRelations(
            self.relations[chosen],
            tuple(self.expert_names[expert] for expert in chosen),
            self.alternative_names,
        )

    def to_csv(self) -> str:
        """The relations in the one-file format; see :func:`load_preference_relations`."""
        lines = ["expert,alternative," + ",".join(_quote(name) for name in self.alternative_names)]
        for expert, expert_name in enumerate(self.expert_names):
            for row, alternative_name in enumerate(self.alternative_names):
                values = ",".join(repr(float(value)) for value in self.relations[expert, row])
                lines.append(f"{_quote(expert_name)},{_quote(alternative_name)},{values}")
        return "\n".join(lines) + "\n"


@dataclass(frozen=True, eq=False)
class PreferenceAnalysis:
    """The result of :func:`analyze_preferences`; experts and alternatives are numbered from zero.

    ``distances`` are the Kuzmin distances between the relations and ``tolerance`` the fuzzy tolerance between
    them that is clustered. ``allotment`` is the principal allotment of the relations, or ``None`` when the
    algorithm finds none or there is a single relation. ``allotment_tie`` describes a tie at the top of the ranked
    allotments, or is ``None``; with a tie the first allotment is taken, that is, the typical points earliest in
    the order of the relations. ``typical_relations`` are the typical points of the clusters, in the order of the
    clusters; without an allotment every relation is a candidate. ``fuzziness_indices`` holds the modified linear
    index of fuzziness of every relation. ``selected_relations`` are the typical relations with the smallest index
    of fuzziness (all of them on a tie), ascending. ``non_dominated`` is the fuzzy set of non-dominated
    alternatives of the selected relation, or the aggregated set of several selected relations with equal
    weights. ``ranking`` lists the alternatives by decreasing degree of non-dominance, equal degrees keeping the
    order of the alternatives; ``best_alternatives`` are those with the largest degree, ascending, and
    ``acceptance_degree`` is that degree.
    """

    distances: FloatArray
    tolerance: FloatArray
    allotment: Allotment | None
    allotment_tie: str | None
    typical_relations: tuple[int, ...]
    fuzziness_indices: FloatArray
    selected_relations: tuple[int, ...]
    non_dominated: FloatArray
    ranking: tuple[int, ...]
    best_alternatives: tuple[int, ...]
    acceptance_degree: float


# --- reading and writing ----------------------------------------------------------------------------------


def load_preference_relations(path: str | PathLike[str]) -> PreferenceRelations:
    """Read the relations of several experts from one delimited text file.

    The header row ``expert,alternative,a_1,...,a_n`` names the alternatives, which must not be numbers. Every
    expert has ``n`` rows ``expert name, alternative name, mu(a_i, a_1), ..., mu(a_i, a_n)``; the rows may come
    in any order but every alternative occurs exactly once. Comma, semicolon or tab separate the cells. A
    ``ValueError`` names the line of a malformed row.
    """
    file = Path(path)
    return parse_preference_relations(file.read_text(encoding="utf-8"), file.name)


def parse_preference_relations(text: str, source: str = "input") -> PreferenceRelations:
    """Preference relations from delimited text in the one-file format; see :func:`load_preference_relations`."""
    table = parse_table(text, source)
    if table.header is None:
        raise ValueError(
            f"{source}: a header row 'expert,alternative,<names of the alternatives>' is expected; "
            "the names of the alternatives must not be numbers."
        )
    alternative_count = table.column_count - 2
    if alternative_count < 1:
        raise ValueError(
            f"{source}: an expert column, an alternative column and one column per alternative are expected."
        )

    alternatives = table.header[2:]
    position: dict[str, int] = {}
    for index, name in enumerate(alternatives):
        if name in position:
            raise ValueError(f"{source}: the alternative '{name}' is named twice in the header.")
        position[name] = index

    experts: list[str] = []
    matrices: dict[str, FloatArray] = {}
    seen: dict[str, list[bool]] = {}
    for row_index, row in enumerate(table.rows):
        line = row_index + 2
        expert, alternative_name = row[0], row[1]
        if not expert:
            raise ValueError(f"{source}: line {line} has no expert name.")
        if alternative_name not in position:
            raise ValueError(
                f"{source}: line {line}: '{alternative_name}' is not one of the alternatives of the header."
            )
        alternative_index = position[alternative_name]
        if expert not in matrices:
            matrices[expert] = np.zeros((alternative_count, alternative_count))
            seen[expert] = [False] * alternative_count
            experts.append(expert)
        if seen[expert][alternative_index]:
            raise ValueError(f"{source}: line {line}: expert '{expert}' has a second row for '{alternative_name}'.")
        seen[expert][alternative_index] = True
        for column in range(alternative_count):
            value = table.number(row_index, column + 2)
            if value < 0.0 or value > 1.0:
                raise ValueError(
                    f"{source}: line {line}, {table.column_name(column + 2)}: value {value!r} lies outside [0, 1]."
                )
            matrices[expert][alternative_index, column] = value
    if not experts:
        raise ValueError(f"{source}: the file contains no data rows.")
    for expert in experts:
        if not all(seen[expert]):
            raise ValueError(f"{source}: expert '{expert}' has no row for '{alternatives[seen[expert].index(False)]}'.")
    return PreferenceRelations(np.stack([matrices[expert] for expert in experts]), tuple(experts), alternatives)


def load_preference_matrices(paths: Sequence[str | PathLike[str]]) -> PreferenceRelations:
    """Read one square matrix per file; the expert is named after the file without its extension.

    Every file has a header row of alternative names and an optional first column of names (without a header
    the alternatives are ``a1``, ``a2``, ...). All files must name the same alternatives in the same order.
    """
    if len(paths) == 0:
        raise ValueError("At least one file is needed.")
    matrices: list[FloatArray] = []
    alternatives: tuple[str, ...] | None = None
    for path in paths:
        file = Path(path)
        matrix, names = _matrix_from_table(parse_table(file.read_text(encoding="utf-8"), file.name))
        if alternatives is None:
            alternatives = names
        elif alternatives != names:
            raise ValueError(f"{file.name}: the alternatives differ from those of the first file.")
        matrices.append(matrix)
    return PreferenceRelations(np.stack(matrices), tuple(Path(path).stem for path in paths), alternatives)


def _matrix_from_table(table: Table) -> tuple[FloatArray, tuple[str, ...]]:
    first_column = 0 if table.is_numeric_column(0) else 1  # a first column of alternative names
    size = len(table.rows)
    if size == 0 or table.column_count - first_column != size:
        raise ValueError(
            f"{table.source}: a square matrix is expected, found {size} rows and "
            f"{table.column_count - first_column} columns."
        )
    if table.header is None:
        names = tuple(f"a{position}" for position in range(1, size + 1))
    else:
        names = table.header[first_column:]
    matrix = np.empty((size, size))
    for row in range(size):
        for column in range(size):
            value = table.number(row, column + first_column)
            if value < 0.0 or value > 1.0:
                raise ValueError(
                    f"{table.source}: value {value!r} at row {row + 1}, column {column + 1} lies outside [0, 1]."
                )
            matrix[row, column] = value
    return matrix, names


def _quote(name: str) -> str:
    if any(symbol in name for symbol in ',;\t"\n'):
        return '"' + name.replace('"', '""') + '"'
    return name


# --- the analysis -----------------------------------------------------------------------------------------


def kuzmin_distance(first: ArrayLike, second: ArrayLike) -> float:
    """Kuzmin's metric between two relations: the sum of the absolute differences of their entries."""
    first_relation = _as_relation(first)
    second_relation = _as_relation(second)
    if second_relation.shape != first_relation.shape:
        raise ValueError("The relations must be defined on the same alternatives.")
    return _ordered_sum(np.abs(first_relation - second_relation))


def kuzmin_distances(relations: PreferenceRelations) -> FloatArray:
    """Matrix of the Kuzmin distances between all relations of the set."""
    count = relations.expert_count
    distances = np.zeros((count, count))
    for row in range(count):
        for column in range(row + 1, count):
            distances[row, column] = distances[column, row] = kuzmin_distance(
                relations.relations[row], relations.relations[column]
            )
    return distances


def relation_tolerance(distances: ArrayLike) -> FloatArray:
    """The fuzzy tolerance between relations: one minus the distance divided by the largest distance.

    When all relations are equal every entry is one. Values that differ by rounding noise only are merged into
    one level.
    """
    matrix = np.asarray(distances, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"A square matrix of distances is expected, got an array of shape {matrix.shape}.")
    count = matrix.shape[0]
    largest = max(0.0, float(matrix.max())) if matrix.size else 0.0
    scaled = np.clip(1.0 - matrix / largest, 0.0, 1.0) if largest > 0.0 else np.ones((count, count))
    upper = np.triu(scaled, 1)
    tolerance = upper + upper.T
    np.fill_diagonal(tolerance, 1.0)
    return snap_levels(tolerance)


def linear_index_of_fuzziness(relation: ArrayLike) -> float:
    """The modified linear index of fuzziness ``2 / n**2`` times the sum of ``|mu - mu_crisp|``.

    The crisp relation is the one nearest to the relation: its entry is one where the relation exceeds 0.5 and
    zero elsewhere. The index is zero for a crisp relation and grows with the vagueness of the preferences.
    """
    values = _as_relation(relation)
    size = values.shape[0]
    crisp = np.where(values > 0.5, 1.0, 0.0)
    return 2.0 * _ordered_sum(np.abs(values - crisp)) / (float(size) * size)


def non_dominated_set(relation: ArrayLike) -> FloatArray:
    """Orlovsky's fuzzy set of non-dominated alternatives of one relation.

    The strict preference is ``max(mu(j, i) - mu(i, j), 0)``; the degree of non-dominance of alternative ``i`` is
    one minus the largest strict preference of any alternative ``j`` over it.
    """
    values = _as_relation(relation)
    strongest = np.maximum((values - values.T).max(axis=0), 0.0)
    return 1.0 - strongest


def aggregated_non_dominated_set(
    relations: ArrayLike | Sequence[ArrayLike],
    weights: Sequence[float] | None = None,
) -> FloatArray:
    """Orlovsky's non-dominated set of several relations with weights.

    It is the intersection (the minimum) of the non-dominated set of the intersection of the relations and that of
    their weighted sum. The weights are non-negative and sum to one; without them they are equal. For a single
    relation the result is its non-dominated set.
    """
    stacked = np.array([_as_relation(relation) for relation in relations], dtype=np.float64)
    count = stacked.shape[0] if stacked.ndim == 3 else 0
    if count == 0:
        raise ValueError("At least one relation is needed.")
    if any(relation.shape != stacked.shape[1:] for relation in stacked):
        raise ValueError("The relations must be defined on the same alternatives.")
    if weights is not None:
        weight_values = [float(weight) for weight in weights]
        if len(weight_values) != count:
            raise ValueError(f"{len(weight_values)} weights for {count} relations.")
        weight_sum = float(np.cumsum(weight_values)[-1])
        if any(not weight >= 0.0 for weight in weight_values) or not abs(weight_sum - 1.0) <= _WEIGHT_SUM_TOLERANCE:
            raise ValueError("The weights must be non-negative and sum to 1.")
    else:
        weight_values = [1.0 / count] * count

    intersection = stacked.min(axis=0)
    convolution = np.zeros(stacked.shape[1:])
    for expert in range(count):
        convolution = convolution + weight_values[expert] * stacked[expert]
    return np.minimum(non_dominated_set(intersection), non_dominated_set(convolution))


def rank_alternatives(degrees: ArrayLike, tolerance: float = LEVEL_TOLERANCE) -> tuple[int, ...]:
    """Alternatives by decreasing degree; degrees within ``tolerance`` keep the order of the alternatives."""
    values = np.asarray(degrees, dtype=np.float64).ravel()
    order = list(range(values.size))
    # A stable insertion sort with a tolerant comparison keeps the result a total, deterministic order.
    for position in range(1, len(order)):
        current = order[position]
        target = position
        while target > 0 and values[current] > values[order[target - 1]] + tolerance:
            order[target] = order[target - 1]
            target -= 1
        order[target] = current
    return tuple(order)


def analyze_preferences(
    relations: PreferenceRelations,
    *,
    clusterer: Clusterer | None = None,
    tie_tolerance: float = LEVEL_TOLERANCE,
) -> PreferenceAnalysis:
    """Select the most representative preference relations of a group of experts and the best alternatives.

    The relations are clustered by ``clusterer``, a function from the fuzzy tolerance between the relations to a
    :class:`vfc.Ranking` (default :func:`vfc.dpafc`). The typical point of every cluster of the first allotment
    is a representative relation; the representatives with the smallest index of fuzziness are selected and their
    non-dominated sets decide the ranking. Values that differ by no more than ``tie_tolerance`` are equal when the
    smallest index of fuzziness and the best alternatives are determined.
    """
    if not tie_tolerance >= 0.0:
        raise ValueError("The tie tolerance must not be negative.")
    distances = kuzmin_distances(relations)
    tolerance = relation_tolerance(distances)
    algorithm = dpafc if clusterer is None else clusterer
    ranked = algorithm(tolerance) if relations.expert_count >= 2 else Ranking()

    allotment = ranked[0] if len(ranked) > 0 else None
    typical = allotment.centers if allotment is not None else tuple(range(relations.expert_count))

    indices = np.array([linear_index_of_fuzziness(relation) for relation in relations.relations])
    smallest = min(indices[expert] for expert in typical)
    selected = tuple(sorted(expert for expert in typical if indices[expert] <= smallest + tie_tolerance))

    non_dominated = aggregated_non_dominated_set([relations.relations[expert] for expert in selected])
    ranking = rank_alternatives(non_dominated, tie_tolerance)
    acceptance = float(non_dominated.max())
    best = tuple(
        alternative for alternative, degree in enumerate(non_dominated) if degree >= acceptance - tie_tolerance
    )
    return PreferenceAnalysis(
        distances,
        tolerance,
        allotment,
        ranked.describe_tie(),
        tuple(typical),
        indices,
        selected,
        non_dominated,
        ranking,
        best,
        acceptance,
    )


def _as_relation(relation: ArrayLike) -> FloatArray:
    values = np.asarray(relation, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError("A preference relation must be a square matrix.")
    return values


def _ordered_sum(values: FloatArray) -> float:
    """The sum of the entries in row-major order, added from left to right."""
    flat = values.ravel()
    return float(np.cumsum(flat)[-1]) if flat.size else 0.0

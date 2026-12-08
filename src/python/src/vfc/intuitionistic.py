"""Intuitionistic fuzzy data and the algorithms D-PAIFC, D-AIFC(c) and D-PAIFC-TC.

An intuitionistic fuzzy value is a pair: a membership degree μ and a non-membership degree
ν with μ + ν ≤ 1; the rest, 1 − μ − ν, is the hesitancy. An intuitionistic fuzzy tolerance
gives such a pair for every two objects. A cluster is cut out of it by two thresholds: the
objects whose membership to the typical point is at least α and whose non-membership is at
most β.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from functools import cmp_to_key
from os import PathLike
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from . import io
from .results import Allotment, Ranking, SearchStats, ThresholdPair
from .tolerance import LEVEL_TOLERANCE

__all__ = [
    "IntuitionisticData",
    "IntuitionisticTolerance",
    "daifc",
    "dpaifc",
    "dpaifc_tc",
    "intuitionistic_closure",
    "intuitionistic_tolerance",
    "load_intuitionistic_data",
    "load_intuitionistic_tolerance",
    "parse_intuitionistic_data",
]

FloatArray = NDArray[np.float64]
DEFAULT_MAX_NODES = 50_000_000
DEFAULT_MAX_RESULTS = 200
_SUM_TOLERANCE = 1e-9
_KEPT_ALTERNATIVES = 10
_SCAN_ORDERS = ("beta-inner", "beta-outer", "order-free")


@dataclass(frozen=True, eq=False)
class IntuitionisticData:
    """Attribute data whose values are pairs (membership, non-membership)."""

    membership: FloatArray = field(repr=False)
    nonmembership: FloatArray = field(repr=False)
    attribute_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        membership = np.array(self.membership, dtype=np.float64)
        nonmembership = np.array(self.nonmembership, dtype=np.float64)
        if membership.ndim != 2 or membership.shape != nonmembership.shape:
            raise ValueError("The membership and non-membership tables must have the same shape.")
        wrong = (membership < 0.0) | (nonmembership < 0.0) | (membership + nonmembership > 1.0 + _SUM_TOLERANCE)
        if wrong.any():
            row, attribute = np.argwhere(wrong)[0]
            raise ValueError(
                f"Object {row + 1}, attribute {attribute + 1}: the pair must satisfy μ ≥ 0, ν ≥ 0, μ + ν ≤ 1."
            )
        names = tuple(self.attribute_names) or tuple(f"a{index + 1}" for index in range(membership.shape[1]))
        if len(names) != membership.shape[1]:
            raise ValueError(f"{len(names)} attribute names were given for {membership.shape[1]} attributes.")
        object.__setattr__(self, "membership", membership)
        object.__setattr__(self, "nonmembership", nonmembership)
        object.__setattr__(self, "attribute_names", names)

    @property
    def object_count(self) -> int:
        return int(self.membership.shape[0])

    @property
    def attribute_count(self) -> int:
        return int(self.membership.shape[1])

    @property
    def hesitancy(self) -> FloatArray:
        """What neither degree accounts for: 1 − μ − ν."""
        return 1.0 - self.membership - self.nonmembership


@dataclass(frozen=True, eq=False)
class IntuitionisticTolerance:
    """An intuitionistic fuzzy tolerance: a membership and a non-membership matrix.

    Both matrices must be square, symmetric, with values in [0, 1] whose sum does not exceed
    one. The diagonal is set to (1, 0), and values that differ only by rounding noise are
    merged into one.
    """

    membership: FloatArray = field(repr=False)
    nonmembership: FloatArray = field(repr=False)

    def __post_init__(self) -> None:
        membership = np.array(self.membership, dtype=np.float64)
        nonmembership = np.array(self.nonmembership, dtype=np.float64)
        if (
            membership.ndim != 2
            or membership.shape[0] != membership.shape[1]
            or nonmembership.shape != membership.shape
        ):
            raise ValueError("The membership and non-membership matrices must be square and of the same size.")
        np.fill_diagonal(membership, 1.0)
        np.fill_diagonal(nonmembership, 0.0)
        upper = np.triu(np.ones(membership.shape, dtype=bool), 1)
        asymmetric = (np.abs(membership - membership.T) > _SUM_TOLERANCE) | (
            np.abs(nonmembership - nonmembership.T) > _SUM_TOLERANCE
        )
        outside = (membership < 0.0) | (membership > 1.0) | (nonmembership < 0.0) | (nonmembership > 1.0)
        too_much = membership + nonmembership > 1.0 + _SUM_TOLERANCE
        for row, column in np.argwhere(upper & (asymmetric | outside | too_much)):
            if asymmetric[row, column]:
                raise ValueError(f"The relation is not symmetric at ({row + 1}, {column + 1}).")
            if outside[row, column]:
                raise ValueError(f"A degree at ({row + 1}, {column + 1}) lies outside [0, 1].")
            raise ValueError(
                f"Membership and non-membership at ({row + 1}, {column + 1}) sum to more than 1 "
                f"({membership[row, column]!r} + {nonmembership[row, column]!r})."
            )
        membership = np.triu(membership) + np.triu(membership, 1).T
        nonmembership = np.triu(nonmembership) + np.triu(nonmembership, 1).T
        object.__setattr__(self, "membership", _snap_values(membership))
        object.__setattr__(self, "nonmembership", _snap_values(nonmembership))

    @property
    def size(self) -> int:
        return int(self.membership.shape[0])

    def alpha_sequence(self) -> FloatArray:
        """The thresholds on the membership: its distinct positive values, ascending."""
        values = np.unique(self.membership)
        return values[values > 0.0]

    def beta_sequence(self) -> FloatArray:
        """The thresholds on the non-membership: its distinct values below one, descending."""
        values = np.unique(self.nonmembership)
        return values[values < 1.0][::-1].copy()


def parse_intuitionistic_data(text: str, source: str = "input") -> IntuitionisticData:
    """Intuitionistic attribute data from delimited text; see :func:`load_intuitionistic_data`."""
    return _data_from_table(io.parse_table(text, source))


def load_intuitionistic_data(path: str | PathLike[str]) -> IntuitionisticData:
    """Read intuitionistic attribute data.

    The numeric columns come in pairs, the membership and then the non-membership of every
    attribute; an attribute is named after its membership column without the ending ``_mu``.
    Text columns are ignored.
    """
    file = Path(path)
    return _data_from_table(io.parse_table(file.read_text(encoding="utf-8"), file.name))


def load_intuitionistic_tolerance(
    membership_path: str | PathLike[str], nonmembership_path: str | PathLike[str]
) -> IntuitionisticTolerance:
    """Read an intuitionistic fuzzy tolerance from two files with square matrices."""
    return IntuitionisticTolerance(_square_matrix(membership_path), _square_matrix(nonmembership_path))


def intuitionistic_tolerance(data: IntuitionisticData, measure: str = "hamming") -> IntuitionisticTolerance:
    """Intuitionistic fuzzy tolerance of the objects of intuitionistic attribute data.

    The similarity of two objects is built from the differences of their non-membership
    degrees and of their hesitancies, attribute by attribute: ``hamming`` uses their means,
    ``euclidean`` the mean length of the vector of the two differences.
    """
    key = _measure(measure)
    opposite = data.nonmembership
    hesitancy = data.hesitancy
    membership = np.eye(data.object_count)
    nonmembership = np.zeros((data.object_count, data.object_count))
    for first in range(data.object_count):
        for second in range(first + 1, data.object_count):
            degree, opposite_degree = _similarity(
                opposite[first], hesitancy[first], opposite[second], hesitancy[second], key
            )
            membership[first, second] = membership[second, first] = degree
            nonmembership[first, second] = nonmembership[second, first] = opposite_degree
    return IntuitionisticTolerance(membership, nonmembership)


def intuitionistic_closure(relation: IntuitionisticTolerance) -> IntuitionisticTolerance:
    """Transitive closure: max-min for the membership, min-max for the non-membership."""
    membership = relation.membership.copy()
    nonmembership = relation.nonmembership.copy()
    for pivot in range(relation.size):
        np.maximum(membership, np.minimum(membership[:, pivot, None], membership[None, pivot, :]), out=membership)
        np.minimum(
            nonmembership,
            np.maximum(nonmembership[:, pivot, None], nonmembership[None, pivot, :]),
            out=nonmembership,
        )
    return IntuitionisticTolerance(membership, nonmembership)


def dpaifc(
    relation: IntuitionisticTolerance,
    *,
    scan_order: str = "beta-inner",
    max_nodes: int = DEFAULT_MAX_NODES,
    max_results: int = DEFAULT_MAX_RESULTS,
) -> Ranking:
    """D-PAIFC: the principal allotment among intuitionistic fuzzy clusters.

    The pairs of thresholds (α, β) are tried from the loosest on; at the first pair that
    admits an allotment among fully separated clusters, the allotments with the least
    number of clusters are returned. ``scan_order`` says which threshold changes faster:
    ``beta-inner`` (default) or ``beta-outer``.

    With ``scan_order="order-free"`` no order is imposed: all pairs are examined, the least
    number of clusters over all of them is found, and the allotments are ranked by their own
    quality, the sum over the clusters of the mean difference of membership and
    non-membership. The pairs at which an allotment exists are then listed in
    ``ranking.stats.admissible_pairs``.
    """
    order = _scan_order(scan_order)
    stats = SearchStats()
    if order == "order-free":
        return Ranking(_order_free(relation, max_nodes, max_results, stats), stats)
    for alpha, beta in _threshold_pairs(relation, order):
        clusters = _initial_allotment(relation, alpha, beta)
        if clusters is None:
            continue  # some cluster is the whole set
        for cluster_count in range(2, relation.size):
            found, exhausted = _allotments(
                relation, clusters, cluster_count, 0, alpha, beta, max_nodes, max_results, stats
            )
            if found or exhausted:
                return Ranking(found, stats)
    return Ranking((), stats)


def daifc(
    relation: IntuitionisticTolerance,
    clusters: int,
    *,
    scan_order: str = "beta-inner",
    max_nodes: int = DEFAULT_MAX_NODES,
    max_results: int = DEFAULT_MAX_RESULTS,
) -> Ranking:
    """D-AIFC(c): the allotment among a given number of intuitionistic fuzzy clusters.

    The pairs of thresholds are tried from the loosest on for fully separated clusters; only
    when no pair gives an allotment among ``clusters`` clusters, two clusters are allowed to
    share one more object, and the pairs are tried again.
    """
    order = _scan_order(scan_order)
    _check_cluster_count(clusters, relation.size)
    if order == "order-free":
        raise ValueError(
            "The order-free definition is available for D-PAIFC and D-PAIFC-TC; "
            "D-AIFC(c) scans the pairs of thresholds in the order beta-inner or beta-outer."
        )
    stats = SearchStats()
    for bound in range(relation.size + 1):
        for alpha, beta in _threshold_pairs(relation, order):
            initial = _initial_allotment(relation, alpha, beta)
            if initial is None:
                continue
            found, exhausted = _allotments(
                relation, initial, clusters, bound, alpha, beta, max_nodes, max_results, stats
            )
            if found or exhausted:
                return Ranking(found, stats)
    return Ranking((), stats)


def dpaifc_tc(
    data: IntuitionisticData | IntuitionisticTolerance,
    *,
    measure: str = "hamming",
    scan_order: str = "beta-inner",
    max_nodes: int = DEFAULT_MAX_NODES,
    max_results: int = DEFAULT_MAX_RESULTS,
) -> Ranking:
    """D-PAIFC-TC: the principal allotment on the transitive closure of the tolerance.

    Given attribute data, the tolerance is built with ``measure`` first, and allotments that
    share the value of the criterion are told apart by how far the typical points lie from
    the mean objects of their clusters. Given a tolerance, D-PAIFC runs on its closure.
    """
    if isinstance(data, IntuitionisticTolerance):
        return dpaifc(intuitionistic_closure(data), scan_order=scan_order, max_nodes=max_nodes, max_results=max_results)
    key = _measure(measure)
    closure = intuitionistic_closure(intuitionistic_tolerance(data, key))
    found = dpaifc(closure, scan_order=scan_order, max_nodes=max_nodes, max_results=max_results)
    with_distance = [
        replace(allotment, tiebreaker=_prototype_dissimilarity(allotment, data, key)) for allotment in found
    ]
    # the order-free result lists the least number of clusters first; within a number the usual order
    with_distance.sort(key=lambda allotment: (allotment.cluster_count, allotment.sort_key()))
    return Ranking(with_distance, found.stats)


# --- thresholds and clusters -------------------------------------------------------------

Cluster = tuple[int, tuple[int, ...], int]
"""A candidate cluster: its typical point, its objects and the same objects as a bit set."""


def _threshold_pairs(relation: IntuitionisticTolerance, order: str) -> Iterator[tuple[float, float]]:
    alphas = [float(alpha) for alpha in relation.alpha_sequence()]
    betas = [float(beta) for beta in relation.beta_sequence()]
    if order == "beta-inner":
        pairs = ((alpha, beta) for alpha in alphas for beta in betas)
    else:
        pairs = ((alpha, beta) for beta in betas for alpha in alphas)
    for alpha, beta in pairs:
        if alpha + beta <= 1.0 + LEVEL_TOLERANCE:
            yield alpha, beta


def _initial_allotment(relation: IntuitionisticTolerance, alpha: float, beta: float) -> list[Cluster] | None:
    """The distinct clusters of a pair of thresholds; ``None`` when one of them is the whole set."""
    membership, nonmembership = relation.membership, relation.nonmembership
    inside = (membership >= alpha) & (nonmembership <= beta)
    if inside.all(axis=1).any():
        return None
    packed = np.packbits(inside, axis=1, bitorder="little")
    clusters: list[Cluster] = []
    for row in range(relation.size):
        bits = int.from_bytes(packed[row].tobytes(), "little")
        members = np.flatnonzero(inside[row])
        duplicate = any(
            existing_bits == bits
            and bool((membership[existing_row, members] == membership[row, members]).all())
            and bool((nonmembership[existing_row, members] == nonmembership[row, members]).all())
            for existing_row, _, existing_bits in clusters
        )
        if not duplicate:
            clusters.append((row, tuple(members.tolist()), bits))
    return clusters


def _allotments(
    relation: IntuitionisticTolerance,
    clusters: Sequence[Cluster],
    cluster_count: int,
    bound: int,
    alpha: float,
    beta: float,
    max_nodes: int,
    max_results: int | None,
    stats: SearchStats,
) -> tuple[list[Allotment], bool]:
    """Allotments among ``cluster_count`` of the clusters, best first, and whether the budget ran out."""
    available = len(clusters)
    stats.levels_total += 1
    if available < cluster_count:
        return [], False
    stats.levels_searched += 1
    everything = (1 << relation.size) - 1
    # what the clusters from a position onwards can still cover
    suffix_union = [0] * (available + 1)
    for index in range(available - 1, -1, -1):
        suffix_union[index] = suffix_union[index + 1] | clusters[index][2]

    results: list[Allotment] = []
    chosen = [0] * cluster_count
    nodes = 0
    exhausted = False

    def search(depth: int, first: int, covered: int) -> None:
        nonlocal nodes, exhausted
        if exhausted:
            return
        if depth == cluster_count:
            if covered == everything:
                results.append(_assemble(relation, clusters, chosen, alpha, beta, bound))
            return
        nodes += 1
        if nodes > max_nodes:
            exhausted = True
            return
        for index in range(first, available - (cluster_count - depth) + 1):
            if covered | suffix_union[index] != everything:
                return  # later clusters offer even less
            bits = clusters[index][2]
            if any((bits & clusters[chosen[earlier]][2]).bit_count() > bound for earlier in range(depth)):
                continue
            chosen[depth] = index
            search(depth + 1, index + 1, covered | bits)

    search(0, 0, 0)
    stats.nodes_visited += nodes
    stats.budget_exhausted |= exhausted
    ranked = _rank(results)
    if max_results is not None:
        del ranked[max_results:]
    return ranked, exhausted


def _rank(allotments: list[Allotment]) -> list[Allotment]:
    """Order by the criterion, then by the typical points; equal values become one number."""

    def compare(first: Allotment, second: Allotment) -> int:
        if abs(first.score - second.score) > LEVEL_TOLERANCE:
            return -1 if first.score > second.score else 1
        return (first.centers > second.centers) - (first.centers < second.centers)

    ranked = sorted(allotments, key=cmp_to_key(compare))
    for index in range(1, len(ranked)):
        if abs(ranked[index].score - ranked[index - 1].score) <= LEVEL_TOLERANCE:
            ranked[index] = replace(ranked[index], score=ranked[index - 1].score)
    return ranked


def _assemble(
    relation: IntuitionisticTolerance,
    clusters: Sequence[Cluster],
    chosen: Sequence[int],
    alpha: float,
    beta: float,
    bound: int,
) -> Allotment:
    cluster_count = len(chosen)
    membership = np.zeros((relation.size, cluster_count))
    nonmembership = np.zeros((relation.size, cluster_count))
    centers = []
    member_sets = []
    membership_term = nonmembership_term = 0.0
    for position, index in enumerate(chosen):
        row, members, _ = clusters[index]
        centers.append(row)
        member_sets.append(members)
        membership_sum = nonmembership_sum = 0.0
        for member in members:
            degree = float(relation.membership[row, member])
            opposite = float(relation.nonmembership[row, member])
            membership[member, position] = degree
            nonmembership[member, position] = opposite
            membership_sum += degree
            nonmembership_sum += opposite
        membership_term += membership_sum / len(members)
        nonmembership_term += nonmembership_sum / len(members)
    criterion = membership_term - alpha * cluster_count - (nonmembership_term - beta * cluster_count)
    return Allotment(
        alpha,
        tuple(centers),
        tuple(member_sets),
        membership,
        criterion,
        "F_IFS",
        beta=beta,
        nonmembership=nonmembership,
        intersection_bound=bound,
    )


# --- the order-free definition -----------------------------------------------------------


def _order_free(
    relation: IntuitionisticTolerance, max_nodes: int, max_results: int, stats: SearchStats
) -> list[Allotment]:
    alphas = [float(alpha) for alpha in relation.alpha_sequence()]
    betas = [float(beta) for beta in relation.beta_sequence()]
    # different pairs often give the same clusters; each distinct family is searched once
    searched: dict[tuple, list[Allotment]] = {}
    admissible: list[tuple[int, int, list[Allotment]]] = []
    for alpha_index, alpha in enumerate(alphas):
        for beta_index, beta in enumerate(betas):
            if alpha + beta > 1.0 + LEVEL_TOLERANCE:
                continue
            clusters = _initial_allotment(relation, alpha, beta)
            if clusters is None:
                continue
            signature = tuple((row, bits) for row, _, bits in clusters)
            found = searched.get(signature)
            if found is None:
                found = []
                for cluster_count in range(2, relation.size):
                    at_count, exhausted = _allotments(
                        relation, clusters, cluster_count, 0, alpha, beta, max_nodes, max_results, stats
                    )
                    if exhausted:
                        return []  # without a complete search the least number of clusters is not known
                    if at_count:
                        found = at_count
                        break
                searched[signature] = found
            if found:
                admissible.append((alpha_index, beta_index, found))
    if not admissible:
        return []

    # A pair is on the frontier when no other admissible pair is at least as loose in both
    # thresholds; the sequences run from loose to strict, so looser means a smaller index.
    def on_frontier(alpha_index: int, beta_index: int) -> bool:
        return not any(
            (other_alpha, other_beta) != (alpha_index, beta_index)
            and other_alpha <= alpha_index
            and other_beta <= beta_index
            for other_alpha, other_beta, _ in admissible
        )

    pairs = [
        ThresholdPair(
            alphas[alpha_index],
            betas[beta_index],
            found[0].cluster_count,
            on_frontier(alpha_index, beta_index),
        )
        for alpha_index, beta_index, found in admissible
    ]
    stats.admissible_pairs = tuple(pairs)

    results: list[Allotment] = []
    for cluster_count in sorted({pair.cluster_count for pair in pairs if pair.on_frontier}):
        # The least number of clusters: every allotment with that number competes, at whatever
        # pair it occurs. A larger number: only what the frontier pairs with that number give.
        least = not results
        candidates = [
            allotment
            for pair, (_, _, found) in zip(pairs, admissible, strict=True)
            if pair.cluster_count == cluster_count and (least or pair.on_frontier)
            for allotment in found
        ]
        results.extend(_ranked_by_quality(candidates)[: max_results if least else _KEPT_ALTERNATIVES])
    return results


def _ranked_by_quality(allotments: Sequence[Allotment]) -> list[Allotment]:
    distinct: dict[tuple, Allotment] = {}
    for allotment in allotments:
        key = tuple(zip(allotment.centers, allotment.clusters, strict=True))
        if key not in distinct:
            distinct[key] = _with_own_thresholds(allotment)
    return _rank(list(distinct.values()))


def _with_own_thresholds(allotment: Allotment) -> Allotment:
    """The allotment with its own thresholds and its quality in place of those of the scan."""
    assert allotment.nonmembership is not None
    least_membership, largest_nonmembership, quality = 1.0, 0.0, 0.0
    for cluster, members in enumerate(allotment.clusters):
        total = 0.0
        for member in members:
            degree = float(allotment.membership[member, cluster])
            opposite = float(allotment.nonmembership[member, cluster])
            total += degree - opposite
            least_membership = min(least_membership, degree)
            largest_nonmembership = max(largest_nonmembership, opposite)
        quality += total / len(members)
    return replace(allotment, alpha=least_membership, beta=largest_nonmembership, score=quality, criterion="Q_IFS")


# --- helpers -----------------------------------------------------------------------------


def _similarity(
    first_opposite: FloatArray,
    first_hesitancy: FloatArray,
    second_opposite: FloatArray,
    second_hesitancy: FloatArray,
    measure: str,
) -> tuple[float, float]:
    attribute_count = first_opposite.size
    opposite_difference = hesitancy_difference = euclidean = 0.0
    for attribute in range(attribute_count):
        delta_opposite = abs(float(first_opposite[attribute]) - float(second_opposite[attribute]))
        delta_hesitancy = abs(float(first_hesitancy[attribute]) - float(second_hesitancy[attribute]))
        opposite_difference += delta_opposite
        hesitancy_difference += delta_hesitancy
        euclidean += float(np.sqrt(delta_opposite * delta_opposite + delta_hesitancy * delta_hesitancy))
    if measure == "hamming":
        opposite = opposite_difference / attribute_count
        return max(0.0, 1.0 - opposite - hesitancy_difference / attribute_count), opposite
    return max(0.0, 1.0 - euclidean / (2.0 * attribute_count)), opposite_difference / (2.0 * attribute_count)


def _prototype_dissimilarity(allotment: Allotment, data: IntuitionisticData, measure: str) -> float:
    opposite, hesitancy = data.nonmembership, data.hesitancy
    total = 0.0
    for center, members in zip(allotment.centers, allotment.clusters, strict=True):
        index = list(members)
        mean_opposite = np.cumsum(opposite[index], axis=0)[-1] / len(index)
        mean_hesitancy = np.cumsum(hesitancy[index], axis=0)[-1] / len(index)
        similarity, _ = _similarity(opposite[center], hesitancy[center], mean_opposite, mean_hesitancy, measure)
        total += 1.0 - similarity
    return total


def _snap_values(matrix: FloatArray) -> FloatArray:
    """Replace values that differ only by rounding noise by the smallest value of their group."""
    distinct = np.unique(matrix)
    starts_group = np.concatenate(([True], np.diff(distinct) > LEVEL_TOLERANCE))
    if starts_group.all():
        return matrix
    representative = distinct[starts_group][np.cumsum(starts_group) - 1]
    return representative[np.searchsorted(distinct, matrix)]


def _data_from_table(table: io.Table) -> IntuitionisticData:
    if not table.rows:
        raise ValueError(f"{table.source}: the file contains no data rows.")
    numeric = [column for column in range(table.column_count) if table.is_numeric_column(column)]
    if not numeric or len(numeric) % 2 != 0:
        raise ValueError(
            f"{table.source}: intuitionistic data need an even number of numeric columns "
            f"(membership and non-membership of every attribute); found {len(numeric)}."
        )
    object_count, attribute_count = len(table.rows), len(numeric) // 2
    membership = np.empty((object_count, attribute_count))
    nonmembership = np.empty((object_count, attribute_count))
    names = []
    for attribute in range(attribute_count):
        membership_column, nonmembership_column = numeric[2 * attribute], numeric[2 * attribute + 1]
        header = "" if table.header is None else table.header[membership_column]
        if not header:
            names.append(f"a{attribute + 1}")
        else:
            names.append(header[:-3] if header.lower().endswith("_mu") else header)
        for row in range(object_count):
            membership[row, attribute] = table.number(row, membership_column)
            nonmembership[row, attribute] = table.number(row, nonmembership_column)
    return IntuitionisticData(membership, nonmembership, tuple(names))


def _square_matrix(path: str | PathLike[str]) -> FloatArray:
    file = Path(path)
    table = io.parse_table(file.read_text(encoding="utf-8"), file.name)
    if not table.rows:
        raise ValueError(f"{table.source}: the file contains no data rows.")
    first_column = 0 if table.is_numeric_column(0) else 1
    size = len(table.rows)
    if table.column_count - first_column != size:
        raise ValueError(
            f"{table.source}: a square matrix is expected, found {size} rows and "
            f"{table.column_count - first_column} columns."
        )
    return np.array([[table.number(row, column + first_column) for column in range(size)] for row in range(size)])


def _scan_order(name: str) -> str:
    key = name.strip().lower() or "beta-inner"
    if key not in _SCAN_ORDERS:
        raise ValueError(f"Unknown scan order: '{name}'. Valid names: beta-inner, beta-outer, order-free")
    return key


def _measure(name: str) -> str:
    key = name.strip().lower() or "hamming"
    if key not in ("hamming", "euclidean"):
        raise ValueError(f"Unknown intuitionistic measure: '{name}'. Valid names: hamming, euclidean")
    return key


def _check_cluster_count(cluster_count: int, object_count: int) -> None:
    if not 2 <= cluster_count < object_count:
        raise ValueError(f"The number of clusters must satisfy 2 ≤ c < n = {object_count}; got {cluster_count}.")

"""Validity measures of an allotment and its comparison with known classes."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .results import Allotment

__all__ = [
    "AllotmentMeasures",
    "ClusterCountBounds",
    "ClusterIndices",
    "ClusterSizeSelection",
    "ClusterSizeStep",
    "ExternalValidation",
    "allotment_measures",
    "cluster_count_bounds",
    "cluster_count_possibility",
    "external_validation",
    "least_max_size",
    "select_max_size",
]


@dataclass(frozen=True)
class ClusterIndices:
    """Indices of one fuzzy cluster."""

    linear_fuzziness: float
    quadratic_fuzziness: float
    density: float


@dataclass(frozen=True)
class AllotmentMeasures:
    """Validity measures of an allotment: V_LMF, V_QMF and V_MSC."""

    linear_fuzziness: float
    quadratic_fuzziness: float
    separation_compactness: float
    clusters: tuple[ClusterIndices, ...]

    def value(self, measure: str) -> float:
        """The measure named ``lmf``, ``qmf`` or ``msc``."""
        key = measure.strip().lower()
        if key == "lmf":
            return self.linear_fuzziness
        if key == "qmf":
            return self.quadratic_fuzziness
        if key == "msc":
            return self.separation_compactness
        raise ValueError(f"Unknown validity measure: '{measure}'. Valid names: lmf, qmf, msc")


@dataclass(frozen=True)
class ExternalValidation:
    """Agreement of an allotment with known classes."""

    purity: float
    rand_index: float
    adjusted_rand_index: float
    normalized_mutual_information: float
    fowlkes_mallows: float
    majority_class: tuple[int, ...]
    """For every cluster, the index of the class most of its objects belong to."""
    majority_name: tuple[str, ...]


def allotment_measures(allotment: Allotment) -> AllotmentMeasures:
    """Linear and quadratic fuzziness and the measure of separation and compactness.

    The fuzziness of a cluster is the distance of its membership function, on the objects of
    the cluster, from the nearest crisp set; the measures of the allotment are the sums over
    the clusters. The measure of separation and compactness is the mean density of the
    clusters plus the weight of the shared objects minus the threshold.
    """
    cluster_count = allotment.cluster_count
    object_count = allotment.object_count
    coverage = np.zeros(object_count, dtype=np.intp)
    clusters = []
    linear_sum = quadratic_sum = density_sum = 0.0
    for cluster, members in enumerate(allotment.clusters):
        absolute_deviation = squared_deviation = membership_sum = 0.0
        for member in members:
            membership = float(allotment.membership[member, cluster])
            deviation = 1.0 - membership if membership > 0.5 else membership
            absolute_deviation += deviation
            squared_deviation += deviation * deviation
            membership_sum += membership
            coverage[member] += 1
        linear = 2.0 * absolute_deviation / len(members)
        quadratic = 2.0 * math.sqrt(squared_deviation) / math.sqrt(len(members))
        density = membership_sum / len(members)
        clusters.append(ClusterIndices(linear, quadratic, density))
        linear_sum += linear
        quadratic_sum += quadratic
        density_sum += density

    shared_membership = 0.0
    for cluster, members in enumerate(allotment.clusters):
        for member in members:
            if coverage[member] > 1:
                shared_membership += float(allotment.membership[member, cluster])
    separation_compactness = (
        density_sum / cluster_count + cluster_count / object_count * shared_membership - allotment.alpha
    )
    return AllotmentMeasures(linear_sum, quadratic_sum, separation_compactness, tuple(clusters))


def external_validation(
    allotment: Allotment,
    labels: ArrayLike,
    class_names: Sequence[str] | None = None,
) -> ExternalValidation:
    """Purity, Rand index, adjusted Rand index, NMI and the Fowlkes–Mallows index.

    ``labels`` gives the class of every object as an index from zero. An object that belongs
    to several clusters is counted in the one where its membership is largest.
    """
    classes = np.asarray(labels, dtype=np.intp)
    object_count = classes.size
    if object_count != allotment.object_count:
        raise ValueError(
            f"{object_count} class labels were given for an allotment of {allotment.object_count} objects."
        )
    class_count = int(classes.max()) + 1 if class_names is None else len(class_names)
    names = tuple(class_names) if class_names is not None else tuple(str(index) for index in range(class_count))
    cluster_of = np.maximum(allotment.labels, 0)

    contingency = np.zeros((allotment.cluster_count, class_count), dtype=np.int64)
    np.add.at(contingency, (cluster_of, classes), 1)
    cluster_sizes = contingency.sum(axis=1)
    class_sizes = contingency.sum(axis=0)

    majority_class = tuple(int(index) for index in contingency.argmax(axis=1))
    purity = float(contingency.max(axis=1).sum()) / object_count

    def pairs(counts: NDArray[np.int64]) -> int:
        return int((counts * (counts - 1) // 2).sum())

    together_in_both = pairs(contingency)
    together_in_cluster = pairs(cluster_sizes)
    together_in_class = pairs(class_sizes)
    all_pairs = object_count * (object_count - 1) // 2
    apart_in_both = all_pairs - together_in_cluster - together_in_class + together_in_both
    rand_index = (together_in_both + apart_in_both) / all_pairs if all_pairs > 0 else 1.0

    expected = together_in_cluster * together_in_class / all_pairs if all_pairs > 0 else 0.0
    denominator = 0.5 * (together_in_cluster + together_in_class) - expected
    adjusted_rand_index = 1.0 if denominator == 0.0 else (together_in_both - expected) / denominator

    mutual_information = 0.0
    for cluster in range(allotment.cluster_count):
        for index in range(class_count):
            count = int(contingency[cluster, index])
            if count == 0:
                continue
            mutual_information += (
                count
                / object_count
                * math.log(count * object_count / (float(cluster_sizes[cluster]) * float(class_sizes[index])))
            )
    entropy_sum = _entropy(class_sizes, object_count) + _entropy(cluster_sizes, object_count)
    normalized_mutual_information = max(0.0, 2.0 * mutual_information / entropy_sum) if entropy_sum > 0 else 1.0

    fowlkes_mallows = (
        together_in_both / math.sqrt(together_in_cluster * together_in_class)
        if together_in_cluster > 0 and together_in_class > 0
        else 0.0
    )
    return ExternalValidation(
        purity,
        rand_index,
        adjusted_rand_index,
        normalized_mutual_information,
        fowlkes_mallows,
        majority_class,
        tuple(names[index] for index in majority_class),
    )


def _entropy(counts: NDArray[np.int64], total: int) -> float:
    entropy = 0.0
    for count in counts:
        if count == 0:
            continue
        share = int(count) / total
        entropy -= share * math.log(share)
    return entropy


@dataclass(frozen=True)
class ClusterCountBounds:
    """The potential numbers of clusters around the number found.

    ``possibility[index]`` is the possibility degree of ``least + index`` clusters.
    """

    least: int
    largest: int
    possibility: tuple[float, ...]


def cluster_count_possibility(
    object_count: int, cluster_count: int, alpha: float, count: int, shape: str = "triangular"
) -> float:
    """Possibility degree of ``count`` clusters when ``cluster_count`` were found at the threshold ``alpha``."""
    return max(0.0, _count_possibility(object_count, cluster_count, alpha, _count_shape(shape))(count))


def cluster_count_bounds(
    object_count: int, cluster_count: int, alpha: float, shape: str = "triangular"
) -> ClusterCountBounds:
    """Least and largest potential numbers of clusters.

    The number of clusters found is a fuzzy number with the mode ``cluster_count`` on the
    range from 2 to ``object_count − 1``; its membership function is ``triangular`` or
    ``gaussian``. The potential numbers are those whose possibility is at least ``alpha``.
    """
    if object_count < 3:
        raise ValueError("At least three objects are needed.")
    if not 2 <= cluster_count < object_count:
        raise ValueError(f"The number of clusters must satisfy 2 ≤ c < n = {object_count}; got {cluster_count}.")
    if not 0.0 < alpha < 1.0:
        raise ValueError("The threshold α must lie strictly between 0 and 1.")
    possibility = _count_possibility(object_count, cluster_count, alpha, _count_shape(shape))
    comparison_tolerance = 1e-12
    least = largest = cluster_count
    while least - 1 >= 2 and possibility(least - 1) >= alpha - comparison_tolerance:
        least -= 1
    while largest + 1 <= object_count - 1 and possibility(largest + 1) >= alpha - comparison_tolerance:
        largest += 1
    return ClusterCountBounds(least, largest, tuple(possibility(count) for count in range(least, largest + 1)))


@dataclass(frozen=True, eq=False)
class ClusterSizeStep:
    """What one bound on the size of a cluster gives: the best allotment, if any, and its measures."""

    max_size: int
    allotment: Allotment | None
    measures: AllotmentMeasures | None
    tied: bool
    """True when a second allotment shares the best value of the criterion."""


@dataclass(frozen=True, eq=False)
class ClusterSizeSelection:
    """Scan over the largest number of objects in a cluster."""

    optimal_max_size: int | None
    """The first bound after which the validity measure does not change; ``None`` when there is none."""
    steps: tuple[ClusterSizeStep, ...]
    budget_exhausted: bool = False
    """A combination search stopped at its node budget, so some steps may be incomplete."""

    @property
    def allotment(self) -> Allotment | None:
        """The allotment of the optimal bound."""
        for step in self.steps:
            if step.max_size == self.optimal_max_size:
                return step.allotment
        return None


def least_max_size(tolerance: ArrayLike, *, data: ArrayLike | None = None, criterion: str = "f1") -> int | None:
    """The least sensible bound on the size of a cluster: the smallest cluster of the principal allotment.

    The principal allotment is constructed by D-PAFC; with ``data``, the normalised attribute
    data of the tolerance, by D-PAFC-TC. ``None`` is returned when there is no allotment.
    """
    from .prototype import dpafc_tc
    from .relational import dpafc

    if data is None:
        principal = dpafc(tolerance, criterion=criterion)
    else:
        principal = dpafc_tc(tolerance, data=data, criterion=criterion)
    return min(principal[0].sizes) if principal else None


def select_max_size(
    tolerance: ArrayLike,
    first: int,
    last: int,
    *,
    measure: str = "lmf",
    criterion: str = "f1",
    max_nodes: int | None = None,
) -> ClusterSizeSelection:
    """Run D-AFC(u) for every bound ``u`` from ``first`` to ``last`` and find where the structure settles.

    The optimal bound is the first one whose validity measure (``lmf``, ``qmf`` or ``msc``)
    equals that of the next bound. A bound without an allotment is recorded and breaks the
    comparison with its neighbours.
    """
    from .relational import DEFAULT_MAX_NODES, dafc_u

    object_count = np.asarray(tolerance).shape[0]
    if first < 1 or last >= object_count or first > last:
        raise ValueError(f"The range of u must satisfy 1 ≤ first ≤ last < n = {object_count}; got {first}..{last}.")
    AllotmentMeasures(0.0, 0.0, 0.0, ()).value(measure)  # an unknown name fails before the scan
    steps: list[ClusterSizeStep] = []
    optimal: int | None = None
    previous: ClusterSizeStep | None = None
    budget_exhausted = False
    for max_size in range(first, last + 1):
        found = dafc_u(tolerance, max_size, criterion=criterion, max_nodes=max_nodes or DEFAULT_MAX_NODES)
        budget_exhausted = budget_exhausted or found.stats.budget_exhausted
        if not found:
            step = ClusterSizeStep(max_size, None, None, False)
        else:
            tied = len(found) > 1 and abs(found[0].score - found[1].score) < 1e-12
            step = ClusterSizeStep(max_size, found[0], allotment_measures(found[0]), tied)
        steps.append(step)
        if (
            optimal is None
            and previous is not None
            and previous.measures is not None
            and step.measures is not None
            and abs(step.measures.value(measure) - previous.measures.value(measure)) <= 1e-12
        ):
            optimal = previous.max_size
        previous = step
    return ClusterSizeSelection(optimal, tuple(steps), budget_exhausted)


def _count_shape(shape: str) -> str:
    key = shape.strip().lower()
    if key not in ("triangular", "gaussian"):
        raise ValueError(f"Unknown shape: '{shape}'. Valid names: triangular, gaussian")
    return key


def _count_possibility(object_count: int, cluster_count: int, alpha: float, shape: str) -> Callable[[int], float]:
    if shape == "triangular":

        def triangular(count: int) -> float:
            if count < cluster_count:
                return 1.0 - (cluster_count - count) / (cluster_count - 1)
            return 1.0 - (count - cluster_count) / (object_count - cluster_count)

        return triangular

    scale = math.sqrt(-2.0 * math.log(1.0 - alpha))
    left_spread = (1.0 - alpha) * (cluster_count - 1) / scale
    right_spread = (1.0 - alpha) * (object_count - cluster_count) / scale
    spread = max(left_spread, right_spread)

    def gaussian(count: int) -> float:
        standardised = (count - cluster_count) / spread
        return math.exp(-0.5 * standardised * standardised)

    return gaussian

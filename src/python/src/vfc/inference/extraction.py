"""Fuzzy rule bases from an allotment of the D-AFC family.

:func:`extract_rules` builds one rule per fuzzy cluster of an :class:`~vfc.results.Allotment`.
The antecedent terms follow the construction of Viattchenin's monograph for the allotment
``R*_c(X) = {A^1_(α), ..., A^c_(α)}``:

* the support of the cluster ``A^l_α`` (the objects with membership at least ``α``) gives the
  range ``[x_min, x_max]`` of every attribute;
* the kernel (the typical points, whose membership equals the height of the cluster) gives the
  core ``[m_low, m_high]``;
* the feet lie on the lines through ``(m_low, 1), (x_min, 1 - α)`` and ``(m_high, 1),
  (x_max, 1 - α)``, that is ``a = m_low - (m_low - x_min) / α`` and
  ``d = m_high + (x_max - m_high) / α``.

The trapezoid ``(a, m_low, m_high, d)`` degenerates to a triangle when the kernel holds one
point. The triangular shape puts the apex at the typical point of the cluster and the Gaussian
shape puts a Gaussian on the middle of the core with the degree ``1 - α`` at the farther end
of the support; both are extensions of the monograph. Antecedent terms keep height 1 even for
subnormal clusters.

Five kinds of rule base exist:

``"allotment"``
    A Mamdani system with one output ``y_l`` per cluster on ``[0, 1]``. The consequent is
    ``high`` for the own output and ``low`` for the outputs of the clusters that share objects
    with the cluster, with ``high = (α, μ_low, μ_high, 1)`` and ``low = (0, 1 - μ_high,
    1 - μ_low, 1 - α)``, where ``μ_low`` and ``μ_high`` are the least and the largest
    membership over the support of the cluster.
``"classifier"``
    A classifier: the class of rule ``l`` is the class of cluster ``l``.
``"mamdani"``
    A Mamdani regression of a target column with one output term per cluster.
``"sugeno-zero"``, ``"sugeno-first"``
    A Takagi-Sugeno regression of a target column with constant or linear consequents fitted
    by :func:`fit_sugeno`.

>>> allotment = vfc.dafc(vfc.build_tolerance(data, distance="squared-euclidean", normalization="max"), 2)
>>> system = extract_rules(allotment, data)
>>> system.describe(system.rules[0])
'IF x1 is C1 AND x2 is C1 THEN y1 is high AND y2 is low'
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..results import Allotment
from .membership import SHAPES, Gaussian, MembershipFunction, Trapezoidal, Triangular
from .system import FuzzyInferenceSystem, Rule, Term, Variable

__all__ = [
    "RULE_BASE_KINDS",
    "ClusterSets",
    "describe_cluster",
    "extract_rules",
    "fit_sugeno",
    "fit_term",
]

RULE_BASE_KINDS = ("allotment", "classifier", "mamdani", "sugeno-zero", "sugeno-first")
"""Names of the kinds of rule base."""

_REGRESSION_KINDS = ("mamdani", "sugeno-zero", "sugeno-first")
_KERNEL_TOLERANCE = 1e-12
_RIDGE = 1e-9
"""Ridge term of the fit of the Sugeno consequents, relative to the mean diagonal of ``X'WX``."""
_SINGULAR_PIVOT = 1e-300
_MINIMAL_LEVEL_AT_REACH = 1e-6


@dataclass(frozen=True)
class ClusterSets:
    """The sets of one fuzzy cluster at the threshold of its allotment.

    ``support`` holds the objects whose membership is positive and at least the threshold,
    ``kernel`` the typical points among them (membership equal to the height), and
    ``least_membership`` and ``largest_membership`` the extreme memberships over the support.
    The largest membership is the height of the cluster; a cluster of height below 1 is subnormal.
    """

    support: tuple[int, ...]
    kernel: tuple[int, ...]
    least_membership: float
    largest_membership: float

    @property
    def height(self) -> float:
        """The height of the cluster: its largest membership."""
        return self.largest_membership


def describe_cluster(allotment: Allotment, cluster: int) -> ClusterSets:
    """The support, kernel and membership range of a cluster of an allotment."""
    membership = allotment.membership[:, cluster]
    support = tuple(int(index) for index in np.flatnonzero((membership > 0) & (membership >= allotment.alpha)))
    if not support:
        return ClusterSets((), (), 0.0, 0.0)
    degrees = membership[list(support)]
    largest = float(degrees.max())
    # typical points: the objects where the membership attains the height of the cluster
    kernel = tuple(index for index in support if membership[index] >= largest - _KERNEL_TOLERANCE)
    return ClusterSets(support, kernel, float(degrees.min()), largest)


def fit_term(
    data: ArrayLike,
    column: int,
    sets: ClusterSets,
    typical_point: int,
    alpha: float,
    *,
    shape: str = "trapezoidal",
) -> MembershipFunction:
    """The antecedent term of a cluster on one column of the data, built from its sets (see the module description).

    ``typical_point`` is the index of the typical point of the cluster, ``alpha`` its threshold.
    """
    _check_shape(shape)
    values = np.asarray(data, dtype=np.float64)[:, column]
    support_min, support_max = float(values[list(sets.support)].min()), float(values[list(sets.support)].max())
    core_min, core_max = float(values[list(sets.kernel)].min()), float(values[list(sets.kernel)].max())

    if shape == "triangular":
        apex = float(values[typical_point]) if typical_point in sets.kernel else (core_min + core_max) / 2
        return Triangular(_left_foot(apex, support_min, alpha), apex, _right_foot(apex, support_max, alpha))
    if shape == "gaussian":
        center = (core_min + core_max) / 2
        reach = max(center - support_min, support_max - center)
        # the degree is 1 - alpha at the farther end of the support; 1 - alpha is floored so that alpha = 1 stays finite
        level_at_reach = max(1 - alpha, _MINIMAL_LEVEL_AT_REACH)
        sigma = reach / math.sqrt(-2 * math.log(level_at_reach))
        return Gaussian(center, max(sigma, Gaussian.MIN_SIGMA * (1 + abs(center))))
    return Trapezoidal(
        _left_foot(core_min, support_min, alpha), core_min, core_max, _right_foot(core_max, support_max, alpha)
    )


def extract_rules(
    allotment: Allotment,
    data: ArrayLike,
    *,
    kind: str = "allotment",
    shape: str = "trapezoidal",
    target_column: int | None = None,
    feature_names: Sequence[str] | None = None,
    labels: ArrayLike | None = None,
    class_names: Sequence[str] | None = None,
    name: str | None = None,
) -> FuzzyInferenceSystem:
    """A fuzzy rule base with one rule per fuzzy cluster of an allotment.

    ``data`` is the table of objects by attributes the allotment was built on. ``kind`` is
    one of :data:`RULE_BASE_KINDS` and ``shape`` one of :data:`~vfc.inference.membership.SHAPES`
    (the shape of the antecedent terms and of the output terms of a Mamdani regression).
    ``target_column`` is the column that is the output of a regression (``mamdani``,
    ``sugeno-zero``, ``sugeno-first``) and is excluded from the inputs. ``feature_names`` name
    all columns, the target included; they default to ``x1, x2, …``.

    ``labels`` are the true classes of the objects (indices into ``class_names``). With them
    the class of a classifier rule is the majority class of its cluster and the outputs of an
    allotment system are named after it; without them the clusters are the classes. A cluster
    whose set of objects at the threshold is empty gets no rule.

    Raises ``ValueError`` when the allotment is empty or does not match the data, or when an
    option is missing or unknown.
    """
    _check_choice(kind, RULE_BASE_KINDS, "kind of rule base")
    _check_shape(shape)
    table = np.asarray(data, dtype=np.float64)
    if table.ndim != 2:
        raise ValueError("The data must be a table of objects by attributes.")
    object_count, column_count = table.shape
    cluster_count = allotment.cluster_count
    if cluster_count == 0:
        raise ValueError("The allotment is empty.")
    if allotment.membership.shape != (object_count, cluster_count):
        raise ValueError(
            f"Membership matrix is {allotment.membership.shape[0]}×{allotment.membership.shape[1]}, "
            f"expected {object_count}×{cluster_count} (objects × clusters)."
        )
    alpha = allotment.alpha
    if not 0 < alpha <= 1:
        raise ValueError(f"alpha must lie in (0, 1], got {alpha}.")

    regression = kind in _REGRESSION_KINDS
    if regression and (target_column is None or not 0 <= target_column < column_count):
        raise ValueError("A target column is required for Mamdani / Sugeno regression.")
    label_array = None if labels is None else np.asarray(labels, dtype=np.intp)
    if label_array is not None and (label_array.shape != (object_count,) or class_names is None):
        raise ValueError("Labels need one entry per object and class names.")

    if feature_names is not None and len(feature_names) == column_count:
        column_names = [str(feature) for feature in feature_names]
    else:
        column_names = [f"x{column + 1}" for column in range(column_count)]
    input_columns = [column for column in range(column_count) if not regression or column != target_column]

    clusters = [describe_cluster(allotment, cluster) for cluster in range(cluster_count)]
    kept_clusters = [cluster for cluster in range(cluster_count) if clusters[cluster].support]
    if not kept_clusters:
        raise ValueError("Every α-level set is empty.")

    inputs = []
    for column in input_columns:
        terms = tuple(
            Term(
                f"C{cluster + 1}",
                fit_term(table, column, clusters[cluster], allotment.centers[cluster], alpha, shape=shape),
            )
            for cluster in kept_clusters
        )
        inputs.append(_with_universe(column_names[column], table[:, column], terms))

    class_of_cluster, all_class_names = _cluster_classes(allotment, clusters, label_array, class_names)

    system_classes: tuple[str, ...] = ()
    outputs: list[Variable] = []
    if kind == "allotment":
        for cluster in kept_clusters:
            least, largest = clusters[cluster].least_membership, clusters[cluster].largest_membership
            outputs.append(
                Variable(
                    f"y{cluster + 1}",
                    0.0,
                    1.0,
                    (
                        Term("high", Trapezoidal(alpha, least, largest, 1.0)),
                        Term("low", Trapezoidal(0.0, 1 - largest, 1 - least, 1 - alpha)),
                    ),
                )
            )
        system_classes = tuple(all_class_names[class_of_cluster[cluster]] for cluster in kept_clusters)
    elif kind == "classifier":
        system_classes = tuple(all_class_names)
    elif kind == "mamdani":
        assert target_column is not None
        terms = tuple(
            Term(
                f"C{cluster + 1}",
                fit_term(table, target_column, clusters[cluster], allotment.centers[cluster], alpha, shape=shape),
            )
            for cluster in kept_clusters
        )
        outputs.append(_with_universe(column_names[target_column], table[:, target_column], terms))
    else:
        assert target_column is not None
        outputs.append(_with_universe(column_names[target_column], table[:, target_column], ()))

    sugeno_order = 1 if kind == "sugeno-first" else 0
    rules = []
    for rule_index, cluster in enumerate(kept_clusters):
        antecedent = (rule_index,) * len(input_columns)
        label = f"C{cluster + 1}"
        if kind == "allotment":
            # high for the own output, low for the outputs of clusters that share objects with this one, none otherwise
            consequent = tuple(
                0
                if output_position == rule_index
                else 1
                if set(clusters[cluster].support) & set(clusters[kept_clusters[output_position]].support)
                else -1
                for output_position in range(len(kept_clusters))
            )
            rules.append(Rule(label=label, antecedent=antecedent, consequent=consequent))
        elif kind == "classifier":
            rules.append(Rule(label=label, antecedent=antecedent, class_index=class_of_cluster[cluster]))
        elif kind == "mamdani":
            rules.append(Rule(label=label, antecedent=antecedent, consequent=(rule_index,)))
        else:
            coefficients = (0.0,) * (1 if sugeno_order == 0 else len(input_columns) + 1)
            rules.append(Rule(label=label, antecedent=antecedent, coefficients=coefficients))

    system = FuzzyInferenceSystem(
        name=name if name is not None else "fis",
        kind="classifier" if kind == "classifier" else "mamdani" if kind in ("allotment", "mamdani") else "sugeno",
        sugeno_order=sugeno_order,
        inputs=tuple(inputs),
        outputs=tuple(outputs),
        classes=system_classes,
        rules=tuple(rules),
    )
    if system.kind == "sugeno":
        assert target_column is not None
        system = fit_sugeno(system, table[:, input_columns], table[:, target_column])
    return system


def fit_sugeno(system: FuzzyInferenceSystem, inputs: ArrayLike, targets: ArrayLike) -> FuzzyInferenceSystem:
    """A copy of a Sugeno system with the consequents fitted to a sample by local weighted least squares.

    Rule ``k`` is fitted on its own to the sample, every object weighted by the firing strength
    of the rule for it, so every rule stays an interpretable local model. The weights are
    taken from the rule as if it were enabled with weight 1, so toggling a rule does not change
    its fit. A small ridge term keeps singular local fits solvable (the intercept is not
    penalised); a rule that never fires on the sample becomes the constant mean of the targets.
    Call it again after the antecedent terms are edited.

    ``inputs`` is the table of objects by input variables, ``targets`` the values to fit.
    """
    if system.kind != "sugeno":
        raise ValueError("Only Sugeno consequents can be fitted.")
    table = np.asarray(inputs, dtype=np.float64)
    values = np.asarray(targets, dtype=np.float64)
    if table.ndim != 2 or table.shape[1] != len(system.inputs):
        raise ValueError("Input columns do not match the system inputs.")
    if values.shape != (table.shape[0],):
        raise ValueError("One target per row expected.")

    coefficient_count = 1 if system.sugeno_order == 0 else table.shape[1] + 1
    target_mean = float(values.mean()) if table.shape[0] else 0.0
    fitted_rules = []
    for rule in system.rules:
        unweighted_rule = Rule(antecedent=rule.antecedent, negated=rule.negated, connective=rule.connective)
        normal_matrix = np.zeros((coefficient_count, coefficient_count))  # X'WX
        right_hand_side = np.zeros(coefficient_count)  # X'Wy
        firing_total = 0.0
        for row, target in zip(table, values, strict=True):
            firing = system.firing_strength(unweighted_rule, row)
            if firing <= 0:
                continue
            firing_total += firing
            regressors = np.concatenate(([1.0], row))[:coefficient_count]
            weighted_regressors = firing * regressors
            right_hand_side += weighted_regressors * target
            normal_matrix += np.outer(weighted_regressors, regressors)
        if firing_total <= 0:
            # the rule never fires on the sample: fall back to a constant at the global mean
            coefficients = (target_mean,) + (0.0,) * (coefficient_count - 1)
        else:
            ridge = _RIDGE * float(np.trace(normal_matrix)) / coefficient_count
            for diagonal in range(1, coefficient_count):  # the intercept is not penalised
                normal_matrix[diagonal, diagonal] += ridge
            coefficients = tuple(float(coefficient) for coefficient in _solve(normal_matrix, right_hand_side))
        fitted_rules.append(replace(rule, coefficients=coefficients))
    return replace(system, rules=tuple(fitted_rules))


def _solve(matrix: NDArray[np.float64], right_hand_side: NDArray[np.float64]) -> NDArray[np.float64]:
    """Gaussian elimination with partial pivoting; the coefficient of a singular column stays 0."""
    size = right_hand_side.size
    reduced = matrix.copy()
    values = right_hand_side.copy()
    for pivot_column in range(size):
        pivot_row = pivot_column + int(np.argmax(np.abs(reduced[pivot_column:, pivot_column])))
        if abs(reduced[pivot_row, pivot_column]) < _SINGULAR_PIVOT:
            continue
        if pivot_row != pivot_column:
            reduced[[pivot_column, pivot_row]] = reduced[[pivot_row, pivot_column]]
            values[[pivot_column, pivot_row]] = values[[pivot_row, pivot_column]]
        for row in range(pivot_column + 1, size):
            factor = reduced[row, pivot_column] / reduced[pivot_column, pivot_column]
            if factor == 0:
                continue
            reduced[row, pivot_column:] -= factor * reduced[pivot_column, pivot_column:]
            values[row] -= factor * values[pivot_column]
    solution = np.zeros(size)
    for row in range(size - 1, -1, -1):
        if abs(reduced[row, row]) < _SINGULAR_PIVOT:
            continue
        remainder = values[row] - float(reduced[row, row + 1 :] @ solution[row + 1 :])
        solution[row] = remainder / reduced[row, row]
    return solution


def _left_foot(core: float, support_min: float, alpha: float) -> float:
    # the line through (core, 1) and (support bound, 1 - alpha) reaches 0 at core -/+ |core - bound| / alpha
    return core - (core - support_min) / alpha


def _right_foot(core: float, support_max: float, alpha: float) -> float:
    return core + (support_max - core) / alpha


def _with_universe(name: str, column_values: NDArray[np.float64], terms: tuple[Term, ...]) -> Variable:
    """A variable whose universe covers the data of its column and the supports of its terms."""
    lower, upper = float(column_values.min()), float(column_values.max())
    for term in terms:
        term_lower, term_upper = term.function.support
        lower, upper = min(lower, term_lower), max(upper, term_upper)
    if upper - lower < 1e-12:
        lower, upper = lower - 0.5, upper + 0.5
    return Variable(name, lower, upper, terms)


def _cluster_classes(
    allotment: Allotment,
    clusters: list[ClusterSets],
    labels: NDArray[np.intp] | None,
    class_names: Sequence[str] | None,
) -> tuple[list[int], tuple[str, ...]]:
    """The class index of every cluster and the list of class names (the majority class when labels are known)."""
    cluster_count = len(clusters)
    if labels is None or class_names is None:
        return list(range(cluster_count)), tuple(f"C{number}" for number in range(1, cluster_count + 1))

    class_of_cluster = []
    for cluster in range(cluster_count):
        votes = np.zeros(len(class_names), dtype=np.intp)
        for object_index in clusters[cluster].support:
            votes[labels[object_index]] += 1
        # the first class with the most votes; a tie goes to the class of the typical point
        majority = int(np.argmax(votes))
        typical_point = allotment.centers[cluster] if len(allotment.centers) > cluster else -1
        if typical_point >= 0 and votes[labels[typical_point]] == votes[majority]:
            majority = int(labels[typical_point])
        class_of_cluster.append(majority)
    return class_of_cluster, tuple(class_names)


def _check_choice(value: str, valid: tuple[str, ...], what: str) -> None:
    if value not in valid:
        raise ValueError(f"Unknown {what}: '{value}'. Valid names: {', '.join(valid)}")


def _check_shape(shape: str) -> None:
    _check_choice(shape, SHAPES, "shape of membership function")

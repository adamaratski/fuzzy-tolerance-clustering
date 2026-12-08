"""Quality of a fuzzy inference system on a sample: classification and regression reports.

>>> report = classification_report(system, inputs, truth)
>>> report.accuracy
0.95
>>> regression_report(sugeno_system, inputs, targets).rmse
0.12
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .system import FuzzyInferenceSystem

__all__ = ["ClassificationReport", "RegressionReport", "classification_report", "regression_report"]


@dataclass(frozen=True, eq=False)
class ClassificationReport:
    """Classification quality on a labelled sample.

    ``confusion[true, predicted]`` counts the objects of every true class by the class
    assigned to them. Two extra columns follow the classes: ``ambiguous`` (the best score is
    tied, the object is "double-classified") and ``rejected`` (no evidence for any class).
    ``classes`` names the rows and the first columns.
    """

    correct: int
    misclassified: int
    ambiguous: int
    rejected: int
    confusion: NDArray[np.intp]
    classes: tuple[str, ...]

    @property
    def total(self) -> int:
        """The number of objects."""
        return self.correct + self.misclassified + self.ambiguous + self.rejected

    @property
    def accuracy(self) -> float:
        """The share of the objects assigned to their true class; ambiguous and rejected objects count as errors."""
        return self.correct / self.total if self.total else 0.0


@dataclass(frozen=True)
class RegressionReport:
    """Regression quality. The root mean squared and the mean absolute error are taken over the
    ``evaluated`` objects on which some rule fired; ``no_fire`` objects had no output."""

    rmse: float
    mae: float
    evaluated: int
    no_fire: int


def classification_report(
    system: FuzzyInferenceSystem, inputs: ArrayLike, truth: Sequence[str]
) -> ClassificationReport:
    """Evaluate a classifying system on the rows of ``inputs`` against the true class name of every row.

    Classes are matched by name, so several outputs may stand for one class (two clusters
    with the same majority class). The confusion matrix is over the distinct names: the classes
    of the system first, then the names that occur only in the truth.
    """
    if not system.is_classifying:
        raise ValueError("The system does not produce class decisions.")
    table = np.asarray(inputs, dtype=np.float64)
    if table.ndim != 2:
        raise ValueError("The inputs must be a table of objects by input variables.")
    if len(truth) != table.shape[0]:
        raise ValueError("One label per row expected.")

    class_names = tuple(dict.fromkeys([*system.classes, *truth]))
    index_of_name = {name: index for index, name in enumerate(class_names)}
    class_count = len(class_names)
    ambiguous_column, rejected_column = class_count, class_count + 1
    confusion = np.zeros((class_count, class_count + 2), dtype=np.intp)
    correct = misclassified = ambiguous = rejected = 0

    for row, true_name in zip(table, truth, strict=True):
        result = system.evaluate(row)
        true_class = index_of_name[true_name]
        if result.ambiguous:
            ambiguous += 1
            confusion[true_class, ambiguous_column] += 1
        elif result.predicted_class < 0:
            rejected += 1
            confusion[true_class, rejected_column] += 1
        else:
            predicted_class = index_of_name[system.classes[result.predicted_class]]
            confusion[true_class, predicted_class] += 1
            if predicted_class == true_class:
                correct += 1
            else:
                misclassified += 1
    return ClassificationReport(correct, misclassified, ambiguous, rejected, confusion, class_names)


def regression_report(system: FuzzyInferenceSystem, inputs: ArrayLike, targets: ArrayLike) -> RegressionReport:
    """Evaluate the first output of a Mamdani or Sugeno system on the rows of ``inputs`` against target values."""
    if system.kind == "classifier":
        raise ValueError("Use classification_report for a classifier.")
    table = np.asarray(inputs, dtype=np.float64)
    values = np.asarray(targets, dtype=np.float64)
    if table.ndim != 2:
        raise ValueError("The inputs must be a table of objects by input variables.")
    if values.shape != (table.shape[0],):
        raise ValueError("One target per row expected.")

    squared_error_sum = absolute_error_sum = 0.0
    evaluated = no_fire = 0
    for row, target in zip(table, values, strict=True):
        prediction = system.evaluate(row).output
        if math.isnan(prediction):
            no_fire += 1
            continue
        error = prediction - target
        squared_error_sum += error * error
        absolute_error_sum += abs(error)
        evaluated += 1
    if evaluated == 0:
        return RegressionReport(float("nan"), float("nan"), 0, no_fire)
    return RegressionReport(
        math.sqrt(squared_error_sum / evaluated), absolute_error_sum / evaluated, evaluated, no_fire
    )

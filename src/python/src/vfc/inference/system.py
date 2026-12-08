"""Fuzzy inference systems: linguistic variables, rules and their evaluation.

A system maps a vector of input values to outputs through fuzzy rules ``IF x1 is A1 AND ...
THEN consequent``. Three kinds exist:

``"mamdani"``
    The consequents are terms of output variables; every output is the defuzzified union of
    the consequent sets clipped (or scaled) by the firing strengths of the rules.
``"sugeno"``
    The consequent is a constant (order 0) or a linear function of the inputs (order 1); the
    output is the average of the consequents weighted by the firing strengths.
``"classifier"``
    The consequent is a class; the class with the largest aggregated firing strength wins.

The model is immutable: variables, terms, rules, settings and the system are frozen
dataclasses, and a modified system comes from :func:`dataclasses.replace`. A system is checked
when it is built, so every system that exists refers only to terms and classes that exist.

>>> low = Term("low", Triangular(0.0, 0.0, 10.0))
>>> high = Term("high", Triangular(0.0, 10.0, 10.0))
>>> level = Variable("level", 0.0, 10.0, (low, high))
>>> system = FuzzyInferenceSystem(
...     kind="classifier",
...     inputs=(level,),
...     classes=("cold", "hot"),
...     rules=(Rule(antecedent=(0,), class_index=0), Rule(antecedent=(1,), class_index=1)),
... )
>>> system.evaluate([2.0]).predicted_class
0
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .membership import MembershipFunction
from .operators import (
    DEFUZZIFICATIONS,
    IMPLICATIONS,
    S_NORMS,
    T_NORMS,
    defuzzify,
    implication,
    s_norm,
    t_norm,
)

__all__ = [
    "CONNECTIVES",
    "KINDS",
    "FuzzyInferenceSystem",
    "InferenceResult",
    "InferenceSettings",
    "Rule",
    "Term",
    "Variable",
]

KINDS = ("mamdani", "sugeno", "classifier")
"""Names of the kinds of systems."""

CONNECTIVES = ("and", "or")
"""Names of the connectives of the clauses of a rule."""

_SUGENO_ORDERS = (0, 1)


def _check_name(name: str, valid: tuple[str, ...], what: str) -> None:
    if name not in valid:
        raise ValueError(f"Unknown {what}: '{name}'. Valid names: {', '.join(valid)}")


def _set(instance: object, attribute: str, value: object) -> None:
    """Assign an attribute of a frozen dataclass (used to normalise its fields)."""
    object.__setattr__(instance, attribute, value)


@dataclass(frozen=True)
class Term:
    """A linguistic term: a name and its membership function."""

    name: str
    function: MembershipFunction


@dataclass(frozen=True)
class Variable:
    """A linguistic variable over the universe ``[minimum, maximum]`` with its terms."""

    name: str
    minimum: float
    maximum: float
    terms: tuple[Term, ...] = ()

    def __post_init__(self) -> None:
        _set(self, "terms", tuple(self.terms))
        if not (math.isfinite(self.minimum) and math.isfinite(self.maximum) and self.minimum <= self.maximum):
            raise ValueError(
                f"Variable '{self.name}': the universe must be a finite interval, got [{self.minimum}, {self.maximum}]."
            )


@dataclass(frozen=True)
class Rule:
    """``IF x1 is A1 AND ... AND xm is Am THEN consequent``.

    ``antecedent`` holds one term index per input variable, ``-1`` when the input takes no part
    in the rule. ``negated`` marks the inputs of the form "x is NOT A" (the degree of membership
    becomes ``1 - mu``); empty means no negations. ``connective`` joins the clauses. ``weight``
    in ``[0, 1]`` multiplies the firing strength and a disabled rule never fires.

    The consequent depends on the kind of the system: ``consequent`` holds one term index per
    output variable (``-1`` when the output is not mentioned) for a Mamdani system,
    ``class_index`` is the class of a classifier, and ``coefficients`` are ``p0`` (order 0) or
    ``p0, p1, ..., pm`` (order 1, ``y = p0 + p1 x1 + ... + pm xm``) of a Sugeno system.
    ``label`` is an optional name, for instance the cluster the rule was extracted from.
    """

    label: str | None = None
    antecedent: tuple[int, ...] = ()
    negated: tuple[bool, ...] = ()
    connective: str = "and"
    weight: float = 1.0
    enabled: bool = True
    consequent: tuple[int, ...] = ()
    class_index: int = 0
    coefficients: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        _set(self, "antecedent", tuple(int(term) for term in self.antecedent))
        _set(self, "negated", tuple(bool(flag) for flag in self.negated))
        _set(self, "consequent", tuple(int(term) for term in self.consequent))
        _set(self, "coefficients", tuple(float(value) for value in self.coefficients))
        _check_name(self.connective, CONNECTIVES, "connective")
        if not 0 <= self.weight <= 1:
            raise ValueError(f"The weight of a rule must lie in [0, 1], got {self.weight}.")

    def is_negated(self, input_index: int) -> bool:
        """True when the clause on the input is "x is NOT A"."""
        return input_index < len(self.negated) and self.negated[input_index]


@dataclass(frozen=True)
class InferenceSettings:
    """The operators and numerical settings of a system.

    ``and_norm`` joins the clauses of a rule with the connective ``and`` and ``or_norm`` those
    with ``or``. ``implication`` shapes a Mamdani consequent by the firing strength.
    ``aggregation`` combines rule outputs: the implied Mamdani sets, or the votes of the rules
    for a class. ``defuzzification`` turns the aggregated Mamdani set into a number on a grid
    of ``resolution`` points of the output universe. Two class scores that differ by at most
    ``tie_tolerance`` are a tie.
    """

    and_norm: str = "minimum"
    or_norm: str = "maximum"
    implication: str = "minimum"
    aggregation: str = "maximum"
    defuzzification: str = "centroid"
    resolution: int = 1001
    tie_tolerance: float = 1e-9

    def __post_init__(self) -> None:
        _check_name(self.and_norm, T_NORMS, "t-norm")
        _check_name(self.or_norm, S_NORMS, "s-norm")
        _check_name(self.implication, IMPLICATIONS, "implication")
        _check_name(self.aggregation, S_NORMS, "s-norm")
        _check_name(self.defuzzification, DEFUZZIFICATIONS, "defuzzification method")
        if self.resolution < 2:
            raise ValueError(f"The resolution must be at least 2 points, got {self.resolution}.")
        if not self.tie_tolerance >= 0:
            raise ValueError(f"The tie tolerance must not be negative, got {self.tie_tolerance}.")


@dataclass(frozen=True, eq=False)
class InferenceResult:
    """The result of evaluating a system for one vector of inputs."""

    firing: NDArray[np.float64]
    """The firing strength of every rule (0 for a disabled rule)."""
    outputs: NDArray[np.float64]
    """The crisp value of every output (Mamdani, Sugeno); NaN where no fired rule mentions the
    output. Empty for a classifier."""
    class_scores: NDArray[np.float64]
    """The score of every class: the aggregated firing strength (classifier) or the crisp output
    (Mamdani with one output per class). Empty otherwise."""
    predicted_class: int
    """The winning class; -1 when no class has evidence or the best score is tied."""
    ambiguous: bool
    """True when two or more classes share the best score."""
    rule_outputs: NDArray[np.float64]
    """Sugeno: the consequent value of every rule. Empty otherwise."""
    output_grids: tuple[NDArray[np.float64], ...] | None = None
    """Mamdani: the grid of every output universe, when requested."""
    output_memberships: tuple[NDArray[np.float64], ...] | None = None
    """Mamdani: the aggregated output set of every output on its grid, when requested."""

    @property
    def output(self) -> float:
        """The first output, NaN when there is none."""
        return float(self.outputs[0]) if self.outputs.size else float("nan")

    @property
    def fired(self) -> bool:
        """True when some rule fired."""
        return bool((self.firing > 0).any())

    @property
    def rejected(self) -> bool:
        """True when the system has no class decision and the best class is not tied."""
        return self.predicted_class < 0 and not self.ambiguous


@dataclass(frozen=True)
class FuzzyInferenceSystem:
    """A fuzzy inference system: Mamdani (several outputs), Sugeno (one output) or classifier.

    ``outputs`` are the output variables: with terms for Mamdani, a single variable naming the
    output for Sugeno, none for a classifier. ``sugeno_order`` is 0 (constant consequents) or
    1 (linear consequents). ``classes`` are required for a classifier; for a Mamdani system with
    one output per class (output ``k`` is the degree of belonging to class ``k``) they enable a
    class decision.

    Raises ``ValueError`` when the system is invalid: an unknown kind, a rule with the wrong
    number of clauses or a consequent that refers to a term, class or coefficient that does not
    exist.
    """

    name: str = "fis"
    kind: str = "mamdani"
    sugeno_order: int = 0
    inputs: tuple[Variable, ...] = ()
    outputs: tuple[Variable, ...] = ()
    classes: tuple[str, ...] = ()
    rules: tuple[Rule, ...] = ()
    settings: InferenceSettings = field(default_factory=InferenceSettings)

    def __post_init__(self) -> None:
        _set(self, "inputs", tuple(self.inputs))
        _set(self, "outputs", tuple(self.outputs))
        _set(self, "classes", tuple(self.classes))
        _set(self, "rules", tuple(self.rules))
        self._validate()

    @property
    def is_classifying(self) -> bool:
        """True when the system yields a class decision: a classifier, or a Mamdani system with
        one output per class."""
        return self.kind == "classifier" or (
            self.kind == "mamdani" and len(self.classes) > 0 and len(self.classes) == len(self.outputs)
        )

    def firing_strength(self, rule: Rule, inputs: ArrayLike) -> float:
        """The weighted firing strength of a rule for a vector of input values; 0 for a disabled rule."""
        if not rule.enabled:
            return 0.0
        values = np.asarray(inputs, dtype=np.float64)
        use_and = rule.connective == "and"
        strength = 1.0 if use_and else 0.0
        has_clause = False
        for input_index, variable in enumerate(self.inputs):
            term_index = rule.antecedent[input_index]
            if term_index < 0:
                continue
            degree = float(variable.terms[term_index].function.evaluate(values[input_index]))
            if rule.is_negated(input_index):
                degree = 1.0 - degree
            if use_and:
                strength = float(t_norm(self.settings.and_norm, strength, degree))
            else:
                strength = float(s_norm(self.settings.or_norm, strength, degree))
            has_clause = True
        # a rule with no clauses in its antecedent always fires fully
        return (strength if has_clause else 1.0) * rule.weight

    def evaluate(self, inputs: ArrayLike, *, include_output_sets: bool = False) -> InferenceResult:
        """Evaluate the system for one vector of input values.

        With ``include_output_sets`` a Mamdani result also carries the grid and the aggregated
        set of every output.
        """
        values = np.asarray(inputs, dtype=np.float64)
        if values.ndim != 1 or values.size != len(self.inputs):
            raise ValueError(f"Expected {len(self.inputs)} input values, got shape {values.shape}.")
        firing = np.array([self.firing_strength(rule, values) for rule in self.rules], dtype=np.float64)
        if self.kind == "classifier":
            return self._evaluate_classifier(firing)
        if self.kind == "sugeno":
            return self._evaluate_sugeno(firing, values)
        return self._evaluate_mamdani(firing, include_output_sets)

    def describe(self, rule: Rule) -> str:
        """The rule as text, for instance ``IF x1 is C1 AND x2 is C1 THEN class is setosa``."""
        return f"IF {self.describe_antecedent(rule)} THEN {self.describe_consequent(rule)}"

    def describe_antecedent(self, rule: Rule) -> str:
        """The condition of the rule as text; ``always`` when it has no clauses."""
        clauses = []
        for input_index, variable in enumerate(self.inputs[: len(rule.antecedent)]):
            term_index = rule.antecedent[input_index]
            if 0 <= term_index < len(variable.terms):
                negation = "NOT " if rule.is_negated(input_index) else ""
                clauses.append(f"{variable.name} is {negation}{variable.terms[term_index].name}")
        if not clauses:
            return "always"
        return (" AND " if rule.connective == "and" else " OR ").join(clauses)

    def describe_consequent(self, rule: Rule) -> str:
        """The conclusion of the rule as text."""
        if self.kind == "classifier":
            known = 0 <= rule.class_index < len(self.classes)
            return f"class is {self.classes[rule.class_index] if known else '?'}"
        if self.kind == "mamdani":
            clauses = []
            for output_index, variable in enumerate(self.outputs[: len(rule.consequent)]):
                term_index = rule.consequent[output_index]
                if 0 <= term_index < len(variable.terms):
                    clauses.append(f"{variable.name} is {variable.terms[term_index].name}")
            return " AND ".join(clauses) if clauses else "nothing"
        output_name = self.outputs[0].name if self.outputs else "y"
        return f"{output_name} = {self._linear_text(rule.coefficients)}"

    def _linear_text(self, coefficients: Sequence[float]) -> str:
        if not coefficients:
            return "0"
        parts = [_format_coefficient(coefficients[0])]
        for term_index in range(1, min(len(coefficients), len(self.inputs) + 1)):
            coefficient = coefficients[term_index]
            sign = " − " if coefficient < 0 else " + "
            parts.append(f"{sign}{_format_coefficient(abs(coefficient))}·{self.inputs[term_index - 1].name}")
        return "".join(parts)

    def _evaluate_classifier(self, firing: NDArray[np.float64]) -> InferenceResult:
        scores = np.zeros(len(self.classes))
        for rule, strength in zip(self.rules, firing, strict=True):
            if strength <= 0:
                continue
            scores[rule.class_index] = s_norm(self.settings.aggregation, scores[rule.class_index], strength)
        winner, tie = self._decide(scores, scores > 0)
        return InferenceResult(firing, np.empty(0), scores, winner, tie, np.empty(0))

    def _evaluate_sugeno(self, firing: NDArray[np.float64], values: NDArray[np.float64]) -> InferenceResult:
        rule_outputs = np.zeros(len(self.rules))
        weighted_sum = firing_sum = 0.0
        for rule_index, rule in enumerate(self.rules):
            coefficients = rule.coefficients
            rule_output = coefficients[0] if coefficients else 0.0
            for term_index in range(1, min(len(coefficients), values.size + 1)):
                rule_output += coefficients[term_index] * values[term_index - 1]
            rule_outputs[rule_index] = rule_output
            weighted_sum += firing[rule_index] * rule_output
            firing_sum += firing[rule_index]
        output = weighted_sum / firing_sum if firing_sum > 0 else float("nan")
        return InferenceResult(firing, np.array([output]), np.empty(0), -1, False, rule_outputs)

    def _evaluate_mamdani(self, firing: NDArray[np.float64], include_output_sets: bool) -> InferenceResult:
        settings = self.settings
        crisp = np.zeros(len(self.outputs))
        grids: list[NDArray[np.float64]] = []
        aggregated_sets: list[NDArray[np.float64]] = []
        for output_index, output in enumerate(self.outputs):
            step = (output.maximum - output.minimum) / (settings.resolution - 1)
            grid = output.minimum + np.arange(settings.resolution) * step
            aggregated = np.zeros(settings.resolution)
            for rule, strength in zip(self.rules, firing, strict=True):
                term_index = rule.consequent[output_index]
                if strength <= 0 or term_index < 0:
                    continue
                consequent = output.terms[term_index].function.evaluate(grid)
                implied = implication(settings.implication, strength, consequent)
                aggregated = np.asarray(s_norm(settings.aggregation, aggregated, implied))
            crisp[output_index] = defuzzify(settings.defuzzification, grid, aggregated)
            grids.append(grid)
            aggregated_sets.append(aggregated)
        sets = (tuple(grids), tuple(aggregated_sets)) if include_output_sets else (None, None)
        if not self.is_classifying:
            return InferenceResult(firing, crisp, np.empty(0), -1, False, np.empty(0), *sets)
        # output k is the degree of belonging to class k; an output that no fired rule speaks about has no evidence
        winner, tie = self._decide(crisp, ~np.isnan(crisp))
        return InferenceResult(firing, crisp, crisp, winner, tie, np.empty(0), *sets)

    def _decide(self, scores: NDArray[np.float64], has_evidence: NDArray[np.bool_]) -> tuple[int, bool]:
        winner = -1
        for class_index in range(scores.size):
            if has_evidence[class_index] and (winner < 0 or scores[class_index] > scores[winner]):
                winner = class_index
        if winner < 0:
            return -1, False
        for class_index in range(scores.size):
            if (
                class_index != winner
                and has_evidence[class_index]
                and scores[winner] - scores[class_index] <= self.settings.tie_tolerance
            ):
                return -1, True
        return winner, False

    def _validate(self) -> None:
        _check_name(self.kind, KINDS, "kind of system")
        if self.sugeno_order not in _SUGENO_ORDERS:
            raise ValueError(f"The order of a Sugeno system is 0 or 1, got {self.sugeno_order}.")
        if self.kind == "sugeno" and len(self.outputs) > 1:
            raise ValueError("A Sugeno system has a single output.")
        for rule_index, rule in enumerate(self.rules):
            number = rule_index + 1
            if len(rule.antecedent) != len(self.inputs):
                raise ValueError(
                    f"Rule {number}: antecedent has {len(rule.antecedent)} clauses, "
                    f"system has {len(self.inputs)} inputs."
                )
            for variable, term_index in zip(self.inputs, rule.antecedent, strict=True):
                if term_index < -1 or term_index >= len(variable.terms):
                    raise ValueError(f"Rule {number}: input '{variable.name}' has no term #{term_index + 1}.")
            if self.kind == "mamdani":
                self._validate_mamdani_consequent(rule, number)
            elif self.kind == "classifier":
                if not 0 <= rule.class_index < len(self.classes):
                    raise ValueError(f"Rule {number}: class #{rule.class_index + 1} does not exist.")
            else:
                needed = 1 if self.sugeno_order == 0 else len(self.inputs) + 1
                if len(rule.coefficients) != needed:
                    raise ValueError(
                        f"Rule {number}: order-{self.sugeno_order} consequent needs {needed} coefficients."
                    )

    def _validate_mamdani_consequent(self, rule: Rule, number: int) -> None:
        if len(rule.consequent) != len(self.outputs):
            raise ValueError(
                f"Rule {number}: consequent has {len(rule.consequent)} clauses, system has {len(self.outputs)} outputs."
            )
        for variable, term_index in zip(self.outputs, rule.consequent, strict=True):
            if term_index < -1 or term_index >= len(variable.terms):
                raise ValueError(f"Rule {number}: output '{variable.name}' has no term #{term_index + 1}.")


def _format_coefficient(value: float) -> str:
    """A number with at most three decimals and no trailing zeros."""
    text = f"{value:.3f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text

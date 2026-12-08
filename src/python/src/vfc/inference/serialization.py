"""Reading and writing fuzzy inference systems: JSON and the ``.fis`` text format.

The JSON document has camelCase property names, the names of the options in camelCase
(``probabilisticSum``, ``meanOfMaximum``, …) and membership functions tagged by a ``"type"``
(``triangular``, ``trapezoidal`` or ``gaussian``)::

    {
      "name": "fis",
      "kind": "classifier",
      "sugenoOrder": 0,
      "inputs": [{"name": "x", "min": 0, "max": 10, "terms": [{"name": "low", "mf": {"type": "triangular",
                  "leftFoot": 0, "apex": 0, "rightFoot": 10}}]}],
      "outputs": [],
      "classes": ["a"],
      "rules": [{"label": null, "antecedent": [0], "negated": [], "connective": "and", "weight": 1,
                 "enabled": true, "consequent": [], "class": 0, "coefficients": []}],
      "settings": {"and": "minimum", "or": "maximum", "implication": "minimum", "aggregation": "maximum",
                   "defuzzification": "centroid", "resolution": 1001, "tieTolerance": 1e-09}
    }

The ``.fis`` format is the text format of the MATLAB Fuzzy Logic Toolbox (version 2.0, readable
by ``readfis``).

>>> text = to_json(system)
>>> from_json(text) == system
True
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from os import PathLike
from pathlib import Path
from typing import Any

from .membership import Gaussian, MembershipFunction, Trapezoidal, Triangular
from .operators import DEFUZZIFICATIONS, IMPLICATIONS, S_NORMS, T_NORMS
from .system import CONNECTIVES, KINDS, FuzzyInferenceSystem, InferenceSettings, Rule, Term, Variable

__all__ = ["from_json", "load_json", "save_fis", "save_json", "to_fis", "to_json"]

_MEMBERSHIP_PROPERTIES: dict[str, tuple[type[MembershipFunction], tuple[str, ...]]] = {
    "triangular": (Triangular, ("leftFoot", "apex", "rightFoot")),
    "trapezoidal": (Trapezoidal, ("leftFoot", "leftShoulder", "rightShoulder", "rightFoot")),
    "gaussian": (Gaussian, ("center", "sigma")),
}
_INTEGER_LIMIT = 1e15


# ---- JSON -----------------------------------------------------------------------------------


def to_json(system: FuzzyInferenceSystem) -> str:
    """The JSON document of a system (indented, camelCase properties)."""
    return json.dumps(_system_to_document(system), indent=2, ensure_ascii=False, allow_nan=False)


def from_json(text: str) -> FuzzyInferenceSystem:
    """Parse and validate a system from a JSON document.

    Raises ``ValueError`` when the text is not JSON, a property has the wrong type or an
    option has an unknown name, or the system is invalid.
    """
    try:
        document = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"The FIS document is not valid JSON: {error}") from error
    return _system_from_document(document)


def load_json(path: str | PathLike[str]) -> FuzzyInferenceSystem:
    """Read a system from a JSON file."""
    return from_json(Path(path).read_text(encoding="utf-8-sig"))


def save_json(system: FuzzyInferenceSystem, path: str | PathLike[str]) -> None:
    """Write a system to a JSON file."""
    Path(path).write_text(to_json(system) + "\n", encoding="utf-8")


def _camel_case(name: str) -> str:
    first, *rest = name.split("-")
    return first + "".join(word.capitalize() for word in rest)


def _json_number(value: float) -> float | int:
    """A whole number is written without a decimal point."""
    value = float(value)
    return int(value) if value.is_integer() and abs(value) < _INTEGER_LIMIT else value


def _system_to_document(system: FuzzyInferenceSystem) -> dict[str, Any]:
    settings = system.settings
    return {
        "name": system.name,
        "kind": system.kind,
        "sugenoOrder": system.sugeno_order,
        "inputs": [_variable_to_document(variable) for variable in system.inputs],
        "outputs": [_variable_to_document(variable) for variable in system.outputs],
        "classes": list(system.classes),
        "rules": [_rule_to_document(rule) for rule in system.rules],
        "settings": {
            "and": _camel_case(settings.and_norm),
            "or": _camel_case(settings.or_norm),
            "implication": _camel_case(settings.implication),
            "aggregation": _camel_case(settings.aggregation),
            "defuzzification": _camel_case(settings.defuzzification),
            "resolution": settings.resolution,
            "tieTolerance": _json_number(settings.tie_tolerance),
        },
    }


def _variable_to_document(variable: Variable) -> dict[str, Any]:
    return {
        "name": variable.name,
        "min": _json_number(variable.minimum),
        "max": _json_number(variable.maximum),
        "terms": [{"name": term.name, "mf": _membership_to_document(term.function)} for term in variable.terms],
    }


def _membership_to_document(function: MembershipFunction) -> dict[str, Any]:
    _, properties = _MEMBERSHIP_PROPERTIES[function.shape]
    document: dict[str, Any] = {"type": function.shape}
    for property_name, value in zip(properties, function.parameters, strict=True):
        document[property_name] = _json_number(value)
    return document


def _rule_to_document(rule: Rule) -> dict[str, Any]:
    return {
        "label": rule.label,
        "antecedent": list(rule.antecedent),
        "negated": list(rule.negated),
        "connective": rule.connective,
        "weight": _json_number(rule.weight),
        "enabled": rule.enabled,
        "consequent": list(rule.consequent),
        "class": rule.class_index,
        "coefficients": [_json_number(coefficient) for coefficient in rule.coefficients],
    }


def _system_from_document(document: Any) -> FuzzyInferenceSystem:
    properties = _as_object(document, "the FIS document")
    defaults = FuzzyInferenceSystem()
    return FuzzyInferenceSystem(
        name=_string(properties.get("name", defaults.name), "name"),
        kind=_option(properties.get("kind", defaults.kind), KINDS, "kind"),
        sugeno_order=_integer(properties.get("sugenoOrder", defaults.sugeno_order), "sugenoOrder"),
        inputs=tuple(_variable_from_document(entry) for entry in _array(properties.get("inputs", []), "inputs")),
        outputs=tuple(_variable_from_document(entry) for entry in _array(properties.get("outputs", []), "outputs")),
        classes=tuple(_string(entry, "classes") for entry in _array(properties.get("classes", []), "classes")),
        rules=tuple(_rule_from_document(entry) for entry in _array(properties.get("rules", []), "rules")),
        settings=_settings_from_document(properties.get("settings", {})),
    )


def _settings_from_document(document: Any) -> InferenceSettings:
    properties = _as_object(document, "settings")
    defaults = InferenceSettings()
    return InferenceSettings(
        and_norm=_option(properties.get("and", defaults.and_norm), T_NORMS, "settings.and"),
        or_norm=_option(properties.get("or", defaults.or_norm), S_NORMS, "settings.or"),
        implication=_option(properties.get("implication", defaults.implication), IMPLICATIONS, "settings.implication"),
        aggregation=_option(properties.get("aggregation", defaults.aggregation), S_NORMS, "settings.aggregation"),
        defuzzification=_option(
            properties.get("defuzzification", defaults.defuzzification), DEFUZZIFICATIONS, "settings.defuzzification"
        ),
        resolution=_integer(properties.get("resolution", defaults.resolution), "settings.resolution"),
        tie_tolerance=_number(properties.get("tieTolerance", defaults.tie_tolerance), "settings.tieTolerance"),
    )


def _variable_from_document(document: Any) -> Variable:
    properties = _as_object(document, "a variable")
    terms = []
    for entry in _array(properties.get("terms", []), "terms"):
        term = _as_object(entry, "a term")
        if "mf" not in term:
            raise ValueError("A term of the FIS document has no membership function ('mf').")
        terms.append(Term(_string(term.get("name"), "term name"), _membership_from_document(term["mf"])))
    return Variable(
        name=_string(properties.get("name"), "variable name"),
        minimum=_number(properties.get("min", 0.0), "min"),
        maximum=_number(properties.get("max", 0.0), "max"),
        terms=tuple(terms),
    )


def _membership_from_document(document: Any) -> MembershipFunction:
    properties = _as_object(document, "a membership function")
    shape = properties.get("type")
    if shape not in _MEMBERSHIP_PROPERTIES:
        valid = ", ".join(_MEMBERSHIP_PROPERTIES)
        raise ValueError(f"Unknown membership function type: {shape!r}. Valid types: {valid}")
    constructor, names = _MEMBERSHIP_PROPERTIES[shape]
    return constructor(*(_number(properties.get(name, 0.0), name) for name in names))  # type: ignore[arg-type]


def _rule_from_document(document: Any) -> Rule:
    properties = _as_object(document, "a rule")
    label = properties.get("label")
    return Rule(
        label=None if label is None else _string(label, "label"),
        antecedent=tuple(
            _integer(entry, "antecedent") for entry in _array(properties.get("antecedent", []), "antecedent")
        ),
        negated=tuple(_boolean(entry, "negated") for entry in _array(properties.get("negated", []), "negated")),
        connective=_option(properties.get("connective", "and"), CONNECTIVES, "connective"),
        weight=_number(properties.get("weight", 1.0), "weight"),
        enabled=_boolean(properties.get("enabled", True), "enabled"),
        consequent=tuple(
            _integer(entry, "consequent") for entry in _array(properties.get("consequent", []), "consequent")
        ),
        class_index=_integer(properties.get("class", 0), "class"),
        coefficients=tuple(
            _number(entry, "coefficients") for entry in _array(properties.get("coefficients", []), "coefficients")
        ),
    )


def _as_object(value: Any, what: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"Expected a JSON object for {what}.")
    return value


def _array(value: Any, what: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"Expected a JSON array for '{what}'.")
    return value


def _string(value: Any, what: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"Expected a string for '{what}', got {value!r}.")
    return value


def _boolean(value: Any, what: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"Expected true or false for '{what}', got {value!r}.")
    return value


def _number(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"Expected a number for '{what}', got {value!r}.")
    return float(value)


def _integer(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or value != int(value):
        raise ValueError(f"Expected an integer for '{what}', got {value!r}.")
    return int(value)


def _option(value: Any, valid: tuple[str, ...], what: str) -> str:
    """The name of an option, read from its camelCase spelling (case does not matter)."""
    if isinstance(value, str):
        spellings = {_camel_case(name).lower(): name for name in valid}
        if value.lower() in spellings:
            return spellings[value.lower()]
        if value in valid:
            return value
    spelled = ", ".join(_camel_case(name) for name in valid)
    raise ValueError(f"Unknown value {value!r} for '{what}'. Valid values: {spelled}")


# ---- .fis text format -------------------------------------------------------------------------

_FIS_T_NORMS = {"minimum": "min", "product": "prod"}
_FIS_S_NORMS = {"maximum": "max", "probabilistic-sum": "probor"}
_FIS_DEFUZZIFICATIONS = {
    "centroid": "centroid",
    "bisector": "bisector",
    "mean-of-maximum": "mom",
    "smallest-of-maximum": "som",
    "largest-of-maximum": "lom",
}
_FIS_SHAPES = {"triangular": "trimf", "trapezoidal": "trapmf", "gaussian": "gaussmf"}


def to_fis(system: FuzzyInferenceSystem) -> str:
    """The system in the text format ``.fis`` of the MATLAB Fuzzy Logic Toolbox.

    Rules use the encoding of the toolbox: 1-based term indices, 0 for a variable that is not
    used, a negative index for NOT, then the weight and the connection (1 for AND, 2 for OR).
    Disabled rules are left out. Raises ``NotImplementedError`` for what the format cannot
    express: classifiers (there are no class consequents; export a Mamdani allotment system
    instead) and operators the toolbox does not know by name.
    """
    if system.kind == "classifier":
        raise NotImplementedError(
            "The .fis format has no class consequents; export a Mamdani (allotment) system instead."
        )
    settings = system.settings
    sugeno = system.kind == "sugeno"
    enabled_rules = [rule for rule in system.rules if rule.enabled]
    lines = [
        "[System]",
        f"Name='{_escape(system.name)}'",
        "Type='sugeno'" if sugeno else "Type='mamdani'",
        "Version=2.0",
        f"NumInputs={len(system.inputs)}",
        f"NumOutputs={len(system.outputs)}",
        f"NumRules={len(enabled_rules)}",
        f"AndMethod='{_fis_name(_FIS_T_NORMS, settings.and_norm, 'T-norm', 'min | prod')}'",
        f"OrMethod='{_fis_name(_FIS_S_NORMS, settings.or_norm, 'S-norm', 'max | probor')}'",
        f"ImpMethod='{'prod' if sugeno or settings.implication == 'product' else 'min'}'",
        f"AggMethod='{'sum' if sugeno else _fis_name(_FIS_S_NORMS, settings.aggregation, 'S-norm', 'max | probor')}'",
        f"DefuzzMethod='{'wtaver' if sugeno else _FIS_DEFUZZIFICATIONS[settings.defuzzification]}'",
    ]

    for position, variable in enumerate(system.inputs, start=1):
        lines.extend(_variable_section(f"Input{position}", variable))

    for position, variable in enumerate(system.outputs, start=1):
        if not sugeno:
            lines.extend(_variable_section(f"Output{position}", variable))
            continue
        # one constant or linear output function per rule; the toolbox orders linear coefficients as [p1 ... pm p0]
        lines.extend(
            [
                "",
                f"[Output{position}]",
                f"Name='{_escape(variable.name)}'",
                f"Range=[{_number_text(variable.minimum)} {_number_text(variable.maximum)}]",
                f"NumMFs={len(enabled_rules)}",
            ]
        )
        kind = "constant" if system.sugeno_order == 0 else "linear"
        for rule_number, rule in enumerate(enabled_rules, start=1):
            coefficients = rule.coefficients
            values = coefficients[:1] if system.sugeno_order == 0 else (*coefficients[1:], coefficients[0])
            label = rule.label if rule.label is not None else f"r{rule_number}"
            numbers = " ".join(_number_text(value) for value in values)
            lines.append(f"MF{rule_number}='{_escape(label)}':'{kind}',[{numbers}]")

    lines.extend(["", "[Rules]"])
    for rule_number, rule in enumerate(enabled_rules, start=1):
        antecedent = [
            0 if term < 0 else (term + 1) * (-1 if rule.is_negated(position) else 1)
            for position, term in enumerate(rule.antecedent)
        ]
        consequent = [rule_number] if sugeno else [0 if term < 0 else term + 1 for term in rule.consequent]
        connection = "1" if rule.connective == "and" else "2"
        lines.append(
            f"{' '.join(map(str, antecedent))}, {' '.join(map(str, consequent))} "
            f"({_number_text(rule.weight)}) : {connection}"
        )
    return "\n".join(lines) + "\n"


def save_fis(system: FuzzyInferenceSystem, path: str | PathLike[str]) -> None:
    """Write a system to a ``.fis`` file (see :func:`to_fis`)."""
    Path(path).write_text(to_fis(system), encoding="utf-8")


def _variable_section(header: str, variable: Variable) -> list[str]:
    lines = [
        "",
        f"[{header}]",
        f"Name='{_escape(variable.name)}'",
        f"Range=[{_number_text(variable.minimum)} {_number_text(variable.maximum)}]",
        f"NumMFs={len(variable.terms)}",
    ]
    for position, term in enumerate(variable.terms, start=1):
        function = term.function
        # the toolbox function gaussmf takes [sigma c]
        parameters = (function.sigma, function.center) if isinstance(function, Gaussian) else function.parameters
        numbers = " ".join(_number_text(value) for value in parameters)
        lines.append(f"MF{position}='{_escape(term.name)}':'{_FIS_SHAPES[function.shape]}',[{numbers}]")
    return lines


def _fis_name(names: Mapping[str, str], name: str, what: str, available: str) -> str:
    if name not in names:
        raise NotImplementedError(f"{what} {name} has no .fis name ({available}).")
    return names[name]


def _number_text(value: float) -> str:
    """The shortest text that reads back as the same number."""
    if not math.isfinite(value):
        return str(value)
    if float(value).is_integer() and abs(value) < _INTEGER_LIMIT:
        return str(int(value))
    return repr(float(value)).replace("e", "E")


def _escape(name: str) -> str:
    return name.replace("'", "''")

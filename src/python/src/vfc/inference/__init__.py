"""Fuzzy inference systems built from fuzzy clusters.

A fuzzy inference system turns input values into outputs (Mamdani, Takagi-Sugeno) or into a
class (classifier) through fuzzy IF-THEN rules over linguistic variables. This subpackage
holds membership functions, the fuzzy operators, the model and its evaluation, the extraction
of a rule base from an allotment of the D-AFC family, and reading and writing of systems as
JSON and as ``.fis`` text of the MATLAB Fuzzy Logic Toolbox.

>>> allotment = vfc.dafc(vfc.build_tolerance(data, distance="squared-euclidean", normalization="max"), 2)
>>> system = extract_rules(allotment, data)
>>> system.evaluate(data[0]).outputs
"""

from __future__ import annotations

from .evaluation import ClassificationReport, RegressionReport, classification_report, regression_report
from .extraction import (
    RULE_BASE_KINDS,
    ClusterSets,
    describe_cluster,
    extract_rules,
    fit_sugeno,
    fit_term,
)
from .membership import SHAPES, Gaussian, MembershipFunction, Trapezoidal, Triangular
from .operators import (
    DEFUZZIFICATIONS,
    IMPLICATIONS,
    S_NORMS,
    T_NORMS,
    defuzzify,
    dual_s_norm,
    implication,
    s_norm,
    t_norm,
)
from .serialization import from_json, load_json, save_fis, save_json, to_fis, to_json
from .system import (
    CONNECTIVES,
    KINDS,
    FuzzyInferenceSystem,
    InferenceResult,
    InferenceSettings,
    Rule,
    Term,
    Variable,
)

__all__ = [
    "CONNECTIVES",
    "DEFUZZIFICATIONS",
    "IMPLICATIONS",
    "KINDS",
    "RULE_BASE_KINDS",
    "SHAPES",
    "S_NORMS",
    "T_NORMS",
    "ClassificationReport",
    "ClusterSets",
    "FuzzyInferenceSystem",
    "Gaussian",
    "InferenceResult",
    "InferenceSettings",
    "MembershipFunction",
    "RegressionReport",
    "Rule",
    "Term",
    "Trapezoidal",
    "Triangular",
    "Variable",
    "classification_report",
    "defuzzify",
    "describe_cluster",
    "dual_s_norm",
    "extract_rules",
    "fit_sugeno",
    "fit_term",
    "from_json",
    "implication",
    "load_json",
    "regression_report",
    "s_norm",
    "save_fis",
    "save_json",
    "t_norm",
    "to_fis",
    "to_json",
]

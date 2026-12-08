"""Fuzzy inference systems: evaluation of the three kinds, validation, JSON and the .fis format.

All systems start from a small Mamdani system with one input "x" on [0, 10] (terms low and high)
and one output "y" on [0, 10] (terms small and large) with two mirror-image rules.
"""

import json
import math
from dataclasses import replace

import numpy as np
import pytest

from vfc.inference import (
    FuzzyInferenceSystem,
    Gaussian,
    InferenceSettings,
    Rule,
    Term,
    Trapezoidal,
    Triangular,
    Variable,
    classification_report,
    fit_sugeno,
    from_json,
    load_json,
    regression_report,
    save_fis,
    save_json,
    to_fis,
    to_json,
)


def places(count):
    """The tolerance of a comparison to a number of decimals (a unit test of the form ``precision: N``)."""
    return 0.5 * 10.0**-count


@pytest.fixture
def two_rule_mamdani():
    return FuzzyInferenceSystem(
        kind="mamdani",
        inputs=(
            Variable(
                "x",
                0,
                10,
                (Term("low", Triangular(0, 0, 10)), Term("high", Triangular(0, 10, 10))),
            ),
        ),
        outputs=(
            Variable(
                "y",
                0,
                10,
                (Term("small", Trapezoidal(0, 0, 2, 4)), Term("large", Trapezoidal(6, 8, 10, 10))),
            ),
        ),
        rules=(
            Rule(antecedent=(0,), consequent=(0,)),
            Rule(antecedent=(1,), consequent=(1,)),
        ),
    )


def with_rule(system, index, **changes):
    """A system whose rule number ``index`` is changed."""
    rules = list(system.rules)
    rules[index] = replace(rules[index], **changes)
    return replace(system, rules=tuple(rules))


def with_term_function(system, input_index, term_index, function):
    """A system with the membership function of one term of an input replaced."""
    variable = system.inputs[input_index]
    terms = list(variable.terms)
    terms[term_index] = replace(terms[term_index], function=function)
    inputs = list(system.inputs)
    inputs[input_index] = replace(variable, terms=tuple(terms))
    return replace(system, inputs=tuple(inputs))


def as_classifier(system):
    return replace(
        system,
        kind="classifier",
        outputs=(),
        classes=("a", "b"),
        rules=(
            Rule(antecedent=(0,), class_index=0),
            Rule(antecedent=(1,), class_index=1),
        ),
    )


def as_sugeno(system, coefficients):
    return replace(
        system,
        kind="sugeno",
        sugeno_order=1,
        outputs=(Variable("y", 0, 10),),
        rules=tuple(
            Rule(antecedent=rule.antecedent, coefficients=values)
            for rule, values in zip(system.rules, coefficients, strict=True)
        ),
    )


def test_mamdani_is_symmetric_and_monotone(two_rule_mamdani):
    system = two_rule_mamdani
    assert system.evaluate([5]).output == pytest.approx(5, abs=places(3))  # equal firing of mirror-image rules
    output_at_two = system.evaluate([2]).output
    output_at_eight = system.evaluate([8]).output
    assert output_at_eight == pytest.approx(10 - output_at_two, abs=places(3))
    assert system.evaluate([0]).output < output_at_two
    assert [round(strength, 12) for strength in system.evaluate([2]).firing] == [0.8, 0.2]


def test_mamdani_single_fired_rule_defuzzifies_its_clipped_set(two_rule_mamdani):
    system = with_rule(two_rule_mamdani, 1, enabled=False)
    result = system.evaluate([0], include_output_sets=True)
    # only "small" (0, 0, 2, 4) fires with w = 1: centroid = (16 + 8 + 4) / (3·6) = 14/9
    assert result.output == pytest.approx(14.0 / 9, abs=places(3))
    assert result.firing[1] == 0
    assert len(result.output_grids[0]) == system.settings.resolution
    assert len(result.output_memberships[0]) == system.settings.resolution
    assert system.evaluate([0]).output_grids is None


def test_mamdani_no_rule_fired_gives_nan(two_rule_mamdani):
    system = with_term_function(two_rule_mamdani, 0, 0, Triangular(0, 1, 2))
    system = with_term_function(system, 0, 1, Triangular(8, 9, 10))
    assert math.isnan(system.evaluate([5]).output)
    assert not system.evaluate([5]).fired


def test_rule_weight_and_negation_shape_firing(two_rule_mamdani):
    system = with_rule(with_rule(two_rule_mamdani, 0, weight=0.5), 1, negated=(True,))
    firing = system.evaluate([2]).firing
    assert firing[0] == pytest.approx(0.4, abs=places(12))  # 0.8 · 0.5
    assert firing[1] == pytest.approx(0.8, abs=places(12))  # 1 − 0.2
    assert "NOT high" in system.describe(system.rules[1])


def test_or_connective_uses_s_norm(two_rule_mamdani):
    extra_input = Variable("z", 0, 1, (Term("any", Triangular(0, 1, 1)),))
    system = replace(
        two_rule_mamdani,
        inputs=(*two_rule_mamdani.inputs, extra_input),
        rules=tuple(replace(rule, antecedent=(rule.antecedent[0], 0)) for rule in two_rule_mamdani.rules),
        settings=InferenceSettings(or_norm="probabilistic-sum"),
    )
    system = with_rule(system, 0, connective="or")
    firing = system.evaluate([2, 0.5]).firing
    assert firing[0] == pytest.approx(0.8 + 0.5 - 0.4, abs=places(12))
    assert firing[1] == pytest.approx(0.2, abs=places(12))  # AND with min


def test_sugeno_is_firing_weighted_average(two_rule_mamdani):
    system = as_sugeno(two_rule_mamdani, [(1, 0), (0, 2)])  # y = 1 and y = 2x
    result = system.evaluate([2])
    assert result.output == pytest.approx((0.8 * 1 + 0.2 * 4) / 1.0, abs=places(12))
    assert list(result.rule_outputs) == [1.0, 4.0]


def test_first_order_fit_recovers_linear_target_exactly(two_rule_mamdani):
    system = as_sugeno(two_rule_mamdani, [(0, 0), (0, 0)])
    inputs = np.arange(11, dtype=float).reshape(-1, 1)
    targets = np.array([3 - 0.5 * value for value in range(11)])

    fitted = fit_sugeno(system, inputs, targets)

    assert all(rule.coefficients == (0, 0) for rule in system.rules)  # the argument is not modified
    for rule in fitted.rules:
        assert rule.coefficients[0] == pytest.approx(3, abs=places(6))
        assert rule.coefficients[1] == pytest.approx(-0.5, abs=places(6))
    assert regression_report(fitted, inputs, targets).rmse == pytest.approx(0, abs=places(6))


def test_zero_order_fit_and_unfired_rule_fall_back_to_the_mean(two_rule_mamdani):
    system = replace(
        two_rule_mamdani,
        kind="sugeno",
        outputs=(Variable("y", 0, 10),),
        rules=(Rule(antecedent=(0,), coefficients=(0,)), Rule(antecedent=(1,), coefficients=(0,))),
    )
    system = with_term_function(system, 0, 1, Triangular(20, 25, 30))  # never fires on the sample
    inputs = np.array([[0.0], [5.0], [10.0]])
    fitted = fit_sugeno(system, inputs, [1.0, 2.0, 6.0])
    assert fitted.rules[1].coefficients == (3.0,)
    assert fitted.rules[0].coefficients[0] == pytest.approx((1 * 1.0 + 0.5 * 2.0) / 1.5, abs=places(9))
    with pytest.raises(ValueError, match="Only Sugeno"):
        fit_sugeno(two_rule_mamdani, inputs, [1.0, 2.0, 6.0])
    with pytest.raises(ValueError, match="One target per row"):
        fit_sugeno(system, inputs, [1.0, 2.0])


def test_classifier_picks_strongest_class_reports_ties_and_rejects(two_rule_mamdani):
    system = as_classifier(two_rule_mamdani)

    assert system.evaluate([2]).predicted_class == 0
    assert system.evaluate([9]).predicted_class == 1
    tie = system.evaluate([5])
    assert tie.ambiguous
    assert tie.predicted_class == -1

    rejecting = with_term_function(system, 0, 1, Triangular(8, 9, 10))
    rejecting = with_term_function(rejecting, 0, 0, Triangular(0, 1, 2))
    assert rejecting.evaluate([5]).rejected

    inputs = np.array([[1.0], [9.0], [5.0], [1.5]])
    report = classification_report(rejecting, inputs, ["a", "b", "a", "b"])
    assert (report.correct, report.misclassified, report.ambiguous, report.rejected) == (2, 1, 0, 1)
    assert report.confusion[1, 0] == 1  # true b → predicted a
    assert report.confusion[0, 3] == 1  # true a → rejected
    assert report.accuracy == 0.5
    assert report.total == 4
    assert report.classes == ("a", "b")


def test_classification_report_matches_classes_by_name_and_checks_arguments(two_rule_mamdani):
    system = as_classifier(two_rule_mamdani)
    inputs = np.array([[1.0], [9.0]])
    report = classification_report(system, inputs, ["a", "c"])
    assert report.classes == ("a", "b", "c")  # names that occur only in the truth come last
    assert report.confusion.shape == (3, 5)
    assert report.confusion[2, 1] == 1  # true c → predicted b
    with pytest.raises(ValueError, match="One label per row"):
        classification_report(system, inputs, ["a"])
    with pytest.raises(ValueError, match="class decisions"):
        classification_report(two_rule_mamdani, inputs, ["a", "b"])
    with pytest.raises(ValueError, match="classification_report"):
        regression_report(system, inputs, [0.0, 1.0])


def test_mamdani_with_one_output_per_class_decides_a_class(two_rule_mamdani):
    output_terms = (Term("high", Trapezoidal(0.5, 1, 1, 1)),)
    system = replace(
        two_rule_mamdani,
        outputs=(Variable("a", 0, 1, output_terms), Variable("b", 0, 1, output_terms)),
        classes=("a", "b"),
        rules=(Rule(antecedent=(0,), consequent=(0, -1)), Rule(antecedent=(1,), consequent=(-1, 0))),
    )
    assert system.is_classifying
    assert system.evaluate([2]).predicted_class == 0
    assert system.evaluate([9]).predicted_class == 1
    no_class = replace(system, classes=())
    assert not no_class.is_classifying
    assert no_class.evaluate([2]).predicted_class == -1


def test_regression_report_counts_objects_without_output(two_rule_mamdani):
    system = with_rule(two_rule_mamdani, 1, enabled=False)
    system = with_term_function(system, 0, 0, Triangular(0, 1, 2))
    report = regression_report(system, np.array([[1.0], [5.0], [1.0]]), [1.0, 5.0, 2.0])
    assert (report.evaluated, report.no_fire) == (2, 1)
    assert math.isfinite(report.rmse)
    nothing = regression_report(system, np.array([[5.0]]), [1.0])
    assert nothing.evaluated == 0
    assert math.isnan(nothing.rmse)


def test_validation_rejects_dangling_term_indices_and_classes(two_rule_mamdani):
    with pytest.raises(ValueError, match="Rule 1: input 'x' has no term #6"):
        replace(two_rule_mamdani, rules=(Rule(antecedent=(5,), consequent=(0,)),))
    with pytest.raises(ValueError, match="Rule 1: antecedent has 2 clauses"):
        replace(two_rule_mamdani, rules=(Rule(antecedent=(0, 0), consequent=(0,)),))
    with pytest.raises(ValueError, match="Rule 1: output 'y' has no term #4"):
        replace(two_rule_mamdani, rules=(Rule(antecedent=(0,), consequent=(3,)),))
    with pytest.raises(ValueError, match="Rule 1: consequent has 2 clauses"):
        replace(two_rule_mamdani, rules=(Rule(antecedent=(0,), consequent=(0, 0)),))
    classifier = as_classifier(two_rule_mamdani)
    with pytest.raises(ValueError, match="Rule 1: class #3 does not exist"):
        replace(classifier, rules=(Rule(antecedent=(0,), class_index=2),))
    with pytest.raises(ValueError, match="needs 2 coefficients"):
        replace(as_sugeno(two_rule_mamdani, [(1, 0), (0, 2)]), rules=(Rule(antecedent=(0,), coefficients=(1,)),))
    with pytest.raises(ValueError, match="single output"):
        replace(as_sugeno(two_rule_mamdani, [(1, 0), (0, 2)]), outputs=two_rule_mamdani.outputs * 2)
    with pytest.raises(ValueError, match="Valid names: mamdani, sugeno, classifier"):
        replace(two_rule_mamdani, kind="fuzzy")


def test_settings_reject_unknown_options():
    with pytest.raises(ValueError, match="Valid names: minimum, product, lukasiewicz"):
        InferenceSettings(and_norm="maximum")
    with pytest.raises(ValueError, match="Valid names: centroid"):
        InferenceSettings(defuzzification="mean")
    with pytest.raises(ValueError, match="resolution"):
        InferenceSettings(resolution=1)
    with pytest.raises(ValueError, match="weight"):
        Rule(weight=1.5)
    with pytest.raises(ValueError, match="connective"):
        Rule(connective="xor")


def test_evaluation_checks_the_number_of_inputs(two_rule_mamdani):
    with pytest.raises(ValueError, match="Expected 1 input values"):
        two_rule_mamdani.evaluate([1.0, 2.0])
    with pytest.raises(ValueError, match="Expected 1 input values"):
        two_rule_mamdani.evaluate(np.zeros((2, 1)))


def test_systems_are_immutable_and_do_not_change_their_arguments(two_rule_mamdani):
    with pytest.raises(AttributeError):
        two_rule_mamdani.rules = ()  # type: ignore[misc]
    rules = [Rule(antecedent=[0], consequent=[0])]
    system = replace(two_rule_mamdani, rules=rules)
    rules.append(Rule(antecedent=[1], consequent=[1]))
    assert len(system.rules) == 1


def test_descriptions_of_rules(two_rule_mamdani):
    system = two_rule_mamdani
    assert system.describe(system.rules[0]) == "IF x is low THEN y is small"
    assert system.describe_antecedent(Rule(antecedent=(-1,), consequent=(0,))) == "always"
    assert system.describe_consequent(Rule(antecedent=(0,), consequent=(-1,))) == "nothing"
    classifier = as_classifier(system)
    assert classifier.describe(classifier.rules[1]) == "IF x is high THEN class is b"
    sugeno = as_sugeno(system, [(1.5, -0.25), (0, 2)])
    assert sugeno.describe(sugeno.rules[0]) == "IF x is low THEN y = 1.5 − 0.25·x"
    assert sugeno.describe(sugeno.rules[1]) == "IF x is high THEN y = 0 + 2·x"


def test_json_round_trip_preserves_behaviour(two_rule_mamdani):
    system = with_rule(two_rule_mamdani, 1, negated=(True,))
    system = replace(system, settings=InferenceSettings(defuzzification="bisector"))
    system = with_term_function(system, 0, 1, Gaussian(10, 3))

    text = to_json(system)
    restored = from_json(text)

    assert '"type": "gaussian"' in text
    assert '"defuzzification": "bisector"' in text
    assert '"leftShoulder": 0' in text
    # derived members (parameters, support, ...) are not part of the document
    assert '"parameters"' not in text
    assert '"support"' not in text
    assert '"coreCenter"' not in text
    assert restored == system
    for value in (0.0, 2.5, 7.0):
        assert restored.evaluate([value]).output == pytest.approx(system.evaluate([value]).output, abs=places(12))


def test_json_names_the_options_in_camel_case():
    settings = InferenceSettings(
        or_norm="probabilistic-sum",
        aggregation="bounded-sum",
        defuzzification="mean-of-maximum",
    )
    document = json.loads(to_json(FuzzyInferenceSystem(settings=settings)))
    assert document["settings"] == {
        "and": "minimum",
        "or": "probabilisticSum",
        "implication": "minimum",
        "aggregation": "boundedSum",
        "defuzzification": "meanOfMaximum",
        "resolution": 1001,
        "tieTolerance": 1e-09,
    }
    assert document["kind"] == "mamdani"
    assert from_json(json.dumps(document)).settings == settings


DOCUMENT_OF_ANOTHER_WRITER = """
{
  "name": "tool",
  "kind": "classifier",
  "sugenoOrder": 0,
  "inputs": [
    {
      "name": "x",
      "min": 0,
      "max": 10,
      "terms": [
        { "name": "low", "mf": { "type": "triangular", "leftFoot": 0, "apex": 0, "rightFoot": 10 } },
        { "name": "high", "mf": { "type": "trapezoidal", "leftFoot": 5, "leftShoulder": 8, "rightShoulder": 9,
                                  "rightFoot": 10 } },
        { "name": "mid", "mf": { "type": "gaussian", "center": 5, "sigma": 1.5 } }
      ]
    }
  ],
  "outputs": [],
  "classes": ["a", "b"],
  "rules": [
    { "label": "C1", "antecedent": [0], "negated": [], "connective": "and", "weight": 1, "enabled": true,
      "consequent": [], "class": 0, "coefficients": [] },
    { "label": null, "antecedent": [1], "negated": [true], "connective": "or", "weight": 0.5, "enabled": false,
      "consequent": [], "class": 1, "coefficients": [] }
  ],
  "settings": {
    "and": "product", "or": "probabilisticSum", "implication": "product", "aggregation": "boundedSum",
    "defuzzification": "largestOfMaximum", "resolution": 201, "tieTolerance": 1E-09
  }
}
"""


def test_json_of_another_writer_is_read():
    system = from_json(DOCUMENT_OF_ANOTHER_WRITER)
    assert system.kind == "classifier"
    assert [term.function for term in system.inputs[0].terms] == [
        Triangular(0, 0, 10),
        Trapezoidal(5, 8, 9, 10),
        Gaussian(5, 1.5),
    ]
    assert system.rules[0].label == "C1"
    assert system.rules[1] == Rule(
        antecedent=(1,), negated=(True,), connective="or", weight=0.5, enabled=False, class_index=1
    )
    assert system.settings == InferenceSettings(
        "product", "probabilistic-sum", "product", "bounded-sum", "largest-of-maximum", 201, 1e-9
    )


def test_json_rejects_bad_documents():
    with pytest.raises(ValueError, match="not valid JSON"):
        from_json("{")
    with pytest.raises(ValueError, match="JSON object"):
        from_json("[]")
    with pytest.raises(ValueError, match="Unknown membership function type: 'sigmoid'"):
        from_json(DOCUMENT_OF_ANOTHER_WRITER.replace('"gaussian"', '"sigmoid"'))
    with pytest.raises(ValueError, match=r"Unknown value 'median' for 'settings.defuzzification'"):
        from_json(DOCUMENT_OF_ANOTHER_WRITER.replace("largestOfMaximum", "median"))
    with pytest.raises(ValueError, match="Rule 1: class #3 does not exist"):
        from_json(DOCUMENT_OF_ANOTHER_WRITER.replace('"class": 0', '"class": 2'))
    with pytest.raises(ValueError, match="Expected a number"):
        from_json(DOCUMENT_OF_ANOTHER_WRITER.replace('"apex": 0', '"apex": "zero"'))


def test_json_files_round_trip(tmp_path, two_rule_mamdani):
    path = tmp_path / "system.json"
    save_json(two_rule_mamdani, path)
    assert load_json(path) == two_rule_mamdani


def test_fis_file_writes_matlab_sections(two_rule_mamdani):
    system = with_rule(two_rule_mamdani, 1, negated=(True,))
    text = to_fis(system)

    assert "Type='mamdani'" in text
    assert "DefuzzMethod='centroid'" in text
    assert "MF1='low':'trimf',[0 0 10]" in text
    assert "MF2='large':'trapmf',[6 8 10 10]" in text
    assert "1, 1 (1) : 1" in text
    assert "-2, 2 (1) : 1" in text

    with pytest.raises(NotImplementedError, match="T-norm lukasiewicz"):
        to_fis(replace(system, settings=InferenceSettings(and_norm="lukasiewicz")))
    with pytest.raises(NotImplementedError, match="class consequents"):
        to_fis(as_classifier(system))


def test_fis_file_of_a_sugeno_system_and_of_other_operators(two_rule_mamdani, tmp_path):
    sugeno = with_rule(as_sugeno(two_rule_mamdani, [(1.5, -0.25), (0, 2)]), 1, label="rise")
    text = to_fis(sugeno)
    assert "Type='sugeno'" in text
    assert "NumMFs=2" in text
    assert "MF1='r1':'linear',[-0.25 1.5]" in text
    assert "MF2='rise':'linear',[2 0]" in text
    assert "1, 1 (1) : 1\n2, 2 (1) : 1" in text
    assert "DefuzzMethod='wtaver'" in text

    settings = InferenceSettings(
        or_norm="probabilistic-sum",
        aggregation="probabilistic-sum",
        implication="product",
        defuzzification="mean-of-maximum",
    )
    mamdani = with_rule(replace(two_rule_mamdani, settings=settings), 0, connective="or", weight=0.5)
    mamdani = with_rule(mamdani, 1, enabled=False)
    text = to_fis(mamdani)
    assert "NumRules=1" in text
    assert "OrMethod='probor'" in text
    assert "ImpMethod='prod'" in text
    assert "DefuzzMethod='mom'" in text
    assert "1, 1 (0.5) : 2" in text

    path = tmp_path / "system.fis"
    save_fis(mamdani, path)
    assert path.read_text(encoding="utf-8") == text

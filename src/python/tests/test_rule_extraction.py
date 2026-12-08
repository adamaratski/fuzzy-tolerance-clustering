"""Rule bases from D-AFC(c) clusters against the worked example of the monograph.

Viattchenin (2013), section 4.5.3: the Sneath-Sokal data, c = 2, the clustering of section 2.2.6
(alpha* = 0.81944, object 5 in both clusters with the memberships 0.92969 and 0.875) and
Anderson's Iris data with c = 3.
"""

from dataclasses import replace

import numpy as np
import pytest

import vfc
from vfc.inference import (
    ClusterSets,
    Gaussian,
    Trapezoidal,
    classification_report,
    describe_cluster,
    extract_rules,
    fit_term,
    from_json,
    regression_report,
    to_fis,
    to_json,
)

OBJECT_COUNT = 16

# Table 4.10: defuzzified (class 1, class 2) per object.
TABLE_4_10 = np.array(
    [
        [0.919, 0.0798], [0.924, 0.0746], [0.915, 0.0853], [0.918, 0.0815],
        [0.500, 0.5000], [0.918, 0.0815], [0.918, 0.0815], [0.915, 0.0853],
        [0.0824, 0.919], [0.0824, 0.919], [0.0853, 0.915], [0.0808, 0.920],
        [0.0764, 0.925], [0.0808, 0.920], [0.0853, 0.915], [0.0853, 0.915],
    ]
)  # fmt: skip


def places(count):
    """The tolerance of a comparison to a number of decimals (a unit test of the form ``precision: N``)."""
    return 0.5 * 10.0**-count


@pytest.fixture
def allotment(sneath_sokal_tolerance):
    """D-AFC(2) on the Sneath-Sokal data with the squared Euclidean distance and max normalisation."""
    return vfc.dafc(sneath_sokal_tolerance, 2)[0]


def support_of(allotment, cluster):
    return [index for index in range(OBJECT_COUNT) if allotment.membership[index, cluster] >= allotment.alpha]


def test_clustering_is_the_one_of_section_2_2_6(allotment):
    assert allotment.alpha == pytest.approx(0.81944, abs=places(5))
    assert allotment.membership[4, 0] == pytest.approx(0.92969, abs=places(5))
    assert allotment.membership[4, 1] == pytest.approx(0.875, abs=places(5))


def test_antecedents_reproduce_input_ranges_of_fig_4_12(allotment, sneath_sokal_data):
    system = extract_rules(allotment, sneath_sokal_data)

    # Fig. 4.12: x1 in [0, 8.2203], x2 in [-0.661, 6.661]
    assert system.inputs[0].minimum == pytest.approx(0, abs=places(4))
    assert system.inputs[0].maximum == pytest.approx(8.2203, abs=places(4))
    assert system.inputs[1].minimum == pytest.approx(-0.6610, abs=places(4))
    assert system.inputs[1].maximum == pytest.approx(6.6610, abs=places(4))


def test_antecedent_passes_through_one_minus_alpha_at_support_bounds(allotment, sneath_sokal_data):
    data = sneath_sokal_data
    system = extract_rules(allotment, data)

    for cluster in range(2):
        support = support_of(allotment, cluster)
        for feature in range(2):
            function = system.inputs[feature].terms[cluster].function
            assert isinstance(function, Trapezoidal)
            support_min = min(data[index, feature] for index in support)
            support_max = max(data[index, feature] for index in support)
            # (4.21)/(4.22) where the support bound differs from the core, (4.25)/(4.26) at the typical point
            if support_min < function.left_shoulder:
                assert function.evaluate(support_min) == pytest.approx(1 - allotment.alpha, abs=places(9))
            if support_max > function.right_shoulder:
                assert function.evaluate(support_max) == pytest.approx(1 - allotment.alpha, abs=places(9))
            # one typical point: triangle apex
            assert function.left_shoulder == pytest.approx(data[allotment.centers[cluster], feature], abs=places(12))


def test_consequents_are_high_and_low_trapezoids_of_the_monograph(allotment, sneath_sokal_data):
    system = extract_rules(allotment, sneath_sokal_data)

    assert len(system.outputs) == 2
    # the clusters share object 5, so every rule speaks about both outputs: HIGH own, LOW other
    assert system.rules[0].consequent == (0, 1)
    assert system.rules[1].consequent == (1, 0)

    # C²₂ = (α, μ₂ low, μ₂ high, 1) with μ low = 0.875 (object 5), μ high = 1; C²₁ = (0, 1 − μ high, 1 − μ low, 1 − α)
    high = system.outputs[1].terms[0].function
    low = system.outputs[1].terms[1].function
    assert [term.name for term in system.outputs[1].terms] == ["high", "low"]
    assert replace(high, left_shoulder=round(high.left_shoulder, 5)) == Trapezoidal(allotment.alpha, 0.875, 1, 1)
    assert replace(low, right_shoulder=round(low.right_shoulder, 5)) == Trapezoidal(0, 0, 0.125, 1 - allotment.alpha)
    assert system.classes == ("C1", "C2")
    assert system.is_classifying


def test_outputs_agree_with_table_4_10(allotment, sneath_sokal_data):
    system = extract_rules(allotment, sneath_sokal_data)

    for row in range(OBJECT_COUNT):
        outputs = system.evaluate(sneath_sokal_data[row]).outputs
        # the table is reproduced to 3.2e-3: the published values fit a consequent level of about 0.83
        # rather than alpha* = 0.81944 (antecedents and decisions agree exactly, see the tests above)
        assert outputs[0] == pytest.approx(TABLE_4_10[row, 0], abs=0.0035)
        assert outputs[1] == pytest.approx(TABLE_4_10[row, 1], abs=0.0035)
    fifth = system.evaluate(sneath_sokal_data[4]).outputs
    assert fifth[0] == pytest.approx(0.5, abs=places(9))
    assert fifth[1] == pytest.approx(0.5, abs=places(9))


def test_allotment_classifies_every_object_as_the_clustering_fifth_is_double_classified(allotment, sneath_sokal_data):
    system = extract_rules(allotment, sneath_sokal_data)
    truth = ["C1" if row < 8 else "C2" for row in range(OBJECT_COUNT)]

    report = classification_report(system, sneath_sokal_data, truth)

    assert report.correct == 15
    assert report.ambiguous == 1  # object 5 belongs to both classes
    assert report.confusion[0, 2] == 1


def test_classifier_uses_majority_class_of_cluster(allotment, sneath_sokal_data):
    labels = np.array([1 if row < 8 else 0 for row in range(OBJECT_COUNT)])  # "left" = 1, "right" = 0
    system = extract_rules(
        allotment, sneath_sokal_data, kind="classifier", labels=labels, class_names=["right", "left"]
    )

    assert system.kind == "classifier"
    assert [rule.class_index for rule in system.rules] == [1, 0]
    truth = ["left" if label == 1 else "right" for label in labels]
    report = classification_report(system, sneath_sokal_data, truth)
    assert report.correct == 15
    assert report.ambiguous == 1
    assert system.describe(system.rules[0]) == "IF x1 is C1 AND x2 is C1 THEN class is left"


def test_classifier_without_labels_takes_the_clusters_as_classes(allotment, sneath_sokal_data):
    system = extract_rules(allotment, sneath_sokal_data, kind="classifier")
    assert system.classes == ("C1", "C2")
    assert [rule.class_index for rule in system.rules] == [0, 1]
    assert [rule.label for rule in system.rules] == ["C1", "C2"]


@pytest.mark.parametrize("kind", ["mamdani", "sugeno-zero", "sugeno-first"])
def test_regression_predicts_target_column(kind, allotment, sneath_sokal_data):
    data = sneath_sokal_data
    system = extract_rules(allotment, data, kind=kind, target_column=1, feature_names=["u", "v"])

    assert len(system.inputs) == 1
    assert system.inputs[0].name == "u"
    assert system.outputs[0].name == "v"
    report = regression_report(system, data[:, [0]], data[:, 1])

    assert report.evaluated == OBJECT_COUNT
    # sanity bound only: v has std about 1.70 and barely depends on u, so no model does much better
    assert 0 <= report.rmse <= 2.5


def test_sugeno_kinds_have_the_coefficients_of_their_order(allotment, sneath_sokal_data):
    zero = extract_rules(allotment, sneath_sokal_data, kind="sugeno-zero", target_column=1)
    first = extract_rules(allotment, sneath_sokal_data, kind="sugeno-first", target_column=1)
    assert (zero.kind, zero.sugeno_order) == ("sugeno", 0)
    assert (first.kind, first.sugeno_order) == ("sugeno", 1)
    assert all(len(rule.coefficients) == 1 for rule in zero.rules)
    assert all(len(rule.coefficients) == 2 for rule in first.rules)
    assert zero.outputs[0].terms == ()
    # the constant of a zero-order rule is the average of the targets weighted by the firing of the rule
    rule = zero.rules[0]
    weights = np.array([zero.firing_strength(replace(rule, weight=1.0), row) for row in sneath_sokal_data[:, [0]]])
    assert rule.coefficients[0] == pytest.approx(
        float(np.sum(weights * sneath_sokal_data[:, 1]) / np.sum(weights)), abs=places(9)
    )


@pytest.mark.parametrize("shape", ["triangular", "gaussian"])
def test_other_shapes_keep_one_minus_alpha_at_the_wider_support_bound(shape, allotment, sneath_sokal_data):
    data = sneath_sokal_data
    system = extract_rules(allotment, data, shape=shape)
    support = support_of(allotment, 0)
    function = system.inputs[0].terms[0].function
    support_min = min(data[index, 0] for index in support)
    support_max = max(data[index, 0] for index in support)

    assert function.shape == shape
    assert function.evaluate(data[allotment.centers[0], 0]) == pytest.approx(1, abs=places(9))
    narrower = min(function.evaluate(support_min), function.evaluate(support_max))
    assert narrower == pytest.approx(1 - allotment.alpha, abs=places(9))


def test_extract_rejects_results_not_over_objects(allotment, sneath_sokal_data):
    broken = replace(allotment, membership=np.zeros((2, 2)))
    with pytest.raises(ValueError, match="Membership matrix is 2×2, expected 16×2"):
        extract_rules(broken, sneath_sokal_data)


def test_extract_rejects_bad_options(allotment, sneath_sokal_data):
    with pytest.raises(ValueError, match="Valid names: allotment, classifier, mamdani, sugeno-zero, sugeno-first"):
        extract_rules(allotment, sneath_sokal_data, kind="fuzzy")
    with pytest.raises(ValueError, match="Valid names: triangular, trapezoidal, gaussian"):
        extract_rules(allotment, sneath_sokal_data, shape="bell")
    with pytest.raises(ValueError, match="target column"):
        extract_rules(allotment, sneath_sokal_data, kind="mamdani")
    with pytest.raises(ValueError, match="target column"):
        extract_rules(allotment, sneath_sokal_data, kind="sugeno-zero", target_column=2)
    with pytest.raises(ValueError, match="Labels need one entry per object"):
        extract_rules(allotment, sneath_sokal_data, kind="classifier", labels=[0, 1], class_names=["a", "b"])
    with pytest.raises(ValueError, match="Labels need one entry per object"):
        extract_rules(allotment, sneath_sokal_data, kind="classifier", labels=[0] * OBJECT_COUNT)


def test_extraction_does_not_modify_its_arguments(allotment, sneath_sokal_data):
    data_before = sneath_sokal_data.copy()
    membership_before = allotment.membership.copy()
    extract_rules(allotment, sneath_sokal_data, kind="sugeno-first", target_column=1)
    assert np.array_equal(sneath_sokal_data, data_before)
    assert np.array_equal(allotment.membership, membership_before)


def test_cluster_sets_of_the_sneath_sokal_clustering(allotment, sneath_sokal_data):
    first = describe_cluster(allotment, 0)
    second = describe_cluster(allotment, 1)
    assert isinstance(first, ClusterSets)
    assert set(first.support) & set(second.support) == {4}
    assert first.kernel == (allotment.centers[0],)
    assert first.height == pytest.approx(1)
    assert second.least_membership == pytest.approx(0.875, abs=places(9))
    # a trapezoid on one column from the sets of the cluster
    function = fit_term(sneath_sokal_data, 0, first, allotment.centers[0], allotment.alpha)
    assert isinstance(function, Trapezoidal)
    gaussian = fit_term(sneath_sokal_data, 0, first, allotment.centers[0], allotment.alpha, shape="gaussian")
    assert isinstance(gaussian, Gaussian)


def test_iris_reproduces_fig_4_14_ranges_and_classification_of_section_4_5_3(datasets):
    """The monograph reports the input ranges of Fig. 4.14 and "five objects incorrectly and two
    objects were double-classified ... rejected objects are absent"."""
    iris = vfc.io.load_data(datasets / "iris_labeled.csv")
    tolerance = vfc.build_tolerance(iris.values, distance="squared-euclidean", normalization="max")
    allotment = vfc.dafc(tolerance, 3)[0]

    system = extract_rules(allotment, iris.values, labels=iris.labels, class_names=iris.class_names)

    fig_4_14_ranges = [(4.274, 7.907), (1.9851, 4.4371), (0.9814, 6.9297), (0.0963, 2.5074)]
    for variable, (lower, upper) in zip(system.inputs, fig_4_14_ranges, strict=True):
        assert variable.minimum == pytest.approx(lower, abs=0.0005)
        assert variable.maximum == pytest.approx(upper, abs=0.0005)
    truth = [iris.class_names[label] for label in iris.labels]
    report = classification_report(system, iris.values, truth)
    assert (report.correct, report.misclassified, report.ambiguous, report.rejected) == (143, 5, 2, 0)


def test_generated_system_exports_to_fis_and_json(allotment, sneath_sokal_data):
    system = extract_rules(allotment, sneath_sokal_data, name="sneath")
    text = to_fis(system)
    assert "Name='sneath'" in text
    assert "NumOutputs=2" in text
    assert "MF2='low':'trapmf'" in text
    assert "1 1, 1 2 (1) : 1" in text
    restored = from_json(to_json(system))
    assert len(restored.rules) == len(system.rules)
    assert restored == system


def test_generated_regression_systems_survive_json(allotment, sneath_sokal_data):
    for kind in ("mamdani", "sugeno-first"):
        system = extract_rules(allotment, sneath_sokal_data, kind=kind, target_column=1)
        restored = from_json(to_json(system))
        row = sneath_sokal_data[3, [0]]
        assert restored.evaluate(row).output == pytest.approx(system.evaluate(row).output, abs=places(9))

"""Attribute reduction by clustering the attributes.

The first group of tests are the unit tests of the reduction methods; the pinned selections
and the clustering after the reduction are the values of the reference implementation.
"""

import numpy as np
import pytest

import vfc
from vfc.applications.reduction import (
    REDUCTION_METHODS,
    AttributeReduction,
    reduce_and_cluster,
    reduce_attributes,
)

# 10 objects, 6 features: features {0, 1, 2} are correlated, {3, 4, 5} are correlated
CORRELATED_FEATURES = np.array(
    [
        [0.1, 0.12, 0.09, 0.9, 0.88, 0.92],
        [0.2, 0.21, 0.19, 0.8, 0.79, 0.81],
        [0.3, 0.31, 0.28, 0.7, 0.68, 0.72],
        [0.4, 0.42, 0.38, 0.6, 0.59, 0.61],
        [0.5, 0.52, 0.48, 0.5, 0.51, 0.49],
        [0.6, 0.61, 0.59, 0.4, 0.39, 0.41],
        [0.7, 0.69, 0.71, 0.3, 0.31, 0.29],
        [0.8, 0.82, 0.78, 0.2, 0.19, 0.21],
        [0.9, 0.91, 0.88, 0.1, 0.11, 0.09],
        [1.0, 0.99, 1.01, 0.0, 0.01, 0.02],
    ]
)  # fmt: skip

# 8 objects in 2D: a clear 2-group structure
TWO_GROUP_DATA = np.array(
    [
        [0.05, 0.05],
        [0.10, 0.08],
        [0.08, 0.12],
        [0.06, 0.09],
        [0.92, 0.95],
        [0.95, 0.90],
        [0.88, 0.93],
        [0.91, 0.88],
    ]
)  # fmt: skip

# 14 objects, 7 attributes with three groups of related ones, where the attribute chosen
# from a group is not simply the first.
MIXED_ATTRIBUTES = np.array(
    [
        [0.13, 0.15, 0.92, 0.14, 0.3, 0.87, 0.82],
        [0.5, 0.5, 0.55, 0.79, 0.83, 0.13, 0.2],
        [0.6, 0.63, 0.41, 0.67, 0.69, 0.47, 0.6],
        [0.03, 0.1, 1.0, 0.51, 0.52, 0.28, 0.23],
        [0.15, 0.17, 0.86, 0.82, 0.88, 0.08, 0.09],
        [0.93, 0.84, 0.2, 0.55, 0.69, 0.9, 0.84],
        [0.07, 0.08, 1.0, 0.98, 1.08, 0.43, 0.42],
        [0.13, 0.22, 0.89, 0.2, 0.38, 0.15, 0.37],
        [0.95, 0.9, 0.16, 0.55, 0.6, 0.67, 0.76],
        [0.62, 0.63, 0.41, 0.48, 0.55, 0.2, 0.33],
        [0.37, 0.34, 0.64, 0.35, 0.4, 0.9, 0.92],
        [0.51, 0.46, 0.58, 0.59, 0.79, 0.22, 0.38],
        [0.66, 0.68, 0.47, 0.24, 0.42, 0.03, 0.26],
        [0.28, 0.31, 0.73, 0.8, 0.87, 0.2, 0.44],
    ]
)  # fmt: skip


@pytest.mark.parametrize("method", REDUCTION_METHODS)
def test_reduction_keeps_the_objects_and_some_attributes(method):
    reduction = reduce_attributes(CORRELATED_FEATURES, method)

    assert isinstance(reduction, AttributeReduction)
    assert reduction.data.shape[0] == 10
    assert 1 <= reduction.data.shape[1] <= 6
    assert reduction.attribute_count == reduction.data.shape[1]


@pytest.mark.parametrize("method", REDUCTION_METHODS)
def test_selected_attributes_are_valid_column_indices_of_the_reduced_data(method):
    reduction = reduce_attributes(CORRELATED_FEATURES, method)

    assert all(0 <= index <= 5 for index in reduction.selected)
    assert len(set(reduction.selected)) == len(reduction.selected)
    np.testing.assert_array_equal(reduction.data, CORRELATED_FEATURES[:, list(reduction.selected)])


@pytest.mark.parametrize("method", REDUCTION_METHODS)
def test_correlated_attributes_are_reduced_to_one_per_group(method):
    reduction = reduce_attributes(CORRELATED_FEATURES, method)

    assert reduction.selected == (0, 3)
    assert reduction.allotment is not None
    assert reduction.allotment.clusters == ((0, 1, 2), (3, 4, 5))


@pytest.mark.parametrize(
    ("method", "distance", "normalization", "expected"),
    [
        ("dpafc", "euclidean", "minmax", (4, 0)),
        ("dpafc", "squared-euclidean", "max", (4, 6)),
        ("dpafc-tc", "euclidean", "minmax", (0, 2)),
        ("dpafc-tc", "squared-euclidean", "max", (0, 3)),
        ("dpafc-taga", "euclidean", "minmax", (0, 2)),
        ("dpafc-taga", "squared-euclidean", "max", (0, 3)),
    ],
)
def test_selection_and_its_order_agree_with_the_reference(method, distance, normalization, expected):
    reduction = reduce_attributes(MIXED_ATTRIBUTES, method, distance=distance, normalization=normalization)

    assert reduction.selected == expected
    np.testing.assert_array_equal(reduction.data, MIXED_ATTRIBUTES[:, list(expected)])


def test_names_with_the_suffix_dr_are_accepted():
    assert reduce_attributes(CORRELATED_FEATURES, "dpafc-taga-dr").selected == (0, 3)
    assert reduce_attributes(CORRELATED_FEATURES, " DPAFC-DR ").selected == (0, 3)


def test_a_single_attribute_cannot_be_reduced():
    column = CORRELATED_FEATURES[:, :1]

    reduction = reduce_attributes(column)

    assert reduction.selected == (0,)
    assert reduction.allotment is None
    np.testing.assert_array_equal(reduction.data, column)


def test_the_arguments_are_not_modified_and_the_result_does_not_alias_them():
    data = CORRELATED_FEATURES.copy()

    reduction = reduce_attributes(data, "dpafc-tc")
    reduction.data[:] = -1.0

    np.testing.assert_array_equal(data, CORRELATED_FEATURES)


def test_the_aggregation_operator_is_passed_to_the_approximation():
    for operator in ("max", "min", "mean", "median"):
        reduction = reduce_attributes(MIXED_ATTRIBUTES, "dpafc-taga", operator=operator)

        assert 1 <= reduction.attribute_count <= 7


def test_the_criterion_and_the_least_group_size_are_passed_on():
    by_f2 = reduce_attributes(CORRELATED_FEATURES, criterion="f2")
    with_larger_groups = reduce_attributes(CORRELATED_FEATURES, min_size=2)

    assert by_f2.allotment is not None
    assert by_f2.allotment.criterion == "F2"
    assert with_larger_groups.allotment is not None
    assert min(with_larger_groups.allotment.sizes) >= 2


def test_unknown_names_are_listed_in_the_error():
    with pytest.raises(ValueError, match="dpafc, dpafc-tc, dpafc-taga"):
        reduce_attributes(CORRELATED_FEATURES, "dpafc-to")
    with pytest.raises(ValueError, match="Valid names: euclidean"):
        reduce_attributes(CORRELATED_FEATURES, distance="squared_euclidean")
    with pytest.raises(ValueError, match="Valid names: minmax"):
        reduce_attributes(CORRELATED_FEATURES, normalization="maxx")
    with pytest.raises(ValueError, match="Unknown criterion"):
        reduce_attributes(CORRELATED_FEATURES, criterion="f3")
    with pytest.raises(ValueError, match="Unknown TAGA operator"):
        reduce_attributes(CORRELATED_FEATURES, "dpafc-taga", operator="average")


def test_an_operator_is_rejected_for_the_methods_without_approximation():
    with pytest.raises(ValueError, match="dpafc-taga"):
        reduce_attributes(CORRELATED_FEATURES, "dpafc-tc", operator="mean")


def test_bad_data_are_rejected():
    with pytest.raises(ValueError, match="non-empty table"):
        reduce_attributes(np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError, match="finite"):
        reduce_attributes(np.array([[1.0, np.nan], [2.0, 3.0]]))


# -- Clustering of the objects on the remaining attributes -----------------------------------


@pytest.mark.parametrize("method", REDUCTION_METHODS)
def test_every_reduction_method_leads_to_an_allotment_of_the_two_groups(method):
    clustering = reduce_and_cluster(TWO_GROUP_DATA, method)

    best = clustering.ranking.best
    assert best is not None
    assert sorted(best.clusters) == [(0, 1, 2, 3), (4, 5, 6, 7)]


@pytest.mark.parametrize("method", REDUCTION_METHODS)
def test_clustering_after_the_reduction_agrees_with_the_reference_on_correlated_features(method):
    clustering = reduce_and_cluster(CORRELATED_FEATURES, method)

    best = clustering.ranking.best
    assert best is not None
    assert clustering.reduction.selected == (0, 3)
    assert best.alpha == pytest.approx(0.5555555555555556, abs=1e-12)
    assert best.score == pytest.approx(0.4444444444444442, abs=1e-9)
    assert best.centers == (0, 9)
    assert best.clusters == ((0, 1, 2, 3, 4), (5, 6, 7, 8, 9))


def test_clustering_after_the_reduction_agrees_with_the_reference_on_the_two_groups():
    best = reduce_and_cluster(TWO_GROUP_DATA, "dpafc-tc").ranking.best

    assert best is not None
    assert best.alpha == pytest.approx(0.07771084580234955, abs=1e-12)
    assert best.score == pytest.approx(1.7759418371009652, abs=1e-9)
    assert best.centers == (0, 4)


def test_clustering_after_the_reduction_agrees_with_the_reference_on_mixed_attributes():
    clustering = reduce_and_cluster(MIXED_ATTRIBUTES, "dpafc-tc")

    best = clustering.ranking.best
    assert best is not None
    assert len(clustering.ranking) == 2
    assert best.alpha == pytest.approx(0.49728515672484397, abs=1e-12)
    assert best.score == pytest.approx(0.584209029484287, abs=1e-9)
    assert best.centers == (3, 5)
    assert best.clusters == ((0, 3, 4, 6, 7, 10, 13), (1, 2, 5, 8, 9, 11, 12))


def test_clustering_after_the_reduction_equals_dpafc_on_the_reduced_data():
    clustering = reduce_and_cluster(MIXED_ATTRIBUTES, "dpafc-taga", distance="squared-euclidean", normalization="max")

    reduced = clustering.reduction.data
    direct = vfc.dpafc(vfc.build_tolerance(reduced, distance="squared-euclidean", normalization="max"))
    assert [allotment.centers for allotment in clustering.ranking] == [allotment.centers for allotment in direct]
    assert clustering.ranking[0].score == direct[0].score


def test_the_least_group_size_of_the_attributes_and_of_the_objects_are_separate_options():
    clustering = reduce_and_cluster(CORRELATED_FEATURES, attribute_min_size=2, min_size=5)

    assert clustering.reduction.attribute_count == 2
    assert clustering.ranking.best is not None
    assert min(clustering.ranking.best.sizes) >= 5
    assert not reduce_and_cluster(CORRELATED_FEATURES, min_size=6).ranking

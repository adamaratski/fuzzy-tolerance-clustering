"""Clustering of large data sets through interval-valued representatives.

The source of the method publishes only the twelve interval-valued objects of the Iris data
obtained by a k-means run whose initialisation is not stated, and it does not cluster them;
no published vector exists for the k-means partition or for the clustering of the reduced
data. The tests therefore check the numbers of the book (the number of representatives is the
integer part of the square root of the number of objects) and the invariants of the procedure.
The pinned partitions and results of the Iris data are those of the reference implementation,
which draws the k-means++ seeding from the same generator.
"""

import dataclasses

import numpy as np
import pytest

import vfc
from vfc.applications.large_data import (
    IntervalRepresentatives,
    LargeDataResult,
    _SeededSequence,
    build_representatives,
    burillo_bustince_tolerance,
    carry_to_objects,
    cluster_large_data,
    kmeans_partition,
    reduce_to_representatives,
    representative_count,
)

IRIS_PARTITION_12_SEED_0 = [
    0, 1, 1, 1, 0, 2, 1, 0, 1, 1, 2, 0, 1, 1, 2, 2, 2, 0, 2, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1,
    1, 0, 2, 2, 1, 1, 2, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 2, 0, 3, 3, 3, 4, 3, 5, 3, 6, 3, 4,
    6, 5, 4, 3, 4, 3, 5, 5, 7, 4, 8, 5, 7, 3, 3, 3, 3, 3, 5, 4, 4, 4, 4, 8, 5, 3, 3, 7, 5, 4,
    5, 3, 4, 6, 5, 5, 5, 5, 6, 5, 9, 8, 10, 10, 9, 11, 4, 11, 10, 11, 10, 10, 10, 8, 8, 9, 10,
    11, 11, 7, 9, 8, 11, 7, 9, 11, 8, 8, 10, 10, 11, 11, 10, 7, 7, 11, 9, 10, 8, 10, 9, 10, 8,
    9, 9, 10, 7, 10, 9, 8,
]  # fmt: skip

IRIS_PARTITION_12_SEED_7_HEAD = [0, 1, 1, 1, 0, 2, 1, 0, 1, 1, 2, 0, 1, 1, 2, 2, 2, 0, 2, 2, 0, 0, 1, 0, 0, 1]

IRIS_PARTITION_3_SEED_0_ONE_RESTART = [0] * 50 + [
    1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 2, 2, 2, 2, 1, 2, 2, 2,
    2, 2, 2, 1, 1, 2, 2, 2, 2, 1, 2, 1, 2, 1, 2, 2, 1, 1, 2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 1, 2,
    2, 2, 1, 2, 2, 2, 1, 2, 2, 1,
]  # fmt: skip


@pytest.fixture(scope="module")
def iris(datasets):
    return vfc.io.load_data(datasets / "iris.csv").values


def dafc_with_three_clusters(tolerance):
    return vfc.dafc(tolerance, 3)


def places(count):
    """The tolerance of a comparison to a number of decimals (a unit test of the form ``precision: N``)."""
    return 0.5 * 10.0**-count


# -- The number of representatives and the interval-valued objects ---------------------------


@pytest.mark.parametrize(
    ("object_count", "expected"),
    [
        (150, 12),  # Iris, as in the source
        (10_000, 100),  # the remark of the book
        (0, 0),
        (1, 1),
        (15, 3),
        (16, 4),
    ],
)
def test_representative_count_is_the_floor_of_the_square_root(object_count, expected):
    assert representative_count(object_count) == expected


def test_representative_count_of_a_negative_number_is_rejected():
    with pytest.raises(ValueError, match="negative"):
        representative_count(-1)


def test_representatives_take_minima_and_maxima_per_class_and_attribute():
    data = np.array([[1.0, 5.0], [2.0, 4.0], [10.0, 0.0], [1.5, 6.0], [12.0, 1.0]])

    representatives = build_representatives(data, [0, 0, 1, 0, 1])

    assert isinstance(representatives, IntervalRepresentatives)
    assert representatives.count == 2
    assert representatives.class_members[0] == (0, 1, 3)
    assert representatives.class_members[1] == (2, 4)
    assert representatives.lower[0, 0] == 1.0
    assert representatives.upper[0, 0] == 2.0
    assert representatives.lower[0, 1] == 4.0
    assert representatives.upper[0, 1] == 6.0
    assert representatives.lower[1, 0] == 10.0
    assert representatives.upper[1, 0] == 12.0
    assert representatives.lower[1, 1] == 0.0
    assert representatives.upper[1, 1] == 1.0
    np.testing.assert_array_equal(representatives.class_of_object, [0, 0, 1, 0, 1])

    with pytest.raises(ValueError, match="Class 1 of the partition has no objects"):
        build_representatives(data, [0, 0, 2, 0, 2])


def test_representatives_reject_a_partition_of_the_wrong_size_and_negative_classes():
    data = np.array([[1.0], [2.0], [3.0]])

    with pytest.raises(ValueError, match="2 entries for 3 objects"):
        build_representatives(data, [0, 1])
    with pytest.raises(ValueError, match="non-negative"):
        build_representatives(data, [0, -1, 1])


def test_representatives_do_not_modify_or_alias_their_arguments():
    data = np.array([[1.0, 5.0], [2.0, 4.0], [10.0, 0.0]])
    labels = np.array([0, 0, 1])
    before = data.copy()

    representatives = build_representatives(data, labels)
    labels[:] = 7
    representatives.lower[:] = -1.0

    np.testing.assert_array_equal(data, before)
    np.testing.assert_array_equal(representatives.class_of_object, [0, 0, 1])


def test_iris_is_reduced_to_twelve_boxes_that_contain_their_classes_and_attain_their_bounds(iris):
    representatives = reduce_to_representatives(iris)

    assert representatives.count == 12
    assert sum(len(members) for members in representatives.class_members) == 150

    for class_index, members in enumerate(representatives.class_members):
        for attribute in range(iris.shape[1]):
            values = iris[list(members), attribute]
            lower = representatives.lower[class_index, attribute]
            upper = representatives.upper[class_index, attribute]
            assert ((lower <= values) & (values <= upper)).all()
            assert (values == lower).any()
            assert (values == upper).any()
        assert (representatives.class_of_object[list(members)] == class_index).all()


def test_supplied_partition_replaces_k_means(iris):
    by_species = np.arange(150) // 50

    representatives = reduce_to_representatives(iris, partition=by_species)

    assert representatives.count == 3
    assert representatives.class_members[1] == tuple(range(50, 100))


def test_supplied_partition_may_use_any_labels_and_is_renumbered_by_first_object():
    data = np.array([[1.0], [2.0], [3.0], [4.0]])

    representatives = reduce_to_representatives(data, partition=[7, -3, 7, -3])

    np.testing.assert_array_equal(representatives.class_of_object, [0, 1, 0, 1])
    assert representatives.class_members == ((0, 2), (1, 3))


def test_without_reduction_every_object_is_its_own_class(iris):
    representatives = reduce_to_representatives(iris, reduce=False)

    assert representatives.count == 150
    np.testing.assert_array_equal(representatives.lower, iris)
    np.testing.assert_array_equal(representatives.upper, iris)


def test_the_number_of_representatives_and_the_partition_normalisation_are_options(iris):
    four = reduce_to_representatives(iris, representatives=4)
    scaled = reduce_to_representatives(iris, representatives=4, partition_normalization="minmax")

    assert four.count == 4
    assert scaled.count == 4
    # more classes than objects are clamped to one class per object; Iris has coincident objects, so 149 remain
    assert reduce_to_representatives(iris, representatives=1000).count == 149
    assert reduce_to_representatives(iris, representatives=0).count == 1
    with pytest.raises(ValueError, match="Valid names: none, minmax, max"):
        reduce_to_representatives(iris, partition_normalization="zscore")


# -- k-means -----------------------------------------------------------------------------------


def test_kmeans_separates_well_separated_groups_and_numbers_classes_by_first_object():
    data = np.array([[10.0, 10.0], [0.0, 0.1], [10.1, 10.0], [0.1, 0.0], [20.0, 0.0], [20.1, 0.1]])

    labels = kmeans_partition(data, 3)

    np.testing.assert_array_equal(labels, [0, 1, 0, 1, 2, 2])


def test_kmeans_returns_fewer_classes_when_objects_coincide():
    data = np.array([[1.0], [1.0], [2.0], [2.0]])

    labels = kmeans_partition(data, 3)

    np.testing.assert_array_equal(labels, [0, 0, 1, 1])


def test_kmeans_of_no_objects_is_empty_and_of_bad_arguments_is_rejected(iris):
    assert kmeans_partition(np.zeros((0, 2)), 3).size == 0
    with pytest.raises(ValueError, match=r"\[1, 150\]"):
        kmeans_partition(iris, 0)
    with pytest.raises(ValueError, match=r"\[1, 150\]"):
        kmeans_partition(iris, 151)
    with pytest.raises(ValueError, match="restart"):
        kmeans_partition(iris, 3, restarts=0)
    with pytest.raises(ValueError, match="iteration"):
        kmeans_partition(iris, 3, max_iterations=0)
    with pytest.raises(ValueError, match="finite"):
        kmeans_partition(np.array([[1.0], [np.nan]]), 1)


def test_kmeans_with_one_class_and_with_one_class_per_object():
    data = np.array([[1.0, 2.0], [3.0, 1.0], [0.0, 0.0]])

    np.testing.assert_array_equal(kmeans_partition(data, 1), [0, 0, 0])
    np.testing.assert_array_equal(kmeans_partition(data, 3), [0, 1, 2])


def test_kmeans_does_not_modify_the_data(iris):
    before = iris.copy()

    kmeans_partition(iris, 12)

    np.testing.assert_array_equal(iris, before)


def test_kmeans_is_reproducible_and_the_seed_matters(iris):
    first = kmeans_partition(iris, 12, seed=3)
    second = kmeans_partition(iris, 12, seed=3)
    other = kmeans_partition(iris, 12, seed=7)

    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, other)


def test_the_seeded_sequence_is_that_of_the_reference_implementation():
    # Five integers below 150, then three doubles, recorded from the reference implementation.
    expected = {
        0: ([108, 122, 115, 83, 30], [0.5588847946184151, 0.9060270660119257, 0.44217787331071584]),
        1: ([37, 16, 70, 115, 98], [0.43278260130099144, 0.3540837636003661, 0.9438622761256351]),
        42: ([100, 21, 18, 78, 25], [0.26259267528662117, 0.7244083647264207, 0.5129227915373271]),
        -5: ([50, 42, 39, 93, 69], [0.9283738280312968, 0.1463105539541275, 0.9505998873853124]),
        2**31 - 1: ([108, 122, 115, 83, 30], [0.5588847946184151, 0.9060270660119257, 0.44217787331071584]),
    }
    for seed, (integers, doubles) in expected.items():
        sequence = _SeededSequence(seed)
        assert [sequence.next_below(150) for _ in range(5)] == integers
        assert [sequence.next_double() for _ in range(3)] == doubles


def test_the_seeded_sequence_stays_in_range_over_many_draws():
    sequence = _SeededSequence(2024)

    draws = [sequence.next_double() for _ in range(5000)]

    assert all(0.0 <= draw < 1.0 for draw in draws)
    assert 0.45 < sum(draws) / len(draws) < 0.55


def test_iris_partitions_are_those_of_the_reference_implementation(iris):
    np.testing.assert_array_equal(kmeans_partition(iris, 12), IRIS_PARTITION_12_SEED_0)
    np.testing.assert_array_equal(kmeans_partition(iris, 12, seed=7)[:26], IRIS_PARTITION_12_SEED_7_HEAD)
    np.testing.assert_array_equal(kmeans_partition(iris, 3, restarts=1), IRIS_PARTITION_3_SEED_0_ONE_RESTART)
    np.testing.assert_array_equal(kmeans_partition(iris, 3, restarts=3, seed=5), IRIS_PARTITION_3_SEED_0_ONE_RESTART)
    default = reduce_to_representatives(iris)
    np.testing.assert_array_equal(default.class_of_object, IRIS_PARTITION_12_SEED_0)


# -- The tolerance of the interval-valued objects --------------------------------------------


def test_degenerate_intervals_give_the_tolerance_of_the_point_data(iris):
    interval = burillo_bustince_tolerance(iris, iris)

    point = vfc.build_tolerance(iris, distance="euclidean", normalization="minmax")
    np.testing.assert_allclose(interval, point, atol=1e-12, rtol=0)


def test_tolerance_of_intervals_is_a_fuzzy_tolerance_that_depends_on_both_bounds():
    lower = np.array([[0.0, 0.0], [0.0, 1.0], [4.0, 4.0]])
    upper = np.array([[1.0, 1.0], [3.0, 2.0], [4.0, 4.0]])

    tolerance = burillo_bustince_tolerance(lower, upper)

    vfc.as_tolerance(tolerance)
    # attribute ranges 4 and 4; objects 0 and 1: squares (0 + 0.25)^2... computed by hand
    normalised_lower = lower / 4.0
    normalised_upper = upper / 4.0
    squares = (normalised_lower[0] - normalised_lower[1]) ** 2 + (normalised_upper[0] - normalised_upper[1]) ** 2
    assert tolerance[0, 1] == pytest.approx(1.0 - np.sqrt(squares.sum() / 4.0), abs=1e-12)


def test_tolerance_of_intervals_with_an_accuracy_is_rounded_to_its_multiples(iris):
    lower = iris[:30]
    tolerance = burillo_bustince_tolerance(lower, lower, accuracy=0.1)

    off_diagonal = tolerance[np.triu_indices(30, 1)]
    np.testing.assert_allclose(off_diagonal * 10.0, np.round(off_diagonal * 10.0), atol=1e-9)


def test_tolerance_of_intervals_rejects_bounds_of_different_shapes():
    with pytest.raises(ValueError, match="same shape"):
        burillo_bustince_tolerance(np.zeros((3, 2)), np.zeros((3, 3)))


def test_constant_attributes_contribute_nothing():
    lower = np.array([[1.0, 0.0], [1.0, 2.0], [1.0, 4.0]])

    tolerance = burillo_bustince_tolerance(lower, lower)

    # only the second attribute differs: normalised distances 1 and 1/2 of the two bounds, over 2m = 4
    assert tolerance[0, 2] == pytest.approx(1.0 - np.sqrt(2.0 / 4.0), abs=1e-12)
    assert tolerance[0, 1] == pytest.approx(1.0 - np.sqrt(0.5 / 4.0), abs=1e-12)


# -- The whole procedure -----------------------------------------------------------------------


def test_every_object_is_assigned_with_the_membership_of_its_class(iris):
    result = cluster_large_data(iris, dafc_with_three_clusters)
    best = result.best
    representative_best = result.representative_ranking[0]

    assert isinstance(result, LargeDataResult)
    assert best is not None
    assert best.cluster_count == 3
    assert best.membership.shape[0] == 150
    assert sorted({member for members in best.clusters for member in members}) == list(range(150))

    class_of_object = result.representatives.class_of_object
    for object_index in range(150):
        class_index = class_of_object[object_index]
        for cluster in range(3):
            assert best.membership[object_index, cluster] == representative_best.membership[class_index, cluster]
            assert (object_index in best.clusters[cluster]) == (class_index in representative_best.clusters[cluster])

    # The typical point of a cluster is an object of its typical class.
    for cluster in range(3):
        assert representative_best.centers[cluster] == class_of_object[best.centers[cluster]]
    assert best.alpha == representative_best.alpha
    assert best.score == representative_best.score


def test_iris_result_agrees_with_the_reference_implementation(iris):
    result = cluster_large_data(iris, dafc_with_three_clusters)

    best = result.best
    assert best is not None
    assert len(result.ranking) == len(result.representative_ranking) == 29
    assert best.alpha == pytest.approx(0.7409695343929654, abs=1e-12)
    assert best.score == pytest.approx(0.4347087504169851, abs=1e-9)
    assert best.centers == (17, 89, 105)
    assert result.representative_ranking[0].centers == (0, 4, 11)
    assert best.sizes == (50, 65, 35)
    assert result.representative_ranking[0].sizes == (3, 6, 3)
    assert result.tolerance[0, 1] == pytest.approx(0.8287095314129805, abs=1e-12)
    np.testing.assert_allclose(best.membership[0], [1.0, 0.0, 0.0], atol=1e-12)


def test_without_reduction_the_result_equals_the_direct_run(iris):
    reduced = cluster_large_data(iris, dafc_with_three_clusters, reduce=False).best
    direct = vfc.dafc(vfc.build_tolerance(iris, distance="euclidean", normalization="minmax"), 3)[0]

    assert reduced is not None
    assert direct.has_same_clusters(reduced)
    assert direct.centers == reduced.centers
    assert reduced.alpha == pytest.approx(direct.alpha, abs=1e-12)
    assert reduced.score == pytest.approx(direct.score, abs=1e-9)
    np.testing.assert_allclose(reduced.membership, direct.membership, atol=1e-12, rtol=0)


def test_reduction_is_deterministic(iris):
    first = cluster_large_data(iris, dafc_with_three_clusters)
    second = cluster_large_data(iris, dafc_with_three_clusters)

    np.testing.assert_array_equal(first.representatives.class_of_object, second.representatives.class_of_object)
    assert first.best is not None
    assert second.best is not None
    assert first.best.centers == second.best.centers
    assert first.best.alpha == second.best.alpha
    np.testing.assert_array_equal(first.best.membership, second.best.membership)


def test_a_supplied_partition_is_clustered(iris):
    by_species = np.arange(150) // 50

    result = cluster_large_data(iris, lambda tolerance: vfc.dafc(tolerance, 2), partition=by_species)

    assert result.representatives.count == 3
    assert result.best is not None
    assert result.best.cluster_count == 2
    assert sorted(len(members) for members in result.best.clusters) == [50, 100]


def test_the_algorithm_is_not_called_for_fewer_than_two_representatives(iris):
    calls = []

    def algorithm(tolerance):
        calls.append(tolerance)
        return vfc.dpafc(tolerance)

    result = cluster_large_data(iris, algorithm, representatives=1)

    assert calls == []
    assert result.representatives.count == 1
    assert len(result.ranking) == 0
    assert result.best is None


def test_an_algorithm_that_finds_nothing_gives_an_empty_result(iris):
    result = cluster_large_data(iris, lambda tolerance: vfc.Ranking())

    assert result.best is None
    assert len(result.ranking) == 0


def test_a_custom_tolerance_of_the_representatives_is_used(iris):
    seen = {}

    def builder(lower, upper):
        seen["shape"] = lower.shape
        return burillo_bustince_tolerance(lower, upper, accuracy=0.05)

    result = cluster_large_data(iris, dafc_with_three_clusters, representative_tolerance=builder)

    assert seen["shape"] == (12, 4)
    assert result.tolerance.shape == (12, 12)
    np.testing.assert_allclose(result.tolerance, burillo_bustince_tolerance(*_bounds(result), accuracy=0.05))


def _bounds(result):
    return result.representatives.lower, result.representatives.upper


def test_the_search_statistics_are_kept(iris):
    result = cluster_large_data(iris, dafc_with_three_clusters)

    assert result.ranking.stats is result.representative_ranking.stats


def test_carrying_over_keeps_the_nonmembership_of_the_class_and_the_other_fields():
    data = np.array([[0.0, 0.0], [0.1, 0.1], [0.9, 0.9], [1.0, 1.0], [0.5, 0.5]])
    representatives = build_representatives(data, [0, 0, 1, 1, 2])
    membership = np.array([[1.0, 0.0], [0.0, 1.0], [0.3, 0.4]])
    nonmembership = np.array([[0.0, 0.9], [0.8, 0.0], [0.1, 0.2]])
    allotment = vfc.Allotment(
        alpha=0.5,
        centers=(0, 1),
        clusters=((0, 2), (1, 2)),
        membership=membership,
        score=0.7,
        criterion="F1",
        tiebreaker=0.25,
        beta=0.1,
        nonmembership=nonmembership,
        intersection_bound=1,
    )

    carried = carry_to_objects(data, representatives, allotment)

    assert carried.clusters == ((0, 1, 4), (2, 3, 4))
    np.testing.assert_array_equal(carried.membership, membership[[0, 0, 1, 1, 2]])
    np.testing.assert_array_equal(carried.nonmembership, nonmembership[[0, 0, 1, 1, 2]])
    assert (carried.alpha, carried.score, carried.criterion) == (0.5, 0.7, "F1")
    assert (carried.tiebreaker, carried.beta, carried.intersection_bound) == (0.25, 0.1, 1)
    # inputs are untouched
    assert allotment.centers == (0, 1)
    assert allotment.membership.shape == (3, 2)
    assert dataclasses.is_dataclass(carried)


def test_the_typical_point_is_the_member_nearest_to_the_midpoint_of_the_box_and_the_smaller_index_wins():
    data = np.array([[0.0, 0.0], [1.0, 1.0], [0.4, 0.5], [0.6, 0.5], [2.0, 2.0]])
    representatives = build_representatives(data, [0, 1, 0, 0, 1])
    membership = np.array([[1.0, 0.0], [0.0, 1.0]])
    allotment = vfc.Allotment(
        alpha=0.0, centers=(0, 1), clusters=((0,), (1,)), membership=membership, score=0.0, criterion="F1"
    )

    carried = carry_to_objects(data, representatives, allotment)

    # Class 0 = objects 0, 2, 3 with the box [0, 0.6] x [0, 0.5]; the midpoint in min-max normalised data is
    # (0.15, 0.125) for the first attribute scaled by 1/2 and the second by 1/2; objects 2 and 3 are further
    # than object 0 from it only on the first attribute, so the nearest is object 0 ... computed below.
    normalised = vfc.normalize(data, "minmax")
    members = representatives.class_members[0]
    midpoint = (normalised[list(members)].min(axis=0) + normalised[list(members)].max(axis=0)) / 2.0
    distances = ((normalised[list(members)] - midpoint) ** 2).sum(axis=1)
    assert carried.centers[0] == members[int(np.argmin(distances))]
    # a class of one object has itself as its typical point
    single = build_representatives(data, [0, 1, 2, 3, 4])
    singles = vfc.Allotment(
        alpha=0.0, centers=(3, 1), clusters=((3,), (1,)), membership=np.eye(5)[:, :2], score=0.0, criterion="F1"
    )
    assert carry_to_objects(data, single, singles).centers == (3, 1)


def test_carrying_over_rejects_data_that_do_not_match_the_partition():
    data = np.array([[0.0], [1.0], [2.0]])
    representatives = build_representatives(data, [0, 0, 1])
    allotment = vfc.Allotment(
        alpha=0.0, centers=(0,), clusters=((0, 1),), membership=np.ones((2, 1)), score=0.0, criterion="F1"
    )

    with pytest.raises(ValueError, match="do not match"):
        carry_to_objects(data[:2], representatives, allotment)

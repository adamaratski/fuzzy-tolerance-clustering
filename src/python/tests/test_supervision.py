"""Clustering with partial supervision against the published examples.

D-AFC-PS(c) on the five-object tolerance of the book and on the Yang-Wu and Sneath-Sokal data,
D-AIFC-PS(c) on the five cars and on Hung's relation, the partially supervised fuzzy c-means and
the two-step classification by typical points on Anderson's Iris data.
"""

import itertools

import numpy as np
import pytest

import vfc

TRIANGLE_HUNG = [
    [0.2, 0.7],
    [0.5, 0.5, 0.3, 0.6],
    [0.8, 0.1, 0.6, 0.4, 0.5, 0.4],
    [0.6, 0.3, 0.7, 0.2, 0.3, 0.6, 0.7, 0.2],
    [0.2, 0.7, 0.9, 0.1, 0.4, 0.5, 0.3, 0.6, 0.2, 0.7],
    [0.3, 0.7, 0.2, 0.7, 0.1, 0.9, 0.5, 0.4, 0.4, 0.5, 0.1, 0.7],
    [0.9, 0.1, 0.8, 0.2, 0.3, 0.6, 0.4, 0.6, 0.5, 0.5, 0.3, 0.7, 0.6, 0.3],
    [0.4, 0.5, 0.3, 0.7, 0.7, 0.2, 0.1, 0.8, 0.8, 0.1, 0.7, 0.2, 0.1, 0.8, 0.0, 0.9],
    [0.3, 0.7, 0.2, 0.7, 0.6, 0.3, 0.3, 0.7, 0.9, 0.1, 0.2, 0.7, 0.3, 0.7, 0.2, 0.8, 0.1, 0.8],
]

# The published table of the Hamming-based five-car tolerance, two decimals.
TRIANGLE_ROUNDED_FIVE_CARS = [
    [0.80, 0.10],
    [0.72, 0.12, 0.82, 0.08],
    [0.75, 0.13, 0.72, 0.10, 0.70, 0.05],
    [0.65, 0.22, 0.68, 0.18, 0.63, 0.23, 0.63, 0.25],
]

MONOGRAPH_ACCURACY = 1e-5


def relation_from_triangle(lower_triangle):
    """A relation from its lower triangle of (membership, non-membership) pairs; the diagonal is (1, 0)."""
    size = len(lower_triangle) + 1
    membership = np.zeros((size, size))
    nonmembership = np.zeros((size, size))
    for row in range(1, size):
        for column in range(row):
            membership[row, column] = membership[column, row] = lower_triangle[row - 1][2 * column]
            nonmembership[row, column] = nonmembership[column, row] = lower_triangle[row - 1][2 * column + 1]
    return vfc.IntuitionisticTolerance(membership, nonmembership)


def one_based(indices):
    return [index + 1 for index in indices]


def label_of_object(object_number, membership, nonmembership):
    """An intuitionistic label of the object with the given one-based number."""
    return vfc.Label(object_number - 1, membership, nonmembership)


def misclassified(assignment, truth):
    """Misclassified objects under the best one-to-one matching of clusters and classes."""
    assignment = np.asarray(assignment)
    truth = np.asarray(truth)
    symbol_count = max(int(assignment.max()), int(truth.max())) + 1
    return min(
        int(np.count_nonzero(np.array(matching)[assignment] != truth))
        for matching in itertools.permutations(range(symbol_count))
    )


@pytest.fixture
def book_labels_run(book_tolerance):
    """``run(*labels)``: D-AFC-PS(3) on the tolerance of the book."""

    def run(*labels):
        return vfc.dafc_ps(book_tolerance, 3, labels)

    return run


@pytest.fixture
def monograph_tolerance():
    """The tolerance of data under the settings of the monograph: max normalisation, squared distance."""

    def build(data):
        return vfc.build_tolerance(data, distance="squared-euclidean", normalization="max", accuracy=MONOGRAPH_ACCURACY)

    return build


@pytest.fixture
def hung():
    return relation_from_triangle(TRIANGLE_HUNG)


@pytest.fixture
def rounded_five_cars():
    return relation_from_triangle(TRIANGLE_ROUNDED_FIVE_CARS)


@pytest.fixture
def hung_labels():
    return [
        label_of_object(2, 0.7, 0.2),
        label_of_object(3, 0.5, 0.3),
        label_of_object(5, 0.6, 0.3),
        label_of_object(8, 0.5, 0.4),
    ]


# ---------------------------------------- D-AFC-PS(c) ----------------------------------------


def test_dafc_ps_book_tolerance_label_selects_the_second_allotment_of_b3(book_labels_run):
    # B(3) = {P(0.8), P(0.5)}; x2 with membership 1 is the typical point of P(0.8) only
    found = book_labels_run(vfc.Label(1, 1.0))

    assert len(found) == 1
    best = found[0]
    assert best.alpha == pytest.approx(0.8, abs=0.5e-10)
    assert one_based(best.centers) == [2, 3, 4]
    assert best.score == pytest.approx(0.5, abs=0.5e-10)  # F1(P(0.8), 0.8)


def test_dafc_ps_book_tolerance_labels_keep_only_the_best_allotment(book_labels_run):
    # x1 lies in the cluster of P(0.5) with degree 1, x5 with T(x4, x5) = 0.5; in P(0.8) the degree
    # of x1 is T(x2, x1) = 0.8 < 1, so P(0.8) leaves B(3)
    found = book_labels_run(vfc.Label(0, 1.0), vfc.Label(4, 0.5))

    assert len(found) == 1
    best = found[0]
    assert best.alpha == pytest.approx(0.5, abs=0.5e-10)
    assert one_based(best.centers) == [1, 3, 4]
    assert best.score == pytest.approx(1.15, abs=0.5e-10)


def test_dafc_ps_book_tolerance_objects_of_one_class_share_a_cluster(book_labels_run):
    # x1 and x5 lie together only in the cluster {x1, x2, x5} of P(0.8)
    together = book_labels_run(vfc.Label(0, 0.1, class_index=7), vfc.Label(4, 0.1, class_index=7))
    assert len(together) == 1
    assert together[0].alpha == pytest.approx(0.8, abs=0.5e-10)


def test_dafc_ps_book_tolerance_objects_of_different_classes_get_separated(book_labels_run):
    # x1 and x2 lie together in every allotment of B(3): as different classes they are inconsistent
    # at w = 0, so w is increased until an allotment separates them
    labels = [vfc.Label(0, 0.1), vfc.Label(1, 0.1)]

    apart = book_labels_run(*labels)

    assert len(apart) > 0
    for allotment in apart:
        assert allotment.intersection_count > 0
        assert vfc.assign_classes(allotment, labels) is not None


def test_dafc_ps_yang_wu_reproduces_the_monograph_threshold(datasets, monograph_tolerance):
    # c = 2, x1 and x9 labelled with y = 1: an allotment among two partially separated clusters at 0.92663
    data = vfc.io.load_data(datasets / "yang_wu.csv").values
    labels = [vfc.Label(0, 1.0), vfc.Label(8, 1.0)]

    found = vfc.dafc_ps(monograph_tolerance(data), 2, labels)

    best = found[0]
    assert best.alpha == pytest.approx(0.92663, abs=0.5e-5)
    assert best.intersection_count > 0  # partially, not fully, separated
    assert one_based(best.centers) == [1, 9]  # y = 1: the labelled objects are typical points
    assert vfc.assign_classes(best, labels) == (0, 1)


def test_dafc_ps_sneath_sokal_equals_the_result_of_dafc(sneath_sokal_data, monograph_tolerance):
    # x8 (y = 0.85351) and x13 (y = 0.85916): the result is equal to the result of D-AFC(c): classes of
    # 8 and 9 objects at alpha = 0.81944, the fifth object in both
    tolerance = monograph_tolerance(sneath_sokal_data)

    supervised = vfc.dafc_ps(tolerance, 2, [vfc.Label(7, 0.85351), vfc.Label(12, 0.85916)])
    unsupervised = vfc.dafc(tolerance, 2)

    best = supervised[0]
    assert best.alpha == pytest.approx(0.81944, abs=0.5e-5)
    assert sorted(len(members) for members in best.clusters) == [8, 9]
    assert all(4 in members for members in best.clusters)
    assert best.centers == unsupervised[0].centers
    assert best.alpha == unsupervised[0].alpha


@pytest.mark.parametrize("membership", [0.0, 1.5, float("nan")])
def test_dafc_ps_membership_outside_the_unit_interval_is_rejected(book_tolerance, membership):
    with pytest.raises(ValueError):
        vfc.dafc_ps(book_tolerance, 3, [vfc.Label(0, membership)])


@pytest.mark.parametrize(
    "labels",
    [
        [vfc.Label(5, 1.0)],  # outside the five objects
        [vfc.Label(1, 1.0), vfc.Label(1, 0.5)],  # one object labelled twice
        [vfc.Label(0, 1.0), vfc.Label(2, 1.0), vfc.Label(3, 1.0)],  # three classes, c = 2
        [],  # no labelled object
    ],
    ids=["outside", "twice", "too-many-classes", "none"],
)
def test_dafc_ps_invalid_label_sets_are_rejected(book_tolerance, labels):
    with pytest.raises(ValueError):
        vfc.dafc_ps(book_tolerance, 2, labels)


def test_dafc_ps_random_tolerances_give_consistent_results_and_keep_the_unsupervised_optimum_when_consistent():
    generator = np.random.default_rng(20261110)
    for _ in range(40):
        tolerance = np.eye(9)
        for row in range(9):
            for column in range(row + 1, 9):
                tolerance[row, column] = tolerance[column, row] = round(float(generator.random()), 1)
        labels = [
            vfc.Label(int(generator.integers(0, 4)), 0.5),
            vfc.Label(int(generator.integers(4, 9)), 0.5),
        ]

        supervised = vfc.dafc_ps(tolerance, 3, labels)
        unsupervised = vfc.dafc(tolerance, 3)

        for allotment in supervised:
            assert vfc.assign_classes(allotment, labels) is not None
        if len(unsupervised) > 0 and vfc.assign_classes(unsupervised[0], labels) is not None:
            assert supervised[0].alpha == unsupervised[0].alpha
            assert supervised[0].centers == unsupervised[0].centers


# ---------------------------------------- D-AIFC-PS(c) ----------------------------------------


@pytest.mark.parametrize("rule", ["step10", "full-scan"])
def test_daifc_ps_five_cars_x1_x5_beta_outer_reproduces_the_published_pair(rounded_five_cars, rule):
    # reported: two fully separated clusters at (0.70, 0.25); {x1, ..., x4} (typical point x1), {x5}
    labels = [label_of_object(1, 1.0, 0.0), label_of_object(5, 1.0, 0.0)]

    outer = vfc.daifc_ps(rounded_five_cars, 2, labels, scan_order="beta-outer", rule=rule)
    inner = vfc.daifc_ps(rounded_five_cars, 2, labels, scan_order="beta-inner", rule=rule)

    assert len(outer) == 1
    best = outer[0]
    assert (best.alpha, best.beta) == (0.70, 0.25)
    assert best.intersection_bound == 0
    assert one_based(best.centers) == [1, 5]
    assert best.clusters == ((0, 1, 2, 3), (4,))
    assert best.score == pytest.approx(0.83, abs=0.5e-12)

    # the printed order stops earlier, with the same classes
    assert len(inner) == 1
    printed = inner[0]
    assert (printed.alpha, printed.beta) == (0.63, 0.13)
    assert one_based(printed.centers) == [1, 5]
    assert printed.clusters == ((0, 1, 2, 3), (4,))
    assert printed.score == pytest.approx(0.73, abs=0.5e-12)


@pytest.mark.parametrize("rule", ["step10", "full-scan"])
def test_daifc_ps_five_cars_x4_x5_beta_outer_reproduces_the_published_pair(rounded_five_cars, rule):
    # reported: (0.70, 0.25); {x1, ..., x4} (typical point x4), {x5}
    labels = [label_of_object(4, 1.0, 0.0), label_of_object(5, 0.9, 0.1)]

    outer = vfc.daifc_ps(rounded_five_cars, 2, labels, scan_order="beta-outer", rule=rule)
    inner = vfc.daifc_ps(rounded_five_cars, 2, labels, scan_order="beta-inner", rule=rule)

    assert len(outer) == 1
    best = outer[0]
    assert (best.alpha, best.beta) == (0.70, 0.25)
    assert one_based(best.centers) == [4, 5]
    assert best.clusters == ((0, 1, 2, 3), (4,))
    assert best.score == pytest.approx(0.8225, abs=0.5e-12)

    assert len(inner) == 1
    printed = inner[0]
    assert (printed.alpha, printed.beta) == (0.63, 0.13)
    assert printed.clusters == ((0, 1, 2, 3), (4,))


@pytest.mark.parametrize("scan_order", ["beta-inner", "beta-outer"])
@pytest.mark.parametrize("rule", ["step10", "full-scan"])
def test_daifc_ps_five_cars_x3_x4_has_no_allotment(rounded_five_cars, scan_order, rule):
    # reported: no allotment exists; reproduced under both orders and under both rules for w
    labels = [label_of_object(3, 0.8, 0.1), label_of_object(4, 0.7, 0.2)]

    assert len(vfc.daifc_ps(rounded_five_cars, 2, labels, scan_order=scan_order, rule=rule)) == 0


def test_daifc_ps_five_cars_dpaifc_comparison(rounded_five_cars):
    # D-PAIFC in the same manuscript: (0.63, 0.13), typical points x2, x5; F = 0.765, the maximum of four allotments
    found = vfc.dpaifc(rounded_five_cars)

    assert len(found) == 4
    assert (found[0].alpha, found[0].beta) == (0.63, 0.13)
    assert one_based(found[0].centers) == [2, 5]
    assert found[0].score == pytest.approx(0.765, abs=0.5e-12)


@pytest.mark.parametrize("scan_order", ["beta-inner", "beta-outer"])
def test_daifc_ps_hung_printed_step10_finds_no_solution(hung, hung_labels, scan_order):
    # not reproduced: with w increased at the current pair as in Step 10, no solution is found
    assert len(vfc.daifc_ps(hung, 4, hung_labels, scan_order=scan_order, rule="step10")) == 0


@pytest.mark.parametrize(
    ("scan_order", "alpha", "beta"),
    [("beta-inner", 0.1, 0.3), ("beta-outer", 0.6, 0.4)],
)
def test_daifc_ps_hung_full_scan_finds_an_allotment_with_w1_first(hung, hung_labels, scan_order, alpha, beta):
    # with w increased only after a full threshold scan, an admissible allotment with w = 1 is
    # found first: at (0.1, 0.3) with beta inner, at (0.6, 0.4) with beta outer
    found = vfc.daifc_ps(hung, 4, hung_labels, scan_order=scan_order, rule="full-scan")

    assert len(found) > 0
    assert (found[0].alpha, found[0].beta) == (alpha, beta)
    for allotment in found:
        assert allotment.intersection_bound == 1
        assert vfc.assign_classes(allotment, hung_labels) is not None


def test_daifc_ps_hung_reported_clusters_form_a_consistent_allotment_with_w2(hung, hung_labels):
    # the reported clusters at (0.1, 0.4): {x2, x6, x9} (x6), {x3, x5, x10} (x10), {x1, x4, x5, x8} (x1),
    # {x1, x2, x7, x8} (x8); they cover X, are consistent with the labels, and |C1 and C8| = 2
    alpha, beta = 0.1, 0.4
    typical_points = (5, 9, 0, 7)
    member_sets = tuple(
        tuple(
            column
            for column in range(hung.size)
            if hung.membership[row, column] >= alpha and hung.nonmembership[row, column] <= beta
        )
        for row in typical_points
    )

    assert member_sets == ((1, 5, 8), (2, 4, 9), (0, 3, 4, 7), (0, 1, 6, 7))
    assert len({member for members in member_sets for member in members}) == 10
    assert len(set(member_sets[2]) & set(member_sets[3])) == 2

    membership = np.zeros((hung.size, 4))
    nonmembership = np.zeros((hung.size, 4))
    for cluster, members in enumerate(member_sets):
        for member in members:
            membership[member, cluster] = hung.membership[typical_points[cluster], member]
            nonmembership[member, cluster] = hung.nonmembership[typical_points[cluster], member]
    reported = vfc.Allotment(
        alpha,
        typical_points,
        member_sets,
        membership,
        0.0,
        "F_IFS",
        beta=beta,
        nonmembership=nonmembership,
        intersection_bound=2,
    )
    assert vfc.assign_classes(reported, hung_labels) is not None


def test_daifc_ps_hung_daifc_comparison(hung):
    # D-AIFC(c) for comparison in the same manuscript: c = 4 at (0.1, 0.3)
    found = vfc.daifc(hung, 4)

    assert (found[0].alpha, found[0].beta) == (0.1, 0.3)


@pytest.mark.parametrize(
    ("membership", "nonmembership"),
    [
        (0.7, 0.4),  # membership + non-membership above 1
        (0.0, 0.2),  # the membership must be positive
        (0.5, 1.0),  # the non-membership must be below 1
    ],
)
def test_daifc_ps_incorrect_conditions_of_classification_are_rejected(rounded_five_cars, membership, nonmembership):
    labels = [label_of_object(1, membership, nonmembership), label_of_object(5, 1.0, 0.0)]

    with pytest.raises(ValueError, match="conditions of classification are incorrect"):
        vfc.daifc_ps(rounded_five_cars, 2, labels)


def test_daifc_ps_order_free_is_rejected(rounded_five_cars):
    labels = [label_of_object(1, 1.0, 0.0), label_of_object(5, 1.0, 0.0)]

    with pytest.raises(ValueError, match="beta-inner or beta-outer"):
        vfc.daifc_ps(rounded_five_cars, 2, labels, scan_order="order-free")


def test_daifc_ps_cluster_count_out_of_range_is_rejected(rounded_five_cars):
    with pytest.raises(ValueError):
        vfc.daifc_ps(rounded_five_cars, 5, [label_of_object(1, 1.0, 0.0)])


# --------------------------- partially supervised classification (two steps) ---------------------------


@pytest.mark.parametrize("weighting", ["plain", "balanced"])
def test_supervised_fuzzy_c_means_properties_on_sneath_sokal(sneath_sokal_data, weighting):
    data = vfc.normalize(sneath_sokal_data, "max")
    labels = [vfc.Label(1, 1.0, class_index=0), vfc.Label(12, 1.0, class_index=1)]

    partition = vfc.supervised_fuzzy_c_means(data, 2, labels, weighting=weighting)

    assert partition.converged
    assert partition.membership.sum(axis=1) == pytest.approx(np.ones(len(data)), abs=0.5e-12)
    assert np.all(partition.membership >= 0.0)
    assert np.all(partition.membership <= 1.0)
    assert partition.assignment[1] == 0
    assert partition.assignment[12] == 1
    # the two groups of the data lie on the two sides of the line x = 4
    for object_index in range(len(data)):
        if object_index != 4:
            expected_cluster = 0 if sneath_sokal_data[object_index, 0] < 4 else 1
            assert partition.assignment[object_index] == expected_cluster


@pytest.mark.parametrize(
    "labels",
    [
        [vfc.Label(1, 1.0, class_index=0)],  # the second cluster has no labelled object
        [vfc.Label(1, 1.0, class_index=0), vfc.Label(2, 1.0, class_index=2)],  # class beyond the clusters
    ],
    ids=["uncovered-cluster", "class-out-of-range"],
)
def test_supervised_fuzzy_c_means_labelled_classes_must_cover_the_clusters(sneath_sokal_data, labels):
    with pytest.raises(ValueError):
        vfc.supervised_fuzzy_c_means(sneath_sokal_data, 2, labels)


def test_classification_by_typical_points_on_iris_is_stable_with_respect_to_the_distance(datasets):
    # Normalisation by the maximum, accuracy 1e-5, D-AFC(3) with three distances, its typical points as
    # labelled objects, then the partially supervised fuzzy c-means. The first step reproduces the
    # thresholds of the monograph; two of the three typical points are common to all three experiments.
    # The assignment is the same in all three experiments and bounded by the errors of the first step.
    iris = vfc.io.load_data(datasets / "iris_labeled.csv")
    experiments = [
        ("hamming", 0.81916, 15),
        ("euclidean", 0.81044, 6),
        ("squared-euclidean", 0.96418, 6),
    ]

    assignments = []
    typical_point_sets = []
    for distance, alpha, first_step_errors in experiments:
        result = vfc.classify_by_typical_points(
            iris.values, 3, distance=distance, normalization="max", accuracy=MONOGRAPH_ACCURACY
        )

        assert result is not None
        assert result.allotment.alpha == pytest.approx(alpha, abs=0.5e-5)
        assert result.partition.converged
        assert result.allotment.centers == tuple(label.object_index for label in result.labels)
        assert misclassified(result.partition.assignment, iris.labels) <= first_step_errors
        assignments.append(result.partition.assignment)
        typical_point_sets.append(set(result.allotment.centers))

    assert len(typical_point_sets[0] & typical_point_sets[1] & typical_point_sets[2]) == 2
    assert np.array_equal(assignments[0], assignments[1])
    assert np.array_equal(assignments[0], assignments[2])

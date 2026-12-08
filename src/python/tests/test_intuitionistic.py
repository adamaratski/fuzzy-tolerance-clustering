"""D-PAIFC, D-AIFC(c) and D-PAIFC-TC on the published intuitionistic examples.

The relations are Hung's ten-object tolerance, a seven-object relation and the car data of
Viattchenin and Shyrai. Expected values of the criteria are exact fractions recomputed from the
printed data.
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

TRIANGLE_SEVEN_OBJECTS = [
    [0.75, 0.20],
    [0.25, 0.70, 0.50, 0.50],
    [0.00, 0.90, 0.25, 0.70, 0.75, 0.20],
    [0.25, 0.70, 0.50, 0.50, 0.50, 0.50, 0.75, 0.20],
    [0.25, 0.70, 0.00, 0.90, 0.50, 0.50, 0.75, 0.20, 0.50, 0.50],
    [0.50, 0.50, 0.75, 0.20, 0.75, 0.20, 0.50, 0.50, 0.75, 0.20, 0.25, 0.70],
]

# The published table of the five-car tolerance, two decimals.
TRIANGLE_ROUNDED_FIVE_CARS = [
    [0.80, 0.10],
    [0.72, 0.12, 0.82, 0.08],
    [0.75, 0.13, 0.72, 0.10, 0.70, 0.05],
    [0.65, 0.22, 0.68, 0.18, 0.63, 0.23, 0.63, 0.25],
]

# Rows of (membership, non-membership) pairs, one pair per attribute.
ROWS_FIVE_CARS = [
    [0.3, 0.5, 0.6, 0.1, 0.4, 0.3, 0.8, 0.1, 0.1, 0.6, 0.5, 0.4],
    [0.6, 0.3, 0.5, 0.2, 0.6, 0.1, 0.7, 0.1, 0.3, 0.6, 0.4, 0.3],
    [0.4, 0.4, 0.8, 0.1, 0.5, 0.1, 0.6, 0.2, 0.4, 0.5, 0.3, 0.2],
    [0.2, 0.4, 0.4, 0.1, 0.9, 0.0, 0.8, 0.1, 0.2, 0.5, 0.7, 0.1],
    [0.5, 0.2, 0.3, 0.6, 0.6, 0.3, 0.7, 0.1, 0.6, 0.2, 0.5, 0.3],
]

ROWS_TEN_CARS = [
    [0.8, 0.1, 0.4, 0.1, 0.6, 0.1, 0.7, 0.3, 0.6, 0.2, 0.5, 0.0],
    [0.0, 0.3, 0.1, 0.3, 0.0, 0.6, 0.0, 0.5, 0.5, 0.3, 0.4, 0.2],
    [0.2, 0.0, 0.9, 0.1, 0.0, 0.7, 0.0, 0.1, 0.3, 0.2, 0.8, 0.2],
    [0.0, 0.5, 0.3, 0.0, 0.7, 0.1, 0.6, 0.1, 0.0, 0.7, 0.7, 0.2],
    [0.4, 0.6, 0.2, 0.4, 0.9, 0.1, 0.6, 0.1, 0.7, 0.2, 0.7, 0.3],
    [0.0, 0.2, 0.0, 0.0, 0.5, 0.4, 0.5, 0.4, 0.3, 0.6, 0.0, 0.0],
    [0.8, 0.1, 0.2, 0.1, 0.1, 0.0, 0.7, 0.0, 0.6, 0.4, 0.0, 0.6],
    [0.1, 0.7, 0.0, 0.5, 0.8, 0.1, 0.7, 0.1, 0.7, 0.1, 0.0, 0.0],
    [0.0, 0.1, 0.5, 0.1, 0.3, 0.1, 0.7, 0.3, 0.1, 0.3, 0.7, 0.2],
    [0.3, 0.2, 0.7, 0.1, 0.2, 0.2, 0.2, 0.0, 0.1, 0.9, 0.9, 0.1],
]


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


def data_from_rows(rows):
    table = np.array(rows, dtype=float)
    return vfc.IntuitionisticData(table[:, 0::2], table[:, 1::2])


def one_based(indices):
    return [index + 1 for index in indices]


def sorted_cluster_texts(allotment):
    return sorted(",".join(str(member) for member in members) for members in allotment.clusters)


def frontier(ranking):
    """The frontier pairs of an order-free search as (alpha, beta, cluster count), rounded, by alpha."""
    pairs = sorted((pair for pair in ranking.stats.admissible_pairs if pair.on_frontier), key=lambda pair: pair.alpha)
    return [(round(pair.alpha, 4), round(pair.beta, 4), pair.cluster_count) for pair in pairs]


@pytest.fixture
def three_objects():
    return relation_from_triangle([[0.80, 0.20], [0.70, 0.25, 0.20, 0.75]])


@pytest.fixture
def hung():
    return relation_from_triangle(TRIANGLE_HUNG)


@pytest.fixture
def seven_objects():
    return relation_from_triangle(TRIANGLE_SEVEN_OBJECTS)


@pytest.fixture
def rounded_five_cars():
    return relation_from_triangle(TRIANGLE_ROUNDED_FIVE_CARS)


@pytest.fixture
def five_cars():
    return data_from_rows(ROWS_FIVE_CARS)


@pytest.fixture
def ten_cars():
    return data_from_rows(ROWS_TEN_CARS)


def test_threshold_sequences_of_the_three_object_example(three_objects):
    assert three_objects.alpha_sequence() == pytest.approx([0.20, 0.70, 0.80, 1.00], abs=1e-12)
    assert three_objects.beta_sequence() == pytest.approx([0.75, 0.25, 0.20, 0.00], abs=1e-12)


@pytest.mark.parametrize("scan_order", ["beta-inner", "beta-outer"])
def test_dpaifc_three_objects_gives_two_tied_allotments(three_objects, scan_order):
    found = vfc.dpaifc(three_objects, scan_order=scan_order)

    assert len(found) == 2
    for allotment in found:
        assert allotment.alpha == 0.20
        assert allotment.beta == 0.20
        assert allotment.cluster_count == 2
        assert allotment.score == pytest.approx(9.0 / 5.0, abs=0.5e-12)
    assert found[0].score == found[1].score  # a tie is visible as equal values


def test_dpaifc_hung_beta_outer_reproduces_the_published_allotments(hung):
    found = vfc.dpaifc(hung, scan_order="beta-outer")

    assert len(found) == 2
    assert (found[0].alpha, found[0].beta) == (0.8, 0.2)
    assert one_based(found[0].centers) == [1, 3, 5, 6, 7]
    assert found[0].score == pytest.approx(47.0 / 30.0, abs=0.5e-12)
    assert one_based(found[1].centers) == [2, 3, 4, 5, 7]
    assert found[1].score == pytest.approx(89.0 / 60.0, abs=0.5e-12)

    # cluster of x1: x1 (1, 0), x4 (0.8, 0.1), x8 (0.9, 0.1)
    assert found[0].clusters[0] == (0, 3, 7)
    assert found[0].membership[3, 0] == 0.8
    assert found[0].nonmembership[3, 0] == 0.1
    assert found[0].membership[7, 0] == 0.9


def test_dpaifc_hung_beta_inner_gives_the_first_pair_of_the_printed_order(hung):
    found = vfc.dpaifc(hung, scan_order="beta-inner")

    assert len(found) == 2
    for allotment in found:
        assert (allotment.alpha, allotment.beta) == (0.1, 0.1)
        assert allotment.cluster_count == 5
        assert allotment.score == pytest.approx(137.0 / 30.0, abs=0.5e-12)


@pytest.mark.parametrize("scan_order", ["beta-inner", "beta-outer"])
def test_dpaifc_seven_objects(seven_objects, scan_order):
    found = vfc.dpaifc(seven_objects, scan_order=scan_order)

    assert len(found) == 1
    best = found[0]
    assert (best.alpha, best.beta) == (0.25, 0.5)
    assert one_based(best.centers) == [1, 6]
    assert best.clusters == ((0, 1, 6), (2, 3, 4, 5))
    assert best.score == pytest.approx(337.0 / 240.0, abs=0.5e-12)


@pytest.mark.parametrize(
    ("cluster_count", "alpha", "beta", "typical_points", "criterion_value", "allotment_count"),
    [
        (2, 0.1, 0.5, [3, 8], 41.0 / 25.0, 1),
        (3, 0.4, 0.6, [6, 8, 10], 34.0 / 15.0, 1),
        (4, 0.1, 0.3, [4, 6, 8, 10], 147.0 / 40.0, 7),
    ],
)
def test_daifc_hung_reproduces_the_published_results(
    hung, cluster_count, alpha, beta, typical_points, criterion_value, allotment_count
):
    found = vfc.daifc(hung, cluster_count)

    assert len(found) == allotment_count
    assert (found[0].alpha, found[0].beta) == (alpha, beta)
    assert one_based(found[0].centers) == typical_points
    assert found[0].score == pytest.approx(criterion_value, abs=0.5e-12)
    assert found[0].intersection_bound == 1  # no fully separated allotment exists


@pytest.mark.parametrize("cluster_count", [10, 1])
def test_daifc_cluster_count_out_of_range_is_rejected(hung, cluster_count):
    with pytest.raises(ValueError):
        vfc.daifc(hung, cluster_count)


def test_hamming_measure_five_cars_gives_the_published_tolerance(five_cars):
    tolerance = vfc.intuitionistic_tolerance(five_cars, "hamming")

    assert tolerance.membership[1, 0] == pytest.approx(4.0 / 5.0, abs=0.5e-12)
    assert tolerance.nonmembership[1, 0] == pytest.approx(1.0 / 10.0, abs=0.5e-12)
    assert tolerance.membership[2, 0] == pytest.approx(43.0 / 60.0, abs=0.5e-12)
    assert tolerance.nonmembership[2, 0] == pytest.approx(7.0 / 60.0, abs=0.5e-12)
    assert tolerance.membership[4, 3] == pytest.approx(19.0 / 30.0, abs=0.5e-12)
    assert tolerance.nonmembership[4, 3] == pytest.approx(1.0 / 4.0, abs=0.5e-12)


def test_euclidean_measure_five_cars_first_pair(five_cars):
    tolerance = vfc.intuitionistic_tolerance(five_cars, "euclidean")

    assert tolerance.membership[1, 0] == pytest.approx(0.912732, abs=0.5e-6)
    assert tolerance.nonmembership[1, 0] == pytest.approx(0.05, abs=0.5e-12)


def test_transitive_closure_five_cars(five_cars):
    closure = vfc.intuitionistic_closure(vfc.intuitionistic_tolerance(five_cars, "hamming"))

    assert closure.membership[2, 0] == pytest.approx(4.0 / 5.0, abs=0.5e-12)  # raised from 43/60
    assert closure.nonmembership[2, 0] == pytest.approx(1.0 / 10.0, abs=0.5e-12)  # lowered from 7/60
    assert closure.membership[3, 2] == pytest.approx(3.0 / 4.0, abs=0.5e-12)
    assert closure.nonmembership[3, 2] == pytest.approx(1.0 / 20.0, abs=0.5e-12)
    for other in range(4):
        assert closure.membership[4, other] == pytest.approx(41.0 / 60.0, abs=0.5e-12)
        assert closure.nonmembership[4, other] == pytest.approx(11.0 / 60.0, abs=0.5e-12)
    assert len(closure.alpha_sequence()) == 5
    assert len(closure.beta_sequence()) == 5


def test_dpaifc_tc_five_cars_reproduces_the_published_partition(five_cars):
    found = vfc.dpaifc_tc(five_cars)

    assert len(found) == 4
    best = found[0]
    assert best.alpha == pytest.approx(41.0 / 60.0, abs=0.5e-12)
    assert best.beta == pytest.approx(1.0 / 10.0, abs=0.5e-12)
    assert one_based(best.centers) == [3, 5]
    assert best.clusters == ((0, 1, 2, 3), (4,))
    assert best.score == pytest.approx(37.0 / 60.0, abs=0.5e-12)
    assert best.membership[0, 0] == pytest.approx(4.0 / 5.0, abs=0.5e-12)  # x1 in the cluster of x3
    assert best.nonmembership[0, 0] == pytest.approx(1.0 / 10.0, abs=0.5e-12)


def test_dpaifc_tc_ten_cars_prototypes_resolve_the_tie(ten_cars):
    found = vfc.dpaifc_tc(ten_cars, max_results=100)

    assert len(found) == 20
    best = found[0]
    assert best.alpha == pytest.approx(29.0 / 60.0, abs=0.5e-12)
    assert best.beta == pytest.approx(1.0 / 6.0, abs=0.5e-12)
    assert best.cluster_count == 4
    assert best.score == pytest.approx(1.73, abs=0.5e-12)
    assert sum(allotment.score == best.score for allotment in found) == 8  # eight allotments share the largest value
    assert sorted_cluster_texts(best) == ["0,2,5,6,8", "1", "3,9", "4,7"]
    assert 0 in best.centers  # x1 is nearest to the prototype of the large class


def test_dpaifc_rounded_five_car_table(rounded_five_cars):
    principal = vfc.dpaifc(rounded_five_cars)
    three = vfc.daifc(rounded_five_cars, 3)

    assert (principal[0].alpha, principal[0].beta) == (0.63, 0.13)
    assert one_based(principal[0].centers) == [2, 5]
    assert principal[0].score == pytest.approx(0.765, abs=0.5e-12)

    assert (three[0].alpha, three[0].beta) == (0.63, 0.08)
    assert three[0].intersection_bound == 0
    assert one_based(three[0].centers) == [1, 3, 5]
    assert three[0].score == pytest.approx(1.146667, abs=0.5e-6)


def test_relation_with_membership_plus_nonmembership_above_one_is_rejected():
    with pytest.raises(ValueError):
        relation_from_triangle([[0.8, 0.3]])


# ---- the order-free definition: all admissible pairs, least number of clusters, quality Q ----


def test_order_free_hung_gives_the_same_classes_as_both_scans_with_own_thresholds(hung):
    found = vfc.dpaifc(hung, scan_order="order-free")

    assert len(found) == 3
    assert found[0].cluster_count == 5
    assert (found[0].alpha, found[0].beta) == (0.8, 0.1)
    assert found[0].score == pytest.approx(137.0 / 30.0, abs=0.5e-12)
    assert found[0].criterion == "Q_IFS"
    assert sorted_cluster_texts(found[0]) == ["0,3,7", "1,5", "2", "4,8,9", "6"]
    # the two scan orders stop at the two ends of the frontier
    assert frontier(found) == [(0.1, 0.1, 5), (0.8, 0.2, 5)]
    # the class of two objects has two equally good typical points
    assert found[0].has_same_clusters(found[1])
    assert not found.is_unique


def test_order_free_seven_objects_gives_the_same_classes_with_better_typical_points(seven_objects):
    found = vfc.dpaifc(seven_objects, scan_order="order-free")

    assert frontier(found) == [(0.25, 0.5, 2)]
    assert found[0].clusters == ((0, 1, 6), (2, 3, 4, 5))
    assert one_based(found[0].centers) == [2, 4]  # the scans return x1, x6 at (0.25, 0.5)
    assert (found[0].alpha, found[0].beta) == (0.75, 0.2)
    assert found[0].score == pytest.approx(1.3625, abs=0.5e-12)


def test_order_free_five_cars_gives_the_published_typical_points(five_cars):
    relation = vfc.intuitionistic_tolerance(five_cars, "hamming")

    found = vfc.dpaifc(relation, scan_order="order-free")

    assert one_based(found[0].centers) == [2, 5]
    assert found[0].score == pytest.approx(1.7625, abs=0.5e-10)
    assert found[0].alpha == pytest.approx(0.716667, abs=0.5e-6)
    assert found[0].beta == pytest.approx(0.1, abs=0.5e-12)
    assert frontier(found) == [(0.6333, 0.1333, 2), (0.7, 0.25, 2)]


def test_order_free_ten_cars_needs_fewer_clusters_than_the_printed_scan(ten_cars):
    relation = vfc.intuitionistic_tolerance(ten_cars, "hamming")

    printed = vfc.dpaifc(relation)
    found = vfc.dpaifc(relation, scan_order="order-free")

    assert printed[0].cluster_count == 6  # the first pair of the printed order
    assert found[0].cluster_count == 4  # the least number of clusters
    assert one_based(found[0].centers) == [1, 3, 6, 10]
    assert found[0].score == pytest.approx(3.194444, abs=0.5e-6)
    assert [count for _, _, count in frontier(found)] == [6, 5, 4, 4]
    # the result lists the least number first, then the larger numbers of the frontier
    distinct_counts = [count for count, _ in itertools.groupby(allotment.cluster_count for allotment in found)]
    assert distinct_counts == [4, 5, 6]


def test_order_free_ten_cars_closure_has_two_clusters_and_the_published_four_on_the_frontier(ten_cars):
    found = vfc.dpaifc_tc(ten_cars, scan_order="order-free")

    assert found[0].cluster_count == 2
    assert sorted(len(members) for members in found[0].clusters) == [1, 9]
    assert frontier(found) == [(0.4833, 0.1667, 4), (0.5167, 0.1833, 2)]

    four = next(allotment for allotment in found if allotment.cluster_count == 4)
    assert sorted_cluster_texts(four) == ["0,2,5,6,8", "1", "3,9", "4,7"]


def test_order_free_is_not_defined_for_a_given_number_of_clusters(hung):
    with pytest.raises(ValueError):
        vfc.daifc(hung, 3, scan_order="order-free")


def random_relation(generator, size):
    """A relation with degrees in tenths, whose sum of membership and non-membership is at most one."""
    lower_triangle = []
    for row in range(1, size):
        pairs = []
        for _ in range(row):
            membership_tenths = int(generator.integers(0, 11))
            nonmembership_tenths = int(generator.integers(0, 11 - membership_tenths))
            pairs.extend([membership_tenths / 10.0, nonmembership_tenths / 10.0])
        lower_triangle.append(pairs)
    return relation_from_triangle(lower_triangle)


def test_order_free_random_relations_have_monotone_counts_and_scans_stop_on_the_frontier():
    """The statements behind the order-free definition, on random relations.

    The number of clusters does not grow when the pair becomes looser; the printed scan stops at the
    frontier pair with the least alpha and the opposite scan at the one with the largest beta; the
    least number of clusters is attained on the frontier; an allotment exists at its own thresholds.
    """
    generator = np.random.default_rng(20261110)
    relations_with_allotments = 0
    scans_above_least = 0

    for _ in range(300):
        relation = random_relation(generator, 7)

        found = vfc.dpaifc(relation, scan_order="order-free")
        inner = vfc.dpaifc(relation, scan_order="beta-inner")
        outer = vfc.dpaifc(relation, scan_order="beta-outer")
        pairs = found.stats.admissible_pairs

        if len(found) == 0:
            assert len(inner) == 0
            assert len(outer) == 0
            continue
        relations_with_allotments += 1

        for looser, stricter in itertools.product(pairs, repeat=2):
            if looser.alpha <= stricter.alpha and looser.beta >= stricter.beta:
                assert looser.cluster_count <= stricter.cluster_count

        frontier_pairs = [pair for pair in pairs if pair.on_frontier]
        least_alpha = min(frontier_pairs, key=lambda pair: pair.alpha)
        largest_beta = max(frontier_pairs, key=lambda pair: pair.beta)
        assert (least_alpha.alpha, least_alpha.beta, least_alpha.cluster_count) == (
            inner[0].alpha,
            inner[0].beta,
            inner[0].cluster_count,
        )
        assert (largest_beta.alpha, largest_beta.beta, largest_beta.cluster_count) == (
            outer[0].alpha,
            outer[0].beta,
            outer[0].cluster_count,
        )

        least = min(pair.cluster_count for pair in pairs)
        assert found[0].cluster_count == least
        assert min(pair.cluster_count for pair in frontier_pairs) == least
        if inner[0].cluster_count > least or outer[0].cluster_count > least:
            scans_above_least += 1

        # the allotment exists at its own thresholds, with the same number of clusters
        assert any(
            pair.alpha == found[0].alpha and pair.beta == found[0].beta and pair.cluster_count == found[0].cluster_count
            for pair in pairs
        )

    assert relations_with_allotments >= 30, f"only {relations_with_allotments} relations had allotments"
    assert scans_above_least > 0, "no relation on which a scan returns more than the least number of clusters"


def test_allotments_with_the_same_clusters_are_told_from_those_with_other_clusters():
    def allotment(centers, clusters, score):
        return vfc.Allotment(0.5, centers, clusters, np.zeros((4, len(centers))), score, "F_IFS")

    first = allotment((0, 2), ((0, 1), (2, 3)), 1.0)
    same_clusters = allotment((1, 3), ((2, 3), (0, 1)), 1.0)
    other_clusters = allotment((0, 3), ((0, 1, 2), (3,)), 1.0)
    lower_score = allotment((0, 3), ((0, 1, 2), (3,)), 0.9)

    assert first.has_same_clusters(same_clusters)
    assert not first.has_same_clusters(other_clusters)
    assert vfc.Ranking([first, same_clusters]).is_unique is False
    assert vfc.Ranking([first]).describe_tie() is None
    assert "the clusters are the same" in vfc.Ranking([first, same_clusters]).describe_tie()
    assert vfc.Ranking([first, other_clusters]).is_unique is False
    assert vfc.Ranking([first, lower_score]).is_unique is True


def test_search_node_budget_is_reported(hung):
    found = vfc.daifc(hung, 4, max_nodes=3)

    assert found.stats.budget_exhausted

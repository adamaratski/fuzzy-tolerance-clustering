"""The transitive opening and the D-AFC-TO family.

The opening is a fuzzy equivalence that lies below the tolerance. It is checked by properties on
random tolerances, on the three-object example of Garmendia et al. (2009, p. 179) and on the
Sneath-Sokal construction of the book (table of merges, levels, maximality); the algorithms are
checked on the same data against the published threshold and classes (Viattchenin and Tati 2013).
"""

import numpy as np
import pytest

import vfc

PRECISION_12 = 0.5e-12
SELECTED_THRESHOLD = 743.0 / 1152  # 0.644965, the value reported in the source
METHODS = ["complete-linkage", "single-linkage-order"]

THREE_OBJECTS = np.array([[1.0, 0.9, 0.7], [0.9, 1.0, 0.2], [0.7, 0.2, 1.0]])


def random_tolerance(size, seed, step=None):
    generator = np.random.default_rng(seed)
    tolerance = np.eye(size)
    for row in range(size):
        for column in range(row + 1, size):
            value = generator.random()
            if step is not None:
                value = round(value / step) * step  # a coarse step produces many equal entries
            tolerance[row, column] = tolerance[column, row] = value
    return tolerance


def is_min_transitive(relation, slack=0.0):
    through_middle = np.minimum(relation[:, :, None], relation[None, :, :]).max(axis=1)
    return bool(np.all(relation >= through_middle - slack))


def assert_fuzzy_equivalence_below(opening, tolerance, context):
    assert np.all(np.diagonal(opening) == 1.0), context
    assert np.array_equal(opening, opening.T), context
    assert np.all(opening <= tolerance), f"{context}: above the tolerance"
    assert is_min_transitive(opening), f"{context}: not min-transitive"


def raisable_pairs(opening, tolerance):
    """The pairs (1-based) whose entry can be raised without leaving the equivalences below T.

    The entry is raised by 1e-9, the max-min closure is taken, and the pair passes when the closure
    is still contained in the tolerance.
    """
    raise_by = 1e-9
    size = opening.shape[0]
    found = []
    for row in range(size):
        for column in range(row + 1, size):
            if opening[row, column] + raise_by > tolerance[row, column]:
                continue
            raised = opening.copy()
            raised[row, column] = raised[column, row] = opening[row, column] + raise_by
            if np.all(vfc.max_min_closure(raised) <= tolerance):
                found.append((row + 1, column + 1))
    return found


def sneath_sokal_opening_tolerance():
    """T = 1 - (9 dx^2 + 16 dy^2) / 1152: maxima 8 and 6, squared normalised Euclidean distance."""
    points = np.array(
        [
            [0, 4], [0, 3], [1, 5], [2, 4], [3, 3], [2, 2], [2, 1], [1, 0],
            [5, 5], [6, 5], [7, 6], [5, 3], [7, 3], [6, 2], [6, 1], [8, 1],
        ]
    )  # fmt: skip
    horizontal = points[:, 0][:, None] - points[:, 0][None, :]
    vertical = points[:, 1][:, None] - points[:, 1][None, :]
    return 1.0 - (9 * horizontal**2 + 16 * vertical**2) / 1152.0


def objects(*one_based):
    return tuple(number - 1 for number in one_based)


def span(first_one_based, last_one_based):
    return tuple(range(first_one_based - 1, last_one_based))


@pytest.fixture
def sneath_sokal_opening():
    return sneath_sokal_opening_tolerance()


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("trial", range(40))
def test_opening_of_a_random_tolerance_is_a_fuzzy_equivalence_below_it(method, trial):
    size = 2 + trial % 13
    tolerance = random_tolerance(size, 100 + trial, 0.1 if trial % 2 == 0 else None)

    opening = vfc.transitive_opening(tolerance, method)

    assert_fuzzy_equivalence_below(opening, tolerance, f"{method}, trial {trial}")


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("trial", range(20))
def test_opening_of_a_fuzzy_equivalence_is_the_relation_itself(method, trial):
    tolerance = random_tolerance(3 + trial, 200 + trial, 0.05 if trial % 2 == 0 else None)
    equivalence = vfc.max_min_closure(tolerance)

    opening = vfc.transitive_opening(equivalence, method)

    assert np.array_equal(opening, equivalence)


def test_opening_has_one_merge_fewer_than_objects():
    opening, merges = vfc.transitive_opening_merges(random_tolerance(12, 7))

    assert opening.shape == (12, 12)
    assert len(merges) == 11
    assert len(merges[-1].first_group) + len(merges[-1].second_group) == 12


def test_three_objects_complete_linkage_returns_the_first_opening():
    # merge x1 and x2 at 0.9, then x3 at min(0.7, 0.2) = 0.2
    opening = vfc.transitive_opening(THREE_OBJECTS, "complete-linkage")

    expected = np.array([[1.0, 0.9, 0.2], [0.9, 1.0, 0.2], [0.2, 0.2, 1.0]])
    assert np.array_equal(opening, expected)


def test_three_objects_both_published_openings_are_maximal():
    first = np.array([[1.0, 0.9, 0.2], [0.9, 1.0, 0.2], [0.2, 0.2, 1.0]])
    second = np.array([[1.0, 0.2, 0.7], [0.2, 1.0, 0.2], [0.7, 0.2, 1.0]])

    assert raisable_pairs(first, THREE_OBJECTS) == []
    assert raisable_pairs(second, THREE_OBJECTS) == []


def test_sneath_sokal_complete_linkage_reproduces_the_table_of_merges(sneath_sokal_opening):
    expected = [
        (objects(9), objects(10), 127.0 / 128),
        (objects(14), objects(15), 71.0 / 72),
        (objects(6), objects(7), 71.0 / 72),
        (objects(1), objects(2), 71.0 / 72),
        (objects(4), objects(5), 1127.0 / 1152),
        (objects(12), objects(13), 31.0 / 32),
        (objects(14, 15), objects(16), 275.0 / 288),
        (objects(9, 10), objects(11), 275.0 / 288),
        (objects(6, 7), objects(8), 1079.0 / 1152),
        (objects(1, 2), objects(3), 1079.0 / 1152),
        (span(1, 3), span(4, 5), 263.0 / 288),
        (span(12, 13), span(14, 16), 1007.0 / 1152),
        (span(1, 5), span(6, 8), 47.0 / 72),
        (span(9, 11), span(12, 16), 743.0 / 1152),
        (span(1, 8), span(9, 16), 7.0 / 32),
    ]

    _, merges = vfc.transitive_opening_merges(sneath_sokal_opening, "complete-linkage")

    assert len(merges) == len(expected)
    for merge, (first_group, second_group, value) in zip(merges, expected, strict=True):
        assert merge.first_group == first_group
        assert merge.second_group == second_group
        assert merge.value == pytest.approx(value, abs=PRECISION_12)


def test_sneath_sokal_complete_linkage_has_eleven_levels(sneath_sokal_opening):
    expected_ascending = [
        7.0 / 32, 743.0 / 1152, 47.0 / 72, 1007.0 / 1152, 263.0 / 288, 1079.0 / 1152,
        275.0 / 288, 31.0 / 32, 1127.0 / 1152, 71.0 / 72, 127.0 / 128,
    ]  # fmt: skip

    opening = vfc.transitive_opening(sneath_sokal_opening, "complete-linkage")
    levels = vfc.alpha_levels(opening)[::-1]

    assert levels == pytest.approx(np.array(expected_ascending), abs=PRECISION_12)


def test_sneath_sokal_complete_linkage_rows_match_the_published_membership_functions(sneath_sokal_opening):
    opening = vfc.transitive_opening(sneath_sokal_opening, "complete-linkage")
    # rows of x2 and x13, six decimals
    row_of_second = [0.986111, 1, 0.936632, 0.913194, 0.913194, 0.652778, 0.652778, 0.652778]
    row_of_second += [0.21875] * 8
    row_of_thirteenth = [0.21875] * 8
    row_of_thirteenth += [0.644965, 0.644965, 0.644965, 0.968750, 1, 0.874132, 0.874132, 0.874132]

    assert opening[1] == pytest.approx(np.array(row_of_second), abs=0.5e-6)
    assert opening[12] == pytest.approx(np.array(row_of_thirteenth), abs=0.5e-6)


def test_sneath_sokal_complete_linkage_is_maximal(sneath_sokal_opening):
    opening = vfc.transitive_opening(sneath_sokal_opening, "complete-linkage")

    assert_fuzzy_equivalence_below(opening, sneath_sokal_opening, "Sneath-Sokal")
    assert raisable_pairs(opening, sneath_sokal_opening) == []


def test_sneath_sokal_single_linkage_order_is_an_equivalence_but_not_maximal(sneath_sokal_opening):
    opening = vfc.transitive_opening(sneath_sokal_opening, "single-linkage-order")

    assert_fuzzy_equivalence_below(opening, sneath_sokal_opening, "single-linkage order")
    # the entries of (x1, x4), (x2, x4), (x3, x4) and (x12, x13) can still be raised
    assert raisable_pairs(opening, sneath_sokal_opening) == [(1, 4), (2, 4), (3, 4), (12, 13)]


def test_sneath_sokal_single_linkage_order_levels(sneath_sokal_opening):
    expected_ascending = [0.21875, 0.375, 0.582465, 0.652778, 0.769965, 0.913194, 0.936632, 0.954861]
    expected_ascending += [0.986111, 0.992188]

    opening = vfc.transitive_opening(sneath_sokal_opening, "single-linkage-order")
    levels = vfc.alpha_levels(opening)[::-1]

    assert levels == pytest.approx(np.array(expected_ascending), abs=0.5e-6)


# ---- D-AFC-TO, D-AFC-TO(alpha) and D-PAFC-TO on the Sneath-Sokal example ----


@pytest.fixture
def sneath_sokal_normalized(sneath_sokal_data):
    return vfc.normalize(sneath_sokal_data, "max")


@pytest.fixture
def opening_best(sneath_sokal_tolerance, sneath_sokal_normalized):
    return vfc.dafc_to(sneath_sokal_tolerance, data=sneath_sokal_normalized)[0]


def test_dafc_to_reproduces_the_published_threshold_and_classes(opening_best):
    assert opening_best.alpha == pytest.approx(SELECTED_THRESHOLD, abs=PRECISION_12)
    assert opening_best.cluster_count == 2
    assert opening_best.clusters[0] == span(1, 8)
    assert opening_best.clusters[1] == span(9, 16)


def test_dafc_to_typical_points_and_criterion(opening_best):
    # x2 as published (tie with x1 at 0.83843, resolved by the prototype rule). The source
    # reports x13 for the second cluster; the book recomputes x14 (contribution 0.82802
    # against 0.81576 for x13, tie with x15 resolved by the prototype rule).
    assert tuple(center + 1 for center in opening_best.centers) == (2, 14)
    assert opening_best.score == pytest.approx(1735.0 / 4608, abs=PRECISION_12)  # F1 = 0.37652

    # membership function of the first cluster: Figure 2 of the source
    first_cluster = [0.98611, 1, 0.93663, 0.91319, 0.91319, 0.65278, 0.65278, 0.65278]
    assert opening_best.membership[:8, 0] == pytest.approx(np.array(first_cluster), abs=0.5e-5)


def test_dafc_to_published_typical_point_x13_has_the_smaller_criterion(sneath_sokal_tolerance, sneath_sokal_normalized):
    ranked = vfc.dafc_to(sneath_sokal_tolerance, data=sneath_sokal_normalized)
    with_thirteenth = next(allotment for allotment in ranked if allotment.centers == (1, 12))

    # book: with x13 the allotment has F1 = 0.36426, with x14 it has 0.37652
    assert with_thirteenth.score == pytest.approx(0.36426, abs=0.5e-5)
    assert with_thirteenth.score < ranked[0].score

    # Figure 2 of the source: the memberships of the second cluster are the row of x13
    row_of_thirteenth = [0.64497, 0.64497, 0.64497, 0.96875, 1, 0.87413, 0.87413, 0.87413]
    assert with_thirteenth.membership[8:, 1] == pytest.approx(np.array(row_of_thirteenth), abs=0.5e-5)


def test_dafc_to_ratio_and_difference_leaps_select_the_same_level(sneath_sokal_tolerance, sneath_sokal_normalized):
    ratio = vfc.dafc_to(sneath_sokal_tolerance, data=sneath_sokal_normalized, leap="ratio")[0]
    difference = vfc.dafc_to(sneath_sokal_tolerance, data=sneath_sokal_normalized, leap="difference")[0]

    assert ratio.alpha == pytest.approx(SELECTED_THRESHOLD, abs=PRECISION_12)
    assert difference.alpha == ratio.alpha
    assert difference.centers == ratio.centers


def test_dpafc_to_returns_the_same_allotment(sneath_sokal_tolerance, sneath_sokal_normalized, opening_best):
    principal = vfc.dpafc_to(sneath_sokal_tolerance, data=sneath_sokal_normalized)[0]

    # the principal threshold equals the first level on these data, so D-PAFC-TO returns the
    # allotment of D-AFC-TO
    assert principal.alpha == pytest.approx(SELECTED_THRESHOLD, abs=PRECISION_12)
    assert principal.has_same_clusters(opening_best)
    assert principal.centers == opening_best.centers
    assert principal.score == opening_best.score


def test_dafc_to_compared_with_the_closure_and_the_taga_minimum(
    sneath_sokal_tolerance, sneath_sokal_normalized, opening_best
):
    taga_minimum = vfc.dafc_taga(sneath_sokal_tolerance, data=sneath_sokal_normalized, operator="min")[0]
    closure = vfc.dafc_tc(sneath_sokal_tolerance, data=sneath_sokal_normalized)[0]

    # book: D-AFC-TAGA with the minimum gives the same threshold and classes
    assert taga_minimum.alpha == pytest.approx(opening_best.alpha, abs=PRECISION_12)
    assert opening_best.has_same_clusters(taga_minimum)

    # D-AFC-TC: threshold 0.96875, classes of 13 and 3 objects, typical points x6 and x10
    assert closure.alpha == pytest.approx(0.96875, abs=PRECISION_12)
    assert closure.sizes == (13, 3)
    assert tuple(center + 1 for center in closure.centers) == (6, 10)


def test_dafc_to_single_linkage_order_gives_the_partition_of_the_closure(
    sneath_sokal_tolerance, sneath_sokal_normalized
):
    # the ratio leap selects 0.375 with the classes {x1..x8, x12..x16} and {x9, x10, x11}
    best = vfc.dafc_to(sneath_sokal_tolerance, data=sneath_sokal_normalized, method="single-linkage-order")[0]

    assert best.alpha == pytest.approx(0.375, abs=PRECISION_12)
    classes = sorted(best.clusters)
    assert classes[0] == span(1, 8) + span(12, 16)
    assert classes[1] == span(9, 11)


@pytest.mark.parametrize("least_alpha", [0.5, 0.9, 0.97])
def test_dafc_to_least_threshold_is_respected(sneath_sokal_tolerance, sneath_sokal_normalized, least_alpha):
    best = vfc.dafc_to(sneath_sokal_tolerance, data=sneath_sokal_normalized, alpha=least_alpha)[0]
    levels = vfc.alpha_levels(vfc.transitive_opening(sneath_sokal_tolerance)).tolist()

    assert best.alpha >= least_alpha
    assert best.alpha in levels
    if least_alpha <= SELECTED_THRESHOLD:  # the unconstrained choice already satisfies the bound
        assert best.alpha == pytest.approx(SELECTED_THRESHOLD, abs=PRECISION_12)


def test_dafc_to_least_threshold_above_every_level_gives_no_result(sneath_sokal_tolerance, sneath_sokal_normalized):
    found = vfc.dafc_to(sneath_sokal_tolerance, data=sneath_sokal_normalized, alpha=0.995)

    assert len(found) == 0


def test_dafc_to_on_a_given_tolerance_agrees_with_the_run_on_attribute_data(
    sneath_sokal_tolerance, sneath_sokal_normalized
):
    from_data = vfc.dafc_to(sneath_sokal_tolerance, data=sneath_sokal_normalized)[0]
    without_attributes = vfc.dafc_to(sneath_sokal_tolerance)[0]

    # without attribute data the threshold and the classes are the same; ties go by object index
    assert without_attributes.alpha == from_data.alpha
    assert from_data.has_same_clusters(without_attributes)
    assert without_attributes.score == pytest.approx(from_data.score, abs=PRECISION_12)
    assert without_attributes.tiebreaker is None

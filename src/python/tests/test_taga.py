"""The transitive approximation (TAGA) and the D-AFC-TAGA family.

Small matrices are worked out by hand; the Sneath-Sokal data reproduce the table of the paper
of Viattchenin and Damaratski (2013).
"""

import itertools

import numpy as np
import pytest

import vfc

PRECISION_12 = 0.5e-12
PRECISION_8 = 0.5e-8

OPERATOR_NAMES = ["max", "min", "mean", "median", "umedian", "dmedian"]

# The five-object example of the book.
BOOK_EXAMPLE = np.array(
    [
        [1.0, 0.8, 0.0, 0.1, 0.2],
        [0.8, 1.0, 0.4, 0.0, 0.9],
        [0.0, 0.4, 1.0, 0.0, 0.0],
        [0.1, 0.0, 0.0, 1.0, 0.5],
        [0.2, 0.9, 0.0, 0.5, 1.0],
    ]
)


def assert_relation(expected, actual):
    assert np.asarray(actual) == pytest.approx(np.asarray(expected), abs=PRECISION_12)


def test_book_example_with_the_maximum_is_the_transitive_closure(book_closure):
    approximation = vfc.transitive_approximation(BOOK_EXAMPLE, "max")

    assert_relation(book_closure, approximation.relation)
    assert approximation.distance == pytest.approx(5.4, abs=PRECISION_12)
    closure = vfc.max_min_closure(BOOK_EXAMPLE)
    assert vfc.relation_distance(closure, approximation.relation) == pytest.approx(0.0, abs=PRECISION_12)


def test_book_example_with_the_mean():
    approximation = vfc.transitive_approximation(BOOK_EXAMPLE, "mean")

    assert_relation(
        [
            [1.0, 0.5, 0.1, 0.2, 0.5],
            [0.5, 1.0, 0.1, 0.2, 0.9],
            [0.1, 0.1, 1.0, 0.1, 0.1],
            [0.2, 0.2, 0.1, 1.0, 0.2],
            [0.5, 0.9, 0.1, 0.2, 1.0],
        ],
        approximation.relation,
    )
    assert approximation.distance == pytest.approx(3.6, abs=PRECISION_12)


@pytest.mark.parametrize(
    ("operator", "distance"),
    [("min", 3.2), ("median", 4.1), ("umedian", 5.4), ("dmedian", 3.2)],
)
def test_book_example_distances(operator, distance):
    approximation = vfc.transitive_approximation(BOOK_EXAMPLE, operator)

    assert approximation.distance == pytest.approx(distance, abs=PRECISION_12)


def test_automatic_choice_takes_the_nearest_approximation():
    # distances: max 5.4, min 3.2, mean 3.6, median 4.1, umedian 5.4, dmedian 3.2; the minimum is
    # the first of the two nearest
    chosen = vfc.transitive_approximation(BOOK_EXAMPLE, "auto")

    assert chosen.operator == "min"
    assert chosen.distance == pytest.approx(3.2, abs=PRECISION_12)


def test_group_that_does_not_close_is_met_again_at_a_lower_level():
    # With the mean the group {1, 2, 3, 4} at level 0.6 aggregates to 0.36 and stays open.
    tolerance = np.array(
        [
            [1.0, 0.8, 0.0, 0.6],
            [0.8, 1.0, 0.0, 0.6],
            [0.0, 0.0, 1.0, 0.6],
            [0.6, 0.6, 0.6, 1.0],
        ]
    )

    mean = vfc.transitive_approximation(tolerance, "mean")
    minimum = vfc.transitive_approximation(tolerance, "min")

    assert_relation(
        [
            [1.0, 0.8, 0.36, 0.36],
            [0.8, 1.0, 0.36, 0.36],
            [0.36, 0.36, 1.0, 0.36],
            [0.36, 0.36, 0.36, 1.0],
        ],
        mean.relation,
    )
    assert mean.distance == pytest.approx(2.88, abs=PRECISION_12)
    assert minimum.distance == pytest.approx(3.6, abs=PRECISION_12)


@pytest.mark.parametrize(
    ("operator", "between", "distance"),
    [
        # value between the blocks {1, 5} and {2, 3, 4}; the median depends on the scanning order
        ("max", 0.9, 6.9),
        ("mean", 0.4, 5.2),
        ("median", 0.4, 4.9),
        ("umedian", 0.7, 5.3),
        ("dmedian", 0.1, 4.9),
    ],
)
def test_two_groups_at_the_top_level_are_processed_in_scanning_order(operator, between, distance):
    tolerance = np.array(
        [
            [1.0, 0.9, 0.0, 0.7, 0.95],
            [0.9, 1.0, 0.5, 0.95, 0.1],
            [0.0, 0.5, 1.0, 0.95, 0.1],
            [0.7, 0.95, 0.95, 1.0, 0.6],
            [0.95, 0.1, 0.1, 0.6, 1.0],
        ]
    )

    approximation = vfc.transitive_approximation(tolerance, operator)

    assert approximation.relation[0, 4] == pytest.approx(0.95, abs=PRECISION_12)
    assert approximation.relation[0, 1] == pytest.approx(between, abs=PRECISION_12)
    assert approximation.relation[4, 2] == pytest.approx(between, abs=PRECISION_12)
    assert approximation.distance == pytest.approx(distance, abs=PRECISION_12)


@pytest.mark.parametrize("operator", OPERATOR_NAMES)
def test_approximation_of_random_tolerances_is_min_transitive(operator):
    generator = np.random.default_rng(len(operator) * 31 + ord(operator[0]))
    for trial in range(40):
        object_count = 3 + trial % 9
        decimals = 1 if trial % 2 == 0 else 3
        upper = np.round(generator.random((object_count, object_count)), decimals)
        tolerance = np.triu(upper, 1)
        tolerance = tolerance + tolerance.T + np.eye(object_count)

        relation = vfc.transitive_approximation(tolerance, operator).relation

        through_middle = np.minimum(relation[:, :, None], relation[None, :, :]).max(axis=1)
        violation = np.argwhere(relation < through_middle - 1e-9)
        assert violation.size == 0, f"{operator}: not transitive at {violation[:1]} in trial {trial}"


def sneath_sokal_as_published(coordinates):
    """The tolerance computed with the plain loop of the 2013 paper and no merging of levels.

    Two mathematically equal similarities then differ in the last bit, which is the arithmetic
    the published table was computed in.
    """
    normalized = coordinates / coordinates.max(axis=0)
    object_count, attribute_count = normalized.shape
    tolerance = np.zeros((object_count, object_count))
    for first in range(object_count):
        for second in range(object_count):
            total = 0.0
            for attribute in range(attribute_count):
                difference = normalized[first, attribute] - normalized[second, attribute]
                total = total + difference * difference
            tolerance[first, second] = 1.0 - total / attribute_count
    return tolerance


def truncate(value):
    return np.floor(value * 1e5) / 1e5


@pytest.mark.parametrize(
    ("operator", "distance", "threshold", "first_size", "second_size"),
    [
        # distance and threshold of Table 1 of the paper (five printed decimals, truncated)
        ("max", 39.43923, 0.96875, 13, 3),
        ("min", 76.63888, 0.64496, 8, 8),
        ("mean", 21.03686, 0.81689, 8, 8),
        ("median", 23.42621, 0.82248, 8, 8),
        ("umedian", 29.02951, 0.93663, 8, 8),
        ("dmedian", 31.55729, 0.76996, 5, 11),
    ],
)
def test_sneath_sokal_exact_comparison_reproduces_the_published_table(
    sneath_sokal_data, operator, distance, threshold, first_size, second_size
):
    tolerance = sneath_sokal_as_published(sneath_sokal_data)

    result = vfc.transitive_approximation(tolerance, operator, tie_tolerance=0.0)
    alpha = vfc.leap_level(vfc.alpha_levels(result.relation), "ratio")

    assert truncate(result.distance) == pytest.approx(distance, abs=0.5e-9)
    assert truncate(alpha) == pytest.approx(threshold, abs=0.5e-9)
    first_class = int((result.relation[0] >= alpha).sum())
    assert first_class == first_size
    assert 16 - first_class == second_size


def test_sneath_sokal_exact_comparison_chooses_the_mean_automatically(sneath_sokal_data):
    tolerance = sneath_sokal_as_published(sneath_sokal_data)

    chosen = vfc.transitive_approximation(tolerance, "auto", tie_tolerance=0.0)

    assert chosen.operator == "mean"


@pytest.mark.parametrize(
    ("operator", "distance", "threshold", "sizes", "typical_points", "criterion_value"),
    [
        # with equal similarities recognised as equal: distance, threshold, sizes, typical points
        # (1-based) and F1
        ("max", 39.43923611, 0.96875000, (13, 3), (6, 10), 0.02955840),
        ("min", 77.52256944, 0.64496528, (8, 8), (2, 14), 0.35796441),
        ("mean", 21.09806713, 0.81689815, (8, 8), (2, 14), 0.20553711),
        ("median", 24.76215278, 0.88845486, (11, 5), (5, 14), 0.12893782),
        ("umedian", 25.15625000, 0.93663194, (8, 8), (6, 14), 0.05631510),
        ("dmedian", 23.53645833, 0.86111111, (11, 5), (5, 14), 0.15318813),
    ],
)
def test_sneath_sokal_with_ties_recognised(
    sneath_sokal_tolerance,
    sneath_sokal_data,
    operator,
    distance,
    threshold,
    sizes,
    typical_points,
    criterion_value,
):
    normalized = vfc.normalize(sneath_sokal_data, "max")

    details = vfc.transitive_approximation(sneath_sokal_tolerance, operator)
    best = vfc.dafc_taga(sneath_sokal_tolerance, data=normalized, operator=operator)[0]

    assert details.distance == pytest.approx(distance, abs=PRECISION_8)
    assert best.alpha == pytest.approx(threshold, abs=PRECISION_8)
    assert best.sizes == sizes
    assert tuple(center + 1 for center in best.centers) == typical_points
    assert best.score == pytest.approx(criterion_value, abs=PRECISION_8)


@pytest.mark.parametrize(
    ("least_alpha", "threshold", "cluster_count"),
    [
        # D-AFC-TAGA(alpha) with the mean: least threshold, selected level, number of clusters
        (0.5, 0.81689815, 2),
        (0.85, 0.93164062, 4),
        (0.9, 0.98611111, 12),
    ],
)
def test_sneath_sokal_least_threshold(sneath_sokal_tolerance, sneath_sokal_data, least_alpha, threshold, cluster_count):
    best = vfc.dafc_taga(
        sneath_sokal_tolerance,
        data=vfc.normalize(sneath_sokal_data, "max"),
        operator="mean",
        alpha=least_alpha,
    )[0]

    assert best.alpha == pytest.approx(threshold, abs=PRECISION_8)
    assert best.cluster_count == cluster_count


def test_leap_heuristic_ratio_and_difference_forms_can_disagree():
    # levels of the mean approximation of the book example: 0.1, 0.2, 0.5, 0.9
    descending = [0.9, 0.5, 0.2, 0.1]

    assert vfc.leap_level(descending, "difference") == 0.9
    assert vfc.leap_level(descending, "ratio") == 0.5  # ratios 0.5, 0.4, 0.556


def test_the_taga_family_on_sneath_sokal(sneath_sokal_tolerance, sneath_sokal_data):
    normalized = vfc.normalize(sneath_sokal_data, "max")

    automatic = vfc.dafc_taga(sneath_sokal_tolerance, data=normalized)[0]
    mean = vfc.dafc_taga(sneath_sokal_tolerance, data=normalized, operator="mean")[0]
    principal = vfc.dpafc_taga(sneath_sokal_tolerance, data=normalized, operator="max")[0]
    closure_principal = vfc.dpafc_tc(sneath_sokal_tolerance, data=normalized)[0]
    hierarchy = vfc.hafc_taga(sneath_sokal_tolerance, data=normalized, operator="mean")

    assert automatic.alpha == mean.alpha  # the mean is the nearest approximation
    assert principal.alpha == closure_principal.alpha  # maximum = transitive closure
    assert principal.centers == closure_principal.centers
    assert any(level.alpha == mean.alpha and level.centers == mean.centers for level in hierarchy.levels)
    for coarser, finer in itertools.pairwise(hierarchy.levels):
        assert finer.cluster_count >= coarser.cluster_count


@pytest.mark.parametrize("operator", OPERATOR_NAMES)
def test_operator_aggregates_a_sorted_row(operator):
    sorted_row = np.array([[0.1, 0.2, 0.5, 0.9]])
    expected = {"max": 0.9, "min": 0.1, "mean": 0.425, "median": 0.35, "umedian": 0.5, "dmedian": 0.2}

    aggregated = vfc.taga.OPERATORS[operator](sorted_row)[0]

    assert aggregated == pytest.approx(expected[operator], abs=PRECISION_12)

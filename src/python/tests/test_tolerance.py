"""Construction of fuzzy tolerances, normalisation, levels, quantisation and the leap heuristic."""

import numpy as np
import pytest

import vfc


def approx_places(expected, places):
    """Equality up to the given number of decimal places."""
    return pytest.approx(expected, abs=0.5 * 10.0**-places)


# --- the relation as an array ----------------------------------------------------------------------


def test_symmetry_and_unit_diagonal_of_a_built_relation():
    data = [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]]

    tolerance = vfc.build_tolerance(data, distance="euclidean", normalization="minmax")

    assert tolerance.shape == (4, 4)
    assert np.all(np.diagonal(tolerance) == 1.0)
    assert np.array_equal(tolerance, tolerance.T)


def test_alpha_levels_exclude_diagonal_and_boundary(make_tolerance):
    tolerance = make_tolerance(3, {(0, 1): 0.6, (0, 2): 0.8, (1, 2): 0.6})

    levels = vfc.alpha_levels(tolerance)

    assert 0.0 not in levels
    assert 1.0 not in levels
    assert 0.6 in levels
    assert 0.8 in levels
    assert levels[0] >= levels[-1]  # descending order


def test_alpha_levels_skip_zero_and_one_off_the_diagonal(make_tolerance):
    tolerance = make_tolerance(3, {(0, 1): 1.0, (0, 2): 0.0, (1, 2): 0.4})

    assert list(vfc.alpha_levels(tolerance)) == [0.4]


def test_functions_do_not_modify_their_argument(make_tolerance):
    tolerance = make_tolerance(3, {(0, 1): 0.96418, (0, 2): 0.96423, (1, 2): 0.12345})
    original = tolerance.copy()
    data = np.array([[2.0, 10.0], [4.0, 20.0], [6.0, 30.0]])
    original_data = data.copy()

    vfc.quantize(tolerance, 0.0001)
    vfc.snap_levels(tolerance)
    vfc.max_min_closure(tolerance)
    vfc.normalize(data, "minmax")
    vfc.build_tolerance(data)

    assert np.array_equal(tolerance, original)
    assert np.array_equal(data, original_data)


# --- building a tolerance --------------------------------------------------------------------------


def test_similar_objects_have_a_high_relation():
    # objects 0 and 1 are close, objects 2 and 3 are close, the groups are far apart
    data = [[0.0, 0.0], [0.1, 0.1], [1.0, 1.0], [0.9, 0.9]]

    tolerance = vfc.build_tolerance(data, distance="euclidean", normalization="minmax")

    assert tolerance[0, 1] > tolerance[0, 2]
    assert tolerance[2, 3] > tolerance[1, 2]


def test_minmax_normalization_scales_columns_to_zero_one():
    data = [[2.0, 10.0], [4.0, 20.0], [6.0, 30.0]]

    result = vfc.normalize(data, "minmax")

    assert result[0, 0] == approx_places(0.0, 10)
    assert result[1, 0] == approx_places(0.5, 10)
    assert result[2, 0] == approx_places(1.0, 10)
    assert result[0, 1] == approx_places(0.0, 10)
    assert result[2, 1] == approx_places(1.0, 10)


def test_max_normalization_divides_by_the_largest_absolute_value_so_negative_columns_are_kept():
    # a non-negative column: value / max; a negative column: value / max|value|, not zeroed
    data = [[2.0, -10.0], [4.0, -1.0]]

    normalized = vfc.normalize(data, "max")

    assert normalized[0, 0] == approx_places(0.5, 12)
    assert normalized[1, 0] == approx_places(1.0, 12)
    assert normalized[0, 1] == approx_places(-1.0, 12)
    assert normalized[1, 1] == approx_places(-0.1, 12)


def test_hamming_distance_is_the_normalised_mean_absolute_difference():
    first = [0.0, 0.5, 1.0]
    second = [0.2, 0.5, 0.4]

    distances = vfc.pairwise_distances([first, second], "hamming")

    # (0.2 + 0 + 0.6) / 3, not a count of the differing attributes
    assert distances[0, 1] == approx_places(0.8 / 3.0, 10)


def test_squared_euclidean_distance_is_the_mean_of_squared_differences():
    first = [0.0, 0.5, 1.0]
    second = [0.2, 0.5, 0.4]

    distances = vfc.pairwise_distances([first, second], "squared-euclidean")

    assert distances[0, 1] == approx_places(0.4 / 3.0, 10)


# --- leap heuristic --------------------------------------------------------------------------------


def test_leap_selects_the_upper_endpoint_of_the_maximal_leap(make_tolerance):
    # Off-diagonal levels ascending 0.4, 0.5, 0.85, 0.9; the leaps 0.1, 0.35, 0.05 give 0.85.
    tolerance = make_tolerance(4, {(0, 1): 0.9, (0, 2): 0.5, (0, 3): 0.4, (1, 2): 0.5, (1, 3): 0.4, (2, 3): 0.85})

    assert vfc.leap_level(vfc.alpha_levels(tolerance)) == approx_places(0.85, 10)


def test_leap_on_the_closure_levels_of_the_book_example_gives_08():
    # Levels of the closure of the five-object example: 0.4 < 0.5 < 0.8 < 0.9; leaps 0.1, 0.3, 0.1.
    assert vfc.leap_level([0.9, 0.8, 0.5, 0.4]) == approx_places(0.8, 10)


@pytest.mark.parametrize(
    ("levels", "expected"),
    [
        # Yang-Wu data (squared Euclidean, max normalisation): the leap 0.98 -> 0.99944, c = 4
        ([0.99969, 0.99944, 0.98, 0.96875], 0.99944),
        # Sneath-Sokal: c = 2
        ([0.99219, 0.98611, 0.9783, 0.96875, 0.94444], 0.96875),
    ],
)
def test_leap_reproduces_published_thresholds(levels, expected):
    assert vfc.leap_level(levels) == approx_places(expected, 10)


def test_leap_ties_resolve_to_the_lowest_leap():
    # ascending 0.1, 0.2, 0.5, 0.6, 0.9: leaps 0.1, 0.3, 0.1, 0.3; the first maximal one wins
    assert vfc.leap_level([0.9, 0.6, 0.5, 0.2, 0.1]) == approx_places(0.5, 10)


def test_leap_of_degenerate_sequences():
    assert vfc.leap_level([0.7, 0.3]) == approx_places(0.7, 10)
    assert vfc.leap_level([0.7]) == approx_places(0.7, 10)
    assert vfc.leap_level([]) is None


# --- transitive closure ----------------------------------------------------------------------------


def test_closure_satisfies_transitivity(make_tolerance):
    tolerance = make_tolerance(3, {(0, 1): 0.8, (1, 2): 0.6, (0, 2): 0.3})

    closure = vfc.max_min_closure(tolerance)

    # closure[0, 2] >= min(T[0, 1], T[1, 2]) = 0.6
    assert closure[0, 2] >= 0.6 - 1e-10


def test_closure_preserves_the_unit_diagonal(make_tolerance):
    closure = vfc.max_min_closure(make_tolerance(4, {(0, 1): 0.7, (2, 3): 0.5}))

    assert np.all(np.diagonal(closure) == 1.0)


def test_closure_remains_symmetric(make_tolerance):
    tolerance = make_tolerance(4, {(0, 1): 0.9, (0, 2): 0.4, (1, 3): 0.7})

    closure = vfc.max_min_closure(tolerance)

    assert closure == pytest.approx(closure.T, abs=0.5e-10)


# --- quantisation ----------------------------------------------------------------------------------


def test_quantize_rounds_to_multiples_of_the_accuracy_and_keeps_diagonal_and_symmetry(make_tolerance):
    tolerance = make_tolerance(3, {(0, 1): 0.96418, (0, 2): 0.96423, (1, 2): 0.12345})

    quantized = vfc.quantize(tolerance, 0.0001)

    assert quantized[0, 0] == 1.0
    assert quantized[0, 1] == approx_places(0.9642, 10)
    assert quantized[0, 2] == approx_places(0.9642, 10)  # merged into one level
    assert quantized[1, 2] == approx_places(0.1235, 10)  # 0.12345 is rounded away from zero
    assert quantized[0, 1] == quantized[1, 0]
    assert len(vfc.alpha_levels(quantized)) == 2
    assert len(vfc.alpha_levels(tolerance)) == 3  # the original is untouched


def test_building_with_an_accuracy_rounds_the_relation():
    data = [[0.0], [0.33333], [1.0]]

    tolerance = vfc.build_tolerance(data, distance="hamming", normalization="none", accuracy=0.1)

    assert tolerance[0, 1] == approx_places(0.7, 10)  # 1 - 0.33333 = 0.66667 -> 0.7
    assert tolerance[0, 2] == approx_places(0.0, 10)
    assert tolerance[1, 2] == approx_places(0.3, 10)  # 1 - 0.66667 = 0.33333 -> 0.3

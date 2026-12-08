"""Fuzzy-number data: the squared distances, the dissimilarities, the tolerance and the readers."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vfc.uncertain.fuzzy_numbers import (
    FuzzyNumberData,
    dissimilarities,
    dissimilarity,
    fuzzy_number_tolerance,
    gaussian_squared,
    left_right_interval_squared,
    left_right_squared,
    load_fuzzy_number_data,
    parse_fuzzy_number_data,
    squared_distance,
    triangular_squared,
)


def approx_places(expected, places):
    """Equality up to the given number of decimal places."""
    return pytest.approx(expected, abs=0.5 * 10.0**-places)


def triple(data, object_index):
    return tuple(float(value) for value in data.parameters[object_index, 0, :3])


# --- the distances ----------------------------------------------------------------------------------


def test_yang_ko_distance_of_two_triangular_numbers_matches_hand_computation():
    # V1 = (3.34, 1.46, 1.30), V2 = (9.56, 0.27, 1.00):
    # dm = -6.22; dm - da/2 = -6.815; dm + db/2 = -6.07; d2 = 38.6884 + 46.444225 + 36.8449.
    distance = triangular_squared(3.34, 1.46, 1.30, 9.56, 0.27, 1.00)

    assert distance == approx_places(121.977525, 9)


def test_left_right_distance_with_other_shape_integrals_matches_hand_computation():
    # (0, 1, 1) and (1, 0, 2) with l = r = 1: dm = -1; (0 - 1) - (1 - 0) = -2; (0 + 1) - (1 + 2) = -2.
    assert left_right_squared(0, 1, 1, 1, 0, 2, 1.0, 1.0) == approx_places(9.0, 12)
    # with l = r = 1/2 it is the Yang-Ko distance
    assert triangular_squared(0, 1, 1, 1, 0, 2) == approx_places(left_right_squared(0, 1, 1, 1, 0, 2, 0.5, 0.5), 12)


def test_trapezoidal_interval_distance_matches_hand_computation():
    # (1, 2, 1, 1) and (0, 3, 0, 2), l = r = 1/2: 1 + 1 + 0.25 + 2.25
    assert left_right_interval_squared(1, 2, 1, 1, 0, 3, 0, 2, 0.5, 0.5) == approx_places(4.5, 12)


def test_gaussian_distance_matches_hand_computation():
    # 3 (1 - 3)^2 + (pi / 2) (2 - 1)^2
    assert gaussian_squared(1, 2, 3, 1) == approx_places(12.0 + math.pi / 2.0, 12)


def test_distance_by_kind_broadcasts_over_arrays_of_values():
    first = np.array([[0.0, 1.0, 1.0], [3.34, 1.46, 1.30]])
    second = np.array([[1.0, 0.0, 2.0], [9.56, 0.27, 1.00]])

    result = squared_distance("fuzzy-number", first, second)

    assert result == pytest.approx([triangular_squared(0, 1, 1, 1, 0, 2), 121.977525], abs=1e-9)
    assert squared_distance("gaussian", [1.0, 2.0], [3.0, 1.0]) == approx_places(12.0 + math.pi / 2.0, 12)
    with pytest.raises(ValueError, match="parameters"):
        squared_distance("gaussian", [1.0, 2.0, 3.0], [3.0, 1.0, 0.0])
    with pytest.raises(ValueError, match="fuzzy-number, fuzzy-interval, gaussian"):
        squared_distance("triangular", first, second)


# --- the tolerance ----------------------------------------------------------------------------------


def test_tolerance_of_three_crisp_triangular_numbers_is_one_minus_the_normalised_squared_distance():
    # (0,0,0), (1,0,0), (3,0,0): d2 = 3 dm^2 = 3, 27, 12, so T = 1 - d2 / 27
    data = parse_fuzzy_number_data("v_m,v_a,v_b\n0,0,0\n1,0,0\n3,0,0\n")

    tolerance = fuzzy_number_tolerance(data)

    assert data.kind == "fuzzy-number"
    assert tolerance[0, 1] == approx_places(8.0 / 9.0, 12)
    assert tolerance[0, 2] == approx_places(0.0, 12)
    assert tolerance[1, 2] == approx_places(5.0 / 9.0, 12)
    assert tolerance[1, 1] == 1.0


def test_dissimilarity_of_vectors_is_the_average_of_the_squared_component_distances():
    # two attributes; component distances 3 (first) and 12 (second): D = 7.5, no square root
    data = parse_fuzzy_number_data("p_m,p_a,p_b,q_m,q_a,q_b\n0,0,0,0,0,0\n1,0,0,2,0,0\n")

    assert data.attribute_count == 2
    assert data.attribute_names == ("p", "q")
    assert dissimilarity(data, 0, 1) == approx_places(7.5, 12)
    assert dissimilarities(data) == pytest.approx(np.array([[0.0, 7.5], [7.5, 0.0]]), abs=1e-12)


def test_accuracy_rounds_the_tolerance_to_multiples_of_the_threshold():
    data = parse_fuzzy_number_data("v_m,v_a,v_b\n0,0,0\n1,0,0\n3,0,0\n")

    tolerance = fuzzy_number_tolerance(data, accuracy=0.1)

    assert tolerance[0, 1] == approx_places(0.9, 12)
    assert tolerance[1, 2] == approx_places(0.6, 12)


def test_tolerance_of_identical_objects_is_one_everywhere():
    data = parse_fuzzy_number_data("v_m,v_a,v_b\n2,1,1\n2,1,1\n")

    assert np.array_equal(fuzzy_number_tolerance(data), np.ones((2, 2)))


def test_shape_integrals_must_be_finite_and_not_negative():
    data = parse_fuzzy_number_data("v_m,v_a,v_b\n0,0,0\n1,0,0\n")

    with pytest.raises(ValueError, match="shape integral"):
        fuzzy_number_tolerance(data, left=-0.5)
    with pytest.raises(ValueError, match="shape integral"):
        dissimilarities(data, right=float("inf"))


def test_shape_integrals_change_the_distance_between_spreads():
    data = parse_fuzzy_number_data("v_m,v_a,v_b\n0,1,1\n1,0,2\n")

    assert dissimilarity(data, 0, 1, left=1.0, right=1.0) == approx_places(9.0, 12)
    assert dissimilarities(data, left=1.0, right=1.0)[0, 1] == approx_places(9.0, 12)


def test_functions_do_not_modify_their_arguments():
    parameters = np.array([[[0.0, 1.0, 1.0]], [[1.0, 0.0, 2.0]]])
    original = parameters.copy()
    data = FuzzyNumberData("fuzzy-number", parameters)

    fuzzy_number_tolerance(data)
    parameters[0, 0, 0] = 99.0  # the data keep their own copy

    assert np.array_equal(data.parameters, original)
    assert not data.parameters.flags.writeable


# --- the data ---------------------------------------------------------------------------------------


def test_data_get_default_attribute_names_and_validate_names_and_shapes():
    data = FuzzyNumberData("gaussian", np.zeros((3, 2, 2)))

    assert data.attribute_names == ("a1", "a2")
    assert data.object_names is None
    assert (data.object_count, data.attribute_count, data.parameter_count) == (3, 2, 2)
    with pytest.raises(ValueError, match="One name per attribute"):
        FuzzyNumberData("gaussian", np.zeros((3, 2, 2)), attribute_names=("only",))
    with pytest.raises(ValueError, match="One name per object"):
        FuzzyNumberData("gaussian", np.zeros((3, 2, 2)), object_names=("only",))
    with pytest.raises(ValueError, match="has 3 parameters"):
        FuzzyNumberData("fuzzy-number", np.zeros((3, 2, 2)))
    with pytest.raises(ValueError, match="at least one object"):
        FuzzyNumberData("fuzzy-number", np.zeros((0, 2, 3)))
    with pytest.raises(ValueError, match="Valid names: fuzzy-number, fuzzy-interval, gaussian"):
        FuzzyNumberData("triangular", np.zeros((3, 2, 3)))


def test_data_reject_invalid_parameters():
    with pytest.raises(ValueError, match="Object 2, attribute 1: the parameters must be finite"):
        FuzzyNumberData("fuzzy-number", np.array([[[0.0, 1.0, 1.0]], [[np.nan, 1.0, 1.0]]]))
    with pytest.raises(ValueError, match="spreads a and b must not be negative"):
        FuzzyNumberData("fuzzy-number", np.array([[[0.0, -1.0, 1.0]]]))
    with pytest.raises(ValueError, match="lower end of the core exceeds the upper end"):
        FuzzyNumberData("fuzzy-interval", np.array([[[2.0, 1.0, 0.0, 0.0]]]))
    with pytest.raises(ValueError, match="spreads a and b must not be negative"):
        FuzzyNumberData("fuzzy-interval", np.array([[[1.0, 2.0, 0.0, -1.0]]]))
    with pytest.raises(ValueError, match="width"):
        FuzzyNumberData("gaussian", np.array([[[1.0, -2.0]]]))


# --- the readers ------------------------------------------------------------------------------------


def test_parse_recognises_the_kind_from_the_suffixes_in_any_column_order():
    interval = parse_fuzzy_number_data("name,w_a,w_ml,w_b,w_mr\nfirst,1,1,1,2\nsecond,0,0,2,3\n")
    assert interval.kind == "fuzzy-interval"
    assert interval.object_names == ("first", "second")
    assert dissimilarity(interval, 0, 1) == approx_places(4.5, 12)  # the trapezoidal case above

    gaussian = parse_fuzzy_number_data("g_sigma,g_m\n2,1\n1,3\n")
    assert gaussian.kind == "gaussian"
    assert dissimilarity(gaussian, 0, 1) == approx_places(12.0 + math.pi / 2.0, 12)


def test_parse_ignores_the_case_of_suffixes_and_of_repeated_attribute_names():
    data = parse_fuzzy_number_data("Height_M,height_A,HEIGHT_b\n1,2,3\n")

    assert data.kind == "fuzzy-number"
    assert data.attribute_names == ("Height",)
    assert tuple(data.parameters[0, 0]) == (1.0, 2.0, 3.0)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("p_m,p_a,p_b,q_m,q_sigma\n0,0,0,0,0\n", "all attributes must be fuzzy values of one kind"),
        ("p_m,p_a\n0,0\n", "attribute p has the columns"),
        ("p_m,p_a,p_b\n0,-1,0\n", "spreads a and b must not be negative"),
        ("1,2,3\n4,5,6\n", "header row"),  # no header
        ("p_m,p_a,p_b\n", "no data rows"),
        ("name,value\nx,1\n", "no fuzzy attribute found"),
        ("p_m,p_a,p_b,p_m\n0,0,0,0\n", "appears twice"),
        ("p_m,p_a,p_b\n0,abc,0\n", "not a number"),
    ],
)
def test_parse_rejects_malformed_files(text, message):
    with pytest.raises(ValueError, match=message):
        parse_fuzzy_number_data(text, "file.csv")


def test_errors_name_the_source():
    with pytest.raises(ValueError, match=r"^file\.csv: "):
        parse_fuzzy_number_data("p_m,p_a,p_b\n0,-1,0\n", "file.csv")


def test_yang_ko_data_files_are_read_as_printed_in_table_3_5(datasets):
    # Ten objects described by three triangular fuzzy numbers; read column by column they are the
    # thirty numbers V1 ... V30 of the Yang-Ko example, whose typical points V1, V15, V28 and V30
    # are printed.
    vectors = load_fuzzy_number_data(datasets / "yang_ko_vectors.csv")
    numbers = load_fuzzy_number_data(datasets / "yang_ko_30.csv")

    assert (vectors.object_count, vectors.attribute_count) == (10, 3)
    assert (numbers.object_count, numbers.attribute_count) == (30, 1)
    assert triple(numbers, 0) == (3.34, 1.46, 1.30)
    assert triple(numbers, 14) == (23.47, 0.81, 0.51)
    assert triple(numbers, 27) == (43.56, 0.92, 0.63)
    assert triple(numbers, 29) == (45.77, 1.71, 0.79)
    for object_index in range(10):
        for attribute in range(3):
            assert np.array_equal(
                vectors.parameters[object_index, attribute],
                numbers.parameters[attribute * 10 + object_index, 0],
            )

    # properties of the tolerance: symmetric, unit diagonal, values in [0, 1], 0 at the farthest pair
    tolerance = fuzzy_number_tolerance(numbers)
    assert tolerance.shape == (30, 30)
    assert np.all(np.diagonal(tolerance) == 1.0)
    assert np.array_equal(tolerance, tolerance.T)
    assert tolerance.min() >= 0.0
    assert tolerance.max() <= 1.0
    assert tolerance.min() == approx_places(0.0, 12)

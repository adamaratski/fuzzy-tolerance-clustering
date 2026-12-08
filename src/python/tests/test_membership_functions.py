"""Membership functions, fuzzy operators and defuzzification.

The shapes of the three membership functions, their alpha-cuts and areas, the identities of the
norms and the defuzzification of sampled sets.
"""

import math

import numpy as np
import pytest

from vfc.inference import (
    DEFUZZIFICATIONS,
    IMPLICATIONS,
    S_NORMS,
    T_NORMS,
    Gaussian,
    Trapezoidal,
    Triangular,
    defuzzify,
    dual_s_norm,
    implication,
    s_norm,
    t_norm,
)


def places(count):
    """The tolerance of a comparison to a number of decimals (a unit test of the form ``precision: N``)."""
    return 0.5 * 10.0**-count


SHAPES_OF_THE_TESTS = [Triangular(0, 2, 6), Trapezoidal(1, 2, 3, 5), Gaussian(1, 2)]


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0.0, 0.0), (1.0, 0.5), (2.0, 1.0), (3.0, 0.75), (6.0, 0.0), (-1.0, 0.0)],
)
def test_triangular_is_piecewise_linear(value, expected):
    assert Triangular(0, 2, 6).evaluate(value) == pytest.approx(expected, abs=places(12))


def test_triangular_with_vertical_side_is_one_at_apex():
    function = Triangular(2, 2, 4)
    assert function.evaluate(2) == 1
    assert function.evaluate(3) == pytest.approx(0.5, abs=places(12))
    assert function.evaluate(1.999) == 0


@pytest.mark.parametrize(
    ("value", "expected"),
    [(1.0, 0.0), (1.5, 0.5), (2.0, 1.0), (3.0, 1.0), (4.0, 0.5), (5.0, 0.0)],
)
def test_trapezoidal_has_flat_core(value, expected):
    assert Trapezoidal(1, 2, 3, 5).evaluate(value) == pytest.approx(expected, abs=places(12))


def test_gaussian_half_maximum_at_sigma_sqrt_2_ln_2():
    function = Gaussian(1, 2)
    assert function.evaluate(1) == pytest.approx(1, abs=places(12))
    assert function.evaluate(1 + 2 * math.sqrt(2 * math.log(2))) == pytest.approx(0.5, abs=places(12))


@pytest.mark.parametrize("function", [*SHAPES_OF_THE_TESTS, Triangular(2, 2, 4), Trapezoidal(0, 0, 1, 1)])
def test_evaluation_of_an_array_agrees_with_evaluation_of_every_number(function):
    values = np.linspace(-3.0, 8.0, 110)
    array_result = function.evaluate(values)
    assert isinstance(array_result, np.ndarray)
    assert array_result.shape == values.shape
    assert [function.evaluate(float(value)) for value in values] == pytest.approx(array_result, abs=0)
    assert isinstance(function.evaluate(1.0), float)
    assert function.evaluate(values.reshape(11, 10)).shape == (11, 10)


def test_with_parameters_repairs_order_and_sigma():
    assert Triangular(0, 0, 0).with_parameters([3, 1, 2]) == Triangular(1, 2, 3)
    assert Trapezoidal(0, 1, 2, 3).with_parameter(1, 1) == Trapezoidal(0, 1, 2, 3)
    assert Trapezoidal(0, 1, 2, 3).with_parameter(1, 2.5) == Trapezoidal(0, 2, 2.5, 3)
    gaussian = Gaussian(0, 1).with_parameter(1, -0.5)
    assert isinstance(gaussian, Gaussian)
    assert gaussian.sigma == 0.5
    assert Gaussian(0, 1).with_parameter(1, 0).sigma == Gaussian.MIN_SIGMA
    with pytest.raises(ValueError, match="3 parameters expected"):
        Triangular(0, 1, 2).with_parameters([0, 1])
    with pytest.raises(ValueError, match="finite"):
        Triangular(0, 1, 2).with_parameters([0, 1, math.inf])


def test_parameters_and_names():
    assert Triangular(0, 2, 6).parameters == (0, 2, 6)
    assert Trapezoidal(1, 2, 3, 5).parameter_names == ("a", "b", "c", "d")
    assert Gaussian(1, 2).parameters == (1, 2)
    assert [function.shape for function in SHAPES_OF_THE_TESTS] == ["triangular", "trapezoidal", "gaussian"]
    assert Triangular(0, 2, 6).support == (0, 6)
    assert Gaussian(1, 2).support == (-7, 9)
    assert Trapezoidal(1, 2, 3, 5).core_center == 2.5


def test_invalid_shapes_are_rejected():
    with pytest.raises(ValueError, match="left_foot <= apex <= right_foot"):
        Triangular(2, 1, 3)
    with pytest.raises(ValueError, match="left_shoulder"):
        Trapezoidal(0, 3, 2, 4)
    with pytest.raises(ValueError, match="sigma"):
        Gaussian(0, 0)
    with pytest.raises(ValueError, match="finite"):
        Gaussian(math.nan, 1)


def test_membership_functions_are_immutable():
    function = Triangular(0, 1, 2)
    with pytest.raises(AttributeError):
        function.apex = 5  # type: ignore[misc]


def test_alpha_cut_is_the_interval_where_membership_reaches_alpha():
    for function in SHAPES_OF_THE_TESTS:
        for alpha in (0.25, 0.5, 1.0):
            lower, upper = function.alpha_cut(alpha)
            assert function.evaluate(lower) == pytest.approx(alpha, abs=places(9))
            assert function.evaluate(upper) == pytest.approx(alpha, abs=places(9))
            assert function.evaluate((lower + upper) / 2) >= alpha - 1e-12
    assert Trapezoidal(1, 2, 3, 5).alpha_cut(1) == (2.0, 3.0)  # alpha = 1: the core
    for invalid in (0, -0.5, 1.5, math.nan):
        with pytest.raises(ValueError, match="alpha"):
            Triangular(0, 1, 2).alpha_cut(invalid)


def test_area_matches_numerical_integral():
    for function in SHAPES_OF_THE_TESTS:
        point_count = 200001
        lower, upper = -15.0, 15.0
        step = (upper - lower) / (point_count - 1)
        degrees = function.evaluate(lower + np.arange(point_count) * step)
        integral = float(np.sum(step * (degrees[1:] + degrees[:-1]) / 2))
        assert function.area == pytest.approx(integral, abs=places(6))


@pytest.mark.parametrize("norm", T_NORMS)
def test_t_norms_have_one_as_identity_and_s_norms_zero(norm):
    dual = dual_s_norm(norm)
    for degree in (0.0, 0.3, 0.8, 1.0):
        assert t_norm(norm, degree, 1) == pytest.approx(degree, abs=places(12))
        assert s_norm(dual, degree, 0) == pytest.approx(degree, abs=places(12))
        assert t_norm(norm, degree, 0.6) <= min(degree, 0.6) + 1e-12  # T <= min
        assert s_norm(dual, degree, 0.6) >= max(degree, 0.6) - 1e-12  # S >= max


@pytest.mark.parametrize("norm", T_NORMS)
def test_s_norm_dual_satisfies_de_morgan(norm):
    for left, right in [(0.2, 0.7), (0.5, 0.5), (0.9, 0.4)]:
        expected = 1 - t_norm(norm, 1 - left, 1 - right)
        assert s_norm(dual_s_norm(norm), left, right) == pytest.approx(expected, abs=places(12))


def test_norms_work_on_arrays_and_agree_with_the_formulas():
    left = np.array([0.0, 0.2, 0.5, 1.0])
    right = np.array([0.3, 0.9, 0.5, 0.4])
    assert t_norm("minimum", left, right) == pytest.approx([0.0, 0.2, 0.5, 0.4])
    assert t_norm("product", left, right) == pytest.approx([0.0, 0.18, 0.25, 0.4])
    assert t_norm("lukasiewicz", left, right) == pytest.approx([0.0, 0.1, 0.0, 0.4])
    assert t_norm("einstein", 0.5, 0.5) == pytest.approx(0.25 / (2 - 0.75))
    assert t_norm("drastic", left, right) == pytest.approx([0.0, 0.0, 0.0, 0.4])
    assert s_norm("maximum", left, right) == pytest.approx([0.3, 0.9, 0.5, 1.0])
    assert s_norm("probabilistic-sum", left, right) == pytest.approx([0.3, 0.92, 0.75, 1.0])
    assert s_norm("bounded-sum", left, right) == pytest.approx([0.3, 1.0, 1.0, 1.0])
    assert s_norm("einstein", 0.5, 0.5) == pytest.approx(1 / 1.25)
    assert s_norm("drastic", left, right) == pytest.approx([0.3, 1.0, 1.0, 1.0])
    assert implication("minimum", 0.4, np.array([0.2, 0.9])) == pytest.approx([0.2, 0.4])
    assert implication("product", 0.4, np.array([0.5, 1.0])) == pytest.approx([0.2, 0.4])


def test_unknown_operator_names_list_the_valid_ones():
    with pytest.raises(ValueError, match="Valid names: minimum, product"):
        t_norm("fuzzy", 0.5, 0.5)
    with pytest.raises(ValueError, match="Valid names: maximum"):
        s_norm("min", 0.5, 0.5)
    with pytest.raises(ValueError, match="Valid names: minimum, product"):
        implication("max", 0.5, 0.5)
    with pytest.raises(ValueError, match="Valid names: centroid"):
        defuzzify("median", [0.0, 1.0], [1.0, 1.0])
    assert IMPLICATIONS == ("minimum", "product")
    assert S_NORMS[1] == "probabilistic-sum"


def sample(membership, lower, upper, point_count=2001):
    """A function sampled on a uniform grid: the grid and the degrees."""
    grid = lower + (upper - lower) * np.arange(point_count) / (point_count - 1)
    return grid, np.array([membership(float(point)) for point in grid])


def test_centroid_of_trapezoid_matches_closed_form():
    function = Trapezoidal(0.2, 0.4, 0.5, 0.9)
    grid, memberships = sample(function.evaluate, 0, 1)
    # centroid of trapezoid (a, b, c, d): (d² + cd + c² − a² − ab − b²) / (3(d + c − a − b))
    expected = (0.81 + 0.45 + 0.25 - 0.04 - 0.08 - 0.16) / (3 * (0.9 + 0.5 - 0.2 - 0.4))
    assert defuzzify("centroid", grid, memberships) == pytest.approx(expected, abs=places(6))


def test_bisector_splits_area_in_half():
    function = Triangular(0, 0, 1)  # area 1/2, half-area point 1 − 1/√2
    grid, memberships = sample(function.evaluate, 0, 1)
    assert defuzzify("bisector", grid, memberships) == pytest.approx(1 - 1 / math.sqrt(2), abs=places(4))


def test_maximum_methods_use_the_plateau():
    function = Trapezoidal(0, 0.25, 0.75, 1)
    grid, memberships = sample(function.evaluate, 0, 1, 101)
    assert defuzzify("smallest-of-maximum", grid, memberships) == pytest.approx(0.25, abs=places(12))
    assert defuzzify("largest-of-maximum", grid, memberships) == pytest.approx(0.75, abs=places(12))
    assert defuzzify("mean-of-maximum", grid, memberships) == pytest.approx(0.5, abs=places(12))


@pytest.mark.parametrize("method", DEFUZZIFICATIONS)
def test_empty_set_gives_nan(method):
    grid, memberships = sample(lambda point: 0.0, 0, 1, 11)
    assert math.isnan(defuzzify(method, grid, memberships))


def test_defuzzification_checks_its_arguments():
    with pytest.raises(ValueError, match="same length"):
        defuzzify("centroid", [0.0, 1.0], [1.0])
    assert math.isnan(defuzzify("centroid", [], []))

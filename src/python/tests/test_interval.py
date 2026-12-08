"""Interval-valued data against the published examples.

The oil data of Ichino and Yaguchi, the artificial data of Sato-Ilic and Jain and the paths of a
project network with interval-valued durations. Unless a comment says otherwise the expected
values are the recomputed values of the book; the sources print them truncated to four decimals.
"""

import json
import math

import numpy as np
import pytest

import vfc
from vfc.uncertain.interval import (
    IntervalData,
    interval_stability,
    interval_tolerance,
    load_interval_data,
    normalize_interval_data,
    parse_interval_data,
    plausible_cluster_counts,
    select_from_structure,
    select_project_paths,
    stable_structure,
)
from vfc.uncertain.interval import evaluate_cluster_count as cluster_count_candidate


def places(count):
    """The tolerance of a comparison to a number of decimals (a unit test of the form ``precision: N``)."""
    return 0.5 * 10.0**-count


@pytest.fixture(scope="module")
def oils(datasets):
    return load_interval_data(datasets / "ichino_oils_interval.csv")


@pytest.fixture(scope="module")
def sato_jain(datasets):
    return load_interval_data(datasets / "sato_jain_interval.csv")


@pytest.fixture(scope="module")
def paths(datasets):
    return load_interval_data(datasets / "project_paths_interval.csv")


def classes(allotment):
    """Member sets as 1-based object numbers, sorted, for readable assertions."""
    return " | ".join(sorted(",".join(str(member + 1) for member in sorted(members)) for members in allotment.clusters))


def typical_points(allotment):
    return sorted(center + 1 for center in allotment.centers)


def point_data(table):
    return IntervalData(table, table)


# -- Reading and normalisation ---------------------------------------------------------------


def test_oil_file_is_read_as_paired_bound_columns(oils):
    assert oils.object_count == 8
    assert oils.attribute_count == 3
    assert oils.attribute_names == ("specific_gravity", "iodine_value", "saponification_value")
    assert oils.object_names[0] == "linseed"
    assert oils.lower[0, 2] == 118
    assert oils.upper[0, 2] == 196
    assert oils.lower[7, 0] == 0.858
    assert not oils.is_degenerate


def test_reader_rejects_a_lower_bound_above_the_upper_bound_and_an_odd_number_of_columns():
    with pytest.raises(ValueError, match="lower bound exceeds"):
        parse_interval_data("a_lo,a_hi\n2,1\n0,3\n")
    with pytest.raises(ValueError, match="even number"):
        parse_interval_data("a_lo,a_hi,b_lo\n1,2,3\n0,3,4\n")


def test_reader_names_attributes_after_the_header_and_numbers_them_without_one():
    named = parse_interval_data("object,height_lo,height_hi,weight_min,weight_max\nfirst,1,2,3,4\nsecond,2,3,4,5\n")
    assert named.attribute_names == ("height", "weight")
    assert named.object_names == ("first", "second")
    bare = parse_interval_data("1,2,3,4\n2,3,4,5\n")
    assert bare.attribute_names == ("a1", "a2")
    assert bare.object_names is None


def test_interval_data_validates_and_does_not_share_its_arguments():
    lower = np.array([[1.0, 2.0]])
    data = IntervalData(lower, lower + 1.0)
    lower[0, 0] = 99.0
    assert data.lower[0, 0] == 1.0
    assert data.attribute_names == ("a1", "a2")
    np.testing.assert_allclose(data.midpoints, [[1.5, 2.5]])
    with pytest.raises(ValueError, match="same shape"):
        IntervalData(np.zeros((2, 2)), np.zeros((2, 3)))
    with pytest.raises(ValueError, match="One name per attribute"):
        IntervalData(np.zeros((2, 2)), np.zeros((2, 2)), attribute_names=("only",))
    with pytest.raises(ValueError, match="finite"):
        IntervalData(np.array([[np.nan]]), np.array([[1.0]]))


def test_oil_data_joint_normalisation(oils):
    # Source report (interval section, test vector): x1 and x8 after the joint normalisation.
    normalized = normalize_interval_data(oils)
    linseed = [0.9351, 1.0, 0.7738, 0.9762, 0.0, 0.9286]
    hog_fat = [0.0, 0.0779, 0.0774, 0.2202, 0.8571, 1.0]
    for attribute in range(3):
        assert normalized.lower[0, attribute] == pytest.approx(linseed[2 * attribute], abs=places(4))
        assert normalized.upper[0, attribute] == pytest.approx(linseed[2 * attribute + 1], abs=places(4))
        assert normalized.lower[7, attribute] == pytest.approx(hog_fat[2 * attribute], abs=places(4))
        assert normalized.upper[7, attribute] == pytest.approx(hog_fat[2 * attribute + 1], abs=places(4))


def test_scaling_names_are_validated(oils):
    with pytest.raises(ValueError, match="minmax, max, none"):
        normalize_interval_data(oils, "unit")
    assert normalize_interval_data(oils, "none") is oils


# -- Tolerances ------------------------------------------------------------------------------


def test_oil_cross_bound_squared_euclidean_tolerance_keeps_its_diagonal(oils):
    tolerance = interval_tolerance(oils, "squared-euclidean")
    perilla = [0.8608, 0.9959, 0.8784, 0.8955, 0.8160, 0.8243, 0.4516, 0.4908]
    hog_fat = [0.3854, 0.4908, 0.7980, 0.7530, 0.8185, 0.8158, 0.9873, 0.9922]
    diagonal = [0.8488, 0.9959, 0.9968, 0.9973, 0.9996, 0.9967, 0.9949, 0.9922]
    for column in range(8):
        assert tolerance[1, column] == pytest.approx(perilla[column], abs=places(4))
        assert tolerance[7, column] == pytest.approx(hog_fat[column], abs=places(4))
        assert tolerance[column, column] == pytest.approx(diagonal[column], abs=places(4))


def test_ju_yuan_tolerance_row_of_sesame(oils):
    tolerance = interval_tolerance(oils, "juyuan", lam=2.0)
    sesame = [0.6443, 0.6821, 0.9472, 1, 0.8888, 0.8992, 0.5085, 0.5083]
    for column in range(8):
        assert tolerance[3, column] == pytest.approx(sesame[column], abs=places(4))


@pytest.mark.parametrize(
    "measure",
    [
        "burillo-bustince",
        "hausdorff",
        "ju-yuan",
        "squared-euclidean",
        "euclidean",
        "squared-euclidean-matching",
        "euclidean-matching",
    ],
)
def test_tolerances_are_symmetric_in_the_unit_interval_and_reflexive_except_the_cross_bound_forms(oils, measure):
    tolerance = interval_tolerance(oils, measure)
    normalized = normalize_interval_data(oils)
    assert tolerance.shape == (8, 8)
    assert (tolerance == tolerance.T).all()
    assert tolerance.min() >= 0.0
    assert tolerance.max() <= 1.0
    if measure not in ("squared-euclidean", "euclidean"):
        assert (np.diagonal(tolerance) == 1.0).all()
        return
    # d(x, x) = (1/2m) * sum over the attributes of (upper - lower)^2
    widths = ((normalized.upper - normalized.lower) ** 2).sum(axis=1)
    self_distance = widths / (2.0 * oils.attribute_count)
    expected = 1.0 - self_distance if measure == "squared-euclidean" else 1.0 - np.sqrt(self_distance)
    np.testing.assert_allclose(np.diagonal(tolerance), expected, rtol=0, atol=places(12))


def test_measure_names_have_aliases_and_are_validated(oils):
    for alias, name in [
        ("bb", "burillo-bustince"),
        ("sqeuclid", "squared-euclidean"),
        ("euclid", "euclidean"),
        ("sqeuclid-matching", "squared-euclidean-matching"),
        ("euclid-matching", "euclidean-matching"),
        ("JuYuan", "ju-yuan"),
    ]:
        assert (interval_tolerance(oils, alias) == interval_tolerance(oils, name)).all()
    with pytest.raises(ValueError, match="Valid names: bb, hausdorff"):
        interval_tolerance(oils, "manhattan")
    with pytest.raises(ValueError, match="λ"):
        interval_tolerance(oils, "ju-yuan", lam=0.5)


def test_degenerate_intervals_give_the_tolerance_of_the_point_data(sato_jain):
    lower = sato_jain.lower.copy()
    degenerate = point_data(lower)
    assert degenerate.is_degenerate

    point_tolerance = vfc.build_tolerance(lower, distance="squared-euclidean", normalization="minmax")
    tolerance = interval_tolerance(degenerate, "squared-euclidean")
    np.testing.assert_allclose(tolerance, point_tolerance, rtol=0, atol=places(12))


# -- Stability of the clustering structure ---------------------------------------------------


def test_oil_structure_is_unstable_with_separately_normalised_bounds(oils):
    stability = interval_stability(oils)
    assert stability.structure == "unstable"

    assert stability.lower.cluster_count == 2
    assert stability.lower.alpha == pytest.approx(0.789977, abs=places(6))
    assert classes(stability.lower.allotment) == "1 | 2,3,4,5,6,7,8"

    assert stability.upper.cluster_count == 3
    assert stability.upper.alpha == pytest.approx(0.949632, abs=places(6))
    assert classes(stability.upper.allotment) == "1,2 | 3,4,5,6 | 7,8"


def test_oil_structure_with_the_printed_joint_normalisation(oils):
    # Open point of the source report: with the joint normalisation both matrices give c = 3,
    # the structure would be quasi-stable, contradicting Fig. 1 of the source.
    stability = interval_stability(oils, bound_normalization="joint")
    assert stability.structure == "quasi-stable"
    assert stability.lower.alpha == pytest.approx(0.902872, abs=places(6))
    assert classes(stability.lower.allotment) == "1 | 2,3,4,5,6 | 7,8"
    assert stability.upper.alpha == pytest.approx(0.987618, abs=places(6))
    assert classes(stability.upper.allotment) == "1,2 | 3,4,5,6 | 7,8"


def test_degenerate_interval_data_have_a_stable_structure(oils):
    stability = interval_stability(point_data(oils.lower))
    assert stability.structure == "stable"


def test_stability_uses_a_given_clusterer_instead_of_dafc_tc(oils):
    seen = []

    def clusterer(table):
        seen.append(table.shape)
        return vfc.dpafc(vfc.build_tolerance(table, distance="euclidean", normalization="none"))

    stability = interval_stability(oils, clusterer=clusterer)
    assert seen == [(8, 3), (8, 3)]
    assert stability.lower.cluster_count >= 2


def test_stability_reports_a_clusterer_that_finds_nothing(oils):
    with pytest.raises(RuntimeError, match="lower bounds"):
        interval_stability(oils, clusterer=lambda table: [])


@pytest.mark.parametrize(
    ("norm", "degrees", "expected_counts"),
    [
        ("max", [1.0, 1.0, 0.8, 0.6, 0.4], (2, 3, 4)),
        ("probsum", [1.0, 1.0, 0.933, 0.8, 0.6], (2, 3, 4, 5)),
        ("boundedsum", [1.0, 1.0, 1.0, 1.0, 0.733], (2, 3, 4, 5)),
    ],
)
def test_oil_possibility_of_the_numbers_of_clusters(oils, norm, degrees, expected_counts):
    plausible = plausible_cluster_counts(interval_stability(oils), 8, norm=norm)
    assert plausible.level == pytest.approx(0.789977, abs=places(6))
    for count in range(2, 7):
        assert plausible.possibility[count] == pytest.approx(degrees[count - 2], abs=places(3))
    assert plausible.counts == expected_counts


def test_plausible_counts_from_pairs_and_validation():
    plausible = plausible_cluster_counts([(2, 0.79), (3, 0.95)], 8)
    assert plausible.counts == (2, 3, 4)
    assert plausible.level == 0.79
    with pytest.raises(ValueError, match="S-norm"):
        plausible_cluster_counts([(2, 0.5)], 8, norm="min")
    with pytest.raises(ValueError, match="number of objects"):
        plausible_cluster_counts([(2, 0.5)])
    with pytest.raises(ValueError, match="three objects"):
        plausible_cluster_counts([(2, 0.5)], 2)
    with pytest.raises(ValueError, match="At least one"):
        plausible_cluster_counts([], 8)


# -- The stable clustering structure ---------------------------------------------------------


def test_oil_stable_structure_with_the_cross_bound_squared_euclidean_measure(oils):
    result = stable_structure(oils, measure="squared-euclidean")
    assert result.plausible.counts == (2, 3, 4)
    assert [candidate.cluster_count for candidate in result.candidates] == [2, 3, 4]
    assert result.candidates[0].is_admissible
    assert result.candidates[1].is_admissible

    two = result.candidates[0]
    assert two.validity == pytest.approx(0.4568, abs=places(4))
    assert two.allotment.alpha == pytest.approx(0.818499, abs=places(6))  # printed 0.8184 (truncated)
    assert two.allotment.score == pytest.approx(0.186656, abs=places(6))
    assert classes(two.allotment) == "1,2,3,4,6 | 5,7,8"
    assert typical_points(two.allotment) == [2, 8]

    three = result.candidates[1]
    assert three.validity == pytest.approx(0.3281, abs=places(4))
    assert three.allotment.alpha == pytest.approx(0.831375, abs=places(6))
    assert three.allotment.score == pytest.approx(0.343538, abs=places(6))
    assert classes(three.allotment) == "1,2 | 3,4,5,6 | 7,8"
    assert typical_points(three.allotment) == [1, 6, 8]

    assert result.selected is two.allotment
    # camellia oil: membership in the second cluster equal to the threshold; similarity to x2 0.8160
    animal_cluster = two.allotment.centers.index(7)
    assert two.allotment.membership[4, animal_cluster] == pytest.approx(0.8185, abs=places(4))
    assert result.tolerance[4, 1] == pytest.approx(0.8160, abs=places(4))


def test_oil_cross_bound_squared_euclidean_measure_admits_no_four_clusters(oils):
    # The bound w is the number of objects shared by the clusters of an allotment, and two typical
    # points never lie in each other's clusters. Under this reading the oil data admit no allotment
    # among four clusters for the squared Euclidean measure. The value V_QMF = 0.4451 of the source
    # belongs to the typical points x2, x6, x7, x8 at alpha = 0.831375, where x7 and x8 lie in each
    # other's clusters and five objects are shared: it needs w as a bound on each pairwise intersection.
    result = stable_structure(oils, measure="squared-euclidean")
    four = result.candidates[2]
    assert four.cluster_count == 4
    assert four.allotment is None
    assert not four.is_admissible


def test_oil_stable_structure_with_the_ju_yuan_measure(oils):
    result = stable_structure(oils, measure="ju-yuan", lam=2.0)
    two = result.candidates[0]
    assert two.is_admissible
    assert two.validity == pytest.approx(0.5221, abs=places(4))
    assert two.allotment.alpha == pytest.approx(0.585281, abs=places(6))  # printed 0.5852 (truncated)
    assert two.allotment.score == pytest.approx(0.633627, abs=places(6))
    assert classes(two.allotment) == "1,2,3,4,5,6 | 7,8"
    assert typical_points(two.allotment) == [4, 8]
    assert not result.candidates[1].is_unique  # c = 3: maximiser not unique
    assert not result.candidates[2].is_unique  # c = 4: maximiser not unique
    assert result.selected is two.allotment


def test_oil_stable_structure_with_the_hausdorff_measure(oils):
    result = stable_structure(oils, measure="hausdorff")
    two = result.candidates[0]
    assert two.validity == pytest.approx(0.5704, abs=places(4))
    assert two.allotment.alpha == pytest.approx(0.524338, abs=places(6))
    assert classes(two.allotment) == "1 | 2,3,4,5,6,7,8"
    assert typical_points(two.allotment) == [1, 6]

    three = result.candidates[1]
    assert three.is_admissible
    assert three.validity == pytest.approx(0.5005, abs=places(4))
    assert three.allotment.alpha == pytest.approx(0.569653, abs=places(6))
    assert typical_points(three.allotment) == [1, 3, 8]

    assert not result.candidates[2].is_unique
    assert result.selected is two.allotment


def test_oil_printed_matching_bound_form_does_not_reproduce_the_published_allotment(oils):
    # Source report, open point 1: the printed form gives alpha* = 0.910043 and {x1, x2}, {x3..x8}.
    tolerance = interval_tolerance(oils, "squared-euclidean-matching")
    candidate = cluster_count_candidate(tolerance, 2)
    assert candidate.allotment.alpha == pytest.approx(0.910043, abs=places(6))
    assert classes(candidate.allotment) == "1,2 | 3,4,5,6,7,8"
    assert typical_points(candidate.allotment) == [1, 5]


def test_given_cluster_counts_replace_the_plausible_ones(oils):
    result = stable_structure(oils, cluster_counts=[3, 2, 3])
    assert result.stability is None
    assert result.plausible is None
    assert [candidate.cluster_count for candidate in result.candidates] == [2, 3]
    assert result.selected is result.candidates[0].allotment


def test_selection_by_the_smallest_validity_and_a_given_stability(oils):
    stability = interval_stability(oils)
    largest = stable_structure(oils, stability=stability)
    smallest = stable_structure(oils, stability=stability, validity_direction="min")
    assert largest.stability is stability
    assert smallest.selected.cluster_count == 3  # V_QMF is 0.3281 for c = 3 and 0.4568 for c = 2


def test_options_of_the_structure_are_validated(oils):
    with pytest.raises(ValueError, match="validity measure"):
        stable_structure(oils, validity="rmse")
    with pytest.raises(ValueError, match="validity direction"):
        stable_structure(oils, validity_direction="up")
    with pytest.raises(ValueError, match="bound normalisation"):
        stable_structure(oils, bound_normalization="split")
    with pytest.raises(ValueError, match="form of the leap"):
        interval_stability(oils, leap="sum")


def test_stable_structure_does_not_modify_the_data(oils):
    lower, upper = oils.lower.copy(), oils.upper.copy()
    stable_structure(oils)
    assert (oils.lower == lower).all()
    assert (oils.upper == upper).all()


# -- Sato-Ilic and Jain ----------------------------------------------------------------------


def test_sato_jain_structure_is_quasi_stable(sato_jain):
    # Normalisation by the maximum (jointly over both bounds), normalised Euclidean distance. The
    # printed thresholds 0.6853 and 0.8151 could not be reproduced; the book's recomputation gives
    # 0.8377 for both.
    stability = interval_stability(sato_jain, bound_normalization="joint", scaling="max", distance="euclidean")
    assert stability.structure == "quasi-stable"
    for bound in stability.bounds:
        assert bound.cluster_count == 2
        assert bound.alpha == pytest.approx(0.8377, abs=places(4))
        assert classes(bound.allotment) == "1,2,3,4 | 5,6,7,8"

    def prototype_of(bound, member):
        index = next(index for index, members in enumerate(bound.allotment.clusters) if member in members)
        return bound.prototypes[index]

    assert prototype_of(stability.lower, 0) == pytest.approx((11.5, 2.75, 3.25), abs=1e-12)
    assert prototype_of(stability.upper, 0) == pytest.approx((11.5, 2.75, 3.25), abs=1e-12)
    assert prototype_of(stability.lower, 4) == pytest.approx((3.75, 9.5, 1.5), abs=1e-12)
    assert prototype_of(stability.upper, 4) == pytest.approx((9.5, 9.5, 10.0), abs=1e-12)


@pytest.mark.parametrize(
    ("measure", "printed_alpha", "second_height"),
    [
        # Values as printed (Viattchenin 2013, sec. 3.4.2), truncated to five decimals there.
        ("ju-yuan", 0.57507, 1.0),
        ("euclidean", 0.52647, 0.64035),
    ],
)
def test_sato_jain_interval_objects_with_dafc_2(sato_jain, measure, printed_alpha, second_height):
    tolerance = interval_tolerance(sato_jain, measure, lam=2.0, scaling="max")
    candidate = cluster_count_candidate(tolerance, 2)
    assert candidate.is_admissible
    allotment = candidate.allotment
    assert printed_alpha <= allotment.alpha <= printed_alpha + 1e-5
    assert classes(allotment) == "1,2,3,4 | 5,6,7,8"
    assert typical_points(allotment) == [1, 5]
    second = allotment.centers.index(4)
    assert allotment.membership[4, second] == pytest.approx(second_height, abs=places(5))


# -- Paths of a project network --------------------------------------------------------------


@pytest.mark.parametrize(
    ("measure", "upper_triangle"),
    [
        ("burillo-bustince", [0.4015, 0.3965, 0.2704, 0.4641, 0.3252, 0.4516]),
        ("hausdorff", [0.2929, 0.2929, 0.1633, 0.3675, 0.2254, 0.3675]),
        ("ju-yuan", [0.4195, 0.4127, 0.2843, 0.4770, 0.3361, 0.4609]),
        ("euclidean", [0.3976, 0.3926, 0.2704, 0.4395, 0.3089, 0.4295]),
    ],
)
def test_path_tolerances(paths, measure, upper_triangle):
    tolerance = interval_tolerance(paths, measure)
    position = 0
    for row in range(4):
        for column in range(row + 1, 4):
            assert tolerance[row, column] == pytest.approx(upper_triangle[position], abs=places(4))
            position += 1
    if measure == "euclidean":
        assert [round(float(tolerance[row, row]), 4) for row in range(4)] == [0.9038, 0.7936, 0.8035, 0.8239]


def test_path_structure_is_quasi_stable_with_separately_normalised_bounds(paths):
    stability = interval_stability(paths)
    assert stability.structure == "quasi-stable"
    for bound in stability.bounds:
        assert bound.alpha == pytest.approx(0.6, abs=1e-12)
        assert classes(bound.allotment) == "1 | 2,3,4"


def test_path_structure_is_unstable_with_the_joint_normalisation(paths):
    # Source report, open point 3: c = 3 on the lower bounds at alpha = 0.8256, c = 2 on the upper ones.
    stability = interval_stability(paths, bound_normalization="joint")
    assert stability.structure == "unstable"
    assert stability.lower.alpha == pytest.approx(0.8256, abs=places(4))
    assert classes(stability.lower.allotment) == "1 | 2,3 | 4"
    assert stability.upper.cluster_count == 2


@pytest.mark.parametrize(
    (
        "measure",
        "alpha",
        "linear_first",
        "linear_second",
        "quadratic_first",
        "quadratic_second",
        "density_first",
        "density_second",
    ),
    [
        # Table 3 of the source, truncated there; the six-decimal values of the source report,
        # the thresholds recomputed.
        ("burillo-bustince", 0.4516, 0.0, 0.610429, 0.0, 0.747690, 1.0, 0.638548),
        ("hausdorff", 0.3675, 0.0, 0.490059, 0.0, 0.600198, 1.0, 0.578363),
        ("ju-yuan", 0.4609, 0.0, 0.625223, 0.0, 0.765852, 1.0, 0.645945),
        ("euclidean", 0.4295, 0.1923, 0.710322, 0.1923, 0.744967, 0.9038, 0.557500),
    ],
)
def test_path_selection_keeps_the_isolated_path(
    paths,
    measure,
    alpha,
    linear_first,
    linear_second,
    quadratic_first,
    quadratic_second,
    density_first,
    density_second,
):
    selection = select_project_paths(paths, measure=measure)
    assert selection.structure.plausible.counts == (2,)
    allotment = selection.allotment
    assert allotment.alpha == pytest.approx(alpha, abs=places(4))
    assert classes(allotment) == "1 | 2,3,4"
    assert typical_points(allotment) == [1, 3]

    first, second = allotment.centers.index(0), allotment.centers.index(2)
    assert selection.indices[first].linear_fuzziness == pytest.approx(linear_first, abs=places(4))
    assert selection.indices[first].quadratic_fuzziness == pytest.approx(quadratic_first, abs=places(4))
    assert selection.indices[first].density == pytest.approx(density_first, abs=places(4))
    assert selection.indices[second].linear_fuzziness == pytest.approx(linear_second, abs=places(6))
    assert selection.indices[second].quadratic_fuzziness == pytest.approx(quadratic_second, abs=places(6))
    assert selection.indices[second].density == pytest.approx(density_second, abs=places(6))

    assert selection.selected_paths == (0,)
    for rule in ("lmf", "qmf"):
        assert select_from_structure(selection.structure, rule).selected_paths == (0,)


def test_path_selection_with_the_printed_matching_bound_form_differs_from_the_published_table(paths):
    # Source report: the printed form gives alpha* = 0.6122, I_L = 0.5112, I_Q = 0.6261, D = 0.7444
    # for the second cluster, not Table 3 of the source.
    selection = select_project_paths(paths, measure="euclid-matching")
    allotment = selection.allotment
    assert allotment.alpha == pytest.approx(0.6122, abs=places(4))
    assert typical_points(allotment) == [1, 3]
    second = allotment.centers.index(2)
    assert selection.indices[second].linear_fuzziness == pytest.approx(0.5112, abs=places(4))
    assert selection.indices[second].quadratic_fuzziness == pytest.approx(0.6261, abs=places(4))
    assert selection.indices[second].density == pytest.approx(0.7444, abs=places(4))


def test_path_selection_rule_names_and_failures(paths):
    with pytest.raises(ValueError, match="Valid names: density, lmf, qmf"):
        select_project_paths(paths, rule="smallest")
    structure = stable_structure(paths, cluster_counts=[4])
    assert structure.selected is None
    with pytest.raises(ValueError, match="no selected allotment"):
        select_from_structure(structure)
    with pytest.raises(RuntimeError, match="No admissible allotment"):
        select_project_paths(paths, cluster_counts=[4])


def test_leap_form_matters_for_the_oil_lower_bounds(oils):
    # The difference form of the leap heuristic does not give the published c = 2 on X^min.
    difference = interval_stability(oils, leap="difference")
    assert difference.lower.cluster_count != 2


# -- Reproduction of the archived run --------------------------------------------------------


def test_oil_dafc2_reproduces_the_archived_results(datasets):
    archive = json.loads((datasets.parent / "results" / "reproduction" / "oils_dafc2_interval.json").read_text())
    tolerance = interval_tolerance(load_interval_data(datasets / "ichino_oils_interval.csv"))
    ranking = vfc.dafc(tolerance, 2)

    assert len(ranking) == archive["resultCount"]
    assert len(archive["results"]) == archive["resultCount"]
    for found, archived in zip(ranking, archive["results"], strict=True):
        assert found.cluster_count == archived["clusterCount"]
        assert found.alpha == pytest.approx(archived["alpha"], abs=1e-12)
        assert found.score == pytest.approx(archived["score"], abs=1e-9)
        assert list(found.centers) == archived["centers"]
        assert [list(members) for members in found.clusters] == archived["clusters"]
        assert math.isfinite(found.score)

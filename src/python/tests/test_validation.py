"""External validation against known classes, D-AFC(u) and the validity measures of an allotment."""

import numpy as np
import pytest

import vfc
from vfc.io import parse_data


def approx_places(expected, places):
    return pytest.approx(expected, abs=0.5 * 10.0**-places)


def one_based(indices):
    return [index + 1 for index in indices]


def make_allotment(centers, clusters, object_count, score=1.0, alpha=0.5):
    return vfc.Allotment(
        alpha=alpha,
        centers=tuple(centers),
        clusters=tuple(tuple(members) for members in clusters),
        membership=np.zeros((object_count, len(centers))),
        score=score,
        criterion="F1",
    )


# --- labelled data ---------------------------------------------------------------------------------


def test_text_labels_are_detected_in_the_last_column():
    dataset = parse_data("x,y,class\n0.1,0.2,setosa\n0.3,0.4,setosa\n0.9,0.8,virginica\n")

    assert dataset.values.shape == (3, 2)  # x and y only
    assert len(dataset.class_names) == 2  # setosa, virginica
    assert list(dataset.labels) == [0, 0, 1]


def test_integer_labels_are_detected_by_the_header():
    dataset = parse_data("class,f1,f2\n1,0.1,0.2\n1,0.3,0.1\n2,0.9,0.8\n")

    assert dataset.values.shape == (3, 2)  # f1 and f2 only
    assert len(dataset.class_names) == 2


def test_data_without_labels_have_none():
    dataset = parse_data("x,y\n0.1,0.2\n0.9,0.8\n")

    assert dataset.labels is None
    assert not dataset.has_labels


def test_text_column_without_header_is_detected_as_labels():
    dataset = parse_data("0.1,0.2,A\n0.3,0.4,A\n0.9,0.8,B\n")

    assert dataset.values.shape[1] == 2
    assert len(dataset.class_names) == 2


# --- external validation ---------------------------------------------------------------------------

PERFECT_LABELS = [0, 0, 0, 1, 1, 1]
CLASS_NAMES = ["A", "B"]


@pytest.fixture
def perfect_allotment():
    return make_allotment([0, 3], [[0, 1, 2], [3, 4, 5]], 6)


def test_perfect_match_gives_all_indices_near_one(perfect_allotment):
    result = vfc.external_validation(perfect_allotment, PERFECT_LABELS, CLASS_NAMES)

    assert result.purity == approx_places(1.0, 6)
    assert result.rand_index == approx_places(1.0, 6)
    assert result.adjusted_rand_index == approx_places(1.0, 6)
    assert result.normalized_mutual_information == approx_places(1.0, 4)
    assert result.fowlkes_mallows == approx_places(1.0, 6)


def test_perfect_match_gives_the_majority_classes(perfect_allotment):
    result = vfc.external_validation(perfect_allotment, PERFECT_LABELS, CLASS_NAMES)

    assert result.majority_name[0] == "A"
    assert result.majority_name[1] == "B"
    assert result.majority_class == (0, 1)


def test_single_cluster_has_the_purity_of_the_larger_class():
    single_cluster = make_allotment([0], [[0, 1, 2, 3, 4, 5]], 6, score=0.5, alpha=0.1)

    result = vfc.external_validation(single_cluster, PERFECT_LABELS, CLASS_NAMES)

    # purity = max(3, 3) / 6 = 0.5
    assert result.purity == approx_places(0.5, 4)


def test_all_indices_of_a_mixed_clustering_are_in_range():
    # cluster 0 gets the objects 0, 1, 2, 3 (mixed), cluster 1 gets 4 and 5
    mixed = make_allotment([0, 4], [[0, 1, 2, 3], [4, 5]], 6, score=0.8)

    result = vfc.external_validation(mixed, PERFECT_LABELS, CLASS_NAMES)

    assert 0.0 <= result.purity <= 1.0
    assert 0.0 <= result.rand_index <= 1.0
    assert -0.5 <= result.adjusted_rand_index <= 1.0  # ARI can be slightly negative
    assert 0.0 <= result.normalized_mutual_information <= 1.0
    assert 0.0 <= result.fowlkes_mallows <= 1.0


# --- D-AFC(u) --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("max_size", "alpha", "intersections", "typical_points", "criterion_value"),
    [
        # u, alpha*, w*, typical points (1-based), F1
        (3, 0.6, 1, [3, 5, 6, 9, 10, 11, 13, 15], 2.366667),
        (4, 0.6, 1, [3, 4, 5, 6, 10, 11, 13], 2.016667),
        (5, 0.4, 1, [6, 12, 14, 15], 1.303333),
        (6, 0.4, 0, [2, 6, 10, 15], 1.45),
        (8, 0.4, 0, [2, 6, 10, 15], 1.45),
    ],
)
def test_tamura_portraits_reproduce_the_published_allotments(
    tamura_tolerance, max_size, alpha, intersections, typical_points, criterion_value
):
    best = vfc.dafc_u(tamura_tolerance, max_size).best

    assert best.alpha == approx_places(alpha, 12)
    assert best.intersection_count == intersections
    assert one_based(best.centers) == typical_points
    assert best.score == approx_places(criterion_value, 6)
    assert all(len(members) <= max_size for members in best.clusters)


def test_tamura_portraits_with_two_objects_per_cluster_have_no_allotment(tamura_tolerance):
    assert len(vfc.dafc_u(tamura_tolerance, 2)) == 0


@pytest.mark.parametrize(
    ("max_size", "alpha", "sizes"),
    [
        (4, 119.0 / 128.0, (4, 4, 4, 4)),
        (5, 263.0 / 288.0, (5, 3, 3, 5)),
        (9, 263.0 / 288.0, (5, 3, 3, 5)),
    ],
)
def test_sneath_sokal_reproduces_the_published_allotments(sneath_sokal_tolerance, max_size, alpha, sizes):
    best = vfc.dafc_u(sneath_sokal_tolerance, max_size).best

    assert best.alpha == approx_places(alpha, 12)
    assert best.intersection_count == 0
    assert best.sizes == sizes


@pytest.mark.parametrize("tolerance_name", ["tamura_tolerance", "sneath_sokal_tolerance"])
def test_large_enough_bound_gives_the_principal_allotment(request, tolerance_name):
    tolerance = request.getfixturevalue(tolerance_name)
    principal = vfc.dpafc(tolerance).best

    best = vfc.dafc_u(tolerance, tolerance.shape[0] - 1).best

    assert best.alpha == principal.alpha
    assert best.centers == principal.centers
    assert best.score == principal.score


def test_bound_not_below_the_number_of_objects_is_rejected(tamura_tolerance):
    with pytest.raises(ValueError):
        vfc.dafc_u(tamura_tolerance, 16)


# --- validity measures -----------------------------------------------------------------------------


def test_sneath_sokal_cluster_indices_equal_the_published_table(sneath_sokal_tolerance):
    # The allotment of D-AFC(5): clusters of 5, 3, 3 and 5 objects.
    best = vfc.dafc_u(sneath_sokal_tolerance, 5).best

    measures = vfc.allotment_measures(best)

    linear = [0.07743056, 0.05671297, 0.04456019, 0.06875000]
    quadratic = [0.09997046, 0.07734306, 0.05783274, 0.08579271]
    density = [0.96128472, 0.97164352, 0.97771991, 0.96562500]
    for cluster in range(4):
        assert measures.clusters[cluster].linear_fuzziness == pytest.approx(linear[cluster], abs=1.1e-8)
        assert measures.clusters[cluster].quadratic_fuzziness == pytest.approx(quadratic[cluster], abs=1.1e-8)
        assert measures.clusters[cluster].density == pytest.approx(density[cluster], abs=1.1e-8)
    assert measures.linear_fuzziness == approx_places(0.247454, 6)
    assert measures.quadratic_fuzziness == approx_places(0.320939, 6)
    assert measures.separation_compactness == approx_places(0.055874, 6)


@pytest.mark.parametrize(
    ("max_size", "linear", "quadratic", "separation"),
    [
        # u, V_LMF, V_QMF, V_MSC on Tamura's portraits
        (3, 1.666667, 2.257210, 1.095833),
        (5, 1.800000, 2.198080, 0.725833),
        (6, 1.620000, 2.019758, 0.362500),
    ],
)
def test_tamura_portraits_measures(tamura_tolerance, max_size, linear, quadratic, separation):
    best = vfc.dafc_u(tamura_tolerance, max_size).best

    measures = vfc.allotment_measures(best)

    assert measures.linear_fuzziness == approx_places(linear, 6)
    assert measures.quadratic_fuzziness == approx_places(quadratic, 6)
    assert measures.separation_compactness == approx_places(separation, 6)
    assert measures.value("lmf") == measures.linear_fuzziness
    assert measures.value("qmf") == measures.quadratic_fuzziness
    assert measures.value("msc") == measures.separation_compactness

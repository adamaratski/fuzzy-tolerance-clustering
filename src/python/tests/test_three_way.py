"""Three-way data: reading, normalisation, the generalised distances and the tolerance."""

from __future__ import annotations

import json

import numpy as np
import pytest

import vfc
from vfc.uncertain.three_way import (
    ThreeWayData,
    load_three_way_data,
    normalize_three_way,
    parse_three_way_data,
    three_way_distances,
    three_way_tolerance,
)


def approx_places(expected, places):
    """Equality up to the given number of decimal places."""
    return pytest.approx(expected, abs=0.5 * 10.0**-places)


@pytest.fixture
def sato_sato(datasets):
    return load_three_way_data(datasets / "sato_sato_threeway.csv")


def best_allotment(tolerance, cluster_count):
    ranking = vfc.dafc(tolerance, cluster_count)
    assert len(ranking) > 0
    return ranking[0]


def carriers(allotment):
    """The clusters as sorted lists of numbers of objects counted from one, ordered by their first."""
    return sorted(sorted(member + 1 for member in members) for members in allotment.clusters)


# --- the data and their normalisation ---------------------------------------------------------------


def test_sato_sato_file_has_thirty_eight_boys_four_attributes_three_ages(sato_sato):
    assert (sato_sato.object_count, sato_sato.attribute_count, sato_sato.situation_count) == (38, 4, 3)
    assert sato_sato.attribute_names == ("height", "weight", "chest_girth", "sitting_height")
    assert sato_sato.situation_names == ("13", "14", "15")
    # boy 32 at 14 and 15
    assert tuple(sato_sato.values[31, :, 1]) == (151.0, 42.0, 74.0, 77.0)
    assert tuple(sato_sato.values[31, :, 2]) == (159.0, 48.0, 79.0, 82.0)


def test_minmax_normalisation_of_the_thirteenth_boy_matches_table_3_7(sato_sato):
    # object 13 after the min-max normalisation, rows are the situations
    expected = np.array(
        [
            [0.2286, 0.1897, 0.2857, 0.2273],
            [0.5143, 0.2931, 0.4048, 0.4091],
            [0.6857, 0.3621, 0.5000, 0.5455],
        ]
    )

    normalized = normalize_three_way(sato_sato, "minmax")

    assert pytest.approx(expected, abs=0.5e-4) == normalized.values[12].T


def test_max_normalisation_of_the_thirteenth_boy_matches_table_3_6(sato_sato):
    expected = np.array(
        [
            [0.8457, 0.4659, 0.7059, 0.8211],
            [0.9029, 0.5341, 0.7549, 0.8632],
            [0.9371, 0.5795, 0.7941, 0.8947],
        ]
    )

    normalized = normalize_three_way(sato_sato, "max")

    assert pytest.approx(expected, abs=0.5e-4) == normalized.values[12].T


def test_normalisation_takes_the_extremes_over_all_objects_and_situations_jointly():
    data = ThreeWayData(np.array([[[0.0, 10.0]], [[5.0, 20.0]]]))

    normalized = normalize_three_way(data, "minmax")

    assert normalized.values[:, 0, :] == pytest.approx(np.array([[0.0, 0.5], [0.25, 1.0]]), abs=1e-12)
    assert np.array_equal(normalize_three_way(data, "none").values, data.values)
    with pytest.raises(ValueError, match="Valid names: minmax, max, none"):
        normalize_three_way(data, "zscore")


def test_functions_do_not_modify_their_argument():
    values = np.array([[[0.0, 1.0]], [[1.0, 1.0]]])
    original = values.copy()
    data = ThreeWayData(values)

    normalize_three_way(data)
    three_way_distances(data)
    three_way_tolerance(data)
    values[0, 0, 0] = 7.0  # the data keep their own copy

    assert np.array_equal(data.values, original)
    assert not data.values.flags.writeable


def test_data_validate_their_arguments():
    data = ThreeWayData(np.zeros((2, 3, 4)))
    assert data.object_names == ("x1", "x2")
    assert data.attribute_names == ("a1", "a2", "a3")
    assert data.situation_names == ("s1", "s2", "s3", "s4")
    with pytest.raises(ValueError, match="at least one object"):
        ThreeWayData(np.zeros((0, 3, 4)))
    with pytest.raises(ValueError, match="objects by attributes by situations"):
        ThreeWayData(np.zeros((3, 4)))
    with pytest.raises(ValueError, match="Object 1, attribute 1, situation 2: the value must be finite"):
        ThreeWayData(np.array([[[0.0, np.inf]]]))
    with pytest.raises(ValueError, match="One name per situation"):
        ThreeWayData(np.zeros((2, 3, 4)), situation_names=("only",))


# --- the generalised distances ----------------------------------------------------------------------


def test_generalised_distances_on_a_small_case_match_hand_computation():
    # one attribute, two situations: x1 = (0, 1), x2 = (1, 1)
    # pairs for (x1, x2): |0-1|, |0-1|, |1-1|, |1-1|, so Hamming 2/4 and squared 2/4
    # pairs for (x1, x1): |0-0|, |0-1|, |1-0|, |1-1|, so 2/4: the self-distance is not 0
    data = ThreeWayData(np.array([[[0.0, 1.0]], [[1.0, 1.0]]]))

    hamming = three_way_distances(data, "hamming")
    squared = three_way_distances(data, "squared-euclidean")
    euclidean = three_way_distances(data, "euclidean")

    assert hamming[0, 1] == approx_places(0.5, 12)
    assert squared[0, 1] == approx_places(0.5, 12)
    assert euclidean[0, 1] == approx_places(np.sqrt(0.5), 12)
    assert hamming[0, 0] == approx_places(0.5, 12)
    assert hamming[1, 1] == approx_places(0.0, 12)
    assert np.array_equal(hamming, hamming.T)

    tolerance = three_way_tolerance(data, normalization="none")
    assert tolerance[0, 0] == 1.0
    assert tolerance[0, 1] == approx_places(0.5, 12)
    relation = three_way_tolerance(data, normalization="none", keep_self_similarity=True)
    assert relation[0, 0] == approx_places(0.5, 12)
    assert relation[1, 1] == approx_places(1.0, 12)


def test_generalised_distances_for_one_situation_are_the_usual_distances():
    # S = 1: the usual normalised Hamming and (squared) Euclidean distances
    data = ThreeWayData(np.array([[[0.2], [0.9]], [[0.6], [0.4]]]))

    assert three_way_distances(data, "hamming")[0, 1] == approx_places((0.4 + 0.5) / 2, 12)
    assert three_way_distances(data, "squared-euclidean")[0, 1] == approx_places((0.16 + 0.25) / 2, 12)
    assert three_way_distances(data, "squared-euclidean")[0, 0] == approx_places(0.0, 12)


def test_unknown_distance_lists_the_valid_names():
    data = ThreeWayData(np.zeros((2, 1, 1)))

    with pytest.raises(ValueError, match="Valid names: hamming, euclidean, squared-euclidean"):
        three_way_distances(data, "manhattan")
    with pytest.raises(ValueError, match="Valid names: hamming, euclidean, squared-euclidean"):
        three_way_tolerance(data, distance="manhattan")


def test_accuracy_rounds_the_tolerance_to_multiples_of_the_threshold(sato_sato):
    tolerance = three_way_tolerance(sato_sato, accuracy=0.01)

    off_diagonal = tolerance[np.triu_indices(38, 1)]
    assert off_diagonal * 100 == pytest.approx(np.round(off_diagonal * 100), abs=1e-9)


def test_tolerance_of_sato_sato_is_symmetric_with_values_in_the_unit_interval(sato_sato):
    tolerance = three_way_tolerance(sato_sato, normalization="minmax", distance="squared-euclidean")

    assert tolerance.shape == (38, 38)
    assert np.all(np.diagonal(tolerance) == 1.0)
    assert np.array_equal(tolerance, tolerance.T)
    assert tolerance.min() >= 0.0
    assert tolerance.max() <= 1.0


# --- the reader -------------------------------------------------------------------------------------


def test_parse_reads_the_long_format_and_checks_completeness():
    data = parse_three_way_data(
        "age,id,a,b\n1,p,1,2\n1,q,3,4\n2,p,5,6\n2,q,7,8\n", object_column="id", situation_column="age"
    )

    assert data.object_names == ("p", "q")
    assert data.attribute_names == ("a", "b")
    assert data.situation_names == ("1", "2")
    assert data.values[0, 1, 1] == 6.0

    with pytest.raises(ValueError, match="object q has no row for situation 2"):
        parse_three_way_data("id,age,a\np,1,1\np,2,2\nq,1,3\n")
    with pytest.raises(ValueError, match="object p has two rows for situation 1"):
        parse_three_way_data("id,age,a\np,1,1\np,1,2\n")
    with pytest.raises(ValueError, match="there is no column named name"):
        parse_three_way_data("id,age,a\np,1,1\n", object_column="name")


def test_parse_ignores_the_case_of_column_names_and_checks_the_layout():
    data = parse_three_way_data("id,age,a\np,1,1\np,2,2\n", situation_column="AGE")
    assert data.situation_names == ("1", "2")

    with pytest.raises(ValueError, match="must differ"):
        parse_three_way_data("id,age,a\np,1,1\n", object_column="age", situation_column="age")
    with pytest.raises(ValueError, match="header row"):
        parse_three_way_data("1,2,3\n4,5,6\n")
    with pytest.raises(ValueError, match="no data rows"):
        parse_three_way_data("id,age,a\n")
    with pytest.raises(ValueError, match="at least one attribute column"):
        parse_three_way_data("id,age\np,1\n")
    with pytest.raises(ValueError, match="attribute column a is not numeric"):
        parse_three_way_data("id,age,a\np,1,x\n")


def test_the_first_column_is_the_default_situation_when_the_object_is_named_by_the_second():
    data = parse_three_way_data("age,id,a\n1,p,1\n2,p,2\n", object_column="id")

    assert data.object_names == ("p",)
    assert data.situation_names == ("1", "2")


# --- the examples of the book -----------------------------------------------------------------------


def test_sato_sato_dafc3_gives_three_fully_separated_clusters_at_the_published_threshold(sato_sato):
    # Normalisation min-max, squared Euclidean generalisation, D-AFC(3): three fully separated
    # clusters at alpha* = 0.93120 of 3, 7 and 28 boys.
    tolerance = three_way_tolerance(sato_sato, normalization="minmax", distance="squared-euclidean")

    best = best_allotment(tolerance, 3)

    assert best.alpha == approx_places(0.93120, 5)
    assert best.intersection_count == 0
    assert sorted(best.sizes) == [3, 7, 28]
    found = carriers(best)
    assert [7, 14, 38] in found
    assert [9, 15, 20, 30, 32, 33, 37] in found


def test_sato_sato_typical_point_memberships_are_those_of_the_relation_with_self_similarity(sato_sato):
    # The published memberships of the typical points, x14: 0.98298, x20: 0.97888, x5: 0.98392, are
    # reproduced on the relation whose diagonal is 1 - e(x, x): the distance of an object to itself
    # is not zero, and the published typical point is the object of largest membership. In the
    # third cluster that object (x5) is not the object that generates the cluster (x31), whose own
    # membership is 0.98217. The second value is printed truncated (0.978886).
    relation = three_way_tolerance(
        sato_sato, normalization="minmax", distance="squared-euclidean", keep_self_similarity=True
    )

    best = best_allotment(relation, 3)

    assert best.alpha == approx_places(0.93120, 5)
    expected = {14: 0.98298, 20: 0.97888, 5: 0.98392}
    typical_points = []
    for cluster, members in enumerate(best.clusters):
        degrees = [best.membership[member, cluster] for member in members]
        typical = members[int(np.argmax(degrees))] + 1
        typical_points.append(typical)
        assert typical in expected, f"unexpected typical point x{typical}"
        assert abs(expected[typical] - best.membership[typical - 1, cluster]) < 1e-5
    assert sorted(typical_points) == [5, 14, 20]


def test_sato_sato_separation_compactness_is_smaller_for_three_clusters_than_for_two(sato_sato):
    # D-AFC(c) for c = 2, 3 with the measure of separation and compactness: c* = 3 at its first minimum.
    tolerance = three_way_tolerance(sato_sato, normalization="minmax", distance="squared-euclidean")

    two_clusters = vfc.allotment_measures(best_allotment(tolerance, 2)).separation_compactness
    three_clusters = vfc.allotment_measures(best_allotment(tolerance, 3)).separation_compactness

    assert three_clusters < two_clusters, f"V_MSC(2) = {two_clusters}, V_MSC(3) = {three_clusters}"


def test_archived_run_of_dafc3_on_sato_sato_is_reproduced(datasets):
    archive = datasets.parent / "results" / "reproduction" / "sato_dafc3_threeway.json"
    expected = json.loads(archive.read_text(encoding="utf-8-sig"))

    tolerance = three_way_tolerance(load_three_way_data(datasets / "sato_sato_threeway.csv"))
    ranking = vfc.dafc(tolerance, 3)

    assert len(ranking) == expected["resultCount"]
    for allotment, reference in zip(ranking, expected["results"], strict=True):
        assert allotment.alpha == pytest.approx(reference["alpha"], abs=1e-12)
        assert allotment.score == pytest.approx(reference["score"], abs=1e-9)
        assert list(allotment.centers) == reference["centers"]
        assert [list(members) for members in allotment.clusters] == reference["clusters"]

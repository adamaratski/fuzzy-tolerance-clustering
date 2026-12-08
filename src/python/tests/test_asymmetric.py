"""Asymmetric proximity data: normalisation, the weak preference, quasi-equivalence and likeness."""

from __future__ import annotations

import json

import numpy as np
import pytest

import vfc
from vfc.uncertain.asymmetric import (
    AsymmetricProximity,
    asymmetric_tolerance,
    load_asymmetric,
    normalize_proximity,
    parse_asymmetric,
    weak_preference,
)


def approx_places(expected, places):
    """Equality up to the given number of decimal places."""
    return pytest.approx(expected, abs=0.5 * 10.0**-places)


@pytest.fixture
def children(datasets):
    return load_asymmetric(datasets / "children_dislike.csv")


def carriers(allotment):
    """The clusters as sorted lists of numbers of objects counted from one, ordered by their first."""
    return sorted(sorted(member + 1 for member in members) for members in allotment.clusters)


# --- the data ---------------------------------------------------------------------------------------


def test_children_file_is_the_antireflexive_sixteen_by_sixteen_matrix_of_table_4_6(children):
    assert children.size == 16
    assert children.is_antireflexive
    assert children.object_names[0] == "x1"
    assert children.matrix[0, 1] == 2.0  # x1 dislikes x2 with degree 2 ...
    assert children.matrix[1, 0] == 6.0  # ... and x2 dislikes x1 with degree 6
    assert children.matrix[8, 11] == 1.0  # x9 -> x12


def test_normalisation_divides_by_the_largest_entry_and_keeps_a_zero_matrix():
    data = AsymmetricProximity(np.array([[0.0, 3.0], [6.0, 0.0]]))

    assert np.array_equal(normalize_proximity(data), [[0.0, 0.5], [1.0, 0.0]])
    assert np.array_equal(normalize_proximity(AsymmetricProximity(np.zeros((2, 2)))), np.zeros((2, 2)))


def test_data_validate_their_arguments_and_keep_their_own_copy():
    matrix = np.array([[0.0, 1.0], [2.0, 0.0]])
    data = AsymmetricProximity(matrix)
    matrix[0, 1] = 9.0

    assert data.matrix[0, 1] == 1.0
    assert not data.matrix.flags.writeable
    assert data.object_names == ("x1", "x2")
    with pytest.raises(ValueError, match="square matrix"):
        AsymmetricProximity(np.zeros((2, 3)))
    with pytest.raises(ValueError, match="square matrix"):
        AsymmetricProximity(np.zeros((0, 0)))
    with pytest.raises(ValueError, match="row 1, column 2: the entries must be finite and non-negative"):
        AsymmetricProximity(np.array([[0.0, -1.0], [1.0, 0.0]]))
    with pytest.raises(ValueError, match="finite"):
        AsymmetricProximity(np.array([[0.0, np.nan], [1.0, 0.0]]))
    with pytest.raises(ValueError, match="One name per object"):
        AsymmetricProximity(np.zeros((2, 2)), ("only",))


# --- the weak preference and the tolerance ----------------------------------------------------------


def test_quasi_equivalence_of_the_children_data_is_the_minimum_of_the_two_preferences(children):
    quasi_equivalence = asymmetric_tolerance(children, method="quasi-equivalence")

    # R = 1 - A/6; Q = min(R_ij, R_ji)
    assert quasi_equivalence[0, 4] == approx_places(5.0 / 6.0, 12)  # A = 1 both ways
    assert quasi_equivalence[0, 6] == approx_places(4.0 / 6.0, 12)  # A(1,7) = 2, A(7,1) = 1
    assert quasi_equivalence[0, 1] == approx_places(0.0, 12)  # A(2,1) = 6
    assert quasi_equivalence[3, 3] == 1.0
    assert np.array_equal(quasi_equivalence, quasi_equivalence.T)


def test_likeness_is_one_for_mutual_maximal_dislike():
    # L = max(min(1 - R_ij, 1 - R_ji), min(R_ij, R_ji))
    data = AsymmetricProximity(np.array([[0.0, 6.0, 2.0], [6.0, 0.0, 3.0], [4.0, 1.0, 0.0]]))

    likeness = asymmetric_tolerance(data, method="likeness")
    quasi_equivalence = asymmetric_tolerance(data, method="quasi-equivalence")

    assert likeness[0, 1] == approx_places(1.0, 12)  # R = 0 both ways, so min(1, 1)
    assert quasi_equivalence[0, 1] == approx_places(0.0, 12)
    # (1, 3): R = 2/3 and 1/3, so max(min(1/3, 2/3), min(2/3, 1/3)) = 1/3
    assert likeness[0, 2] == approx_places(1.0 / 3.0, 12)
    assert quasi_equivalence[0, 2] == approx_places(1.0 / 3.0, 12)
    # (2, 3): R = 1/2 and 5/6, so max(min(1/2, 1/6), min(1/2, 5/6)) = 1/2
    assert likeness[1, 2] == approx_places(0.5, 12)
    assert np.array_equal(likeness, likeness.T)
    assert np.all(np.diagonal(likeness) == 1.0)


def test_weak_preference_follows_the_diagonal():
    similarity = AsymmetricProximity(np.array([[4.0, 2.0], [1.0, 4.0]]))
    preference = weak_preference(similarity)  # reflexive: used as it is
    assert preference[0, 1] == approx_places(0.5, 12)
    assert asymmetric_tolerance(similarity)[0, 1] == approx_places(0.25, 12)

    dissimilarity = AsymmetricProximity(np.array([[0.0, 2.0], [1.0, 0.0]]))
    assert weak_preference(dissimilarity)[0, 1] == approx_places(0.0, 12)  # 1 - 2/2
    assert weak_preference(dissimilarity)[1, 0] == approx_places(0.5, 12)  # 1 - 1/2

    ambiguous = AsymmetricProximity(np.array([[1.0, 2.0], [1.0, 0.0]]))
    with pytest.raises(RuntimeError, match="neither antireflexive"):
        weak_preference(ambiguous)
    assert weak_preference(ambiguous, "dissimilarity")[1, 0] == approx_places(0.5, 12)
    assert weak_preference(ambiguous, "similarity")[1, 0] == approx_places(0.5, 12)
    assert weak_preference(similarity, "dissimilarity")[0, 1] == approx_places(0.5, 12)
    assert weak_preference(dissimilarity, "similarity")[0, 1] == approx_places(1.0, 12)


def test_unknown_names_list_the_valid_ones():
    data = AsymmetricProximity(np.array([[0.0, 1.0], [1.0, 0.0]]))

    with pytest.raises(ValueError, match="Valid names: quasi-equivalence, likeness"):
        asymmetric_tolerance(data, method="mean")
    with pytest.raises(ValueError, match="Valid names: auto, dissimilarity, similarity"):
        asymmetric_tolerance(data, kind="distance")
    with pytest.raises(ValueError, match="Valid names: auto, dissimilarity, similarity"):
        weak_preference(data, "distance")


def test_accuracy_rounds_the_tolerance_to_multiples_of_the_threshold(children):
    tolerance = asymmetric_tolerance(children, accuracy=0.25)

    assert set(np.unique(tolerance)) <= {0.0, 0.25, 0.5, 0.75, 1.0}


def test_functions_do_not_modify_their_argument(children):
    original = children.matrix.copy()

    normalize_proximity(children)
    weak_preference(children)
    asymmetric_tolerance(children, method="likeness")

    assert np.array_equal(children.matrix, original)


# --- the reader -------------------------------------------------------------------------------------


def test_parse_accepts_asymmetric_values_above_one_and_rejects_negative_ones():
    data = parse_asymmetric("a,b\n0,3\n5,0\n")
    assert data.object_names == ("a", "b")
    assert data.matrix[1, 0] == 5.0

    with pytest.raises(ValueError, match="is negative"):
        parse_asymmetric("0,-1\n1,0\n")
    with pytest.raises(ValueError, match="square matrix is expected, found 2 rows and 3 columns"):
        parse_asymmetric("0,1,2\n1,0,2\n")
    with pytest.raises(ValueError, match="no data rows"):
        parse_asymmetric("a,b\n")


def test_parse_reads_a_first_column_of_object_names():
    data = parse_asymmetric("name,p,q\np,0,3\nq,5,0\n")

    assert data.object_names == ("p", "q")
    assert data.matrix[0, 1] == 3.0


# --- the examples of the book -----------------------------------------------------------------------


def test_children_dpafc_on_quasi_equivalence_gives_five_published_clusters(children):
    # R = 1 - A/6, Q = min(R_ij, R_ji), D-PAFC: the principal allotment among five fully separated
    # clusters at alpha* = 4/6 (printed truncated as 0.6666), typical points x5, x2, x8, x10, x12,
    # every other member with membership 0.8333.
    quasi_equivalence = asymmetric_tolerance(children, method="quasi-equivalence")

    ranking = vfc.dpafc(quasi_equivalence)
    assert len(ranking) > 0
    best = ranking[0]

    assert best.cluster_count == 5
    assert best.alpha == approx_places(0.6666, 3)
    assert best.alpha == approx_places(4.0 / 6.0, 12)
    assert best.intersection_count == 0
    assert carriers(best) == [[1, 5, 6, 7], [2, 3, 4], [8, 11], [9, 12, 14, 16], [10, 13, 15]]
    # Within {x8, x11}, {x10, x13, x15} and {x9, x12, x14, x16} every pair has Q = 5/6, so any
    # member can be the typical point: 2 * 3 * 4 = 24 choices give the same clusters and the same
    # value of the criterion (up to rounding noise), and the published typical points are one of them.
    tied = {
        ",".join(str(center) for center in sorted(center + 1 for center in allotment.centers))
        for allotment in ranking
        if abs(allotment.score - best.score) <= 1e-12 and allotment.has_same_clusters(best)
    }
    assert len(tied) == 24
    assert "2,5,8,10,12" in tied
    assert all(centers.startswith("2,5,") for centers in tied)  # x2 and x5 are unique

    for cluster, members in enumerate(best.clusters):
        for member in members:
            expected = 1.0 if member == best.centers[cluster] else 5.0 / 6.0
            assert best.membership[member, cluster] == approx_places(expected, 12)


def test_children_dpafc_on_likeness_gives_the_four_clusters_of_the_recomputation(children):
    # With the likeness relation the monograph reports the same allotment at alpha* = 0.8333; the
    # recomputation does not confirm this and gives four fully separated clusters, because
    # L_ij = 1 for every pair of children who dislike each other maximally.
    likeness = asymmetric_tolerance(children, method="likeness")

    ranking = vfc.dpafc(likeness)
    assert len(ranking) > 0
    best = ranking[0]

    assert best.intersection_count == 0
    assert carriers(best) == [[1, 5, 6, 7, 10, 13, 15], [2, 3, 4], [8, 11], [9, 12, 14, 16]]


def test_archived_run_of_dpafc_on_the_children_data_is_reproduced(datasets):
    archive = datasets.parent / "results" / "reproduction" / "children_dpafc_asymmetric.json"
    expected = json.loads(archive.read_text(encoding="utf-8-sig"))

    tolerance = asymmetric_tolerance(
        load_asymmetric(datasets / "children_dislike.csv"), method="quasi-equivalence", kind="auto"
    )
    ranking = vfc.dpafc(tolerance)

    assert len(ranking) == expected["resultCount"]
    for allotment, reference in zip(ranking, expected["results"], strict=False):
        assert allotment.alpha == pytest.approx(reference["alpha"], abs=1e-12)
        assert allotment.score == pytest.approx(reference["score"], abs=1e-9)
        assert list(allotment.centers) == reference["centers"]
        assert [list(members) for members in allotment.clusters] == reference["clusters"]

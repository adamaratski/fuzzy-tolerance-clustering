"""Checks against the published examples: the five-object tolerance, three objects, Sneath-Sokal, Tamura."""

import numpy as np
import pytest

import vfc

TOLERANCE = 1e-9


def test_five_objects_dafc_among_three_clusters(book_tolerance):
    ranking = vfc.dafc(book_tolerance, 3)

    assert ranking.best.intersection_count == 0  # D-AFC(3) needs no intersections
    assert len(ranking) == 2  # two allotments among three clusters
    assert ranking[0].alpha == pytest.approx(0.5, abs=TOLERANCE)
    assert ranking[0].centers == (0, 2, 3)
    assert ranking[0].score == pytest.approx(1.15, abs=TOLERANCE)  # F1 = 1.15
    assert ranking[1].alpha == pytest.approx(0.8, abs=TOLERANCE)
    assert ranking[1].centers == (1, 2, 3)
    assert ranking[1].score == pytest.approx(0.5, abs=TOLERANCE)


def test_five_objects_transitive_closure_and_leap(book_tolerance, book_closure):
    closure = vfc.max_min_closure(book_tolerance)

    assert np.max(np.abs(closure - book_closure)) < TOLERANCE
    assert vfc.leap_level(vfc.alpha_levels(closure)) == pytest.approx(0.8, abs=TOLERANCE)


def test_three_objects_have_no_fully_separated_allotment(chain_of_three):
    assert len(vfc.dafc(chain_of_three, 2, alpha=0.9, intersections=0)) == 0


def test_three_objects_need_one_shared_object(chain_of_three):
    ranking = vfc.dafc(chain_of_three, 2)

    assert len(ranking) > 0
    assert ranking[0].intersection_count == 1


def test_sneath_sokal_tolerance_of_the_first_two_objects(sneath_sokal_tolerance):
    assert sneath_sokal_tolerance[0, 1] == pytest.approx(1 - (1 / 6) ** 2 / 2, abs=TOLERANCE)


def test_sneath_sokal_dpafc_finds_four_clusters(sneath_sokal_tolerance):
    ranking = vfc.dpafc(sneath_sokal_tolerance)

    best = ranking.best
    assert best is not None
    assert best.cluster_count == 4
    assert best.alpha == pytest.approx(263 / 288, abs=TOLERANCE)  # threshold 0.91319
    assert best.centers == (2, 7, 10, 14)  # typical points 3, 8, 11, 15
    assert best.sizes == (5, 3, 3, 5)
    assert best.score == pytest.approx(0.223495, abs=1e-6)  # F1


def test_accuracy_threshold_rounds_the_values_to_multiples(sneath_sokal_data):
    tolerance = vfc.build_tolerance(sneath_sokal_data, distance="squared-euclidean", normalization="max", accuracy=0.01)

    values = tolerance[np.triu_indices(16, 1)]
    assert np.max(np.abs(values * 100 - np.round(values * 100))) < TOLERANCE


def test_levels_that_differ_by_rounding_noise_are_merged(sneath_sokal_tolerance):
    levels = vfc.alpha_levels(sneath_sokal_tolerance)

    assert np.min(np.abs(np.diff(levels))) > TOLERANCE


def test_tamura_dpafc(tamura_tolerance):
    best = vfc.dpafc(tamura_tolerance).best

    assert best.cluster_count == 4
    assert best.alpha == pytest.approx(0.4, abs=TOLERANCE)
    assert best.centers == (1, 5, 9, 14)
    assert best.score == pytest.approx(1.45, abs=TOLERANCE)  # F1 = 1.45


def test_tamura_clusters_of_at_most_five_objects_with_one_shared_object(tamura_tolerance):
    ranking = vfc.dpafc(tamura_tolerance, max_size=5, intersections=1)

    assert len(ranking) > 0
    assert ranking[0].centers == (5, 11, 13, 14)
    assert ranking[0].score == pytest.approx(1.303333333, abs=1e-6)

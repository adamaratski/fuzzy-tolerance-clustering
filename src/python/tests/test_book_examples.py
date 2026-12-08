"""The worked examples of the book: the five-object tolerance and the Sneath-Sokal data."""

import itertools

import numpy as np
import pytest

import vfc

MONOGRAPH_SETTING = {"distance": "squared-euclidean", "normalization": "max"}


def approx_places(expected, places):
    return pytest.approx(expected, abs=0.5 * 10.0**-places)


def test_dafc_3_on_the_book_matrix_returns_a_fully_separated_allotment_at_alpha_05(book_tolerance):
    results = vfc.dafc(book_tolerance, 3)  # w = 0 with automatic increment

    assert len(results) > 0
    best = results[0]
    assert best.alpha == approx_places(0.5, 10)
    assert best.centers == (0, 2, 3)  # x1, x3, x4
    assert best.score == approx_places(1.15, 10)  # F1 = 0.9 + 1.0 + 0.75 - 1.5
    assert best.intersection_count == 0  # fully separated

    # The class of solutions B(3) contains exactly the allotments at alpha = 0.5 and alpha = 0.8.
    assert len(results) == 2
    assert results[1].alpha == approx_places(0.8, 10)
    assert results[1].centers == (1, 2, 3)  # x2, x3, x4
    assert results[1].score == approx_places(0.5, 10)


def test_automatic_intersections_relax_only_when_no_partition_exists(chain_of_three):
    # Three objects, the neighbours tolerant at 0.9: no fully separated allotment among two
    # clusters exists at any level, so w is incremented until an allotment with one shared object
    # appears.
    results = vfc.dafc(chain_of_three, 2)

    assert len(results) > 0
    assert results[0].intersection_count == 1


def test_explicit_zero_intersections_return_nothing_when_no_partition_exists(chain_of_three):
    assert len(vfc.dafc(chain_of_three, 2, intersections=0)) == 0


def test_max_min_closure_of_the_book_matrix_matches_chapter_3(book_tolerance, book_closure):
    closure = vfc.max_min_closure(book_tolerance)

    assert closure == pytest.approx(book_closure, abs=0.5e-10)
    # leaps 0.1, 0.3, 0.1: the maximal one gives alpha* = 0.8, where the closure has three classes
    assert vfc.leap_level(vfc.alpha_levels(closure)) == approx_places(0.8, 10)


def test_ranking_is_deterministic_across_runs():
    # A random tolerance with only ten distinct values, so there are many ties.
    generator = np.random.default_rng(12345)
    size = 40
    tolerance = np.eye(size)
    for row in range(size):
        for column in range(row + 1, size):
            tolerance[row, column] = tolerance[column, row] = round(float(generator.random()), 1)

    first = vfc.dafc(tolerance, 3, max_results=20)
    second = vfc.dafc(tolerance, 3, max_results=20)

    assert len(first) == len(second)
    for earlier, later in zip(first, second, strict=True):
        assert earlier.alpha == later.alpha
        assert earlier.score == later.score
        assert earlier.centers == later.centers
    for previous, current in itertools.pairwise(first):
        assert previous.sort_key() <= current.sort_key()


def test_dpafc_on_sneath_sokal_returns_the_principal_allotment_among_four_clusters(sneath_sokal_data):
    tolerance = vfc.build_tolerance(sneath_sokal_data, accuracy=1e-5, **MONOGRAPH_SETTING)

    results = vfc.dpafc(tolerance)

    assert len(results) > 0
    best = results[0]
    assert best.cluster_count == 4
    assert best.alpha == approx_places(0.91319, 4)  # alpha* of the monograph
    assert sum(len(members) for members in best.clusters) == 16  # a partition of X
    assert best.intersection_count == 0  # fully separated


def test_admitting_intersections_never_needs_more_clusters_than_fully_separated(sneath_sokal_data):
    tolerance = vfc.build_tolerance(sneath_sokal_data)

    strict = vfc.dpafc(tolerance)
    relaxed = vfc.dpafc(tolerance, intersections=3)

    assert len(strict) > 0
    assert len(relaxed) > 0
    assert all(allotment.intersection_count <= 3 for allotment in relaxed)
    # the scan is ascending, so w > 0 can only stop earlier
    assert relaxed[0].alpha <= strict[0].alpha

"""On a transitive closure the allotments of a level are ranked class by class.

The ranking must agree with the combination search of D-AFC, and a tolerance given without
attribute data must give the clusters of the run on the data.
"""

import itertools

import numpy as np
import pytest

import vfc

ALL_RESULTS = 100_000


@pytest.fixture
def sneath_sokal_normalized(sneath_sokal_data):
    return vfc.normalize(sneath_sokal_data, "max")


def center_key(allotment):
    return ",".join(str(center) for center in allotment.centers)


def centroid_distance(allotment, normalized):
    """Sum over the clusters of the distance from the typical point to the centre of the cluster."""
    total = 0.0
    for center, members in zip(allotment.centers, allotment.clusters, strict=True):
        centroid = normalized[list(members)].mean(axis=0)
        total += float(np.sqrt(((normalized[center] - centroid) ** 2).sum()))
    return total


@pytest.mark.parametrize("criterion", ["f1", "f2"])
def test_dafc_tc_ranked_list_equals_the_combination_search(sneath_sokal_tolerance, sneath_sokal_normalized, criterion):
    closure = vfc.max_min_closure(sneath_sokal_tolerance)

    ranked = vfc.dafc_tc(
        sneath_sokal_tolerance, data=sneath_sokal_normalized, criterion=criterion, max_results=ALL_RESULTS
    )
    assert len(ranked) > 0

    searched = vfc.dafc(
        closure,
        ranked[0].cluster_count,
        alpha=ranked[0].alpha,
        intersections=0,
        criterion=criterion,
        max_results=ALL_RESULTS,
    )

    # the same allotments ...
    assert sorted(center_key(allotment) for allotment in ranked) == sorted(
        center_key(allotment) for allotment in searched
    )

    # ... with the same criterion values (up to the tie tolerance) ...
    searched_scores = {center_key(allotment): allotment.score for allotment in searched}
    for allotment in ranked:
        assert allotment.score == pytest.approx(searched_scores[center_key(allotment)], abs=1e-12)

    # ... in an order that never improves: criterion first, then the centroid distance.
    for better, worse in itertools.pairwise(ranked):
        assert worse.score <= better.score
        if worse.score == better.score:
            assert worse.tiebreaker >= better.tiebreaker

    # the reported tie-breaker is the centroid distance of the allotment
    for allotment in ranked:
        assert allotment.tiebreaker == pytest.approx(centroid_distance(allotment, sneath_sokal_normalized), abs=1e-9)


def test_dafc_tc_max_results_keeps_the_best_ones(sneath_sokal_tolerance, sneath_sokal_normalized):
    everything = vfc.dafc_tc(sneath_sokal_tolerance, data=sneath_sokal_normalized, max_results=ALL_RESULTS)
    top = vfc.dafc_tc(sneath_sokal_tolerance, data=sneath_sokal_normalized, max_results=7)

    assert len(everything) > 7
    assert len(top) == 7
    assert [allotment.centers for allotment in top] == [allotment.centers for allotment in everything[:7]]


def test_hafc_tc_level_of_the_leap_threshold_is_the_allotment_of_dafc_tc(
    sneath_sokal_tolerance, sneath_sokal_normalized
):
    best = vfc.dafc_tc(sneath_sokal_tolerance, data=sneath_sokal_normalized)[0]
    hierarchy = vfc.hafc_tc(sneath_sokal_tolerance, data=sneath_sokal_normalized)

    matching = [level for level in hierarchy.levels if level.alpha == best.alpha]
    assert len(matching) == 1
    assert matching[0].centers == best.centers
    assert matching[0].score == best.score


@pytest.mark.parametrize("cluster_count", [2, 4, 12])
def test_dafc_tc_with_a_given_cluster_count_returns_only_that_count(
    sneath_sokal_tolerance, sneath_sokal_normalized, cluster_count
):
    found = vfc.dafc_tc(sneath_sokal_tolerance, data=sneath_sokal_normalized, clusters=cluster_count)

    assert len(found) > 0
    assert all(allotment.cluster_count == cluster_count for allotment in found)
    for better, worse in itertools.pairwise(found):
        assert better.sort_key() <= worse.sort_key()


def test_dafc_tc_with_a_cluster_count_that_no_level_has_returns_nothing(
    sneath_sokal_tolerance, sneath_sokal_normalized
):
    # the levels of the closure split the objects into 1, 2, 4, 12 or 15 classes, never into 3
    found = vfc.dafc_tc(sneath_sokal_tolerance, data=sneath_sokal_normalized, clusters=3)

    assert len(found) == 0


@pytest.mark.parametrize("algorithm", ["dafc_tc", "dpafc_tc", "hafc_tc"])
def test_closure_algorithm_on_the_tolerance_gives_the_clusters_of_the_data_run(
    sneath_sokal_data, sneath_sokal_tolerance, algorithm
):
    normalized = vfc.normalize(sneath_sokal_data, "max")
    run = getattr(vfc, algorithm)

    from_data = run(sneath_sokal_tolerance, data=normalized)
    from_matrix = run(sneath_sokal_tolerance)
    first_from_data = from_data.levels[0] if algorithm == "hafc_tc" else from_data[0]
    first_from_matrix = from_matrix.levels[0] if algorithm == "hafc_tc" else from_matrix[0]

    assert first_from_data.alpha == first_from_matrix.alpha
    assert sorted(first_from_data.clusters) == sorted(first_from_matrix.clusters)
    assert first_from_data.score == pytest.approx(first_from_matrix.score, abs=1e-12)


def test_hafc_tc_on_the_tolerance_gives_the_levels_of_the_data_run(sneath_sokal_data, sneath_sokal_tolerance):
    normalized = vfc.normalize(sneath_sokal_data, "max")

    from_data = vfc.hafc_tc(sneath_sokal_tolerance, data=normalized)
    from_matrix = vfc.hafc_tc(sneath_sokal_tolerance)

    assert len(from_data.levels) == len(from_matrix.levels)
    for level_from_data, level_from_matrix in zip(from_data.levels, from_matrix.levels, strict=True):
        assert level_from_data.alpha == level_from_matrix.alpha
        assert sorted(level_from_data.clusters) == sorted(level_from_matrix.clusters)
        assert level_from_data.score == pytest.approx(level_from_matrix.score, abs=1e-12)


def test_prototype_algorithm_on_a_tolerance_has_no_geometric_tie_breaker(sneath_sokal_tolerance):
    found = vfc.dafc_tc(sneath_sokal_tolerance)

    assert len(found) > 0
    assert all(allotment.tiebreaker is None for allotment in found)


def test_prototype_algorithm_with_attribute_data_has_a_geometric_tie_breaker(
    sneath_sokal_tolerance, sneath_sokal_normalized
):
    found = vfc.dafc_tc(sneath_sokal_tolerance, data=sneath_sokal_normalized)

    assert len(found) > 0
    assert all(allotment.tiebreaker is not None for allotment in found)

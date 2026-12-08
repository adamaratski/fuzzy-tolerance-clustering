"""D-AFC(c) and D-PAFC on small hand-made tolerances."""

import itertools

import numpy as np
import pytest

import vfc


@pytest.fixture
def two_cluster_tolerance(make_tolerance):
    """Objects 0, 1, 2 are similar to each other, so are objects 3 and 4; the groups are far apart."""
    return make_tolerance(
        5,
        {
            (0, 1): 0.9,
            (0, 2): 0.85,
            (1, 2): 0.88,
            (3, 4): 0.92,
            (0, 3): 0.2,
            (0, 4): 0.18,
            (1, 3): 0.22,
            (1, 4): 0.19,
            (2, 3): 0.21,
            (2, 4): 0.17,
        },
    )


def test_dafc_finds_solutions_for_obvious_two_cluster_data(two_cluster_tolerance):
    assert len(vfc.dafc(two_cluster_tolerance, 2)) > 0


def test_best_result_has_two_clusters(two_cluster_tolerance):
    assert vfc.dafc(two_cluster_tolerance, 2)[0].cluster_count == 2


def test_best_centers_are_from_different_groups(two_cluster_tolerance):
    best = vfc.dafc(two_cluster_tolerance, 2)[0]

    has_center_in_first_group = any(center in (0, 1, 2) for center in best.centers)
    has_center_in_second_group = any(center in (3, 4) for center in best.centers)
    assert has_center_in_first_group
    assert has_center_in_second_group, f"centers {best.centers} should span both groups"


def test_all_results_cover_every_object(two_cluster_tolerance):
    for allotment in vfc.dafc(two_cluster_tolerance, 2):
        covered = {member for members in allotment.clusters for member in members}
        assert covered == set(range(5)), f"alpha={allotment.alpha:.2f} leaves objects uncovered"


def test_membership_values_are_in_zero_one(two_cluster_tolerance):
    best = vfc.dafc(two_cluster_tolerance, 2)[0]

    assert best.membership.shape == (5, 2)
    assert np.all(best.membership >= 0.0)
    assert np.all(best.membership <= 1.0)


def test_results_are_ordered_by_score_descending(two_cluster_tolerance):
    results = vfc.dafc(two_cluster_tolerance, 2)

    scores = [allotment.score for allotment in results]
    assert all(earlier >= later for earlier, later in itertools.pairwise(scores))


def test_min_size_constraint_filters_small_clusters(two_cluster_tolerance):
    # at least three objects per cluster, while the second group has only two
    results = vfc.dafc(two_cluster_tolerance, 2, min_size=3)

    for allotment in results:
        assert all(len(members) >= 3 for members in allotment.clusters)


def test_dpafc_finds_the_number_of_clusters_itself(make_tolerance):
    # three clear groups: {0, 1}, {2, 3}, {4, 5}
    tolerance = make_tolerance(
        6,
        {
            (0, 1): 0.95,
            (2, 3): 0.93,
            (4, 5): 0.91,
            **{
                pair: 0.1
                for pair in itertools.chain(itertools.product((0, 1), (2, 3, 4, 5)), itertools.product((2, 3), (4, 5)))
            },
        },
    )

    results = vfc.dpafc(tolerance)

    assert len(results) > 0
    # c = 3 is the dominant structure
    assert any(allotment.cluster_count == 3 for allotment in results)

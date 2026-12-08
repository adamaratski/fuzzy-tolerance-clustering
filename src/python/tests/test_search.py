"""The combination search: levels, node budget, statistics, and the shape of its input and output."""

import itertools

import numpy as np

import vfc


def test_fully_separated_allotments_have_one_cluster_count_per_level(sneath_sokal_tolerance):
    # The number of fully separated clusters of a level is unique.
    counts_by_level = {}
    for cluster_count in range(2, 9):
        found = vfc.dafc(sneath_sokal_tolerance, cluster_count, intersections=0, max_results=100_000)
        for allotment in found:
            counts_by_level.setdefault(allotment.alpha, set()).add(allotment.cluster_count)

    assert counts_by_level
    assert all(len(counts) == 1 for counts in counts_by_level.values())

    # ... and it does not decrease as the level rises.
    ordered = [next(iter(counts_by_level[alpha])) for alpha in sorted(counts_by_level)]
    assert all(earlier <= later for earlier, later in itertools.pairwise(ordered))


def test_spent_node_budget_is_reported(clustered_data_tolerance):
    tolerance = clustered_data_tolerance(40, 3)

    ranking = vfc.dafc(tolerance, 4, intersections=vfc.UNBOUNDED, max_nodes=50)

    assert ranking.stats.budget_exhausted
    assert ranking.stats.nodes_visited >= 50


def test_search_within_the_node_budget_does_not_report_exhaustion(sneath_sokal_tolerance):
    ranking = vfc.dafc(sneath_sokal_tolerance, 4)

    assert len(ranking) > 0
    assert not ranking.stats.budget_exhausted
    assert ranking.stats.nodes_visited > 0
    assert ranking.stats.levels_searched <= ranking.stats.levels_total


def test_dpafc_with_a_spent_budget_returns_nothing_rather_than_a_wrong_principal_allotment(
    clustered_data_tolerance,
):
    # an unbounded number of shared objects switches the exact-cover bound off, so a tiny
    # budget is certain to run out
    tolerance = clustered_data_tolerance(40, 5)

    ranking = vfc.dpafc(tolerance, intersections=2**31 - 1, max_nodes=1)

    if ranking.stats.budget_exhausted:
        assert len(ranking) == 0
    else:
        assert len(ranking) > 0


def test_dpafc_accepts_an_unbounded_number_of_shared_objects(clustered_data_tolerance):
    tolerance = clustered_data_tolerance(40, 5)

    ranking = vfc.dpafc(tolerance, intersections=vfc.UNBOUNDED, max_nodes=1)

    assert ranking.stats.budget_exhausted
    assert len(ranking) == 0


def test_dpafc_on_a_tolerance_given_as_nested_lists_is_the_run_on_the_array(sneath_sokal_tolerance):
    from_array = vfc.dpafc(sneath_sokal_tolerance)
    from_lists = vfc.dpafc(sneath_sokal_tolerance.tolist())

    assert len(from_array) > 0
    assert from_array[0].alpha == from_lists[0].alpha
    assert sorted(from_array[0].clusters) == sorted(from_lists[0].clusters)
    assert from_array[0].score == from_lists[0].score


def test_dafc_on_a_tolerance_given_as_nested_lists_is_the_run_on_the_array(sneath_sokal_tolerance):
    from_array = vfc.dafc(sneath_sokal_tolerance, 4)
    from_lists = vfc.dafc(sneath_sokal_tolerance.tolist(), 4)

    def describe(ranking):
        return [(allotment.alpha, allotment.score, allotment.centers) for allotment in ranking]

    assert describe(from_array) == describe(from_lists)


def test_object_in_two_clusters_is_counted_where_its_membership_is_largest():
    # Object 2 lies in both clusters with memberships 0.9 (cluster 0) and 0.4 (cluster 1).
    membership = np.zeros((5, 2))
    membership[[0, 1, 2], 0] = [1.0, 0.8, 0.9]
    membership[[2, 3, 4], 1] = [0.4, 1.0, 0.7]
    allotment = vfc.Allotment(
        alpha=0.4,
        centers=(0, 3),
        clusters=((0, 1, 2), (2, 3, 4)),
        membership=membership,
        score=0.0,
        criterion="F1",
    )

    validation = vfc.external_validation(allotment, [0, 0, 0, 1, 1], ["a", "b"])

    assert validation.purity == 1.0
    assert abs(validation.adjusted_rand_index - 1.0) < 0.5e-12

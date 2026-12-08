"""The algorithms on the closure and on a transitive approximation (TC, TAGA): D-AFC, D-PAFC, H-AFC."""

import itertools

import numpy as np
import pytest

import vfc

TWO_GROUP_DATA = np.array(
    [
        [0.05, 0.05],
        [0.10, 0.08],
        [0.08, 0.12],
        [0.06, 0.09],
        [0.92, 0.95],
        [0.95, 0.90],
        [0.88, 0.93],
        [0.91, 0.88],
    ]
)  # objects 0-3 lie near (0, 0), objects 4-7 near (1, 1)


@pytest.fixture
def two_group_tolerance():
    return vfc.build_tolerance(TWO_GROUP_DATA, distance="euclidean", normalization="minmax")


@pytest.fixture
def two_group_normalized():
    return vfc.normalize(TWO_GROUP_DATA, "minmax")


@pytest.fixture
def sneath_sokal_normalized(sneath_sokal_data):
    return vfc.normalize(sneath_sokal_data, "max")


def covered_objects(allotment):
    return {member for members in allotment.clusters for member in members}


def test_dafc_tc_finds_solutions_for_two_group_data(two_group_tolerance, two_group_normalized):
    ranking = vfc.dafc_tc(two_group_tolerance, data=two_group_normalized)

    assert len(ranking) > 0


def test_dafc_tc_best_solution_covers_all_objects(two_group_tolerance, two_group_normalized):
    # The leap heuristic may select a level with more than two clusters, but every allotment
    # must cover all the objects.
    ranking = vfc.dafc_tc(two_group_tolerance, data=two_group_normalized)

    assert len(ranking) > 0
    assert covered_objects(ranking[0]) == set(range(TWO_GROUP_DATA.shape[0]))


def test_closure_of_two_group_data_is_transitive(two_group_tolerance):
    closure = vfc.max_min_closure(two_group_tolerance)

    through_middle = np.minimum(closure[:, :, None], closure[None, :, :]).max(axis=1)
    assert np.all(closure >= through_middle - 1e-10)


def test_dafc_tc_with_a_low_least_threshold_finds_solutions(two_group_tolerance, two_group_normalized):
    ranking = vfc.dafc_tc(two_group_tolerance, data=two_group_normalized, alpha=0.3)

    assert len(ranking) > 0


def test_dafc_tc_with_a_very_high_least_threshold_returns_a_valid_ranking(two_group_tolerance, two_group_normalized):
    # No allotment may exist at such a threshold; the result is then empty, and not an error.
    ranking = vfc.dafc_tc(two_group_tolerance, data=two_group_normalized, alpha=0.999)

    assert isinstance(ranking, vfc.Ranking)


def test_dpafc_tc_finds_solutions_with_two_clusters(two_group_tolerance, two_group_normalized):
    ranking = vfc.dpafc_tc(two_group_tolerance, data=two_group_normalized)

    assert len(ranking) > 0
    assert any(allotment.cluster_count == 2 for allotment in ranking)


def test_dpafc_tc_allotments_cover_all_objects(two_group_tolerance, two_group_normalized):
    ranking = vfc.dpafc_tc(two_group_tolerance, data=two_group_normalized)

    for allotment in ranking:
        assert covered_objects(allotment) == set(range(TWO_GROUP_DATA.shape[0])), (
            f"c={allotment.cluster_count}, alpha={allotment.alpha:.3f}"
        )


def test_dafc_taga_with_the_mean_finds_solutions(two_group_tolerance, two_group_normalized):
    ranking = vfc.dafc_taga(two_group_tolerance, data=two_group_normalized, operator="mean")

    assert len(ranking) > 0


@pytest.mark.parametrize("operator", ["max", "min", "mean", "median"])
def test_dafc_taga_runs_with_every_operator(two_group_tolerance, two_group_normalized, operator):
    ranking = vfc.dafc_taga(two_group_tolerance, data=two_group_normalized, operator=operator)

    assert isinstance(ranking, vfc.Ranking)


def test_hafc_tc_returns_a_hierarchy_with_a_root(two_group_tolerance, two_group_normalized):
    hierarchy = vfc.hafc_tc(two_group_tolerance, data=two_group_normalized)

    assert hierarchy is not None
    assert hierarchy.root is not None


def test_hafc_tc_levels_are_ordered_by_ascending_alpha(two_group_tolerance, two_group_normalized):
    levels = vfc.hafc_tc(two_group_tolerance, data=two_group_normalized).levels

    for coarser, finer in itertools.pairwise(levels):
        assert finer.alpha >= coarser.alpha


def test_hafc_tc_finer_levels_have_at_least_as_many_clusters(two_group_tolerance, two_group_normalized):
    levels = vfc.hafc_tc(two_group_tolerance, data=two_group_normalized).levels

    for coarser, finer in itertools.pairwise(levels):
        assert finer.cluster_count >= coarser.cluster_count


@pytest.mark.parametrize("criterion", ["f1", "f2"])
def test_every_level_of_hafc_tc_equals_the_exhaustive_dafc_search(
    sneath_sokal_tolerance, sneath_sokal_normalized, criterion
):
    closure = vfc.max_min_closure(sneath_sokal_tolerance)

    hierarchy = vfc.hafc_tc(sneath_sokal_tolerance, data=sneath_sokal_normalized, criterion=criterion)

    assert len(hierarchy.levels) > 0
    for level in hierarchy.levels:
        exhaustive = vfc.dafc(closure, level.cluster_count, alpha=level.alpha, criterion=criterion)[0]

        # Same classes and the same optimum; the typical point may differ only among members
        # whose contributions tie up to rounding.
        assert level.score == pytest.approx(exhaustive.score, abs=1e-12)
        assert sorted(level.clusters) == sorted(exhaustive.clusters)


def test_hafc_tc_on_150_objects_does_not_enumerate_center_combinations():
    # The product of the class sizes reaches 10^10 per level, so a combination search would not finish.
    generator = np.random.default_rng(150)
    data = np.arange(150)[:, None] % 3 + generator.random((150, 4))
    tolerance = vfc.build_tolerance(data, distance="squared-euclidean", normalization="max")

    hierarchy = vfc.hafc_tc(tolerance, data=vfc.normalize(data, "max"))

    assert len(hierarchy.levels) > 50
    for level in hierarchy.levels:
        assert sum(level.sizes) == 150

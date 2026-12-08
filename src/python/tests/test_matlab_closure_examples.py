"""The closure algorithms on the Sneath-Sokal data, in the setting of the monograph."""

import itertools

import pytest

import vfc

TOLERANCE = 1e-9


@pytest.fixture
def sneath_sokal_normalized(sneath_sokal_data):
    return vfc.normalize(sneath_sokal_data, "max")


def test_sneath_sokal_dafc_tc_gives_13_and_3_objects_at_the_leap_threshold(
    sneath_sokal_tolerance, sneath_sokal_normalized
):
    best = vfc.dafc_tc(sneath_sokal_tolerance, data=sneath_sokal_normalized)[0]

    assert best.alpha == pytest.approx(0.96875, abs=TOLERANCE)
    assert sorted(best.sizes) == [3, 13]


def test_sneath_sokal_dafc_tc_typical_points(sneath_sokal_tolerance, sneath_sokal_normalized):
    best = vfc.dafc_tc(sneath_sokal_tolerance, data=sneath_sokal_normalized)[0]

    assert best.centers == (5, 9)  # typical points 6 and 10


def test_sneath_sokal_dpafc_tc(sneath_sokal_tolerance, sneath_sokal_normalized):
    best = vfc.dpafc_tc(sneath_sokal_tolerance, data=sneath_sokal_normalized)[0]

    assert best.alpha == pytest.approx(0.96875, abs=TOLERANCE)
    assert best.cluster_count == 2


def test_sneath_sokal_hierarchy_is_refined_level_by_level(sneath_sokal_tolerance, sneath_sokal_normalized):
    levels = vfc.hafc_tc(sneath_sokal_tolerance, data=sneath_sokal_normalized).levels

    counts = [level.cluster_count for level in levels]
    assert len(levels) >= 3
    assert all(finer >= coarser for coarser, finer in itertools.pairwise(counts))

"""Potential numbers of clusters and the choice of the largest size of a cluster."""

import numpy as np
import pytest

import vfc


@pytest.fixture
def sneath_sokal(datasets):
    return vfc.io.load_data(datasets / "sneath_sokal.csv").values


@pytest.fixture
def portraits(datasets):
    return vfc.io.load_tolerance(datasets / "tamura_16.csv")


def test_iris_triangular_bounds_are_the_published_set():
    bounds = vfc.cluster_count_bounds(150, 2, 0.80384, "triangular")

    assert (bounds.least, bounds.largest) == (2, 31)
    assert bounds.possibility[-1] == pytest.approx(0.8041, abs=0.5e-4)


def test_iris_gaussian_bounds_are_the_published_set():
    bounds = vfc.cluster_count_bounds(150, 2, 0.80384, "gaussian")

    assert (bounds.least, bounds.largest) == (2, 12)
    assert bounds.possibility[1] == pytest.approx(0.9981, abs=0.5e-4)
    assert bounds.possibility[-1] == pytest.approx(0.8243, abs=0.5e-4)


def test_sneath_sokal_bounds():
    triangular = vfc.cluster_count_bounds(16, 4, 263.0 / 288.0, "triangular")
    gaussian = vfc.cluster_count_bounds(16, 4, 263.0 / 288.0, "gaussian")

    assert (triangular.least, triangular.largest) == (4, 5)
    assert (gaussian.least, gaussian.largest) == (4, 4)


@pytest.mark.parametrize(
    ("object_count", "cluster_count", "alpha"),
    [(150, 1, 0.5), (150, 150, 0.5), (150, 3, 0.0), (150, 3, 1.0)],
)
def test_invalid_arguments_of_the_bounds_are_rejected(object_count, cluster_count, alpha):
    with pytest.raises(ValueError):
        vfc.cluster_count_bounds(object_count, cluster_count, alpha)


def test_possibility_of_a_count_is_never_negative():
    assert vfc.cluster_count_possibility(16, 4, 0.9, 16) == 0.0
    assert vfc.cluster_count_possibility(16, 4, 0.9, 4) == 1.0


@pytest.mark.parametrize("measure", ["lmf", "qmf", "msc"])
def test_optimal_bound_for_the_portraits_is_six(portraits, measure):
    selection = vfc.select_max_size(portraits, 3, 8, measure=measure)

    assert selection.optimal_max_size == 6
    assert len(selection.steps) == 6
    assert selection.allotment is selection.steps[3].allotment


def test_sneath_sokal_least_bound_is_three_and_optimal_bound_is_five(sneath_sokal):
    tolerance = vfc.build_tolerance(sneath_sokal, distance="squared-euclidean", normalization="max")

    least = vfc.least_max_size(tolerance, data=vfc.normalize(sneath_sokal, "max"))
    selection = vfc.select_max_size(tolerance, 3, 8, measure="lmf")

    assert least == 3  # the closure gives clusters of 13 and 3 objects
    assert selection.optimal_max_size == 5
    assert selection.steps[0].tied


def test_a_bound_without_an_allotment_is_recorded_and_skipped(portraits):
    selection = vfc.select_max_size(portraits, 2, 4, measure="lmf")

    assert selection.steps[0].allotment is None
    assert selection.steps[1].allotment is not None
    assert selection.optimal_max_size is None


def test_an_unknown_measure_or_range_is_rejected_before_the_scan(portraits):
    with pytest.raises(ValueError):
        vfc.select_max_size(portraits, 3, 8, measure="unknown")
    with pytest.raises(ValueError):
        vfc.select_max_size(portraits, 3, np.asarray(portraits).shape[0])

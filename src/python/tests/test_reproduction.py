"""The reference runs of results/reproduction, recomputed and compared value by value.

Every archive file holds the ten best allotments of one run of the command-line tool, the
statistics of its search and, for labelled data, the external indices of the best allotment.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

import vfc

MINMAX = {"normalization": "minmax"}
MONOGRAPH = {"normalization": "max", "distance": "squared-euclidean"}

# name of the run, data file, algorithm, options of the tolerance, options of the algorithm
RUNS = [
    (
        "iris_dafc3_euclidean",
        "iris_labeled.csv",
        "dafc",
        {"distance": "euclidean", **MINMAX},
        {"clusters": 3},
    ),
    ("iris_dafc3_hamming", "iris_labeled.csv", "dafc", {"distance": "hamming", **MINMAX}, {"clusters": 3}),
    (
        "iris_dafc3_chebyshev",
        "iris_labeled.csv",
        "dafc",
        {"distance": "chebyshev", **MINMAX},
        {"clusters": 3},
    ),
    (
        "iris_dafc3_hamming_max_1e-5",
        "iris_labeled.csv",
        "dafc",
        {"distance": "hamming", "normalization": "max", "accuracy": 1e-5},
        {"clusters": 3},
    ),
    (
        "iris_dafc3_euclidean_max_1e-5",
        "iris_labeled.csv",
        "dafc",
        {"distance": "euclidean", "normalization": "max", "accuracy": 1e-5},
        {"clusters": 3},
    ),
    (
        "iris_dafc3_sqeuclid_max_1e-5",
        "iris_labeled.csv",
        "dafc",
        {"accuracy": 1e-5, **MONOGRAPH},
        {"clusters": 3},
    ),
    (
        "iris_dafc3_sqeuclid_max_1e-4",
        "iris_labeled.csv",
        "dafc",
        {"accuracy": 1e-4, **MONOGRAPH},
        {"clusters": 3},
    ),
    (
        "iris_dafc3_sqeuclid_max_1e-3",
        "iris_labeled.csv",
        "dafc",
        {"accuracy": 1e-3, **MONOGRAPH},
        {"clusters": 3},
    ),
    (
        "iris_dafc3_sqeuclid_max_1e-2",
        "iris_labeled.csv",
        "dafc",
        {"accuracy": 1e-2, **MONOGRAPH},
        {"clusters": 3},
    ),
    ("sneath_dpafc_sqeuclid_max_1e-5", "sneath_sokal.csv", "dpafc", {"accuracy": 1e-5, **MONOGRAPH}, {}),
    ("tamura_dafc-u3", "tamura_16.csv", "dafc-u", None, {"max_size": 3}),
    ("tamura_dafc-u4", "tamura_16.csv", "dafc-u", None, {"max_size": 4}),
    ("tamura_dafc-u5", "tamura_16.csv", "dafc-u", None, {"max_size": 5}),
    ("tamura_dafc-u6", "tamura_16.csv", "dafc-u", None, {"max_size": 6}),
    ("tamura_dpafc", "tamura_16.csv", "dpafc", None, {}),
    ("sneath_dafc-u4_sqeuclid_max", "sneath_sokal.csv", "dafc-u", MONOGRAPH, {"max_size": 4}),
    ("sneath_dafc-u5_sqeuclid_max", "sneath_sokal.csv", "dafc-u", MONOGRAPH, {"max_size": 5}),
    ("iris_dafc-u51_sqeuclid_max", "iris_labeled.csv", "dafc-u", MONOGRAPH, {"max_size": 51}),
    ("iris_dafc-u52_sqeuclid_max", "iris_labeled.csv", "dafc-u", MONOGRAPH, {"max_size": 52}),
]

# These runs relax the separation of the clusters many times over; each takes hours in pure Python.
TOO_SLOW = [
    (
        "seeds_dafc3_euclidean",
        "seeds_labeled.csv",
        "dafc",
        {"distance": "euclidean", **MINMAX},
        {"clusters": 3},
    ),
    (
        "wine_dafc3_euclidean",
        "wine_labeled.csv",
        "dafc",
        {"distance": "euclidean", **MINMAX},
        {"clusters": 3},
    ),
    (
        "penguins_dafc3_euclidean",
        "penguins_labeled.csv",
        "dafc",
        {"distance": "euclidean", **MINMAX},
        {"clusters": 3},
    ),
]

ALGORITHMS = {"dafc": vfc.dafc, "dpafc": vfc.dpafc, "dafc-u": vfc.dafc_u}
ABSOLUTE = 1e-9


def repository_root() -> Path:
    for folder in Path(__file__).resolve().parents:
        if (folder / "results" / "reproduction").is_dir() and (folder / "datasets").is_dir():
            return folder
    raise FileNotFoundError("results/reproduction not found above the tests.")


def run_ids(runs: list[tuple]) -> list[str]:
    return [run[0] for run in runs]


@pytest.mark.parametrize(
    ("name", "data_file", "algorithm", "tolerance_options", "options"),
    [*RUNS, *(pytest.param(*run, marks=pytest.mark.slow) for run in TOO_SLOW)],
    ids=run_ids(RUNS + TOO_SLOW),
)
def test_reference_run(name, data_file, algorithm, tolerance_options, options, request):
    if request.node.get_closest_marker("slow") and not os.environ.get("VFC_RUN_SLOW"):
        pytest.skip("takes hours in pure Python; set VFC_RUN_SLOW=1 to run it")
    root = repository_root()
    expected = json.loads((root / "results" / "reproduction" / f"{name}.json").read_text(encoding="utf-8-sig"))

    labels = class_names = None
    if tolerance_options is None:
        tolerance = vfc.io.load_tolerance(root / "datasets" / data_file)
    else:
        dataset = vfc.io.load_data(root / "datasets" / data_file)
        labels, class_names = dataset.labels, dataset.class_names
        tolerance = vfc.build_tolerance(dataset.values, **tolerance_options)
    ranking = ALGORITHMS[algorithm](tolerance, **options)

    assert len(ranking) == expected["resultCount"]
    assert ranking.stats.budget_exhausted == expected["search"]["budgetExhausted"]
    for allotment, reference in zip(ranking, expected["results"], strict=False):
        assert allotment.cluster_count == reference["clusterCount"]
        assert allotment.alpha == pytest.approx(reference["alpha"], abs=1e-12)
        assert allotment.score == pytest.approx(reference["score"], abs=ABSOLUTE)
        assert allotment.criterion == reference["criterion"]
        assert list(allotment.centers) == reference["centers"]
        assert [list(members) for members in allotment.clusters] == reference["clusters"]
        measures = vfc.allotment_measures(allotment)
        assert measures.linear_fuzziness == pytest.approx(reference["measures"]["linearFuzziness"], abs=ABSOLUTE)
        assert measures.quadratic_fuzziness == pytest.approx(reference["measures"]["quadraticFuzziness"], abs=ABSOLUTE)
        assert measures.separation_compactness == pytest.approx(
            reference["measures"]["separationCompactness"], abs=ABSOLUTE
        )

    if "validation" in expected:
        validation = vfc.external_validation(ranking[0], labels, class_names)
        reference = expected["validation"]
        assert validation.purity == pytest.approx(reference["purity"], abs=ABSOLUTE)
        assert validation.rand_index == pytest.approx(reference["randIndex"], abs=ABSOLUTE)
        assert validation.adjusted_rand_index == pytest.approx(reference["adjustedRandIndex"], abs=ABSOLUTE)
        assert validation.normalized_mutual_information == pytest.approx(reference["nmi"], abs=ABSOLUTE)
        assert validation.fowlkes_mallows == pytest.approx(reference["fowlkesMallows"], abs=ABSOLUTE)
        assert list(validation.majority_name) == reference["clusterMajority"]


EUCLIDEAN = {"distance": "euclidean", **MINMAX}
TAGA_OPERATORS = ["max", "min", "mean", "median", "umedian", "dmedian", "auto"]

# name of the run, data file, algorithm, options of the tolerance, options of the algorithm
EQUIVALENCE_RUNS = [
    ("iris_dafc-tc_euclidean", "iris_labeled.csv", vfc.dafc_tc, EUCLIDEAN, {}),
    ("iris_dpafc-tc_euclidean", "iris_labeled.csv", vfc.dpafc_tc, EUCLIDEAN, {}),
    ("penguins_dafc-tc_euclidean", "penguins_labeled.csv", vfc.dafc_tc, EUCLIDEAN, {}),
    ("spiral_dafc-tc_euclidean", "sipu_spiral_labeled.csv", vfc.dafc_tc, EUCLIDEAN, {}),
    ("pathbased_dafc-tc_euclidean", "sipu_pathbased_labeled.csv", vfc.dafc_tc, EUCLIDEAN, {}),
    ("zigzag_dafc-tc_euclidean", "graves_zigzag_labeled.csv", vfc.dafc_tc, EUCLIDEAN, {}),
    ("hepta_dafc-tc_euclidean", "fcps_hepta_labeled.csv", vfc.dafc_tc, EUCLIDEAN, {}),
    (
        "zigzag-outliers_dpafc-tc_euclidean",
        "graves_zigzag_outliers_labeled.csv",
        vfc.dpafc_tc,
        EUCLIDEAN,
        {},
    ),
    ("ecoli_dpafc-tc_euclidean", "ecoli_labeled.csv", vfc.dpafc_tc, EUCLIDEAN, {}),
    (
        "iris_dpafc-tc_sqeuclid_max_1e-4",
        "iris_labeled.csv",
        vfc.dpafc_tc,
        {"accuracy": 1e-4, **MONOGRAPH},
        {},
    ),
    (
        "iris_dafc-tc_sqeuclid_max_1e-4",
        "iris_labeled.csv",
        vfc.dafc_tc,
        {"accuracy": 1e-4, **MONOGRAPH},
        {},
    ),
    ("yangwu_dafc-tc_sqeuclid_max", "yang_wu.csv", vfc.dafc_tc, MONOGRAPH, {}),
    ("yangwu_dpafc-tc_sqeuclid_max", "yang_wu.csv", vfc.dpafc_tc, MONOGRAPH, {}),
    ("sneath_dafc-tc_sqeuclid_max", "sneath_sokal.csv", vfc.dafc_tc, MONOGRAPH, {}),
    *(
        (
            f"sneath_dafc-taga-{operator}_sqeuclid_max",
            "sneath_sokal.csv",
            vfc.dafc_taga,
            MONOGRAPH,
            {"operator": operator},
        )
        for operator in TAGA_OPERATORS
    ),
    (
        "iris_dafc-taga-auto_euclidean_max",
        "iris_labeled.csv",
        vfc.dafc_taga,
        {"normalization": "max", "distance": "euclidean"},
        {"operator": "auto"},
    ),
    ("sneath_dafc-to_sqeuclid_max", "sneath_sokal.csv", vfc.dafc_to, MONOGRAPH, {}),
]

HIERARCHY_RUNS = [
    ("iris_hafc-tc_euclidean", vfc.hafc_tc, {}),
    ("iris_hafc-taga-mean_euclidean", vfc.hafc_taga, {"operator": "mean"}),
]


def reference(name: str) -> dict:
    archive = repository_root() / "results" / "reproduction" / f"{name}.json"
    return json.loads(archive.read_text(encoding="utf-8-sig"))


def assert_same_allotment(allotment: vfc.Allotment, expected: dict) -> None:
    assert allotment.cluster_count == expected["clusterCount"]
    assert allotment.alpha == pytest.approx(expected["alpha"], abs=1e-12)
    assert allotment.score == pytest.approx(expected["score"], abs=ABSOLUTE)
    assert list(allotment.centers) == expected["centers"]
    assert [list(members) for members in allotment.clusters] == expected["clusters"]
    assert allotment.tiebreaker == pytest.approx(expected["distTiebreaker"], abs=ABSOLUTE)
    measures = vfc.allotment_measures(allotment)
    assert measures.linear_fuzziness == pytest.approx(expected["measures"]["linearFuzziness"], abs=ABSOLUTE)
    assert measures.quadratic_fuzziness == pytest.approx(expected["measures"]["quadraticFuzziness"], abs=ABSOLUTE)
    assert measures.separation_compactness == pytest.approx(expected["measures"]["separationCompactness"], abs=ABSOLUTE)


@pytest.mark.parametrize(
    ("name", "data_file", "algorithm", "tolerance_options", "options"),
    EQUIVALENCE_RUNS,
    ids=run_ids(EQUIVALENCE_RUNS),
)
def test_reference_run_on_an_equivalence(name, data_file, algorithm, tolerance_options, options):
    expected = reference(name)
    dataset = vfc.io.load_data(repository_root() / "datasets" / data_file)
    tolerance = vfc.build_tolerance(dataset.values, **tolerance_options)
    normalized = vfc.normalize(dataset.values, tolerance_options["normalization"])

    ranking = algorithm(tolerance, data=normalized, **options)

    assert len(ranking) == expected["resultCount"]
    for allotment, expected_allotment in zip(ranking, expected["results"], strict=False):
        assert_same_allotment(allotment, expected_allotment)
    if "validation" in expected:
        validation = vfc.external_validation(ranking[0], dataset.labels, dataset.class_names)
        assert validation.purity == pytest.approx(expected["validation"]["purity"], abs=ABSOLUTE)
        assert validation.adjusted_rand_index == pytest.approx(
            expected["validation"]["adjustedRandIndex"], abs=ABSOLUTE
        )
        assert validation.normalized_mutual_information == pytest.approx(expected["validation"]["nmi"], abs=ABSOLUTE)


@pytest.mark.parametrize(("name", "algorithm", "options"), HIERARCHY_RUNS, ids=run_ids(HIERARCHY_RUNS))
def test_reference_hierarchy(name, algorithm, options):
    expected = reference(name)
    dataset = vfc.io.load_data(repository_root() / "datasets" / "iris_labeled.csv")
    tolerance = vfc.build_tolerance(dataset.values, **EUCLIDEAN)

    hierarchy = algorithm(tolerance, data=vfc.normalize(dataset.values, "minmax"), **options)

    assert len(hierarchy.levels) == len(expected["results"])
    for allotment, expected_level in zip(hierarchy.levels, expected["results"], strict=True):
        assert_same_allotment(allotment, expected_level)
        validation = vfc.external_validation(allotment, dataset.labels, dataset.class_names)
        assert validation.purity == pytest.approx(expected_level["validation"]["purity"], abs=ABSOLUTE)
        assert validation.adjusted_rand_index == pytest.approx(
            expected_level["validation"]["adjustedRandIndex"], abs=ABSOLUTE
        )
    assert hierarchy.root.objects == tuple(range(dataset.values.shape[0]))


def hung_relation() -> vfc.IntuitionisticTolerance:
    datasets = repository_root() / "datasets"
    return vfc.load_intuitionistic_tolerance(
        datasets / "hung_ifs_membership.csv", datasets / "hung_ifs_nonmembership.csv"
    )


def cars(count: int) -> vfc.IntuitionisticData:
    return vfc.load_intuitionistic_data(repository_root() / "datasets" / f"cars{count}_ifs.csv")


INTUITIONISTIC_RUNS = [
    ("ifs_hung_dpaifc_beta-outer", lambda: vfc.dpaifc(hung_relation(), scan_order="beta-outer")),
    ("ifs_hung_dpaifc_beta-inner", lambda: vfc.dpaifc(hung_relation())),
    ("ifs_hung_daifc3", lambda: vfc.daifc(hung_relation(), 3)),
    ("ifs_hung_dpaifc_order-free", lambda: vfc.dpaifc(hung_relation(), scan_order="order-free")),
    ("ifs_cars5_dpaifc-tc", lambda: vfc.dpaifc_tc(cars(5))),
    ("ifs_cars10_dpaifc-tc", lambda: vfc.dpaifc_tc(cars(10))),
    (
        "ifs_cars5_dpaifc_order-free",
        lambda: vfc.dpaifc(vfc.intuitionistic_tolerance(cars(5)), scan_order="order-free"),
    ),
    (
        "ifs_cars10_dpaifc_order-free",
        lambda: vfc.dpaifc(vfc.intuitionistic_tolerance(cars(10)), scan_order="order-free"),
    ),
    ("ifs_cars10_dpaifc-tc_order-free", lambda: vfc.dpaifc_tc(cars(10), scan_order="order-free")),
    (
        "ifs_cars5_daifc-ps2",
        lambda: vfc.daifc_ps(
            vfc.intuitionistic_tolerance(cars(5)),
            2,
            [vfc.Label(0, 1.0, 0.0), vfc.Label(4, 1.0, 0.0)],
            scan_order="beta-outer",
        ),
    ),
]


@pytest.mark.parametrize(("name", "run"), INTUITIONISTIC_RUNS, ids=run_ids(INTUITIONISTIC_RUNS))
def test_reference_run_on_intuitionistic_data(name, run):
    expected = reference(name)

    ranking = run()

    assert len(ranking) == expected["resultCount"]
    assert ranking.stats.nodes_visited == expected["search"]["nodesVisited"]
    for allotment, expected_allotment in zip(ranking, expected["results"], strict=False):
        assert allotment.cluster_count == expected_allotment["clusterCount"]
        assert allotment.alpha == pytest.approx(expected_allotment["alpha"], abs=1e-12)
        assert allotment.beta == pytest.approx(expected_allotment["beta"], abs=1e-12)
        assert allotment.score == pytest.approx(expected_allotment["score"], abs=ABSOLUTE)
        assert allotment.criterion == expected_allotment["criterion"]
        assert allotment.intersection_bound == expected_allotment["intersectionBound"]
        assert list(allotment.centers) == expected_allotment["centers"]
        assert [list(members) for members in allotment.clusters] == expected_allotment["clusters"]
        if expected_allotment.get("distTiebreaker") is not None:
            assert allotment.tiebreaker == pytest.approx(expected_allotment["distTiebreaker"], abs=ABSOLUTE)
    if "thresholds" in expected:
        pairs = ranking.stats.admissible_pairs
        assert len(pairs) == expected["thresholds"]["admissiblePairs"]
        frontier = [(pair.alpha, pair.beta, pair.cluster_count) for pair in pairs if pair.on_frontier]
        assert frontier == [
            (pair["alpha"], pair["beta"], pair["clusterCount"]) for pair in expected["thresholds"]["frontier"]
        ]


def test_reference_run_with_labelled_objects():
    expected = reference("yangwu_dafc-ps2_sqeuclid_max_1e-5")
    dataset = vfc.io.load_data(repository_root() / "datasets" / "yang_wu.csv")
    tolerance = vfc.build_tolerance(dataset.values, accuracy=1e-5, **MONOGRAPH)

    ranking = vfc.dafc_ps(tolerance, 2, [vfc.Label(0, 1.0), vfc.Label(8, 1.0)])

    assert len(ranking) == expected["resultCount"]
    for allotment, expected_allotment in zip(ranking, expected["results"], strict=False):
        assert allotment.alpha == pytest.approx(expected_allotment["alpha"], abs=1e-12)
        assert allotment.score == pytest.approx(expected_allotment["score"], abs=ABSOLUTE)
        assert list(allotment.centers) == expected_allotment["centers"]
        assert [list(members) for members in allotment.clusters] == expected_allotment["clusters"]

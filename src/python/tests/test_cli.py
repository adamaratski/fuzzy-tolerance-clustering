"""The command-line tool: every command, its main options, its reports and its failures."""

from __future__ import annotations

import csv
import json
import subprocess
import sys

import pytest

import vfc
from vfc.cli import main

SNEATH = ["--distance", "squared-euclidean", "--normalize", "max"]


@pytest.fixture
def run(capsys):
    """Run the tool with the arguments and return the exit code, standard output and standard error."""

    def call(*arguments):
        code = main([str(argument) for argument in arguments])
        captured = capsys.readouterr()
        return code, captured.out, captured.err

    return call


@pytest.fixture
def sneath(datasets):
    return str(datasets / "sneath_sokal.csv")


@pytest.fixture
def iris(datasets):
    return str(datasets / "iris_labeled.csv")


@pytest.fixture
def oils(datasets):
    return str(datasets / "ichino_oils_interval.csv")


# --- the program --------------------------------------------------------------------------------------------------


def test_version_and_help_exit_with_zero(run):
    assert run("--version")[0] == 0
    code, output, _ = run("cluster", "--help")
    assert code == 0
    assert "--algorithm" in output


def test_a_missing_command_or_option_is_a_usage_error(run):
    code, output, error = run()
    assert (code, output) == (1, "")
    assert "required" in error
    assert run("cluster", "--algorithm", "dpafc")[0] == 1
    assert run("bogus")[0] == 1
    assert run("matrix")[0] == 1


def test_options_are_not_abbreviated(run, sneath):
    assert run("cluster", "--algo", "dpafc", "--input", sneath)[0] == 1


def test_python_dash_m_runs_the_tool():
    completed = subprocess.run(
        [sys.executable, "-m", "vfc", "bounds", "--objects", "16", "--clusters", "4", "--alpha", "0.5"],
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0
    assert completed.stdout.decode("utf-8").startswith("Potential numbers of clusters: ")


# --- cluster: reports ---------------------------------------------------------------------------------------------


def test_cluster_table(run, sneath):
    code, output, error = run("cluster", "--algorithm", "dpafc", "--input", sneath, *SNEATH)
    assert (code, error) == (0, "")
    lines = output.splitlines()
    assert lines[0] == "#    c    Alpha    F1         Centers                  Sizes"
    assert lines[2] == "1    4    0.9132   0.2235     2,7,10,14                 [5,3,3,5]"
    assert "Best: c=4, α=0.9132, F1=0.2235" in lines
    assert "  Cluster 1 (center=2): [0,1,2,3,4]" in lines
    assert "  Linear fuzziness V_LMF          0.247454" in lines


def test_cluster_table_is_cut_after_twenty_rows(run, sneath):
    _, output, _ = run("cluster", "--algorithm", "dafc", "--clusters", 4, "--input", sneath, *SNEATH)
    assert "more; use --format json or csv for all)" in output


def test_cluster_json_to_a_file(run, sneath, tmp_path):
    target = tmp_path / "result.json"
    code, output, error = run(
        "cluster", "--algorithm", "dpafc", "--input", sneath, *SNEATH, "--format", "json", "--output", target
    )
    assert (code, output) == (0, "")
    assert error == f"Wrote 1 result(s) to {target}\n"
    raw = target.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    document = json.loads(raw)
    assert list(document) == ["results", "search"]
    result = document["results"][0]
    assert list(result) == [
        "clusterCount",
        "alpha",
        "score",
        "distTiebreaker",
        "criterion",
        "centers",
        "clusters",
        "measures",
    ]
    assert result["centers"] == [2, 7, 10, 14]
    assert result["distTiebreaker"] is None
    assert document["search"]["budgetExhausted"] is False


def test_cluster_csv(run, sneath):
    code, output, _ = run("cluster", "--algorithm", "dpafc-tc", "--input", sneath, *SNEATH, "--format", "csv")
    assert code == 0
    rows = list(csv.reader(output.splitlines()))
    assert rows[0] == ["rank", "c", "alpha", "score", "dist_tiebreaker", "centers", "sizes"]
    assert rows[1][0] == "1"
    assert ";" in rows[1][5] or rows[1][5].isdigit()


def test_labelled_data_reports_external_validation(run, iris):
    code, output, error = run("cluster", "--algorithm", "dpafc-tc", "--input", iris, "--top", 2)
    assert code == 0
    assert error == "Labels detected: 3 classes [setosa, versicolor, virginica]\n"
    assert "External validation (best result vs ground truth):" in output
    assert "[setosa]" in output
    _, document, _ = run("cluster", "--algorithm", "dpafc-tc", "--input", iris, "--top", 2, "--format", "json")
    assert set(json.loads(document)["validation"]) == {
        "purity",
        "randIndex",
        "adjustedRandIndex",
        "nmi",
        "fowlkesMallows",
        "clusterMajority",
    }


def test_hierarchy_report(run, iris, tmp_path):
    code, output, _ = run("cluster", "--algorithm", "hafc-tc", "--input", iris)
    assert code == 0
    lines = output.splitlines()
    assert lines[0].startswith("Hierarchy: 75 levels, from 2 to 145 clusters")
    assert lines[1].startswith("Level  Alpha      c     F1         Sizes (typical points)")
    _, document, _ = run("cluster", "--algorithm", "hafc-tc", "--input", iris, "--format", "json")
    assert all("validation" in level for level in json.loads(document)["results"])


# --- cluster: algorithms ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "options",
    [
        ["--algorithm", "dafc", "--clusters", 2],
        ["--algorithm", "dafc", "--clusters", 3, "--alpha", 0.8, "--intersections", 2],
        ["--algorithm", "dafc-u", "--max-size", 4],
        ["--algorithm", "dpafc", "--min-size", 2, "--criterion", "f2"],
        ["--algorithm", "dafc-tc"],
        ["--algorithm", "dafc-tc", "--clusters", 4],
        ["--algorithm", "dafc-tc-alpha", "--alpha", 0.3],
        ["--algorithm", "dpafc-tc"],
        ["--algorithm", "dafc-taga", "--taga", "mean"],
        ["--algorithm", "dafc-taga-alpha", "--alpha", 0.4, "--taga", "median"],
        ["--algorithm", "dpafc-taga"],
        ["--algorithm", "dafc-to"],
        ["--algorithm", "dafc-to", "--opening", "single-linkage-order"],
        ["--algorithm", "dafc-to-alpha", "--alpha", 0.3],
        ["--algorithm", "dpafc-to"],
        ["--algorithm", "hafc-tc"],
        ["--algorithm", "hafc-taga", "--taga", "mean"],
    ],
    ids=lambda options: " ".join(str(option) for option in options),
)
def test_every_algorithm_on_attribute_data(run, sneath, options):
    code, output, _ = run("cluster", "--input", sneath, *SNEATH, *options, "--top", 5)
    assert code == 0
    assert output.strip()


def test_the_algorithms_agree_with_the_library(run, sneath, datasets):
    data = vfc.io.load_data(sneath)
    tolerance = vfc.build_tolerance(data.values, distance="squared-euclidean", normalization="max")
    expected = vfc.dafc(tolerance, 4, max_results=4)
    _, output, _ = run("cluster", "--algorithm", "dafc", "--clusters", 4, "--input", sneath, *SNEATH, "--top", 4)
    rows = [line.split() for line in output.splitlines()[2 : 2 + len(expected)]]
    assert [row[3] for row in rows] == [f"{allotment.score:.4f}" for allotment in expected]


def test_a_relation_is_clustered_without_attribute_data(run, datasets):
    relation = str(datasets / "tamura_16.csv")
    code, output, error = run("cluster", "--algorithm", "dafc-u", "--max-size", 4, "--matrix", "--input", relation)
    assert (code, error) == (0, "")
    assert "Best: c=" in output
    assert run("cluster", "--algorithm", "dpafc-tc", "--matrix", "--input", relation)[0] == 0


@pytest.mark.parametrize("algorithm", ["dpafc-dr", "dpafc-tc-dr", "dpafc-taga-dr"])
def test_reduction_algorithms(run, datasets, algorithm):
    code, output, _ = run("cluster", "--algorithm", algorithm, "--input", datasets / "dave_sen_fruit.csv", "--top", 2)
    assert code == 0
    assert "Best: c=" in output


def test_algorithms_for_intuitionistic_data(run, datasets):
    membership = str(datasets / "hung_ifs_membership.csv")
    nonmembership = str(datasets / "hung_ifs_nonmembership.csv")
    code, output, _ = run("cluster", "--algorithm", "dpaifc", "--input", membership, "--nonmembership", nonmembership)
    assert code == 0
    assert output.splitlines()[0].split()[:4] == ["#", "c", "Alpha", "Beta"]
    code, output, _ = run(
        "cluster",
        *("--algorithm", "dpaifc", "--input", membership, "--nonmembership", nonmembership),
        *("--scan-order", "order-free"),
    )
    assert "Admissible pairs of thresholds: 10." in output
    code, output, _ = run(
        "cluster", *("--algorithm", "daifc", "--clusters", 3, "--input", membership, "--nonmembership", nonmembership)
    )
    assert code == 0
    cars = str(datasets / "cars5_ifs.csv")
    assert run("cluster", "--algorithm", "dpaifc-tc", "--input", cars)[0] == 0
    assert run("cluster", "--algorithm", "dpaifc-tc", "--input", cars, "--ifs-measure", "euclidean")[0] == 0
    code, output, _ = run(
        "cluster", *("--algorithm", "daifc-ps", "--clusters", 2, "--scan-order", "beta-outer", "--input", cars),
        *("--label", "1:1.0:0.0", "--label", "5:1.0:0.0@1", "--ps-rule", "full-scan", "--format", "json"),
    )  # fmt: skip
    assert code == 0
    assert "intersectionBound" in json.loads(output)["results"][0]


def test_partially_supervised_algorithm(run, datasets):
    code, output, _ = run(
        "cluster",
        *("--algorithm", "dafc-ps", "--clusters", 2, "--accuracy", 0.00001),
        *("--input", datasets / "yang_wu.csv", "--label", "1:1.0", "--label", "9:1.0", *SNEATH),
    )
    assert code == 0
    assert "Best: c=2" in output


# --- cluster: other kinds of input --------------------------------------------------------------------------------


def test_interval_valued_data(run, oils):
    code, output, _ = run("cluster", "--algorithm", "dafc", "--clusters", 2, "--interval", "--input", oils)
    assert code == 0
    assert "Best: c=2" in output
    code, _, _ = run(
        "cluster",
        *("--algorithm", "dpafc", "--interval", "--interval-measure", "juyuan", "--lambda", 3, "--input", oils),
    )
    assert code == 0


def test_three_way_data(run, datasets):
    three_way = str(datasets / "sato_sato_threeway.csv")
    assert run("cluster", "--algorithm", "dafc", "--clusters", 3, "--three-way", "--input", three_way)[0] == 0
    code, _, _ = run(
        "cluster",
        *("--algorithm", "dafc", "--clusters", 3, "--three-way", "--distance", "hamming"),
        *("--input", three_way, "--normalize", "max", "--keep-self-similarity"),
    )
    assert code == 0


def test_asymmetric_proximities(run, datasets):
    proximities = str(datasets / "children_dislike.csv")
    assert run("cluster", "--algorithm", "dpafc", "--asymmetric", "--input", proximities)[0] == 0
    code, _, _ = run(
        "cluster",
        *("--algorithm", "dpafc", "--asymmetric", "--symmetrize", "likeness"),
        *("--proximity", "dissimilarity", "--accuracy", 0.001, "--input", proximities),
    )
    assert code == 0


def test_fuzzy_number_data(run, datasets):
    vectors = str(datasets / "yang_ko_vectors.csv")
    code, output, error = run("cluster", "--algorithm", "dpafc", "--fuzzy-numbers", "--input", vectors)
    assert (code, error) == (0, "")
    assert "Best: c=" in output
    code, _, _ = run(
        "cluster", *("--algorithm", "dpafc", "--fuzzy-numbers", "--shape-left", 0.4, "--shape-right", 0.4),
        *("--input", vectors),
    )  # fmt: skip
    assert code == 0


# --- cluster: rules and files -------------------------------------------------------------------------------------


def test_rules_are_written_and_read_by_infer(run, sneath, tmp_path):
    rules = tmp_path / "rules.json"
    code, _, error = run("cluster", "--algorithm", "dpafc", "--input", sneath, *SNEATH, "--rules", rules)
    assert code == 0
    assert error == f"Wrote the inference system (4 rules) to {rules}\n"
    code, output, _ = run("infer", "--system", rules, "--input", "3,3")
    assert code == 0
    lines = output.splitlines()
    assert lines[0] == "System: Mamdani, 2 inputs, 4 rules"
    assert lines[1].startswith("  rule 1   firing strength ")
    assert "  decision: class 1" in lines
    assert "—" in output


def test_a_written_csv_report_has_unix_line_ends(run, sneath, tmp_path):
    target = tmp_path / "result.csv"
    run("cluster", "--algorithm", "dpafc", "--input", sneath, *SNEATH, "--format", "csv", "--output", target)
    assert b"\r" not in target.read_bytes()


# --- cluster: failures --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--algorithm", "dafc"], "'dafc' needs the number of clusters"),
        (["--algorithm", "xx"], "Unknown algorithm key: 'xx'"),
        (["--algorithm", "dafc", "--clusters", 2, "--format", "xml"], "Unknown format: 'xml'"),
        (["--algorithm", "dafc", "--clusters", 1], "the number of clusters must be at least 2"),
        (["--algorithm", "dafc", "--clusters", 2, "--top", 0], "--top must be at least 1."),
        (["--algorithm", "dpafc", "--clusters", 2, "--taga", "mean"], "does not apply to 'dpafc'"),
        (["--algorithm", "dpafc", "--alpha", 0.5], "the threshold α does not apply to 'dpafc'"),
        (["--algorithm", "dpafc", "--distance", "bogus"], "Unknown distance: 'bogus'"),
        (["--algorithm", "dpafc", "--normalize", "bogus"], "Unknown normalisation: 'bogus'"),
        (["--algorithm", "dpafc", "--criterion", "f3"], "Unknown criterion"),
        (["--algorithm", "dafc-u"], "'dafc-u' needs the maximal number of objects in a cluster"),
        (["--algorithm", "dafc-tc-alpha"], "'dafc-tc-alpha' needs the least threshold α"),
        (["--algorithm", "dpafc", "--matrix", "--distance", "euclidean"], "cannot be combined with --matrix"),
        (["--algorithm", "dpafc", "--matrix", "--rules", "r.json"], "--rules needs attribute data"),
        (["--algorithm", "dpaifc", "--matrix"], "given as two matrices"),
        (["--algorithm", "dpaifc", "--rules", "r.json"], "--rules is not available"),
        (["--algorithm", "dpafc", "--nonmembership", "other.csv"], "applies to the intuitionistic algorithms only"),
        (["--algorithm", "dpaifc", "--min-size", 2], "a bound on the cluster size does not apply"),
        (["--algorithm", "dpaifc", "--scan-order", "sideways"], "Unknown scan order"),
        (["--algorithm", "dpafc", "--scan-order", "beta-outer"], "the scan order of the thresholds does not apply"),
        (["--algorithm", "dafc-ps", "--clusters", 2], "'dafc-ps' needs labelled objects"),
        (["--algorithm", "dafc-ps", "--clusters", 2, "--label", "1:abc"], "expected object:y or object:y:f"),
        (["--algorithm", "dafc-ps", "--clusters", 2, "--label", "0:1.0"], "objects are numbered from 1"),
        (["--algorithm", "dafc-ps", "--clusters", 2, "--label", "1:1@x"], "the class after '@' must be an integer"),
        (["--algorithm", "dafc-ps", "--clusters", 2, "--label", "1:1.0:0.0"], "takes a membership grade only"),
        (["--algorithm", "dafc", "--clusters", 2, "--lambda", 3], "need --interval"),
        (["--algorithm", "dafc", "--clusters", 2, "--interval", "--matrix"], "at most one of these kinds of input"),
        (["--algorithm", "dafc", "--clusters", 2, "--interval", "--distance", "euclidean"], "use --interval-measure"),
        (["--algorithm", "dafc", "--clusters", 2, "--interval", "--accuracy", 0.1], "not rounded to an accuracy"),
        (["--algorithm", "dpaifc", "--asymmetric"], "cannot be used with --asymmetric"),
        (["--algorithm", "dpafc", "--asymmetric", "--rules", "r.json"], "--rules needs attribute data"),
        (["--algorithm", "dpafc-dr", "--asymmetric"], "needs attribute data, not a tolerance matrix"),
        (["--algorithm", "dpafc", "--asymmetric", "--symmetrize", "x"], "Unknown symmetrization"),
        (["--algorithm", "dpafc", "--asymmetric", "--proximity", "x"], "Unknown proximity kind"),
    ],
    ids=lambda value: value if isinstance(value, str) else None,
)
def test_invalid_options_are_reported_with_exit_code_two(run, datasets, arguments, message):
    source = datasets / "sneath_sokal.csv"
    if "--asymmetric" in arguments:
        source = datasets / "children_dislike.csv"
    if "--interval" in arguments:
        source = datasets / "ichino_oils_interval.csv"
    if "dpaifc" in arguments and "sideways" not in arguments:
        source = datasets / "hung_ifs_membership.csv"
    if "sideways" in arguments:
        source = datasets / "cars5_ifs.csv"
    code, output, error = run("cluster", "--input", source, *arguments)
    assert (code, output) == (2, "")
    assert error.startswith("Error: ")
    assert message in error


def test_a_missing_file_is_reported(run, tmp_path):
    code, _, error = run("cluster", "--algorithm", "dpafc", "--input", tmp_path / "missing.csv")
    assert code == 2
    assert error == f"Error: Could not find file '{tmp_path / 'missing.csv'}'.\n"


def test_a_file_of_the_wrong_kind_is_reported(run, datasets):
    code, _, error = run(
        "cluster", "--algorithm", "dpafc", "--matrix", "--input", datasets / "ichino_oils_interval.csv"
    )
    assert code == 2
    assert error.startswith("Error: ")


def test_no_allotment_gives_exit_code_three(run, sneath):
    code, output, error = run("cluster", "--algorithm", "dpafc", "--input", sneath, *SNEATH, "--min-size", 9)
    assert (code, output) == (3, "")
    assert error == "No allotment exists for the given parameters.\n"


def test_an_exhausted_budget_is_a_warning(run, iris):
    code, _, error = run(
        "cluster", "--algorithm", "dafc", "--clusters", 4, "--input", iris, "--max-nodes", 1000, "--accuracy", 0.01
    )
    assert "Warning: the combination search stopped after 1,000 nodes" in error
    assert code in (0, 3)


# --- matrix -------------------------------------------------------------------------------------------------------


def test_matrix_build_and_closure(run, sneath, tmp_path, datasets):
    target = tmp_path / "tolerance.csv"
    code, output, error = run("matrix", "build", "--input", sneath, *SNEATH, "--output", target)
    assert (code, output) == (0, "")
    assert error == f"Wrote the 16 × 16 tolerance matrix to {target}\n"
    rows = [line.split(",") for line in target.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 16 and all(len(row) == 16 for row in rows)
    assert rows[0][0] == "1"

    closure = tmp_path / "closure.csv"
    code, _, error = run("matrix", "closure", "--input", target, "--output", closure)
    assert code == 0
    assert error.startswith("Wrote the transitive closure (")
    assert len(closure.read_text(encoding="utf-8").splitlines()) == 16

    code, output, _ = run("matrix", "closure", "--input", datasets / "tamura_5.csv")
    assert output.splitlines()[0] == "1,0.8,0.4,0.5,0.8"


def test_matrix_failures(run, sneath, tmp_path):
    assert run("matrix", "build", "--input", sneath, "--distance", "bogus")[0] == 2
    assert run("matrix", "build", "--input", tmp_path / "none.csv")[0] == 2
    assert run("matrix", "closure", "--input", sneath)[0] == 2


# --- reduce -------------------------------------------------------------------------------------------------------


def test_attribute_selection(run, iris, tmp_path):
    code, output, _ = run("reduce", "--input", iris)
    assert code == 0
    assert output == "Selected 2 of 4 attributes: sepal_length (column 1), sepal_width (column 2)\n"
    target = tmp_path / "reduced.csv"
    code, output, error = run("reduce", "--input", iris, "--method", "dpafc-tc", "--output", target)
    assert code == 0
    assert target.read_text(encoding="utf-8").splitlines()[0].count(",") == output.count("(column ") - 1
    assert "Wrote the reduced data (150 × " in error


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--taga", "mean"], "--taga does not apply to the method 'dpafc'"),
        (["--clusters", 3], "--clusters: these options need --algorithm"),
        (["--algorithm", "dafc", "--method", "dpafc"], "--method selects attributes"),
        (["--algorithm", "dpafc", "--distance", "euclidean"], "--distance: these options do not apply"),
        (["--algorithm", "dpafc", "--representatives", 1], "--representatives must be at least 2."),
        (["--algorithm", "dpafc", "--representatives", 500], "exceeds the number of objects (150)"),
        (["--algorithm", "dpafc", "--no-reduce", "--representatives", 20], "--no-reduce cannot be combined"),
        (["--algorithm", "dpaifc"], "need intuitionistic fuzzy data"),
        (["--algorithm", "dpafc", "--format", "xml"], "Unknown format: 'xml'"),
        (["--algorithm", "dpafc", "--kmeans-normalization", "x"], "Unknown normalisation: 'x'"),
    ],
)
def test_reduce_failures(run, iris, arguments, message):
    code, _, error = run("reduce", "--input", iris, *arguments)
    assert code == 2
    assert message in error


def test_reduction_of_large_data(run, iris, tmp_path):
    code, output, error = run("reduce", "--algorithm", "dafc", "--clusters", 3, "--input", iris, "--top", 2)
    assert code == 0
    assert output.startswith("Representatives: 12 interval-valued objects for 150 objects\n\n#    c    Alpha")
    assert "Labels detected" in error

    _, document, _ = run("reduce", "--algorithm", "dpafc", "--input", iris, "--top", 2, "--format", "json")
    assert json.loads(document)["reduction"] == {"representatives": 12, "objects": 150, "reduced": True}

    target = tmp_path / "result.csv"
    code, output, error = run(
        "reduce", "--algorithm", "dpafc-tc", "--input", iris, "--top", 2, "--format", "csv", "--output", target
    )
    assert code == 0
    assert "Representatives: 12 interval-valued objects for 150 objects\n" in error
    assert target.read_text(encoding="utf-8").startswith("rank,c,alpha,")

    code, output, _ = run("reduce", "--algorithm", "dpafc-tc", "--input", iris, "--no-reduce", "--top", 1)
    assert output.startswith("Representatives: 150 (no reduction: every object is its own class)")


def test_reduction_with_a_partition_file(run, iris, tmp_path):
    labels = [str(index // 25) for index in range(150)]
    partition = tmp_path / "partition.csv"
    partition.write_text("class\n" + "\n".join(labels) + "\n", encoding="utf-8")
    code, output, _ = run("reduce", "--algorithm", "dpafc-tc", "--input", iris, "--partition", partition, "--top", 1)
    assert code == 0
    assert output.startswith("Representatives: 6 interval-valued objects for 150 objects (partition from file)")
    partition.write_text("0\n1\n", encoding="utf-8")
    code, _, error = run("reduce", "--algorithm", "dpafc-tc", "--input", iris, "--partition", partition)
    assert code == 2
    assert "2 labels for 150 objects." in error


# --- infer --------------------------------------------------------------------------------------------------------


def test_infer_failures(run, sneath, tmp_path):
    assert run("infer", "--system", tmp_path / "none.json", "--input", "1,2")[0] == 2
    assert run("infer", "--system", sneath, "--input", "1,2")[0] == 2
    rules = tmp_path / "rules.json"
    run("cluster", "--algorithm", "dpafc", "--input", sneath, *SNEATH, "--rules", rules)
    code, _, error = run("infer", "--system", rules, "--input", "1,x")
    assert (code, error) == (2, "Error: The input string 'x' was not in a correct format.\n")
    assert run("infer", "--system", rules, "--input", "1,2,3")[0] == 2


# --- size and bounds ----------------------------------------------------------------------------------------------


def test_size(run, sneath):
    code, output, _ = run("size", "--input", sneath, *SNEATH)
    assert code == 0
    lines = output.splitlines()
    assert lines[0] == "Smallest cluster of the principal allotment: 3 objects (u_min)"
    assert lines[1].startswith("u     alpha      w    c    V_LMF")
    assert lines[3].endswith("[2,1,1,1,2,1,2,1,1,1,2,1]  (tied typical points)")
    assert lines[-1] == "Optimal maximal number of objects: u* = 5 (the lmf measure is the same at u = 6)"


def test_size_warns_when_a_search_runs_out_of_budget(run, sneath):
    code, output, error = run("size", "--input", sneath, *SNEATH, "--max-nodes", 20)
    assert code == 0
    assert "no allotment" in output
    assert error == "Warning: a combination search stopped at its node budget; rows of the table may be incomplete.\n"


def test_size_options(run, sneath, datasets):
    code, output, _ = run("size", "--input", sneath, *SNEATH, "--from", 3, "--to", 4, "--measure", "msc")
    assert code == 0
    assert "No plateau of the msc measure in u = 3..4; widen the range with --to." in output
    code, output, _ = run("size", "--input", datasets / "tamura_16.csv", "--matrix", "--to", 7)
    assert code == 0
    assert "u*" in output or "No plateau" in output


def test_size_failures(run, sneath):
    assert run("size", "--input", sneath, "--measure", "bogus", "--from", 3, "--to", 4)[0] == 2
    assert run("size", "--input", sneath, "--from", 3, "--to", 99)[0] == 2


def test_bounds(run):
    code, output, _ = run("bounds", "--objects", 150, "--clusters", 2, "--alpha", 0.80384, "--shape", "gaussian")
    lines = output.splitlines()
    assert code == 0
    assert lines[0] == "Potential numbers of clusters: 2 … 12"
    assert lines[1] == "  c = 2    possibility 1.0000"
    assert run("bounds", "--objects", 16, "--clusters", 4, "--alpha", 1.5)[0] == 2
    code, _, error = run("bounds", "--objects", 16, "--clusters", 4, "--alpha", 0.5, "--shape", "bell")
    assert (code, error) == (2, "Error: Unknown shape: 'bell'. Valid names: triangular, gaussian\n")


# --- interval-valued data -----------------------------------------------------------------------------------------


def test_interval_stability(run, oils, tmp_path):
    code, output, _ = run("interval-stability", "--input", oils)
    assert code == 0
    lines = output.splitlines()
    assert lines[0] == "Objects: 8, attributes: 3 (objects are numbered from 1)"
    assert lines[1] == "Structure: unstable"
    assert lines[2] == "Lower bounds: threshold 0.789977, 2 clusters"
    assert lines[-1] == "Plausible numbers of clusters: {2, 3, 4}"

    target = tmp_path / "stability.json"
    code, output, error = run("interval-stability", "--input", oils, "--format", "json", "--output", target)
    assert (code, output) == (0, "")
    assert error == f"Wrote the report to {target}\n"
    document = json.loads(target.read_text(encoding="utf-8"))
    assert document["plausibleCounts"] == [2, 3, 4]
    assert document["lower"]["classes"][0]["members"] == [1]
    assert document["lower"]["classes"][0]["names"] == ["linseed"]


def test_interval_stability_options(run, oils):
    code, output, _ = run(
        "interval-stability", "--input", oils, *("--snorm", "probsum", "--bound-normalization", "joint"),
        *("--leap", "difference", "--interval-scaling", "max"),
    )  # fmt: skip
    assert code == 0
    assert "(probsum S-norm)" in output
    code, _, error = run("interval-stability", "--input", oils, "--leap", "bogus")
    assert (code, error) == (2, "Error: Unknown leap form: 'bogus'. Valid names: ratio, difference\n")
    assert run("interval-stability", "--input", oils, "--format", "csv")[0] == 2


def test_interval_structure(run, oils):
    code, output, _ = run("interval-structure", "--input", oils)
    assert code == 0
    lines = output.splitlines()
    assert lines[1].startswith("Structure of the matrices of bounds: unstable (lower: c = 2 at 0.789977;")
    assert "4    no allotment" in lines
    assert "Selected allotment: c = 2, alpha = 0.818499, F1 = 0.1867" in lines
    assert lines[-1] == "  Cluster 2 (typical point 8 (hog_fat)): 5 (camellia), 7 (beef_tallow), 8 (hog_fat)"

    _, document, _ = run("interval-structure", "--input", oils, "--format", "json")
    selected = json.loads(document)["selected"]
    assert selected["clusters"][1]["typicalPoint"] == 8
    assert selected["clusters"][1]["names"] == ["camellia", "beef_tallow", "hog_fat"]

    code, output, _ = run(
        "interval-structure", "--input", oils, "--clusters", "2,3", "--validity", "lmf", "--validity-direction", "min"
    )
    assert code == 0
    assert "Numbers of clusters given with --clusters." in output
    assert "V_LMF" in output


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (
            ["--clusters", "2,x"],
            "--clusters expects whole numbers separated by commas, for example 2,3,4; found '2,x'.",
        ),
        (["--validity", "bogus"], "Unknown validity measure: 'bogus'. Valid names: qmf, lmf, msc"),
        (["--validity-direction", "up"], "Unknown validity direction: 'up'. Valid names: max, min"),
        (["--interval-measure", "bogus"], "Unknown interval measure"),
    ],
)
def test_interval_structure_failures(run, oils, arguments, message):
    code, _, error = run("interval-structure", "--input", oils, *arguments)
    assert code == 2
    assert message in error


def test_project_paths(run, datasets, tmp_path):
    paths = datasets / "project_paths_interval.csv"
    code, output, _ = run("project-paths", "--input", paths)
    assert code == 0
    lines = output.splitlines()
    assert lines[0] == "Paths: 4, activities: 10 (paths are numbered from 1)"
    assert "Rule: density. Selected clusters: 1" in lines
    assert lines[-1] == "Selected paths: 1 (1-2-7-17-21)"

    code, output, _ = run("project-paths", "--input", paths, "--select", "lmf", "--format", "json")
    document = json.loads(output)
    assert document["rule"] == "lmf"
    assert document["selectedPaths"] == [1]
    assert [entry["cluster"] for entry in document["indices"]] == [1, 2]
    assert run("project-paths", "--input", paths, "--select", "bogus")[0] == 2


# --- preference relations -----------------------------------------------------------------------------------------


def test_preference(run, datasets, tmp_path):
    relations = datasets / "preference_six_relations.csv"
    code, output, _ = run("preference", "--input", relations)
    assert code == 0
    lines = output.splitlines()
    assert lines[0] == "Relations: 6, alternatives: 4"
    assert lines[3] == "         R1       R2       R3       R4       R5       R6      "
    assert "Allotment of the relations: c = 2, alpha = 0.2759, F1 = 1.0345" in lines
    assert "  Cluster 1: {R1, R2, R3}, typical relation R1" in lines
    assert "  R1         0.4375  (typical)" in lines
    assert lines[-2] == "Ranking: a3 > a2 > a1 > a4"
    assert lines[-1] == "Best alternative(s): a3 with degree 0.8000"

    code, output, _ = run("preference", "--input", relations, "--format", "json")
    document = json.loads(output)
    assert document["bestAlternatives"] == ["a3"]
    assert document["allotment"]["clusters"][0]["relations"] == ["R1", "R2", "R3"]
    assert len(document["distances"]) == 6

    target = tmp_path / "preference.txt"
    code, _, error = run("preference", "--input", relations, "--weights", "1,2,3,4,5,6", "--output", target)
    assert code == 0
    assert error == f"Wrote the report to {target}\n"
    assert "Best alternative(s):" in target.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--weights", "1,2,3"], "--weights: 3 weights for 6 relations."),
        (["--weights", "a,b"], "--weights expects numbers separated by commas; found 'a,b'."),
        (["--weights", "1,-2,3,4,5,6"], "the weights must not be negative"),
        (["--tie-tolerance", -1], "--tie-tolerance must not be negative."),
        (["--format", "xml"], "Unknown format: 'xml'. Valid names: table, json"),
    ],
)
def test_preference_failures(run, datasets, arguments, message):
    code, _, error = run("preference", "--input", datasets / "preference_six_relations.csv", *arguments)
    assert code == 2
    assert message in error

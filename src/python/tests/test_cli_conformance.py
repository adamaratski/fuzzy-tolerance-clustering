"""The command lines of results/reproduce.py run through ``vfc.cli.main``, compared with the archived JSON files.

The list of runs is read from the script that produced the archive, so the two cannot drift apart.
"""

from __future__ import annotations

import ast
import json
import math
import os
from pathlib import Path

import pytest

from vfc.cli import main

ABSOLUTE = 1e-9
SLOW_RUNS = {"seeds_dafc3_euclidean", "wine_dafc3_euclidean", "penguins_dafc3_euclidean"}


def repository_root() -> Path:
    for folder in Path(__file__).resolve().parents:
        if (folder / "results" / "reproduction").is_dir() and (folder / "datasets").is_dir():
            return folder
    raise FileNotFoundError("results/reproduction not found above the tests.")


def archived_runs(root: Path) -> list[tuple[str, str, str, list[str]]]:
    """The runs (name, data file, algorithm, options) listed in results/reproduce.py."""
    tree = ast.parse((root / "results" / "reproduce.py").read_text(encoding="utf-8"))
    wanted = {"MINMAX", "MONO", "NONMEMBERSHIP", "runs"}
    statements = [
        statement
        for statement in tree.body
        if isinstance(statement, ast.Assign)
        and len(statement.targets) == 1
        and isinstance(statement.targets[0], ast.Name)
        and statement.targets[0].id in wanted
    ]
    namespace: dict = {"root": root, "str": str}
    exec(compile(ast.Module(statements, type_ignores=[]), "reproduce.py", "exec"), namespace)
    return [tuple(run) for run in namespace["runs"]]


ROOT = repository_root()
RUNS = archived_runs(ROOT)


def assert_same(actual, expected, path="$"):
    """Equal structure and keys; numbers within the absolute tolerance."""
    if isinstance(expected, dict):
        assert isinstance(actual, dict), path
        assert set(actual) == set(expected), f"{path}: keys {sorted(actual)} != {sorted(expected)}"
        for key, value in expected.items():
            assert_same(actual[key], value, f"{path}.{key}")
    elif isinstance(expected, list):
        assert isinstance(actual, list), path
        assert len(actual) == len(expected), f"{path}: {len(actual)} items, expected {len(expected)}"
        for position, (actual_item, expected_item) in enumerate(zip(actual, expected, strict=True)):
            assert_same(actual_item, expected_item, f"{path}[{position}]")
    elif isinstance(expected, bool) or expected is None or isinstance(expected, str):
        assert actual == expected, path
    else:
        assert math.isclose(actual, expected, rel_tol=ABSOLUTE, abs_tol=ABSOLUTE), f"{path}: {actual} != {expected}"


@pytest.mark.parametrize(
    ("name", "data_file", "algorithm", "options"),
    [pytest.param(*run, marks=pytest.mark.slow) if run[0] in SLOW_RUNS else run for run in RUNS],
    ids=[run[0] for run in RUNS],
)
def test_archived_run(name, data_file, algorithm, options, tmp_path):
    if name in SLOW_RUNS and not os.environ.get("VFC_RUN_SLOW"):
        pytest.skip("takes hours in pure Python; set VFC_RUN_SLOW=1 to run it")
    target = tmp_path / f"{name}.json"
    arguments = ["cluster", "--algorithm", algorithm, "--input", str(ROOT / "datasets" / data_file)]
    arguments += ["--format", "json", "--output", str(target), *options]
    if not name.startswith("ifs_"):
        arguments += ["--criterion", "f1"]

    assert main(arguments) == 0

    expected = json.loads((ROOT / "results" / "reproduction" / f"{name}.json").read_text(encoding="utf-8-sig"))
    produced = json.loads(target.read_bytes().decode("utf-8"))
    assert len(produced["results"]) == expected["resultCount"]
    kept = len(expected["results"])
    comparable = {**produced, "results": produced["results"][:kept], "resultCount": expected["resultCount"]}
    # The number of nodes depends on how the search is organised, so it is compared only where the archive of the
    # intuitionistic runs fixes it; the other runs are compared on everything else.
    if not name.startswith("ifs_"):
        comparable["search"] = {**comparable["search"], "nodesVisited": expected["search"]["nodesVisited"]}
    assert_same(comparable, expected)

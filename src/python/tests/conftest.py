"""Shared data of the tests: the datasets directory and the examples of the book."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import vfc

# The 5 x 5 fuzzy tolerance of the worked example of the book.
BOOK_TOLERANCE = np.array(
    [
        [1.0, 0.8, 0.0, 0.1, 0.2],
        [0.8, 1.0, 0.4, 0.0, 0.9],
        [0.0, 0.4, 1.0, 0.0, 0.0],
        [0.1, 0.0, 0.0, 1.0, 0.5],
        [0.2, 0.9, 0.0, 0.5, 1.0],
    ]
)

# Closure of the book tolerance (chapter 3).
BOOK_CLOSURE = np.array(
    [
        [1.0, 0.8, 0.4, 0.5, 0.8],
        [0.8, 1.0, 0.4, 0.5, 0.9],
        [0.4, 0.4, 1.0, 0.4, 0.4],
        [0.5, 0.5, 0.4, 1.0, 0.5],
        [0.8, 0.9, 0.4, 0.5, 1.0],
    ]
)

# Sneath-Sokal data: 16 objects with two attributes.
SNEATH_SOKAL_COORDINATES = np.array(
    [
        [0, 4], [0, 3], [1, 5], [2, 4], [3, 3], [2, 2], [2, 1], [1, 0],
        [5, 5], [6, 5], [7, 6], [5, 3], [7, 3], [6, 2], [6, 1], [8, 1],
    ],
    dtype=float,
)  # fmt: skip

# Three objects, the first two and the last two pairwise tolerant at 0.9: no fully separated
# allotment among two clusters exists.
CHAIN_OF_THREE = np.array([[1.0, 0.9, 0.3], [0.9, 1.0, 0.9], [0.3, 0.9, 1.0]])

# Settings of the monograph for the Sneath-Sokal data.
MONOGRAPH_SETTING = {"distance": "squared-euclidean", "normalization": "max"}


def find_datasets_directory(start: Path) -> Path:
    """The directory ``datasets`` of the repository, found by walking up from ``start``."""
    for parent in start.resolve().parents:
        candidate = parent / "datasets"
        if (candidate / "tamura_16.csv").is_file():
            return candidate
    raise FileNotFoundError("The directory 'datasets' of the repository was not found.")


@pytest.fixture(scope="session")
def datasets() -> Path:
    return find_datasets_directory(Path(__file__))


@pytest.fixture
def book_tolerance():
    return BOOK_TOLERANCE.copy()


@pytest.fixture
def book_closure():
    return BOOK_CLOSURE.copy()


@pytest.fixture
def chain_of_three():
    return CHAIN_OF_THREE.copy()


@pytest.fixture
def sneath_sokal_data():
    return SNEATH_SOKAL_COORDINATES.copy()


@pytest.fixture
def sneath_sokal_tolerance(sneath_sokal_data):
    return vfc.build_tolerance(sneath_sokal_data, **MONOGRAPH_SETTING)


@pytest.fixture
def tamura_tolerance(datasets):
    """Tamura's fuzzy tolerance on 16 portraits."""
    return vfc.io.load_tolerance(datasets / "tamura_16.csv")


@pytest.fixture
def make_tolerance():
    """Factory of a fuzzy tolerance: ``make_tolerance(size, {(row, column): value})``."""

    def build(size, values):
        tolerance = np.eye(size)
        for (row, column), value in values.items():
            tolerance[row, column] = tolerance[column, row] = value
        return tolerance

    return build


@pytest.fixture
def clustered_data_tolerance():
    """Factory of the tolerance of random data in four well separated groups."""

    def build(object_count, seed):
        generator = np.random.default_rng(seed)
        data = np.arange(object_count)[:, None] % 4 * 2.0 + generator.random((object_count, 3))
        return vfc.build_tolerance(data, distance="euclidean", normalization="minmax")

    return build

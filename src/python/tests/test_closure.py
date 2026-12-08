"""The spanning-tree closure against the definition: the plain max-min iteration."""

import numpy as np
import pytest

import vfc


def random_tolerance(size, seed, step=None, zero_share=0.0):
    generator = np.random.default_rng(seed)
    tolerance = np.eye(size)
    for row in range(size):
        for column in range(row + 1, size):
            value = 0.0 if generator.random() < zero_share else generator.random()
            if step is not None:
                value = round(value / step) * step  # a coarse step produces many equal entries
            tolerance[row, column] = tolerance[column, row] = value
    return tolerance


def reference_closure(relation):
    """Max-min iteration over the pivots, O(n^3)."""
    result = relation.copy()
    for pivot in range(relation.shape[0]):
        through_pivot = np.minimum(result[:, pivot, None], result[None, pivot, :])
        result = np.maximum(result, through_pivot)
    return result


@pytest.mark.parametrize(
    ("size", "seed", "step", "zero_share"),
    [
        (2, 1, None, 0.0),
        (17, 2, None, 0.0),
        (60, 3, 0.1, 0.0),  # many ties
        (60, 4, 0.25, 0.5),  # ties and a sparse relation with zeros
        (150, 5, None, 0.0),
    ],
)
def test_closure_equals_the_max_min_iteration_bit_for_bit(size, seed, step, zero_share):
    relation = random_tolerance(size, seed, step, zero_share)

    closure = vfc.max_min_closure(relation)

    assert np.array_equal(closure, reference_closure(relation))


def test_closure_is_transitive_and_idempotent():
    closure = vfc.max_min_closure(random_tolerance(40, 11, 0.05))

    through_middle = np.minimum(closure[:, :, None], closure[None, :, :]).max(axis=1)
    assert np.all(closure >= through_middle)
    assert np.array_equal(vfc.max_min_closure(closure), closure)


def test_closure_of_a_non_reflexive_matrix_falls_back_to_the_max_min_iteration():
    relation = random_tolerance(12, 21)
    relation[3, 3] = 0.4  # not a tolerance any more

    closure = vfc.max_min_closure(relation)

    assert np.array_equal(closure, reference_closure(relation))

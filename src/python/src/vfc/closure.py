"""Transitive closure and transitive opening of a fuzzy relation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .tolerance import LEVEL_TOLERANCE, snap_levels

__all__ = ["OpeningMerge", "max_min_closure", "transitive_opening", "transitive_opening_merges"]

FloatArray = NDArray[np.float64]


def max_min_closure(relation: ArrayLike) -> FloatArray:
    """Max-min transitive closure of a fuzzy relation.

    For a fuzzy tolerance (symmetric, unit diagonal) the closure is read off a maximum
    spanning tree in O(n²): the closure value of two objects is the weakest link of the tree
    path between them. Any other relation is closed by the Floyd–Warshall scheme in O(n³).
    Both ways only select values of the relation, so the result contains no rounding noise.
    """
    values = np.array(relation, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError(f"A square matrix is expected, got an array of shape {values.shape}.")
    is_tolerance = bool((np.diagonal(values) == 1.0).all() and (values == values.T).all())
    return _spanning_tree_closure(values) if is_tolerance else _floyd_warshall_closure(values)


def _spanning_tree_closure(tolerance: FloatArray) -> FloatArray:
    size = tolerance.shape[0]
    closure = np.eye(size)
    if size < 2:
        return closure

    # Prim's algorithm: `parent[vertex]` is the tree vertex with the strongest link to `vertex`.
    in_tree = np.zeros(size, dtype=bool)
    strongest_link = np.full(size, -np.inf)
    strongest_link[0] = np.inf
    parent = np.zeros(size, dtype=np.intp)
    edges: list[tuple[float, int, int]] = []
    for _ in range(size):
        vertex = int(np.where(in_tree, -np.inf, strongest_link).argmax())
        in_tree[vertex] = True
        if vertex != 0:
            edges.append((float(strongest_link[vertex]), vertex, int(parent[vertex])))
        improved = ~in_tree & (tolerance[vertex] > strongest_link)
        strongest_link[improved] = tolerance[vertex][improved]
        parent[improved] = vertex

    # Replaying the tree edges from the strongest down, each edge joins two components, and
    # it is the weakest link of every path between them.
    edges.sort(key=lambda edge: -edge[0])
    component = list(range(size))
    members: dict[int, list[int]] = {vertex: [vertex] for vertex in range(size)}
    for weight, vertex, neighbour in edges:
        first, second = component[vertex], component[neighbour]
        closure[np.ix_(members[first], members[second])] = weight
        closure[np.ix_(members[second], members[first])] = weight
        if len(members[first]) < len(members[second]):
            first, second = second, first
        for moved in members[second]:
            component[moved] = first
        members[first].extend(members.pop(second))
    return closure


def _floyd_warshall_closure(relation: FloatArray) -> FloatArray:
    closure = relation.copy()
    for pivot in range(closure.shape[0]):
        through_pivot = np.minimum(closure[:, pivot, None], closure[None, pivot, :])
        np.maximum(closure, through_pivot, out=closure)
    return closure


@dataclass(frozen=True)
class OpeningMerge:
    """One step of the construction of a transitive opening: two groups joined at a value."""

    first_group: tuple[int, ...]
    second_group: tuple[int, ...]
    value: float


def transitive_opening(
    tolerance: ArrayLike,
    method: str = "complete-linkage",
    *,
    tie_tolerance: float = LEVEL_TOLERANCE,
) -> FloatArray:
    """A transitive opening of a fuzzy tolerance: a fuzzy equivalence that lies below it.

    ``complete-linkage`` joins, step by step, the two groups whose weakest mutual link is
    the strongest. ``single-linkage-order`` joins the groups in the order of the strongest
    single links and gives every joined pair the weakest link between the two groups.
    """
    return transitive_opening_merges(tolerance, method, tie_tolerance=tie_tolerance)[0]


def transitive_opening_merges(
    tolerance: ArrayLike,
    method: str = "complete-linkage",
    *,
    tie_tolerance: float = LEVEL_TOLERANCE,
) -> tuple[FloatArray, tuple[OpeningMerge, ...]]:
    """The transitive opening together with the merges that built it, in their order."""
    key = method.strip().lower()
    if key not in ("", "complete-linkage", "single-linkage-order"):
        raise ValueError(
            f"Unknown method of the transitive opening: '{method}'. Valid names: complete-linkage, single-linkage-order"
        )
    working = snap_levels(tolerance, tie_tolerance)
    builder = _OpeningBuilder(working)
    if key == "single-linkage-order":
        builder.merge_by_single_linkage_order()
    else:
        builder.merge_by_complete_linkage()
    return builder.opening, tuple(builder.merges)


class _OpeningBuilder:
    def __init__(self, tolerance: FloatArray) -> None:
        self.tolerance = tolerance
        self.size = tolerance.shape[0]
        self.opening = np.eye(self.size)
        self.members: list[list[int]] = [[index] for index in range(self.size)]
        self.least_internal = [1.0] * self.size
        self.group_of = list(range(self.size))
        self.merges: list[OpeningMerge] = []

    def merge_by_complete_linkage(self) -> None:
        link = self.tolerance.copy()
        active = list(range(self.size))
        while len(active) > 1:
            slots = np.array(active)
            first_position, second_position = np.triu_indices(slots.size, 1)
            values = link[slots[first_position], slots[second_position]]
            # of equal values the pair read last wins
            chosen = values.size - 1 - int(values[::-1].argmax())
            kept, absorbed = active[first_position[chosen]], active[second_position[chosen]]
            self._merge(kept, absorbed, float(values[chosen]))
            del active[second_position[chosen]]
            others = [slot for slot in active if slot != kept]
            combined = np.minimum(link[kept, others], link[absorbed, others])
            link[kept, others] = combined
            link[others, kept] = combined

    def merge_by_single_linkage_order(self) -> None:
        rows, columns = np.triu_indices(self.size, 1)
        order = np.lexsort((columns, rows, -self.tolerance[rows, columns]))
        for position in order:
            row_group = self.group_of[rows[position]]
            column_group = self.group_of[columns[position]]
            if row_group == column_group:
                continue
            cross = self.tolerance[np.ix_(self.members[row_group], self.members[column_group])]
            self._merge(row_group, column_group, float(cross.min()))
            if len(self.merges) == self.size - 1:
                break

    def _merge(self, kept: int, absorbed: int, cross_value: float) -> None:
        bridge = min(cross_value, self.least_internal[kept], self.least_internal[absorbed])
        kept_members, absorbed_members = self.members[kept], self.members[absorbed]
        self.opening[np.ix_(kept_members, absorbed_members)] = bridge
        self.opening[np.ix_(absorbed_members, kept_members)] = bridge
        self.merges.append(OpeningMerge(tuple(sorted(kept_members)), tuple(sorted(absorbed_members)), bridge))
        for member in absorbed_members:
            self.group_of[member] = kept
        kept_members.extend(absorbed_members)
        self.members[absorbed] = []
        self.least_internal[kept] = bridge

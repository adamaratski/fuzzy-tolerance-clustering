"""The clustering algorithms by their command-line keys, and the checks of the options that go with them."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .. import applications, prototype, relational, supervision
from ..intuitionistic import (
    daifc,
    dpaifc,
    dpaifc_tc,
    intuitionistic_tolerance,
    load_intuitionistic_data,
    load_intuitionistic_tolerance,
)
from ..results import Ranking
from ..supervision import Label

__all__ = [
    "ALGORITHM_KEYS",
    "AlgorithmOptions",
    "check_options_apply",
    "is_intuitionistic",
    "is_reduction",
    "normalize_key",
    "parse_label",
    "run_intuitionistic",
    "run_on_attributes",
    "run_on_tolerance",
]

ALGORITHM_KEYS = (
    "dafc, dafc-u, dpafc, dafc-tc, dafc-tc-alpha, dpafc-tc, dafc-taga, dafc-taga-alpha, dpafc-taga, "
    "dafc-to, dafc-to-alpha, dpafc-to, dafc-ps, "
    "hafc-tc, hafc-taga, dpafc-dr, dpafc-tc-dr, dpafc-taga-dr, dpaifc, daifc, dpaifc-tc, daifc-ps"
)
_INTUITIONISTIC_KEYS = ("dpaifc", "daifc", "dpaifc-tc", "daifc-ps")

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class AlgorithmOptions:
    """The options that steer an algorithm, with the values the command line gives them by default."""

    distance: str = "euclidean"
    normalization: str = "minmax"
    minkowski_p: float = 3.0
    accuracy: float | None = None
    clusters: int | None = None
    alpha: float | None = None
    taga: str | None = None
    criterion: str = "f1"
    intersections: int | None = None
    min_size: int = 1
    max_size: int = 0
    """Largest number of objects in a cluster; 0 means no bound."""
    max_nodes: int | None = None
    """Node budget of the combination search; ``None`` leaves the default of the algorithm."""
    top: int = 200
    scan_order: str | None = None
    intuitionistic_measure: str | None = None
    opening: str | None = None
    labels: tuple[Label, ...] = ()
    supervision_rule: str | None = None


def normalize_key(algorithm: str) -> str:
    """The key of an algorithm in lower case; an unknown key is an error."""
    key = algorithm.lower().strip()
    if key not in ALGORITHM_KEYS.split(", "):
        raise ValueError(f"Unknown algorithm key: '{algorithm}'. Valid keys: {ALGORITHM_KEYS}")
    return key


def is_intuitionistic(algorithm: str) -> bool:
    """True for the algorithms that work on intuitionistic fuzzy data."""
    return algorithm.lower().strip() in _INTUITIONISTIC_KEYS


def is_reduction(key: str) -> bool:
    """True for the algorithms that reduce the attribute space first (the keys ending in ``-dr``)."""
    return key.endswith("-dr")


def parse_label(text: str) -> Label:
    """A labelled object written ``object:y``, ``object:y:f`` or either followed by ``@class``.

    The object is numbered from 1, ``y`` is its membership grade, ``f`` its non-membership grade
    (intuitionistic data) and the number after ``@`` the class when several objects share one.
    """
    body = text.strip()
    label_class: int | None = None
    class_mark = body.find("@")
    if class_mark >= 0:
        try:
            label_class = int(body[class_mark + 1 :])
        except ValueError:
            raise ValueError(f"Label '{text}': the class after '@' must be an integer.") from None
        body = body[:class_mark]
    parts = body.split(":")
    try:
        if len(parts) not in (2, 3):
            raise ValueError("wrong number of parts")
        object_number = int(parts[0])
        membership = float(parts[1])
    except ValueError:
        raise ValueError(f"Label '{text}': expected object:y or object:y:f, for example 3:0.9 or 3:0.9:0.1.") from None
    nonmembership: float | None = None
    if len(parts) == 3:
        try:
            nonmembership = float(parts[2])
        except ValueError:
            raise ValueError(f"Label '{text}': the non-membership grade is not a number.") from None
    if object_number < 1:
        raise ValueError(f"Label '{text}': objects are numbered from 1.")
    return Label(object_number - 1, membership, nonmembership, label_class)


def check_options_apply(algorithm: str, options: AlgorithmOptions) -> None:
    """Check that every option that was set applies to the algorithm and that the ones it needs are present.

    An option that an algorithm would silently ignore is an error, not a no-op; the message names
    every offending option.
    """
    key = normalize_key(algorithm)
    problems: list[str] = []

    def reject(is_set: bool, option: str, used_by: str) -> None:
        if is_set:
            problems.append(f"{option} does not apply to '{key}' (it is used by {used_by})")

    if key not in ("dafc", "dafc-tc", "daifc", "dafc-ps", "daifc-ps"):
        reject(options.clusters is not None, "the number of clusters", "dafc, dafc-tc, daifc, dafc-ps, daifc-ps")
    if key not in ("dafc-ps", "daifc-ps"):
        reject(len(options.labels) > 0, "labelled objects", "dafc-ps, daifc-ps")
    else:
        if options.clusters is None:
            problems.append(f"'{key}' needs the number of clusters")
        if not options.labels:
            problems.append(f"'{key}' needs labelled objects")
    if key != "daifc-ps":
        reject(bool(options.supervision_rule), "the rule for the intersection bound", "daifc-ps")
    if is_intuitionistic(key):
        reject(
            options.min_size != 1 or options.max_size != 0,
            "a bound on the cluster size",
            "the crisp-relation algorithms",
        )
        reject(options.accuracy is not None, "the accuracy threshold", "the crisp-relation algorithms")
    else:
        reject(bool(options.scan_order), "the scan order of the thresholds", "dpaifc, daifc, dpaifc-tc")
        reject(
            bool(options.intuitionistic_measure), "the intuitionistic similarity measure", "dpaifc, daifc, dpaifc-tc"
        )
    if key == "daifc" and options.clusters is None:
        problems.append("'daifc' needs the number of clusters")
    if key not in ("dafc", "dafc-tc-alpha", "dafc-taga-alpha", "dafc-to-alpha"):
        reject(options.alpha is not None, "the threshold α", "dafc, dafc-tc-alpha, dafc-taga-alpha, dafc-to-alpha")
    if key not in ("dafc-to", "dafc-to-alpha", "dpafc-to"):
        reject(bool(options.opening), "the method of the transitive opening", "dafc-to, dafc-to-alpha, dpafc-to")
    if key not in ("dafc", "dafc-u", "dpafc", "dafc-ps"):
        reject(options.intersections is not None, "the intersection bound w", "dafc, dafc-u, dpafc, dafc-ps")
    if key == "dafc-u" and options.max_size < 1:
        problems.append("'dafc-u' needs the maximal number of objects in a cluster")
    if "taga" not in key:
        reject(bool(options.taga), "the aggregation operator", "the TAGA algorithms")

    if key == "dafc" and options.clusters is None:
        problems.append("'dafc' needs the number of clusters")
    if key in ("dafc-tc-alpha", "dafc-taga-alpha", "dafc-to-alpha") and options.alpha is None:
        problems.append(f"'{key}' needs the least threshold α")
    if options.clusters is not None and options.clusters < 2:
        problems.append("the number of clusters must be at least 2")
    if options.alpha is not None and not 0.0 <= options.alpha <= 1.0:
        problems.append("the threshold α must lie in [0, 1]")
    if options.intersections is not None and options.intersections < 0:
        problems.append("the intersection bound w must not be negative")
    if options.min_size < 1:
        problems.append("the least number of objects in a cluster must be at least 1")

    if problems:
        raise ValueError("; ".join(problems) + ".")


def run_on_tolerance(
    algorithm: str,
    tolerance: FloatArray,
    options: AlgorithmOptions,
    normalized_data: FloatArray | None = None,
) -> Ranking:
    """Run a crisp-relation algorithm on a fuzzy tolerance; a hierarchy is returned as its levels, coarse to fine.

    ``normalized_data`` are the attribute data as normalised for the tolerance; the algorithms that work
    on a transitive relation use them to break ties between typical points.
    """
    key = normalize_key(algorithm)
    if is_intuitionistic(key):
        raise ValueError(
            f"Algorithm '{key}' needs intuitionistic fuzzy data: a membership and a non-membership matrix, "
            "or attribute data given as (membership, non-membership) pairs."
        )
    if is_reduction(key):
        raise ValueError(
            f"Algorithm '{key}' reduces the attribute space and needs attribute data, not a tolerance matrix."
        )
    max_size = options.max_size if options.max_size >= 1 else None
    search = {"max_nodes": options.max_nodes} if options.max_nodes is not None else {}
    common = {"min_size": options.min_size, "criterion": options.criterion, "max_results": options.top}
    bounded = {**common, "max_size": max_size}
    operator = options.taga or "auto"
    opening = options.opening or "complete-linkage"

    if key == "dafc":
        if options.clusters is None:
            raise ValueError("D-AFC(c) needs the number of clusters (--clusters).")
        return relational.dafc(
            tolerance, options.clusters, alpha=options.alpha, intersections=options.intersections, **bounded, **search
        )
    if key == "dafc-ps":
        if options.clusters is None:
            raise ValueError("D-AFC-PS(c) needs the number of clusters (--clusters).")
        if not options.labels:
            raise ValueError("The algorithms with partial supervision need labelled objects (--label).")
        if any(label.nonmembership is not None for label in options.labels):
            raise ValueError("D-AFC-PS(c) takes a membership grade only: --label object:y.")
        return supervision.dafc_ps(
            tolerance, options.clusters, options.labels, intersections=options.intersections, **bounded, **search
        )
    if key == "dafc-u":
        if max_size is None:
            raise ValueError("D-AFC(u) needs the maximal number of objects in a cluster (--max-size).")
        return relational.dafc_u(tolerance, max_size, intersections=options.intersections, **common, **search)
    if key == "dpafc":
        return relational.dpafc(tolerance, intersections=options.intersections or 0, **bounded, **search)
    if key in ("dafc-tc", "dafc-tc-alpha"):
        return prototype.dafc_tc(
            tolerance, data=normalized_data, clusters=options.clusters, alpha=options.alpha, **bounded
        )
    if key == "dpafc-tc":
        return prototype.dpafc_tc(tolerance, data=normalized_data, **bounded)
    if key in ("dafc-taga", "dafc-taga-alpha"):
        return prototype.dafc_taga(tolerance, data=normalized_data, operator=operator, alpha=options.alpha, **bounded)
    if key == "dpafc-taga":
        return prototype.dpafc_taga(tolerance, data=normalized_data, operator=operator, **bounded)
    if key in ("dafc-to", "dafc-to-alpha"):
        return prototype.dafc_to(tolerance, data=normalized_data, method=opening, alpha=options.alpha, **bounded)
    if key == "dpafc-to":
        return prototype.dpafc_to(tolerance, data=normalized_data, method=opening, **bounded)
    if key == "hafc-tc":
        hierarchy = prototype.hafc_tc(
            tolerance, data=normalized_data, min_size=options.min_size, criterion=options.criterion
        )
    else:  # hafc-taga
        hierarchy = prototype.hafc_taga(
            tolerance, data=normalized_data, operator=operator, min_size=options.min_size, criterion=options.criterion
        )
    return Ranking(hierarchy.levels)


def run_on_attributes(algorithm: str, values: FloatArray, options: AlgorithmOptions) -> Ranking:
    """Run an algorithm whose name ends in ``-dr``: reduce the attributes, then D-PAFC on the objects."""
    key = normalize_key(algorithm)
    return applications.reduce_and_cluster(
        values,
        key,
        distance=options.distance,
        normalization=options.normalization,
        accuracy=options.accuracy,
        operator=options.taga or "auto",
        criterion=options.criterion,
        min_size=options.min_size,
        max_size=options.max_size if options.max_size >= 1 else None,
        max_results=options.top,
        max_nodes=options.max_nodes if options.max_nodes is not None else relational.DEFAULT_MAX_NODES,
        minkowski_p=options.minkowski_p,
    ).ranking


def run_intuitionistic(
    algorithm: str, membership_path: str | Path, nonmembership_path: str | Path | None, options: AlgorithmOptions
) -> Ranking:
    """Run an algorithm for intuitionistic fuzzy data.

    The input is the membership matrix together with the non-membership matrix of a tolerance, or,
    without the latter, attribute data in pairs of columns (membership, non-membership).
    """
    key = normalize_key(algorithm)
    if not is_intuitionistic(key):
        raise ValueError(
            f"Algorithm '{key}' does not work on intuitionistic fuzzy data. Use dpaifc, daifc, dpaifc-tc or daifc-ps."
        )
    measure = options.intuitionistic_measure or "hamming"
    search = {"max_nodes": options.max_nodes} if options.max_nodes is not None else {}
    settings = {"scan_order": options.scan_order or "beta-inner", "max_results": options.top, **search}

    if nonmembership_path is not None:
        data = None
        relation = load_intuitionistic_tolerance(membership_path, nonmembership_path)
    else:
        data = load_intuitionistic_data(membership_path)
        relation = None
    if key == "dpaifc-tc":
        return dpaifc_tc(data if data is not None else relation, measure=measure, **settings)
    if relation is None:
        relation = intuitionistic_tolerance(data, measure)
    if key == "dpaifc":
        return dpaifc(relation, **settings)
    if options.clusters is None:
        raise ValueError("D-AIFC(c) needs the number of clusters (--clusters).")
    if key == "daifc":
        return daifc(relation, options.clusters, **settings)
    for label in options.labels:
        if label.nonmembership is None:
            raise ValueError(
                f"The labelled object {label.object_index + 1} needs a non-membership grade for D-AIFC-PS(c): "
                "--label object:y:f."
            )
    rule = (options.supervision_rule or "step10").lower().strip()
    return supervision.daifc_ps(relation, options.clusters, options.labels, rule=rule, **settings)

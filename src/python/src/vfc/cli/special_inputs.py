"""Interval-valued, fuzzy-number, three-way and asymmetric input of ``vfc cluster``, turned into a fuzzy tolerance."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ..uncertain import (
    asymmetric_tolerance,
    fuzzy_number_tolerance,
    interval_tolerance,
    load_asymmetric,
    load_fuzzy_number_data,
    load_interval_data,
    load_three_way_data,
    three_way_tolerance,
)
from .algorithms import AlgorithmOptions, is_intuitionistic

__all__ = ["SpecialInputOptions", "build_tolerance", "check_special_options"]

FloatArray = NDArray[np.float64]

_KIND_OF_OPTION = {
    "--interval-measure": "--interval",
    "--lambda": "--interval",
    "--interval-scaling": "--interval",
    "--shape-left": "--fuzzy-numbers",
    "--shape-right": "--fuzzy-numbers",
    "--object-column": "--three-way",
    "--situation-column": "--three-way",
    "--keep-self-similarity": "--three-way",
    "--symmetrize": "--asymmetric",
    "--proximity": "--asymmetric",
}
_THREE_WAY_DISTANCES = ("hamming", "euclidean", "squared-euclidean")
_NORMALIZATIONS = ("minmax", "max", "none")


@dataclass(frozen=True)
class SpecialInputOptions:
    """The kind of input of ``vfc cluster`` other than attribute data, and the options that describe it."""

    interval: bool = False
    fuzzy_numbers: bool = False
    three_way: bool = False
    asymmetric: bool = False
    interval_measure: str | None = None
    lam: float | None = None
    interval_scaling: str | None = None
    shape_left: float | None = None
    shape_right: float | None = None
    object_column: str | None = None
    situation_column: str | None = None
    keep_self_similarity: bool = False
    symmetrize: str | None = None
    proximity: str | None = None
    given_options: frozenset[str] = frozenset()
    """The names of all the options that were written on the command line."""

    @property
    def any(self) -> bool:
        """True when the input is one of the four kinds that are turned into a tolerance here."""
        return self.interval or self.fuzzy_numbers or self.three_way or self.asymmetric


def check_special_options(
    algorithm: str,
    accuracy: float | None,
    special: SpecialInputOptions,
    *,
    matrix: bool,
    has_nonmembership: bool,
    has_rules: bool,
) -> None:
    """Check which options may be combined with the chosen kind of input."""
    chosen = []
    if matrix:
        chosen.append("--matrix")
    if special.interval:
        chosen.append("--interval")
    if special.fuzzy_numbers:
        chosen.append("--fuzzy-numbers")
    if special.three_way:
        chosen.append("--three-way")
    if special.asymmetric:
        chosen.append("--asymmetric")
    if has_nonmembership:
        chosen.append("--nonmembership")
    if len(chosen) > 1:
        raise ValueError(f"{', '.join(chosen)}: at most one of these kinds of input can be given.")

    kind = chosen[0] if len(chosen) == 1 else None
    misplaced = sorted(
        name for name in special.given_options if name in _KIND_OF_OPTION and _KIND_OF_OPTION[name] != kind
    )
    if misplaced:
        needed = " / ".join(dict.fromkeys(_KIND_OF_OPTION[name] for name in misplaced))
        raise ValueError(
            f"{', '.join(misplaced)}: these options need {needed}"
            + ("." if kind is None else f" and are not available with {kind}.")
        )
    if not special.any:
        return

    if is_intuitionistic(algorithm):
        raise ValueError(
            f"{algorithm}: the intuitionistic algorithms need intuitionistic fuzzy data and cannot be used with {kind}."
        )
    if has_rules:
        raise ValueError(f"--rules needs attribute data: fuzzy rules are built on the attributes, not on {kind} data.")

    for name in ("--distance", "--normalize", "--minkowski-p"):
        if name not in special.given_options:
            continue
        if special.three_way and name != "--minkowski-p":
            continue
        if special.interval:
            hint = " (use --interval-measure and --interval-scaling)."
        elif special.three_way:
            hint = " (the distances of three-way data are hamming, euclidean, squared-euclidean)."
        else:
            hint = "."
        raise ValueError(f"{name}: options on attribute distances do not apply to {kind}{hint}")
    if special.interval and accuracy is not None:
        raise ValueError("--accuracy: the tolerance of interval-valued data is not rounded to an accuracy threshold.")


def build_tolerance(path: str | Path, options: AlgorithmOptions, special: SpecialInputOptions) -> FloatArray:
    """The fuzzy tolerance of the input file, whose kind the special options name."""
    given = special.given_options
    if special.interval:
        return interval_tolerance(
            load_interval_data(path),
            special.interval_measure or "sqeuclid",
            lam=special.lam if special.lam is not None else 2.0,
            scaling=special.interval_scaling or "minmax",
        )
    if special.fuzzy_numbers:
        return fuzzy_number_tolerance(
            load_fuzzy_number_data(path),
            left=special.shape_left if special.shape_left is not None else 0.5,
            right=special.shape_right if special.shape_right is not None else 0.5,
            accuracy=options.accuracy,
        )
    if special.three_way:
        data = load_three_way_data(path, object_column=special.object_column, situation_column=special.situation_column)
        distance = options.distance if "--distance" in given else "squared-euclidean"
        if distance.lower().strip() not in _THREE_WAY_DISTANCES:
            raise ValueError(
                f"Unknown distance of three-way data: '{distance}'. Valid names: {', '.join(_THREE_WAY_DISTANCES)}"
            )
        normalization = options.normalization
        if normalization.lower().strip() not in _NORMALIZATIONS:
            raise ValueError(f"Unknown normalisation: '{normalization}'. Valid names: {', '.join(_NORMALIZATIONS)}")
        return three_way_tolerance(
            data,
            normalization=normalization.lower().strip(),
            distance=distance.lower().strip(),
            keep_self_similarity=special.keep_self_similarity,
            accuracy=options.accuracy,
        )

    proximities = load_asymmetric(path)
    method = (special.symmetrize or "quasi-equivalence").lower().strip()
    if method not in ("quasi-equivalence", "likeness"):
        raise ValueError(f"Unknown symmetrization: '{method}'. Valid names: quasi-equivalence, likeness")
    kind = (special.proximity or "auto").lower().strip()
    if kind not in ("auto", "dissimilarity", "similarity"):
        raise ValueError(f"Unknown proximity kind: '{kind}'. Valid names: auto, dissimilarity, similarity")
    return asymmetric_tolerance(proximities, method=method, kind=kind, accuracy=options.accuracy)

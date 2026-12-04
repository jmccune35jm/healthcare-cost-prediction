"""Assemble honest out-of-fold predictions per family and per selection procedure.

Every evaluated observation receives exactly one outer prediction per procedure, made
by a model whose preprocessing, hyperparameters and (for procedures) family were chosen
without that observation.  Predictions are stored in the deterministic row order of
the modeling table; rows that are not evaluated in a scheme (the earlier panel under
the temporal sensitivity) are ``NaN`` with ``evaluated = False``.

Uniform failure policy: a *family* whose unit failed in **any** outer fold (every
configuration excluded, or no configuration refitted) is removed from every procedure
roster in **all** folds and recorded; the roster is therefore identical across folds.
OLS failing is a procedure failure.  Historical-mean substitution never occurs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from healthcare_cost.evaluation import high_cost
from healthcare_cost.modeling import selection
from healthcare_cost.modeling.cv import OuterSplit, UnitResult
from healthcare_cost.modeling.data import ModelData


class AssemblyError(ValueError):
    """The unit results cannot form a complete, honest out-of-fold prediction set."""


@dataclass
class PredictionSet:
    """Out-of-fold predictions of one family, benchmark or procedure."""

    name: str
    pred: np.ndarray
    pred_raw: np.ndarray
    evaluated: np.ndarray
    extras: dict[str, np.ndarray] = field(default_factory=dict)
    selected_by_fold: dict[int, str] = field(default_factory=dict)  # config or family
    inner_score_by_fold: dict[int, float] = field(default_factory=dict)
    roster: tuple[str, ...] = ()
    failed_families: dict[str, str] = field(default_factory=dict)


def _empty(n: int) -> np.ndarray:
    return np.full(n, np.nan)


def family_prediction_set(
    family: str, units: Mapping[int, UnitResult], splits: Sequence[OuterSplit], n: int
) -> PredictionSet | None:
    """Prediction set of a family, or ``None`` if the family failed in any fold."""
    if {s.outer for s in splits} != set(units):
        raise AssemblyError(f"{family}: units do not cover the outer folds")
    if any(u.failed for u in units.values()):
        return None
    pred, raw = _empty(n), _empty(n)
    evaluated = np.zeros(n, dtype=bool)
    extras: dict[str, np.ndarray] = {}
    out = PredictionSet(family, pred, raw, evaluated)
    for s in splits:
        u = units[s.outer]
        if not np.array_equal(u.evaluation_rows, s.evaluation):
            raise AssemblyError(
                f"{family}: outer fold {s.outer} rows do not match the plan"
            )
        if evaluated[s.evaluation].any():
            raise AssemblyError("an observation was evaluated twice")
        assert u.pred is not None and u.pred_raw is not None
        pred[s.evaluation] = u.pred
        raw[s.evaluation] = u.pred_raw
        evaluated[s.evaluation] = True
        for k, v in u.extras.items():
            extras.setdefault(k, _empty(n))[s.evaluation] = v
        assert u.selected is not None and u.selected_score is not None
        out.selected_by_fold[s.outer] = u.selected
        out.inner_score_by_fold[s.outer] = u.selected_score
    out.extras = extras
    return out


def benchmark_sets(
    data: ModelData, splits: Sequence[OuterSplit]
) -> dict[str, PredictionSet]:
    """M0 (training-fold historical mean) and M1 (prior-year persistence)."""
    n = data.n
    mean_pred, persistence = _empty(n), _empty(n)
    evaluated = np.zeros(n, dtype=bool)
    for s in splits:
        mean_pred[s.evaluation] = float(data.y[s.train].mean())
        persistence[s.evaluation] = data.y_prev[s.evaluation]
        evaluated[s.evaluation] = True
    return {
        "mean": PredictionSet("mean", mean_pred, mean_pred.copy(), evaluated),
        "persistence": PredictionSet(
            "persistence", persistence, persistence.copy(), evaluated.copy()
        ),
    }


def surviving_roster(
    roster: Sequence[str], family_sets: Mapping[str, PredictionSet | None]
) -> tuple[tuple[str, ...], dict[str, str]]:
    """Roster after uniform removal of families that failed in any fold."""
    keep, failed = [], {}
    for f in roster:
        if family_sets.get(f) is None:
            failed[f] = "family failed in at least one outer fold (or was not run)"
        else:
            keep.append(f)
    return tuple(keep), failed


def procedure_set(
    name: str,
    roster: Sequence[str],
    family_sets: Mapping[str, PredictionSet | None],
    splits: Sequence[OuterSplit],
    n: int,
) -> PredictionSet | None:
    """Select a family in every outer fold from inner scores and stitch predictions."""
    keep, failed = surviving_roster(roster, family_sets)
    if "ols" in roster and "ols" not in keep:
        raise AssemblyError("OLS failed: procedure failure (not a family exclusion)")
    if not keep:
        return None
    pred, raw = _empty(n), _empty(n)
    evaluated = np.zeros(n, dtype=bool)
    out = PredictionSet(name, pred, raw, evaluated, roster=keep, failed_families=failed)
    extras: dict[str, np.ndarray] = {}
    for s in splits:
        scores = {}
        for f in keep:
            fs = family_sets[f]
            assert fs is not None
            scores[f] = fs.inner_score_by_fold[s.outer]
        chosen = selection.select_family(scores, keep)
        fs = family_sets[chosen]
        assert fs is not None
        pred[s.evaluation] = fs.pred[s.evaluation]
        raw[s.evaluation] = fs.pred_raw[s.evaluation]
        evaluated[s.evaluation] = True
        out.selected_by_fold[s.outer] = chosen
        out.inner_score_by_fold[s.outer] = scores[chosen]
        for k, v in fs.extras.items():
            extras.setdefault(k, _empty(n))[s.evaluation] = v[s.evaluation]
    out.extras = extras
    return out


def forced_family_set(
    name: str,
    chosen_by_fold: Mapping[int, str],
    family_sets: Mapping[str, PredictionSet | None],
    splits: Sequence[OuterSplit],
    n: int,
) -> PredictionSet:
    """Predictions from a *prescribed* family in each fold (H1 fixed-class variant)."""
    pred, raw = _empty(n), _empty(n)
    evaluated = np.zeros(n, dtype=bool)
    out = PredictionSet(name, pred, raw, evaluated)
    for s in splits:
        fam = chosen_by_fold[s.outer]
        fs = family_sets.get(fam)
        if fs is None:
            raise AssemblyError(f"family {fam} is unavailable for {name}")
        pred[s.evaluation] = fs.pred[s.evaluation]
        raw[s.evaluation] = fs.pred_raw[s.evaluation]
        evaluated[s.evaluation] = True
        out.selected_by_fold[s.outer] = fam
    return out


def fold_local_thresholds(
    data: ModelData,
    splits: Sequence[OuterSplit],
    level: float = high_cost.PERCENTILE_LEVEL,
) -> dict[int, float]:
    """Lower empirical percentile of each outer *training* partition (never EDA's)."""
    return {
        s.outer: high_cost.training_fold_threshold(data.y[s.train], level)
        for s in splits
    }


def check_complete(ps: PredictionSet, expected: np.ndarray) -> dict[str, Any]:
    """Every expected row evaluated exactly once with a finite nonnegative prediction."""
    ok_rows = bool(
        np.array_equal(np.flatnonzero(ps.evaluated), np.flatnonzero(expected))
    )
    finite = bool(np.all(np.isfinite(ps.pred[ps.evaluated])))
    nonneg = bool(np.all(ps.pred[ps.evaluated] >= 0))
    return {"rows_match": ok_rows, "finite": finite, "nonnegative": nonneg}

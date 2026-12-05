"""Assemble honest out-of-fold predictions per family and per selection procedure.

Every evaluated observation receives exactly one outer prediction per procedure, made
by a model whose preprocessing, hyperparameters and (for procedures) family were chosen
without that observation.  Predictions are stored in the deterministic row order of
the modeling table; rows that are not evaluated in a scheme (the earlier panel under
the temporal sensitivity) are ``NaN`` with ``evaluated = False``.

Failure policy (amendment 002, R3), applied **within each outer-training partition**:

* a configuration that failed in an inner fold is excluded in that partition (cv);
* a family whose unit failed in an outer fold has no valid prediction there; a
  *multi-family procedure* simply selects among the families that are valid **in that
  fold** (the roster may differ between folds; a failure in one fold never changes the
  roster of another fold) and records the fold's roster and the failed families;
* a *standalone family* without a valid prediction for every eligible observation is
  labelled ``complete = False``: its predictions exist only where valid and no
  comparable primary score is computed on that subset (metrics and hypothesis
  contrasts refuse an incomplete set);
* a procedure with no valid family in some fold is incomplete in the same way;
* a failed prediction is never replaced by a historical mean.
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
    """The unit results cannot form a consistent out-of-fold prediction set."""


class IncompleteSetError(AssemblyError):
    """A primary score was requested for an incomplete prediction set."""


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
    roster_by_fold: dict[int, tuple[str, ...]] = field(default_factory=dict)
    failed_families_by_fold: dict[int, dict[str, str]] = field(default_factory=dict)
    failed_folds: dict[int, str] = field(default_factory=dict)
    complete: bool = True
    restricted_roster_excluding: tuple[str, ...] = ()

    @property
    def incomplete_reason(self) -> str:
        if self.complete:
            return ""
        return "no valid prediction in outer fold(s) " + ", ".join(
            f"{k} ({v})" for k, v in sorted(self.failed_folds.items())
        )

    def require_complete(self) -> None:
        if not self.complete:
            raise IncompleteSetError(
                f"{self.name}: INCOMPLETE - {self.incomplete_reason}"
            )


def _empty(n: int) -> np.ndarray:
    return np.full(n, np.nan)


def family_prediction_set(
    family: str, units: Mapping[int, UnitResult], splits: Sequence[OuterSplit], n: int
) -> PredictionSet:
    """Prediction set of a family; ``complete`` is False if any fold failed."""
    if {s.outer for s in splits} != set(units):
        raise AssemblyError(f"{family}: units do not cover the outer folds")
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
        if u.failed:
            out.complete = False
            out.failed_folds[s.outer] = u.failure_reason
            continue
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
        out.roster_by_fold[s.outer] = (family,)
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


def _valid_in_fold(fs: PredictionSet | None, outer: int) -> bool:
    return fs is not None and outer in fs.inner_score_by_fold


def procedure_set(
    name: str,
    roster: Sequence[str],
    family_sets: Mapping[str, PredictionSet | None],
    splits: Sequence[OuterSplit],
    n: int,
) -> PredictionSet:
    """Select a family in every outer fold among the families valid in that fold.

    ``roster`` lists the families the procedure is defined over; families absent from
    ``family_sets`` are not part of this run (a prespecified restricted roster) and are
    not failures.  A family present but without a valid unit in a fold is recorded as
    failed *for that fold only*.  A fold in which no family is valid makes the
    procedure incomplete (no replacement prediction is made).
    """
    pred, raw = _empty(n), _empty(n)
    evaluated = np.zeros(n, dtype=bool)
    out = PredictionSet(name, pred, raw, evaluated)
    extras: dict[str, np.ndarray] = {}
    defined = tuple(f for f in roster if f in family_sets)
    for s in splits:
        valid = [f for f in defined if _valid_in_fold(family_sets[f], s.outer)]
        failed = {
            f: _fold_failure_reason(family_sets[f], s.outer)
            for f in defined
            if f not in valid
        }
        out.roster_by_fold[s.outer] = tuple(valid)
        if failed:
            out.failed_families_by_fold[s.outer] = failed
        if not valid:
            out.complete = False
            out.failed_folds[s.outer] = "no valid family in the roster"
            continue
        scores = {}
        for f in valid:
            fs = family_sets[f]
            assert fs is not None
            scores[f] = fs.inner_score_by_fold[s.outer]
        chosen = selection.select_family(scores, valid)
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


def _fold_failure_reason(fs: PredictionSet | None, outer: int) -> str:
    if fs is None:
        return "family was not run"
    return fs.failed_folds.get(outer, "no valid unit")


def forced_family_set(
    name: str,
    chosen_by_fold: Mapping[int, str],
    family_sets: Mapping[str, PredictionSet | None],
    splits: Sequence[OuterSplit],
    n: int,
) -> PredictionSet:
    """Predictions from a *prescribed* family in each fold (same-class H1 variant)."""
    pred, raw = _empty(n), _empty(n)
    evaluated = np.zeros(n, dtype=bool)
    out = PredictionSet(name, pred, raw, evaluated)
    for s in splits:
        fam = chosen_by_fold.get(s.outer)
        fs = family_sets.get(fam) if fam is not None else None
        if fam is None or not _valid_in_fold(fs, s.outer):
            out.complete = False
            out.failed_folds[s.outer] = f"prescribed family {fam} has no valid unit"
            continue
        assert fs is not None
        pred[s.evaluation] = fs.pred[s.evaluation]
        raw[s.evaluation] = fs.pred_raw[s.evaluation]
        evaluated[s.evaluation] = True
        out.selected_by_fold[s.outer] = fam
        out.roster_by_fold[s.outer] = (fam,)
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

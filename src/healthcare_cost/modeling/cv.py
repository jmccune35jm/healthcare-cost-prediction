"""Fold construction and the nested evaluation of one (scenario, outer fold, family).

Outer folds (frozen): household key ``Pnn:DUID`` hashed with SHA-256, seed
2026120201, five folds; identical for every procedure.  Inner folds (frozen): the same
rule with three folds and seed ``20261202010 + outer_fold`` applied to the households
of the outer-training set only.  The PSU-grouped sensitivity uses the PSU-cell rule
of ``psu_folds``; the temporal sensitivity trains on the earlier panel only.  The
``full`` scheme is the post-evaluation full-development selection: one split whose
training partition is every development row (inner seed ``base + 5``) and whose
"evaluation" rows are the same rows, so its predictions are *refit* (in-sample)
predictions and are never reported as out-of-sample performance.

One *unit* evaluates one family in one outer fold:

1. restrict to outer-training rows and build the inner folds;
2. fit the preprocessing on each inner-training fold, evaluate every configuration;
3. score each configuration by the person-pooled inner-validation MSE (amendment 002,
   R1; the panel MSEs are kept as secondary diagnostics);
4. exclude configurations that failed in any inner fold (recorded);
5. select by the frozen rule, refit on the full outer-training set (preprocessing
   refitted), and predict the outer evaluation fold (the only place outer rows are
   used);
6. if the refit of the selected configuration fails, fall back to the next
   configuration in the same deterministic ranking (recorded); if none succeeds the
   family-fold has FAILED (never replaced by a historical mean).
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from healthcare_cost.data import households, psu_folds
from healthcare_cost.modeling import selection, spec
from healthcare_cost.modeling.data import ModelData
from healthcare_cost.modeling.estimators import (
    FITTERS,
    ConfigOutcome,
    FitContext,
    apply_nonnegative_rule,
)
from healthcare_cost.modeling.preprocess import FoldPreprocessor

EARLIER_PANEL = "HC-244"
LATER_PANEL = "HC-252"


class FoldError(ValueError):
    """A fold structure is invalid."""


# ----------------------------------------------------------------------- folds
@dataclass(frozen=True)
class OuterSplit:
    outer: int
    train: np.ndarray  # global row indices, ascending
    evaluation: np.ndarray  # global row indices, ascending


def _hash_assignment(keys: np.ndarray, seed: int, n_folds: int) -> np.ndarray:
    mapping = households.assign_folds(map(str, keys), seed=seed, n_folds=n_folds)
    return np.fromiter((mapping[str(k)] for k in keys), dtype=np.int64, count=len(keys))


def _psu_assignment(cells: np.ndarray, seed: int, n_folds: int) -> np.ndarray:
    mapping = psu_folds.assign_psu_folds(map(str, cells), seed=seed, n_folds=n_folds)
    return np.fromiter(
        (mapping[str(k)] for k in cells), dtype=np.int64, count=len(cells)
    )


def outer_splits(data: ModelData, scheme: str) -> list[OuterSplit]:
    """All outer train/evaluation splits of a fold scheme (deterministic)."""
    n = data.n
    if scheme == "household":
        fold = _hash_assignment(
            data.household, spec.OUTER_FOLD_SEED, spec.N_OUTER_FOLDS
        )
    elif scheme == "psu":
        psu_folds.check_household_nesting(
            list(map(str, data.household)), list(map(str, data.psu_cell))
        )
        fold = _psu_assignment(
            data.psu_cell, psu_folds.PSU_FOLD_SEED, spec.N_OUTER_FOLDS
        )
    elif scheme == "full":
        rows = np.arange(n)
        return [OuterSplit(spec.FULL_DEVELOPMENT_OUTER, rows, rows)]
    elif scheme == "temporal":
        earlier = data.panel == EARLIER_PANEL
        if not earlier.any() or not (data.panel == LATER_PANEL).any():
            raise FoldError("temporal scheme needs both development panels")
        return [
            OuterSplit(
                0,
                np.flatnonzero(earlier),
                np.flatnonzero(data.panel == LATER_PANEL),
            )
        ]
    else:
        raise FoldError(f"unknown fold scheme {scheme!r}")
    rows = np.arange(n)
    splits = [
        OuterSplit(f, rows[fold != f], rows[fold == f])
        for f in range(spec.N_OUTER_FOLDS)
    ]
    for s in splits:
        if s.evaluation.size == 0 or s.train.size == 0:
            raise FoldError(f"outer fold {s.outer} is empty")
    return splits


def inner_assignment(
    data: ModelData, scheme: str, outer: int, train: np.ndarray
) -> np.ndarray:
    """Inner fold id of every outer-training row (3 folds, outer-training groups only)."""
    if scheme in ("household", "full"):
        a = _hash_assignment(
            data.household[train], spec.INNER_FOLD_SEED_BASE + outer, spec.N_INNER_FOLDS
        )
    elif scheme == "psu":
        a = _psu_assignment(
            data.psu_cell[train], psu_folds.inner_psu_seed(outer), spec.N_INNER_FOLDS
        )
    elif scheme == "temporal":
        a = _hash_assignment(
            data.household[train], spec.TEMPORAL_INNER_FOLD_SEED, spec.N_INNER_FOLDS
        )
    else:
        raise FoldError(f"unknown fold scheme {scheme!r}")
    if len(set(a.tolist())) != spec.N_INNER_FOLDS:
        raise FoldError("an inner fold is empty")
    return a


def fold_digest(data: ModelData, scheme: str) -> str:
    """SHA-256 identifying the full outer and inner fold structure of a scheme."""
    h = hashlib.sha256()
    for s in outer_splits(data, scheme):
        h.update(f"outer{s.outer}".encode())
        h.update(s.evaluation.astype(np.int64).tobytes())
        h.update(inner_assignment(data, scheme, s.outer, s.train).tobytes())
    return h.hexdigest()


# ------------------------------------------------------------------- unit result
@dataclass
class UnitResult:
    scenario: str
    outer: int
    family: str
    evaluation_rows: np.ndarray
    failed: bool = False
    failure_reason: str = ""
    selected: str | None = None
    selected_score: float | None = None
    scores: dict[str, float] = field(default_factory=dict)
    panel_scores: dict[str, dict[str, float]] = field(default_factory=dict)
    inner_failures: dict[str, str] = field(default_factory=dict)
    ranking: list[str] = field(default_factory=list)
    refit_attempts: list[dict[str, Any]] = field(default_factory=list)
    pred_raw: np.ndarray | None = None
    pred: np.ndarray | None = None
    extras: dict[str, np.ndarray] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    n_model_fits: int = 0
    n_preprocessor_fits: int = 0
    seconds: float = 0.0

    def summary(self) -> dict[str, Any]:
        """JSON-safe aggregate description (no person-level values)."""
        return {
            "scenario": self.scenario,
            "outer": self.outer,
            "family": self.family,
            "failed": self.failed,
            "failure_reason": self.failure_reason,
            "selected": self.selected,
            "selected_score_pooled_inner_mse": self.selected_score,
            "scores": self.scores,
            "panel_scores": self.panel_scores,
            "inner_failures": self.inner_failures,
            "ranking": self.ranking,
            "refit_attempts": self.refit_attempts,
            "diagnostics": self.diagnostics,
            "n_model_fits": self.n_model_fits,
            "n_preprocessor_fits": self.n_preprocessor_fits,
            "n_evaluation_rows": int(self.evaluation_rows.size),
            "seconds": self.seconds,
        }


# ------------------------------------------------------------------ preprocessing
class PrepCache:
    """Inner-fold preprocessed matrices shared by families of the same kind.

    Shared only within one (scenario, outer fold): the cached matrices depend on the
    training rows of that inner fold and nothing else, so reuse across families
    cannot leak information.  Cleared whenever the (scenario, outer) key changes.
    """

    def __init__(self) -> None:
        self._key: tuple[Any, ...] | None = None
        self._store: dict[
            tuple[str, int], tuple[np.ndarray, np.ndarray, dict[str, Any]]
        ] = {}
        self.fits = 0

    def reset_for(self, key: tuple[Any, ...]) -> None:
        if key != self._key:
            self._key = key
            self._store = {}

    def get(
        self,
        kind: str,
        slot: int,
        build: Callable[[], tuple[np.ndarray, np.ndarray, dict[str, Any]]],
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        key = (kind, slot)
        if key not in self._store:
            self._store[key] = build()
            self.fits += 1
        return self._store[key]


def _prep(
    data: ModelData,
    columns: tuple[str, ...],
    kind: str,
    train_rows: np.ndarray,
    test_rows: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    pre = FoldPreprocessor(kind, columns, data.kinds)
    pre.fit(data.features.iloc[train_rows], data.codes.iloc[train_rows])
    xtr = pre.transform(data.features.iloc[train_rows], data.codes.iloc[train_rows])
    xte = pre.transform(data.features.iloc[test_rows], data.codes.iloc[test_rows])
    return xtr, xte, pre.metadata()


def model_seed(outer: int, slot: int) -> int:
    """Deterministic per-fit seed (slot 0..2 inner folds, 3 the outer refit)."""
    return (spec.MODEL_SEED + 100_003 * outer + 10_007 * slot) % (2**31 - 1)


def run_unit(
    data: ModelData,
    *,
    scenario: str,
    columns: tuple[str, ...],
    scheme: str,
    outer: int,
    family: str,
    cache: PrepCache,
    n_jobs: int = spec.MAX_WORKERS,
) -> UnitResult:
    """Evaluate one family inside one outer fold (see the module docstring)."""
    t0 = time.perf_counter()
    split = next(s for s in outer_splits(data, scheme) if s.outer == outer)
    train, evaluation = split.train, split.evaluation
    kind = spec.PREPROCESSING_KIND[family]
    fitter = FITTERS[family]
    result = UnitResult(scenario, outer, family, evaluation)
    cache.reset_for((scenario, outer, columns, id(data)))
    fits_before = cache.fits
    inner = inner_assignment(data, scheme, outer, train)
    y, panel = data.y, data.panel
    ids = spec.grid_ids(family)

    inner_pred = {cid: np.full(train.size, np.nan) for cid in ids}
    failures: dict[str, str] = {}
    for j in range(spec.N_INNER_FOLDS):
        tr_pos, va_pos = np.flatnonzero(inner != j), np.flatnonzero(inner == j)
        tr_rows, va_rows = train[tr_pos], train[va_pos]
        xtr, xva, _meta = cache.get(
            kind, j, lambda tr=tr_rows, va=va_rows: _prep(data, columns, kind, tr, va)
        )
        ctx = FitContext(model_seed(outer, j), n_jobs)
        outcomes = fitter.fit_predict(xtr, y[tr_rows], xva, ctx, ids)
        result.n_model_fits += _count_fits(family, ids)
        for cid, oc in outcomes.items():
            if not oc.ok:
                failures.setdefault(cid, f"inner{j}:{oc.failure}")
                continue
            assert oc.pred_raw is not None
            inner_pred[cid][va_pos] = apply_nonnegative_rule(oc.pred_raw)[0]
    result.inner_failures = dict(sorted(failures.items()))

    for cid in ids:
        if cid in failures:
            continue
        score, panels = selection.pooled_inner_score(
            y[train], inner_pred[cid], panel[train]
        )
        result.scores[cid] = score
        result.panel_scores[cid] = panels

    if not result.scores:
        result.failed = True
        result.failure_reason = "all_configurations_failed_in_inner_cv"
        result.n_preprocessor_fits = cache.fits - fits_before
        result.seconds = time.perf_counter() - t0
        return result

    result.ranking = selection.ranking(result.scores, ids)
    xtr, xte, meta = cache.get(
        kind, 3, lambda: _prep(data, columns, kind, train, evaluation)
    )
    result.diagnostics["preprocessing_outer_refit"] = meta
    ctx = FitContext(model_seed(outer, 3), n_jobs)
    for cid in result.ranking:
        oc = fitter.fit_predict(xtr, y[train], xte, ctx, [cid])[cid]
        result.n_model_fits += _count_fits(family, [cid])
        attempt = {"config": cid, "ok": oc.ok, "failure": oc.failure}
        result.refit_attempts.append(attempt)
        if oc.ok:
            _store_success(result, cid, oc)
            break
    else:
        result.failed = True
        result.failure_reason = "refit_failed_for_every_eligible_configuration"
    result.n_preprocessor_fits = cache.fits - fits_before
    result.seconds = time.perf_counter() - t0
    return result


def _count_fits(family: str, ids: Any) -> int:
    """Estimator fits implied by evaluating ``ids`` (two-part shares components)."""
    if family == "two_part":
        params = [spec.config_by_id("two_part", c).params for c in ids]
        return len({p["C"] for p in params}) + len({p["alpha"] for p in params})
    return len(ids)


def _store_success(result: UnitResult, cid: str, oc: ConfigOutcome) -> None:
    assert oc.pred_raw is not None
    result.selected = cid
    result.selected_score = result.scores[cid]
    result.pred_raw = oc.pred_raw
    result.pred, n_neg = apply_nonnegative_rule(oc.pred_raw)
    result.extras = dict(oc.extras)
    result.diagnostics["fit"] = dict(oc.diagnostics)
    result.diagnostics["negative_raw_predictions"] = n_neg


def evaluation_rows_complete(units: Mapping[int, UnitResult], n: int) -> np.ndarray:
    """Concatenated evaluation rows of all outer folds (each exactly once)."""
    rows = np.concatenate([u.evaluation_rows for u in units.values()])
    if rows.size != n or len(set(rows.tolist())) != n:
        raise FoldError("outer evaluation folds do not cover each row exactly once")
    return rows

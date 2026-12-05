"""Leakage-safe nested units of Phase 5 (one scenario, one outer fold, one unit name).

Architecture (per outer fold, for every unit):

* **calibration units** ``cal_<family>``: the Phase 4 selected configuration of the
  family is re-fitted on the three inner-training folds of the *outer-training* rows to
  give **cross-fitted** training predictions (same seeds and preprocessing as the Phase
  4 inner fits, so their pooled MSE must reproduce the Phase 4 selection score -- an
  integrity check); every calibrator candidate is fitted on those training-only
  predictions and applied to the Phase 4 outer-refit prediction of the untouched
  evaluation fold.  The evaluation outcomes are never read before scoring.
* **distribution units** ``dist_<candidate>``: fitted on outer-training rows only (inner
  folds select the few new hyperparameters), then the distribution parameters of the
  evaluation rows are produced.

Reusing a Phase 4 *selected configuration* is nested-safe because that selection used
the inner folds of the same outer-training rows only (Phase 4A adversarial tests).
Cross-fitted training predictions come from models trained on two thirds of the
outer-training rows, whereas evaluation predictions come from the full outer-training
refit; ``summary['prediction_scale']`` records the difference.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from healthcare_cost.modeling import cv, selection
from healthcare_cost.modeling import spec as m4
from healthcare_cost.modeling.data import ModelData
from healthcare_cost.modeling.estimators import (
    FITTERS,
    FitContext,
    FitFailureError,
    apply_nonnegative_rule,
)
from healthcare_cost.uncertainty import calibration, dists, fitters, scoring, spec


@dataclass
class PUnit:
    scenario: str
    outer: int
    name: str
    evaluation_rows: np.ndarray
    failed: bool = False
    failure_reason: str = ""
    arrays: dict[str, np.ndarray] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)
    n_model_fits: int = 0
    n_preprocessor_fits: int = 0
    seconds: float = 0.0

    def record(self) -> dict[str, Any]:
        """JSON-safe aggregate description (no person-level values)."""
        return {
            "scenario": self.scenario,
            "outer": self.outer,
            "unit": self.name,
            "failed": self.failed,
            "failure_reason": self.failure_reason,
            "n_model_fits": self.n_model_fits,
            "n_preprocessor_fits": self.n_preprocessor_fits,
            "n_evaluation_rows": int(self.evaluation_rows.size),
            "seconds": self.seconds,
            **self.summary,
        }


def _split(data: ModelData, scheme: str, outer: int) -> cv.OuterSplit:
    return next(s for s in cv.outer_splits(data, scheme) if s.outer == outer)


def _scale_summary(a: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(a.mean()),
        "sd": float(a.std()),
        "p50": float(np.quantile(a, 0.5)),
        "p90": float(np.quantile(a, 0.9)),
        "p99": float(np.quantile(a, 0.99)),
    }


def _failed(unit: PUnit, reason: str, t0: float) -> PUnit:
    unit.failed, unit.failure_reason = True, reason
    unit.seconds = time.perf_counter() - t0
    return unit


# --------------------------------------------------------------------- calibration
def run_cal_unit(
    data: ModelData,
    *,
    scenario: str,
    columns: tuple[str, ...],
    scheme: str,
    outer: int,
    family: str,
    phase4_unit: cv.UnitResult,
    cache: cv.PrepCache,
    n_jobs: int = spec.MAX_WORKERS,
) -> PUnit:
    t0 = time.perf_counter()
    split = _split(data, scheme, outer)
    train, evaluation = split.train, split.evaluation
    unit = PUnit(scenario, outer, f"cal_{family}", evaluation)
    if phase4_unit.failed or phase4_unit.pred is None or phase4_unit.selected is None:
        return _failed(unit, "phase4_unit_failed", t0)
    kind = m4.PREPROCESSING_KIND[family]
    cid = phase4_unit.selected
    cache.reset_for((scenario, outer, columns, id(data)))
    fits_before = cache.fits
    inner = cv.inner_assignment(data, scheme, outer, train)
    y = data.y
    cross_fitted = np.full(train.size, np.nan)
    try:
        for j in range(m4.N_INNER_FOLDS):
            tr_pos, va_pos = np.flatnonzero(inner != j), np.flatnonzero(inner == j)
            tr_rows, va_rows = train[tr_pos], train[va_pos]
            xtr, xva, _meta = cache.get(
                kind,
                j,
                lambda tr=tr_rows, va=va_rows: cv._prep(data, columns, kind, tr, va),
            )
            ctx = FitContext(cv.model_seed(outer, j), n_jobs)
            oc = FITTERS[family].fit_predict(xtr, y[tr_rows], xva, ctx, [cid])[cid]
            unit.n_model_fits += cv._count_fits(family, [cid])
            if not oc.ok or oc.pred_raw is None:
                return _failed(unit, f"cross_fit_failed:{oc.failure}", t0)
            cross_fitted[va_pos] = apply_nonnegative_rule(oc.pred_raw)[0]
    except FitFailureError as e:
        return _failed(unit, f"cross_fit_failed:{e.reason}", t0)
    unit.n_preprocessor_fits = cache.fits - fits_before
    y_train = y[train]
    mse_cf = float(np.mean((cross_fitted - y_train) ** 2))
    stored = phase4_unit.selected_score
    consistent = stored is not None and abs(mse_cf - stored) <= 1e-6 * max(stored, 1.0)
    base_eval = np.asarray(phase4_unit.pred, dtype=np.float64)
    chosen, cv_scores = calibration.select_calibrator(cross_fitted, y_train, inner)
    arrays: dict[str, np.ndarray] = {
        "evaluation_rows": evaluation.astype(np.int64),
        "base": base_eval,
    }
    descriptions: dict[str, Any] = {}
    for k in spec.CAL_CANDIDATES:
        cal = calibration.fit_calibrator(k, cross_fitted, y_train)
        arrays[f"cal_{k}"] = cal.apply(base_eval)
        descriptions[k] = cal.describe()
    arrays["selected"] = arrays[f"cal_{chosen}"]
    unit.arrays = arrays
    unit.summary = {
        "family": family,
        "phase4_selected_configuration": cid,
        "selected_calibrator": chosen,
        "calibrator_parameters": descriptions,
        "cv_scores": cv_scores,
        "cross_fit_reproduces_phase4_selection_score": bool(consistent),
        "cross_fit_pooled_mse": mse_cf,
        "phase4_selection_score": stored,
        "prediction_scale": {
            "cross_fitted_training": _scale_summary(cross_fitted),
            "evaluation_refit": _scale_summary(base_eval),
        },
        "n_training_rows": int(train.size),
    }
    unit.seconds = time.perf_counter() - t0
    return unit


# ------------------------------------------------------------------ distributions
def _logistic_c(phase4: Mapping[str, cv.UnitResult], family: str) -> tuple[str, float]:
    cid = phase4[family].selected
    assert cid is not None
    return cid, float(m4.config_by_id(family, cid).params["C"])


def run_dist_unit(
    data: ModelData,
    *,
    scenario: str,
    columns: tuple[str, ...],
    scheme: str,
    outer: int,
    candidate: str,
    phase4: Mapping[str, cv.UnitResult],
    cache: cv.PrepCache,
    n_jobs: int = spec.MAX_WORKERS,
) -> PUnit:
    t0 = time.perf_counter()
    split = _split(data, scheme, outer)
    train, evaluation = split.train, split.evaluation
    unit = PUnit(scenario, outer, f"dist_{candidate}", evaluation)
    carried = spec.CARRY_FORWARD[candidate]
    if carried is not None and (
        carried not in phase4
        or phase4[carried].failed
        or phase4[carried].selected is None
    ):
        return _failed(unit, "phase4_unit_failed", t0)
    cache.reset_for((scenario, outer, columns, id(data)))
    fits_before = cache.fits
    try:
        if candidate == spec.D1:
            _unit_d1(
                unit, data, columns, train, evaluation, outer, phase4, cache, n_jobs
            )
        elif candidate == spec.D2:
            _unit_d2(
                unit, data, columns, scheme, train, evaluation, outer, phase4, cache
            )
        elif candidate == spec.D3:
            _unit_d3(
                unit, data, columns, train, evaluation, outer, phase4, cache, n_jobs
            )
        elif candidate == spec.D4:
            _unit_d4(unit, data, columns, scheme, train, evaluation, outer, cache)
        else:
            raise ValueError(f"unknown candidate {candidate!r}")
    except FitFailureError as e:
        return _failed(unit, e.reason, t0)
    except dists.DistributionError as e:
        return _failed(unit, f"distribution_error:{str(e)[:60]}", t0)
    unit.n_preprocessor_fits = cache.fits - fits_before
    unit.seconds = time.perf_counter() - t0
    return unit


def _unit_d1(unit, data, columns, train, evaluation, outer, phase4, cache, n_jobs):  # type: ignore[no-untyped-def]
    cid = phase4["two_part"].selected
    xtr, xte, _ = cache.get(
        "glm",
        3,
        lambda: cv._prep(data, columns, "glm", train, evaluation),
    )
    ctx = FitContext(cv.model_seed(outer, 3), n_jobs)
    fit = fitters.fit_two_part_gamma(xtr, data.y[train], xte, cid, ctx)
    d = dists.two_part_gamma(
        fit.params["p_positive"], fit.params["mu_positive"], fit.scalars["phi"]
    )
    unit.n_model_fits += cv._count_fits("two_part", [cid])
    unit.arrays = {"evaluation_rows": evaluation.astype(np.int64), **fit.params}
    stored = phase4["two_part"].pred_raw
    unit.summary = {
        "candidate": spec.D1,
        "carried_forward_configuration": cid,
        "scalars": fit.scalars,
        "diagnostics": fit.diagnostics,
        "rms_difference_to_phase4_mean_prediction": float(
            np.sqrt(np.mean((d.mean() - stored) ** 2))
        )
        if stored is not None
        else None,
    }


def _unit_d3(unit, data, columns, train, evaluation, outer, phase4, cache, n_jobs):  # type: ignore[no-untyped-def]
    cid = phase4["tweedie"].selected
    xtr, xte, _ = cache.get(
        "glm",
        3,
        lambda: cv._prep(data, columns, "glm", train, evaluation),
    )
    ctx = FitContext(cv.model_seed(outer, 3), n_jobs)
    fit = fitters.fit_tweedie_cpg(xtr, data.y[train], xte, cid, ctx)
    d = dists.tweedie_cpg(fit.params["mu"], fit.scalars["power"], fit.scalars["phi"])
    unit.n_model_fits += 1
    unit.arrays = {"evaluation_rows": evaluation.astype(np.int64), **fit.params}
    stored = phase4["tweedie"].pred_raw
    unit.summary = {
        "candidate": spec.D3,
        "carried_forward_configuration": cid,
        "scalars": fit.scalars,
        "diagnostics": {
            **fit.diagnostics,
            "compound_poisson_terms": int(d.positive.shapes.size),  # type: ignore[attr-defined]
            "share_of_zero_mass_p0_mean": float(d.p0.mean()),
        },
        "rms_difference_to_phase4_mean_prediction": float(
            np.sqrt(np.mean((d.mean() - stored) ** 2))
        )
        if stored is not None
        else None,
    }


def _unit_d2(unit, data, columns, scheme, train, evaluation, outer, phase4, cache):  # type: ignore[no-untyped-def]
    cid, c_value = _logistic_c(phase4, "two_part")
    inner = cv.inner_assignment(data, scheme, outer, train)
    y = data.y
    crps_sum = dict.fromkeys(spec.LOGNORMAL_ALPHA_GRID, 0.0)
    failed: dict[str, str] = {}
    for j in range(m4.N_INNER_FOLDS):
        tr_pos, va_pos = np.flatnonzero(inner != j), np.flatnonzero(inner == j)
        tr_rows, va_rows = train[tr_pos], train[va_pos]
        xtr, xva, _ = cache.get(
            "glm",
            j,
            lambda tr=tr_rows, va=va_rows: cv._prep(data, columns, "glm", tr, va),
        )
        p_va = fitters.logistic_probability(xtr, y[tr_rows], xva, c_value)
        unit.n_model_fits += 1
        for alpha in spec.LOGNORMAL_ALPHA_GRID:
            if str(alpha) in failed:
                continue
            try:
                sev = fitters.lognormal_severity(xtr, y[tr_rows], xva, alpha)
            except FitFailureError as e:
                failed[str(alpha)] = f"inner{j}:{e.reason}"
                continue
            unit.n_model_fits += 1
            d = dists.two_part_lognormal(
                p_va, sev.params["m"], float(np.sqrt(sev.scalars["sigma2"]))
            )
            crps_sum[alpha] += float(d.crps(y[va_rows]).sum())
    scores = {
        f"alpha={a}": crps_sum[a] / train.size
        for a in spec.LOGNORMAL_ALPHA_GRID
        if str(a) not in failed
    }
    if not scores:
        raise FitFailureError("not_converged", "every log-normal configuration failed")
    order = [f"alpha={a}" for a in spec.LOGNORMAL_ALPHA_GRID]
    chosen = selection.pick(scores, order)
    alpha = float(chosen.split("=")[1])
    xtr, xte, _ = cache.get(
        "glm",
        3,
        lambda: cv._prep(data, columns, "glm", train, evaluation),
    )
    p_te = fitters.logistic_probability(xtr, y[train], xte, c_value)
    sev = fitters.lognormal_severity(xtr, y[train], xte, alpha)
    unit.n_model_fits += 2
    unit.arrays = {
        "evaluation_rows": evaluation.astype(np.int64),
        "p_positive": p_te,
        **sev.params,
    }
    unit.summary = {
        "candidate": spec.D2,
        "carried_forward_configuration_for_logistic_part": cid,
        "selected": chosen,
        "selection_scores_mean_crps": scores,
        "inner_failures": failed,
        "scalars": sev.scalars,
        "diagnostics": sev.diagnostics,
    }


def _unit_d4(unit, data, columns, scheme, train, evaluation, outer, cache):  # type: ignore[no-untyped-def]
    inner = cv.inner_assignment(data, scheme, outer, train)
    y = data.y
    levels = spec.QUANTILE_LEVELS
    loss_sum = {g["id"]: 0.0 for g in spec.QUANTILE_GRID}
    failed: dict[str, str] = {}
    for j in range(m4.N_INNER_FOLDS):
        tr_pos, va_pos = np.flatnonzero(inner != j), np.flatnonzero(inner == j)
        tr_rows, va_rows = train[tr_pos], train[va_pos]
        xtr, xva, _ = cache.get(
            "tree",
            j,
            lambda tr=tr_rows, va=va_rows: cv._prep(data, columns, "tree", tr, va),
        )
        for g in spec.QUANTILE_GRID:
            if g["id"] in failed:
                continue
            try:
                raw = fitters.fit_quantile_hgb(
                    xtr, y[tr_rows], xva, g, spec.model_seed5(outer, j), levels
                )
            except FitFailureError as e:
                failed[g["id"]] = f"inner{j}:{e.reason}"
                continue
            unit.n_model_fits += len(levels)
            q = dists.QuantileSet(levels, raw)
            loss_sum[g["id"]] += float(
                sum(
                    scoring.pinball(y[va_rows], q.values[:, k], tau).sum()
                    for k, tau in enumerate(levels)
                )
                / len(levels)
            )
    scores = {k: v / train.size for k, v in loss_sum.items() if k not in failed}
    if not scores:
        raise FitFailureError("not_converged", "every quantile configuration failed")
    chosen = selection.pick(scores, [g["id"] for g in spec.QUANTILE_GRID])
    grid = next(g for g in spec.QUANTILE_GRID if g["id"] == chosen)
    xtr, xte, _ = cache.get(
        "tree",
        3,
        lambda: cv._prep(data, columns, "tree", train, evaluation),
    )
    raw = fitters.fit_quantile_hgb(
        xtr, y[train], xte, grid, spec.model_seed5(outer, 3), levels
    )
    unit.n_model_fits += len(levels)
    q = dists.QuantileSet(levels, raw)
    unit.arrays = {
        "evaluation_rows": evaluation.astype(np.int64),
        "quantiles": q.values,
    }
    unit.summary = {
        "candidate": spec.D4,
        "selected": chosen,
        "selection_scores_mean_pinball": scores,
        "inner_failures": failed,
        "levels": list(levels),
        "rows_with_crossing_before_repair": q.n_crossing_rows,
        "share_rows_with_crossing_before_repair": q.n_crossing_rows / q.n,
    }


# ---------------------------------------------------------------- reconstruction
def distribution_from_unit(
    candidate: str, arrays: Mapping[str, np.ndarray], summary: Mapping[str, Any]
) -> Any:
    """Predictive-distribution object of the evaluation rows of one distribution unit."""
    sc = summary.get("scalars", {})
    if candidate == spec.D1:
        return dists.two_part_gamma(
            arrays["p_positive"], arrays["mu_positive"], sc["phi"]
        )
    if candidate == spec.D2:
        return dists.two_part_lognormal(
            arrays["p_positive"], arrays["m"], float(np.sqrt(sc["sigma2"]))
        )
    if candidate == spec.D3:
        return dists.tweedie_cpg(arrays["mu"], sc["power"], sc["phi"])
    if candidate == spec.D4:
        return dists.QuantileSet(spec.QUANTILE_LEVELS, arrays["quantiles"])
    raise ValueError(f"unknown candidate {candidate!r}")

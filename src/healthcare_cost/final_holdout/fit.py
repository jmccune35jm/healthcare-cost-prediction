"""Final fitted procedures: deterministic reconstruction and application.

No fitted object was persisted by Phases 4 and 5 (only predictions, selections and
summaries), so the final procedures are the **exact frozen development-only procedures**
applied once more with ``train = every development row``:

* ``train`` rows are the development rows (outcomes ``y`` known);
* ``evaluation`` rows are the development rows followed by the holdout candidate rows;
  the holdout rows carry a **poisoned outcome (NaN)** so that any use of a holdout
  outcome by preprocessing, fitting or prediction code produces NaN predictions and is
  detected;
* preprocessing is fitted on the training rows only (``cv._prep``), the estimators are
  the frozen ones (``FITTERS``), seeds are the frozen full-development seeds and the
  hyperparameters are the accepted full-development selections - nothing is re-selected
  among mean families and no family or hyperparameter of a mean procedure can change.

The development part of every prediction vector is compared with the accepted Phase 4/5
full-development artifacts (see :func:`verify_against_accepted`), which demonstrates
that this path reproduces the accepted fitted procedures.  The estimator calls are the
unchanged frozen functions; this module only wires them with a custom split because the
frozen unit runners derive their split from the development table alone.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

from healthcare_cost.final_holdout import spec
from healthcare_cost.modeling import cv
from healthcare_cost.modeling import spec as m4
from healthcare_cost.modeling.data import NOT_COLLECTED_CODE, ModelData
from healthcare_cost.modeling.estimators import (
    FITTERS,
    FitContext,
    FitFailureError,
    apply_nonnegative_rule,
)
from healthcare_cost.uncertainty import calibration, nested
from healthcare_cost.uncertainty import spec as s5


class FinalFitError(RuntimeError):
    """A final procedure could not be fitted or applied (stop for human review)."""


def _canonical(obj: Any) -> bytes:
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=float
    ).encode("ascii")


def digest_json(obj: Any) -> str:
    return hashlib.sha256(_canonical(obj)).hexdigest()


def digest_array(a: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(a, dtype=np.float64).tobytes()
    ).hexdigest()


# ------------------------------------------------------------------ combined table
def build_combined(
    dev: ModelData,
    holdout_features: pd.DataFrame,
    holdout_codes: pd.DataFrame,
    *,
    household: Sequence[str],
    psu_cell: Sequence[str],
    weight: np.ndarray,
    y_prev: np.ndarray,
    label: str,
) -> tuple[ModelData, int]:
    """Development rows followed by candidate holdout rows (outcome poisoned).

    Columns are aligned to the development table (the frozen registry order); a column
    absent from the holdout layout is structurally unavailable (code -2) exactly as for
    a development panel without it.
    """
    cols = list(dev.features.columns)
    m = len(holdout_features)
    vals: dict[str, np.ndarray] = {}
    cods: dict[str, np.ndarray] = {}
    for c in cols:
        if c in holdout_features.columns:
            vals[c] = holdout_features[c].to_numpy(np.float64)
            cods[c] = holdout_codes[c].to_numpy(np.int64)
        else:
            vals[c] = np.full(m, np.nan)
            cods[c] = np.full(m, NOT_COLLECTED_CODE, dtype=np.int64)
    extra = [c for c in holdout_features.columns if c not in cols]
    if extra:
        raise FinalFitError(f"holdout predictors outside the frozen registry: {extra}")
    n = dev.n
    combined = ModelData(
        panel=np.concatenate([dev.panel, np.full(m, label, dtype=object)]),
        household=np.concatenate([dev.household, np.asarray(household, dtype=object)]),
        psu_cell=np.concatenate([dev.psu_cell, np.asarray(psu_cell, dtype=object)]),
        weight=np.concatenate([dev.weight, np.asarray(weight, dtype=np.float64)]),
        in_bc=np.concatenate([dev.in_bc, np.zeros(m, dtype=bool)]),
        y=np.concatenate([dev.y, np.full(m, np.nan)]),
        y_prev=np.concatenate([dev.y_prev, np.asarray(y_prev, dtype=np.float64)]),
        features=pd.concat(
            [dev.features, pd.DataFrame(vals, columns=cols)], ignore_index=True
        ),
        codes=pd.concat(
            [dev.codes, pd.DataFrame(cods, columns=cols)], ignore_index=True
        ),
        kinds=dev.kinds,
    )
    return combined, n


# ----------------------------------------------------------------- mean procedures
@dataclass
class FamilyFit:
    role: str
    family: str
    config: str
    pred: np.ndarray
    pred_raw: np.ndarray
    n_negative_raw: int
    diagnostics: dict[str, Any]
    preprocessing: dict[str, Any]


def predict_family(
    data: ModelData,
    columns: tuple[str, ...],
    family: str,
    config: str,
    train: np.ndarray,
    evaluation: np.ndarray,
    *,
    role: str = "",
) -> FamilyFit:
    """The frozen outer refit step (``cv.run_unit``) with a custom evaluation set."""
    kind = m4.PREPROCESSING_KIND[family]
    xtr, xte, meta = cv._prep(data, columns, kind, train, evaluation)
    ctx = FitContext(cv.model_seed(m4.FULL_DEVELOPMENT_OUTER, 3), m4.MAX_WORKERS)
    oc = FITTERS[family].fit_predict(xtr, data.y[train], xte, ctx, [config])[config]
    if not oc.ok or oc.pred_raw is None:
        raise FinalFitError(f"{role or family}: refit failed ({oc.failure})")
    pred, n_neg = apply_nonnegative_rule(oc.pred_raw)
    return FamilyFit(
        role, family, config, pred, oc.pred_raw, n_neg, oc.diagnostics, meta
    )


def calibrated_ols(
    data: ModelData,
    columns: tuple[str, ...],
    config: str,
    train: np.ndarray,
    base_eval: np.ndarray,
    n_jobs: int = m4.MAX_WORKERS,
) -> dict[str, Any]:
    """Frozen Phase 5 calibration of the OLS prediction (``nested.run_cal_unit``).

    Cross-fitted training predictions come from the three inner folds of the training
    rows; every calibrator is fitted on them and the selected one is applied to the
    OLS prediction of the evaluation rows.  Descriptive only.
    """
    outer = m4.FULL_DEVELOPMENT_OUTER
    inner = cv.inner_assignment(data, spec.FULL_SCHEME, outer, train)
    cross = np.full(train.size, np.nan)
    for j in range(m4.N_INNER_FOLDS):
        tr_pos, va_pos = np.flatnonzero(inner != j), np.flatnonzero(inner == j)
        tr_rows, va_rows = train[tr_pos], train[va_pos]
        xtr, xva, _ = cv._prep(data, columns, "linear", tr_rows, va_rows)
        ctx = FitContext(cv.model_seed(outer, j), n_jobs)
        oc = FITTERS["ols"].fit_predict(xtr, data.y[tr_rows], xva, ctx, [config])[
            config
        ]
        if not oc.ok or oc.pred_raw is None:
            raise FinalFitError(f"calibration cross-fit failed ({oc.failure})")
        cross[va_pos] = apply_nonnegative_rule(oc.pred_raw)[0]
    y_train = data.y[train]
    chosen, cv_scores = calibration.select_calibrator(cross, y_train, inner)
    arrays: dict[str, np.ndarray] = {"base": np.asarray(base_eval, dtype=np.float64)}
    descriptions: dict[str, Any] = {}
    for k in s5.CAL_CANDIDATES:
        cal = calibration.fit_calibrator(k, cross, y_train)
        arrays[f"cal_{k}"] = cal.apply(base_eval)
        descriptions[k] = cal.describe()
    arrays["selected"] = arrays[f"cal_{chosen}"]
    return {
        "arrays": arrays,
        "selected_calibrator": chosen,
        "calibrator_parameters": descriptions,
        "cv_scores": cv_scores,
    }


# ------------------------------------------------------------------- distributions
def distribution_units(
    data: ModelData,
    columns: tuple[str, ...],
    train: np.ndarray,
    evaluation: np.ndarray,
    selected: Mapping[str, str],
) -> dict[str, nested.PUnit]:
    """Frozen Phase 5 distribution units D1-D4 with a custom evaluation set.

    ``selected`` carries the accepted full-development Phase 4 configurations of the
    ``two_part`` and ``tweedie`` families (D1/D2 and D3 carry them forward).
    """
    outer = m4.FULL_DEVELOPMENT_OUTER
    phase4 = {
        fam: SimpleNamespace(selected=cid, pred_raw=None, failed=False)
        for fam, cid in selected.items()
    }
    out: dict[str, nested.PUnit] = {}
    for cand in s5.DIST_CANDIDATES:
        unit = nested.PUnit("final_holdout", outer, f"dist_{cand}", evaluation)
        cache = cv.PrepCache()
        cache.reset_for(("final_holdout", outer, columns, id(data), cand))
        try:
            if cand == s5.D1:
                nested._unit_d1(
                    unit,
                    data,
                    columns,
                    train,
                    evaluation,
                    outer,
                    phase4,
                    cache,
                    m4.MAX_WORKERS,
                )  # type: ignore[arg-type]
            elif cand == s5.D2:
                nested._unit_d2(
                    unit,
                    data,
                    columns,
                    spec.FULL_SCHEME,
                    train,
                    evaluation,
                    outer,
                    phase4,
                    cache,
                )  # type: ignore[arg-type]
            elif cand == s5.D3:
                nested._unit_d3(
                    unit,
                    data,
                    columns,
                    train,
                    evaluation,
                    outer,
                    phase4,
                    cache,
                    m4.MAX_WORKERS,
                )  # type: ignore[arg-type]
            else:
                nested._unit_d4(
                    unit,
                    data,
                    columns,
                    spec.FULL_SCHEME,
                    train,
                    evaluation,
                    outer,
                    cache,
                )
        except (FitFailureError, ValueError) as e:
            raise FinalFitError(f"{cand}: {e}") from e
        out[cand] = unit
    return out


# ----------------------------------------------------------------------- the bundle
@dataclass
class FinalPredictions:
    """All predictions for ``evaluation = dev rows + holdout rows`` (dev first)."""

    n_dev: int
    n_hold: int
    mean: dict[str, FamilyFit] = field(default_factory=dict)
    calibrated: dict[str, Any] = field(default_factory=dict)
    dist_arrays: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    dist_summary: dict[str, dict[str, Any]] = field(default_factory=dict)
    selected: dict[str, str] = field(default_factory=dict)

    def hold(self, a: np.ndarray) -> np.ndarray:
        return np.asarray(a)[self.n_dev :]

    def dev_part(self, a: np.ndarray) -> np.ndarray:
        return np.asarray(a)[: self.n_dev]

    def hold_distribution(self, cand: str, rows: np.ndarray | None = None) -> Any:
        arrays = {
            k: (v[self.n_dev :] if rows is None else v[self.n_dev :][rows])
            for k, v in self.dist_arrays[cand].items()
            if k != "evaluation_rows"
        }
        return nested.distribution_from_unit(cand, arrays, self.dist_summary[cand])

    def sealed_arrays(self) -> dict[str, np.ndarray]:
        """Holdout-part prediction arrays in a deterministic order (for sealing)."""
        out: dict[str, np.ndarray] = {}
        for role in sorted(self.mean):
            out[f"mean/{role}"] = self.hold(self.mean[role].pred)
        for k in sorted(self.calibrated.get("arrays", {})):
            out[f"calibrated_ols/{k}"] = self.hold(self.calibrated["arrays"][k])
        for cand in sorted(self.dist_arrays):
            for k in sorted(self.dist_arrays[cand]):
                if k != "evaluation_rows":
                    out[f"{cand}/{k}"] = self.hold(self.dist_arrays[cand][k])
        return out


def fit_and_predict(
    combined: ModelData,
    n_dev: int,
    columns_by_policy: Mapping[str, tuple[str, ...]],
    *,
    roles: Mapping[str, Mapping[str, str]] = spec.PROCEDURES,
    selected: Mapping[str, str] = spec.DISTRIBUTION_CARRY,
    tweedie_selected: str | None = None,
    include_distributions: bool = True,
) -> FinalPredictions:
    """Fit every final procedure on the development rows and predict all rows."""
    train = np.arange(n_dev)
    evaluation = np.arange(combined.n)
    out = FinalPredictions(n_dev=n_dev, n_hold=combined.n - n_dev)
    for role, p in roles.items():
        out.mean[role] = predict_family(
            combined,
            columns_by_policy[p["policy"]],
            p["family"],
            p["config"],
            train,
            evaluation,
            role=role,
        )
    if "primary_ols" in out.mean:
        pol = roles["primary_ols"]["policy"]
        out.calibrated = calibrated_ols(
            combined,
            columns_by_policy[pol],
            roles["primary_ols"]["config"],
            train,
            out.mean["primary_ols"].pred,
        )
    if include_distributions:
        sel = dict(selected)
        sel["tweedie"] = tweedie_selected or roles["actuarial"]["config"]
        units = distribution_units(
            combined, columns_by_policy["primary"], train, evaluation, sel
        )
        out.selected = sel
        for cand, u in units.items():
            out.dist_arrays[cand] = {k: np.asarray(v) for k, v in u.arrays.items()}
            out.dist_summary[cand] = dict(u.summary)
    return out


# -------------------------------------------------------------------- digests / proof
def fit_records(preds: FinalPredictions) -> dict[str, Any]:
    """Aggregate, hashable description of the reconstructed fits (no person data)."""
    rec: dict[str, Any] = {"mean": {}, "calibrated_ols": {}, "distributions": {}}
    for role, f in sorted(preds.mean.items()):
        coef = {
            k: v
            for k, v in f.diagnostics.items()
            if k in ("coef", "intercept", "n_iter", "rank", "n_design_columns")
        }
        rec["mean"][role] = {
            "family": f.family,
            "configuration": f.config,
            "n_negative_raw_development": int(np.sum(preds.dev_part(f.pred_raw) < 0)),
            "parameter_digest_sha256": digest_json(coef) if coef else None,
            "development_prediction_digest_sha256": digest_array(
                preds.dev_part(f.pred)
            ),
            "preprocessing_digest_sha256": digest_json(f.preprocessing),
            "n_design_columns": f.preprocessing.get("n_columns"),
        }
    if preds.calibrated:
        c = preds.calibrated
        rec["calibrated_ols"] = {
            "selected_calibrator": c["selected_calibrator"],
            "parameters_digest_sha256": digest_json(c["calibrator_parameters"]),
            "development_prediction_digest_sha256": digest_array(
                preds.dev_part(c["arrays"]["selected"])
            ),
        }
    for cand, arrays in sorted(preds.dist_arrays.items()):
        summ = preds.dist_summary[cand]
        rec["distributions"][cand] = {
            "scalars": summ.get("scalars"),
            "selected": summ.get("selected"),
            "carried_forward": summ.get("carried_forward_configuration")
            or summ.get("carried_forward_configuration_for_logistic_part"),
            "development_parameter_digests_sha256": {
                k: digest_array(preds.dev_part(v))
                for k, v in sorted(arrays.items())
                if k != "evaluation_rows"
            },
        }
    return rec


def _stored(path: Path, key: str) -> np.ndarray:
    with np.load(path, allow_pickle=False) as z:
        return np.asarray(z[key], dtype=np.float64)


def verify_against_accepted(
    preds: FinalPredictions,
    root: Path,
    *,
    rtol: float = 1e-8,
    atol: float = 1e-6,
) -> dict[str, Any]:
    """Compare the development part with the accepted Phase 4/5 artifacts."""
    p4 = root / "artifacts/model_runs" / spec.PHASE4_RUN_ID
    p5 = root / "artifacts/uncertainty_runs" / spec.PHASE5_RUN_ID / "full_development"
    outer = f"outer{m4.FULL_DEVELOPMENT_OUTER}"
    rows: dict[str, Any] = {}

    def cmp(name: str, mine: np.ndarray, stored: np.ndarray) -> None:
        mine = np.asarray(mine, dtype=np.float64)
        ok = mine.shape == stored.shape and bool(
            np.allclose(mine, stored, rtol=rtol, atol=atol)
        )
        rows[name] = {
            "matches": ok,
            "max_abs_difference": float(np.max(np.abs(mine - stored)))
            if mine.shape == stored.shape and mine.size
            else None,
        }

    for role, (scen, fam) in spec.PHASE4_UNITS.items():
        if role in preds.mean:
            f = p4 / scen / outer / fam / "arrays.npz"
            cmp(
                f"mean/{role}",
                preds.dev_part(preds.mean[role].pred),
                _stored(f, "pred"),
            )
    if preds.calibrated:
        f = p5 / outer / "cal_ols" / "arrays.npz"
        for k in ("base", "selected"):
            cmp(
                f"calibrated_ols/{k}",
                preds.dev_part(preds.calibrated["arrays"][k]),
                _stored(f, k),
            )
    for cand, arrays in preds.dist_arrays.items():
        f = p5 / outer / f"dist_{cand}" / "arrays.npz"
        for k, v in arrays.items():
            if k == "evaluation_rows":
                continue
            cmp(f"{cand}/{k}", preds.dev_part(v), _stored(f, k))
    return {
        "all_match": all(r["matches"] for r in rows.values()),
        "n_compared": len(rows),
        "tolerance": {"rtol": rtol, "atol": atol},
        "comparisons": rows,
    }

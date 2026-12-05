"""Conditional-mean calibration mappings (objective B) and their training-only selection.

A calibrator maps a base conditional-mean prediction ``p >= 0`` to a calibrated
prediction ``g(p) >= 0``.  It is fitted on **training-only cross-fitted** predictions
(the nested architecture of :mod:`healthcare_cost.uncertainty.nested`) and applied to
untouched evaluation-fold predictions.  Candidates (simplest first):

``identity``        ``g(p) = max(p, 0)`` -- mandatory comparator
``multiplicative``  ``g(p) = c p`` with ``c = sum(y) / sum(p)`` (identity if ``sum p <= 0``)
``affine``          ``g(p) = max(a + b p, 0)`` with ``b >= 0`` (least squares; if the
                    unconstrained slope is negative the constant mean is used)
``isotonic``        pool-adjacent-violators monotone regression, clipped at 0

Selection (training data only): the identity is kept unless some candidate lowers the
3-fold cross-validated person-pooled MSE of the calibrated cross-fitted predictions by at
least ``CAL_IDENTITY_TOLERANCE`` (1%); among eligible candidates the lowest score wins,
ties (relative 1e-6) go to the simpler one.  No candidate can produce a negative value.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression

from healthcare_cost.modeling import selection
from healthcare_cost.uncertainty import spec


class CalibrationError(ValueError):
    """A calibrator could not be fitted or applied."""


@dataclass
class Calibrator:
    kind: str
    params: dict[str, Any] = field(default_factory=dict)
    _iso: IsotonicRegression | None = None

    def apply(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=np.float64)
        if not np.all(np.isfinite(p)):
            raise CalibrationError("predictions to calibrate must be finite")
        if self.kind == spec.CAL_IDENTITY:
            out = np.maximum(p, 0.0)
        elif self.kind == spec.CAL_MULTIPLICATIVE:
            out = self.params["c"] * np.maximum(p, 0.0)
        elif self.kind == spec.CAL_AFFINE:
            out = np.maximum(self.params["a"] + self.params["b"] * p, 0.0)
        elif self.kind == spec.CAL_ISOTONIC:
            assert self._iso is not None
            out = np.maximum(self._iso.predict(p), 0.0)
        else:
            raise CalibrationError(f"unknown calibrator {self.kind!r}")
        if not np.all(np.isfinite(out)) or np.any(out < 0):
            raise CalibrationError("calibrated predictions must be finite, nonnegative")
        return out  # type: ignore[no-any-return]

    def describe(self) -> dict[str, Any]:
        return {"kind": self.kind, **self.params}


def fit_calibrator(kind: str, pred: np.ndarray, y: np.ndarray) -> Calibrator:
    """Fit ``kind`` on (cross-fitted prediction, outcome) pairs of training rows."""
    pred = np.asarray(pred, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if pred.shape != y.shape or pred.size == 0:
        raise CalibrationError("prediction and outcome arrays must match")
    if not (np.all(np.isfinite(pred)) and np.all(np.isfinite(y))):
        raise CalibrationError("calibration inputs must be finite")
    if kind == spec.CAL_IDENTITY:
        return Calibrator(kind)
    if kind == spec.CAL_MULTIPLICATIVE:
        s = float(np.maximum(pred, 0.0).sum())
        if s <= 0:
            return Calibrator(kind, {"c": 1.0, "degenerate_zero_sum": True})
        return Calibrator(kind, {"c": float(y.sum() / s), "degenerate_zero_sum": False})
    if kind == spec.CAL_AFFINE:
        if float(np.std(pred)) <= 0:
            return Calibrator(kind, {"a": float(y.mean()), "b": 0.0, "constant": True})
        b, a = np.polyfit(pred, y, 1)
        if b < 0:
            return Calibrator(kind, {"a": float(y.mean()), "b": 0.0, "constant": True})
        return Calibrator(kind, {"a": float(a), "b": float(b), "constant": False})
    if kind == spec.CAL_ISOTONIC:
        iso = IsotonicRegression(increasing=True, y_min=0.0, out_of_bounds="clip")
        iso.fit(pred, y)
        return Calibrator(kind, {"n_steps": len(iso.X_thresholds_)}, _iso=iso)
    raise CalibrationError(f"unknown calibrator {kind!r}")


def cross_validated_scores(
    pred: np.ndarray, y: np.ndarray, fold: np.ndarray
) -> dict[str, dict[str, float]]:
    """Person-pooled CV MSE (and MAE, bias) of every candidate on cross-fitted predictions."""
    scores: dict[str, dict[str, float]] = {}
    for kind in spec.CAL_CANDIDATES:
        out = np.full(pred.size, np.nan)
        for j in np.unique(fold):
            tr, va = fold != j, fold == j
            out[va] = fit_calibrator(kind, pred[tr], y[tr]).apply(pred[va])
        e = out - y
        scores[kind] = {
            "cv_mse": float(np.mean(e**2)),
            "cv_mae": float(np.mean(np.abs(e))),
            "cv_bias": float(np.mean(e)),
        }
    return scores


def select_calibrator(
    pred: np.ndarray, y: np.ndarray, fold: np.ndarray
) -> tuple[str, dict[str, dict[str, float]]]:
    """Training-only selection (see the module docstring); returns kind and CV scores."""
    scores = cross_validated_scores(pred, y, fold)
    base = scores[spec.CAL_IDENTITY]["cv_mse"]
    eligible = {
        k: v["cv_mse"]
        for k, v in scores.items()
        if k == spec.CAL_IDENTITY
        or v["cv_mse"] <= (1.0 - spec.CAL_IDENTITY_TOLERANCE) * base
    }
    return selection.pick(eligible, list(spec.CAL_CANDIDATES)), scores

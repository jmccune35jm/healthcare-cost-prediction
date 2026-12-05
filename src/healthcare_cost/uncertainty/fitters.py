"""Fitting primitives of the Phase 5 distributional candidates (matrix level, no data access).

Every function receives preprocessed *training* matrices and the matrix to predict and
returns plain arrays.  A failure is raised as :class:`FitFailureError` (the Phase 4
failure vocabulary) and is never replaced by a fallback.  Dispersion estimators use
training data only (see ``spec.DISPERSION``).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge

from healthcare_cost.modeling import spec as m4
from healthcare_cost.modeling.estimators import (
    FITTERS,
    FitContext,
    FitFailureError,
    TwoPartFitter,
)
from healthcare_cost.uncertainty import spec


@dataclass
class SeverityFit:
    """Positive-part parameters on the test rows plus scalar parameters."""

    params: dict[str, np.ndarray]
    scalars: dict[str, float]
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _positive_finite(value: float, what: str) -> float:
    if not (np.isfinite(value) and value > 0):
        raise FitFailureError("nonfinite_prediction", f"{what} is not positive finite")
    return float(value)


def _effective_parameters(x: np.ndarray) -> int:
    return int(x.shape[1]) + 1  # design columns plus the intercept


def logistic_probability(
    xtr: np.ndarray, ytr: np.ndarray, xte: np.ndarray, c_value: float
) -> np.ndarray:
    """``P(Y > 0 | x)`` from the frozen Phase 4 logistic implementation."""
    positive = ytr > 0
    result = TwoPartFitter._logistic(
        c_value,
        xtr,
        positive,
        xte,
        int(positive.sum()),
        int((~positive).sum()),
        {},
    )
    if isinstance(result, FitFailureError):
        raise result
    return np.asarray(result, dtype=np.float64)


# ------------------------------------------------------------------------ D1
def fit_two_part_gamma(
    xtr: np.ndarray,
    ytr: np.ndarray,
    xte: np.ndarray,
    config_id: str,
    ctx: FitContext,
) -> SeverityFit:
    """Logistic x Gamma severity: carried-forward Phase 4 two-part configuration.

    The severity dispersion is the Pearson estimator on the training positives.
    """
    stacked = np.vstack([xte, xtr])
    out = FITTERS["two_part"].fit_predict(xtr, ytr, stacked, ctx, [config_id])
    oc = out[config_id]
    if not oc.ok:
        raise FitFailureError(oc.failure or "solver_error", oc.detail)
    p_all = np.asarray(oc.extras["p_positive"], dtype=np.float64)
    mu_all = np.asarray(oc.extras["mu_positive"], dtype=np.float64)
    n_te = xte.shape[0]
    pos = ytr > 0
    mu_tr = mu_all[n_te:][pos]
    resid2 = ((ytr[pos] - mu_tr) / mu_tr) ** 2
    dof = int(pos.sum()) - _effective_parameters(xtr)
    if dof <= 0:
        raise FitFailureError("too_few_positives", "no residual degrees of freedom")
    phi = _positive_finite(float(resid2.sum() / dof), "Gamma dispersion")
    if not (np.all(np.isfinite(p_all)) and np.all(mu_all[:n_te] > 0)):
        raise FitFailureError("nonfinite_prediction")
    return SeverityFit(
        params={"p_positive": p_all[:n_te], "mu_positive": mu_all[:n_te]},
        scalars={"phi": phi},
        diagnostics={"n_positive_train": int(pos.sum()), "dispersion_dof": dof},
    )


# ------------------------------------------------------------------------ D2
def lognormal_severity(
    xtr: np.ndarray, ytr: np.ndarray, xte: np.ndarray, alpha: float
) -> SeverityFit:
    """Ridge regression of ``log y`` on training positives; ``sigma^2`` from the residuals.

    Predictive law of the severity: ``log Z ~ N(m(x), sigma^2)``; its mean is
    ``exp(m + sigma^2 / 2)`` (the retransformation used by the distribution object).
    """
    pos = ytr > 0
    n_pos = int(pos.sum())
    if n_pos < m4.MIN_POSITIVE_COUNT:
        raise FitFailureError("too_few_positives", f"{n_pos} positives")
    x, ly = xtr[pos], np.log(ytr[pos])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = Ridge(alpha=alpha, solver="cholesky", fit_intercept=True).fit(x, ly)
    if any(
        issubclass(w.category, (ConvergenceWarning, RuntimeWarning)) for w in caught
    ):
        raise FitFailureError("numerical_warning", "ridge on log severity")
    fitted = model.predict(x)
    centered = x - x.mean(axis=0)
    d2 = np.linalg.svd(centered, compute_uv=False) ** 2
    df = 1.0 + float(np.sum(d2 / (d2 + alpha)))
    dof = n_pos - df
    if dof <= 1:
        raise FitFailureError("too_few_positives", "no residual degrees of freedom")
    sigma2 = _positive_finite(float(np.sum((ly - fitted) ** 2) / dof), "log variance")
    m_te = np.asarray(model.predict(xte), dtype=np.float64)
    if not np.all(np.isfinite(m_te)):
        raise FitFailureError("nonfinite_prediction")
    return SeverityFit(
        params={"m": m_te},
        scalars={"sigma2": sigma2},
        diagnostics={"effective_df": df, "n_positive_train": n_pos, "alpha": alpha},
    )


# ------------------------------------------------------------------------ D3
def fit_tweedie_cpg(
    xtr: np.ndarray,
    ytr: np.ndarray,
    xte: np.ndarray,
    config_id: str,
    ctx: FitContext,
) -> SeverityFit:
    """Tweedie GLM mean (carried-forward Phase 4 configuration) with Pearson dispersion."""
    power = float(m4.config_by_id("tweedie", config_id).params["power"])
    stacked = np.vstack([xte, xtr])
    out = FITTERS["tweedie"].fit_predict(xtr, ytr, stacked, ctx, [config_id])
    oc = out[config_id]
    if not oc.ok or oc.pred_raw is None:
        raise FitFailureError(oc.failure or "solver_error", oc.detail)
    mu_all = np.asarray(oc.pred_raw, dtype=np.float64)
    n_te = xte.shape[0]
    mu_tr = mu_all[n_te:]
    if not (np.all(np.isfinite(mu_all)) and np.all(mu_all > 0)):
        raise FitFailureError("nonfinite_prediction", "Tweedie means must be positive")
    dof = ytr.size - _effective_parameters(xtr)
    phi = _positive_finite(
        float(np.sum((ytr - mu_tr) ** 2 / mu_tr**power) / dof), "Tweedie dispersion"
    )
    return SeverityFit(
        params={"mu": mu_all[:n_te]},
        scalars={"phi": phi, "power": power},
        diagnostics={"dispersion_dof": int(dof)},
    )


# ------------------------------------------------------------------------ D4
def fit_quantile_hgb(
    xtr: np.ndarray,
    ytr: np.ndarray,
    xte: np.ndarray,
    grid: dict[str, Any],
    seed: int,
    levels: tuple[float, ...] = spec.QUANTILE_LEVELS,
) -> np.ndarray:
    """Raw (possibly crossing) quantile predictions, one gradient-boosting fit per level."""
    fixed = spec.QUANTILE_FIXED
    out = np.empty((xte.shape[0], len(levels)))
    for j, tau in enumerate(levels):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=tau,
                max_leaf_nodes=grid["max_leaf_nodes"],
                max_iter=grid["max_iter"],
                learning_rate=fixed["learning_rate"],
                min_samples_leaf=fixed["min_samples_leaf"],
                l2_regularization=fixed["l2_regularization"],
                max_bins=fixed["max_bins"],
                early_stopping=False,
                random_state=seed,
            ).fit(xtr, ytr)
            pred = model.predict(xte)
        if any(
            issubclass(w.category, (ConvergenceWarning, RuntimeWarning)) for w in caught
        ):
            raise FitFailureError("numerical_warning", f"quantile level {tau}")
        if not np.all(np.isfinite(pred)):
            raise FitFailureError("nonfinite_prediction", f"quantile level {tau}")
        out[:, j] = pred
    return out

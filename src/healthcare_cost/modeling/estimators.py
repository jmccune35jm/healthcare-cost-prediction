"""Estimator adapters for model families M2-M7 (benchmarks M0/M1 live in ``benchmarks``).

Each :class:`FamilyFitter` fits a set of configurations on one training matrix and
predicts one test matrix, returning raw (unclipped) conditional-mean predictions or
a recorded failure reason per configuration.  A failure is **never** replaced by a
fallback prediction; it is recorded and handled by the selection policy.

Failure detection (prespecified):

* a convergence warning, a numerical warning (overflow, singular matrix, ...) or any
  solver exception;
* non-finite coefficients or predictions;
* a raw prediction larger than ``PREDICTION_EXPLOSION_FACTOR`` times the largest
  training outcome (numerically unstable log-link fit; this flags a failed fit, it
  does not cap a prediction);
* degenerate classes for the logistic part, too few positives for the Gamma part.

``rank deficiency`` of the OLS design is *not* a failure: the deterministic
minimum-norm least-squares solution is used and the deficiency is recorded.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import (
    GammaRegressor,
    LogisticRegression,
    Ridge,
    TweedieRegressor,
)

from healthcare_cost.modeling import spec

_FAILURE_WARNINGS: Final = (ConvergenceWarning, RuntimeWarning, UserWarning)


class FitFailureError(Exception):
    """A prespecified fit failure with a reason from ``spec.FAILURE_REASONS``."""

    def __init__(self, reason: str, detail: str = "") -> None:
        if reason not in spec.FAILURE_REASONS:
            raise ValueError(f"unknown failure reason {reason!r}")
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


@dataclass(frozen=True)
class FitContext:
    seed: int
    n_jobs: int = spec.MAX_WORKERS


@dataclass
class ConfigOutcome:
    """Raw predictions (or a failure) of one configuration on the test matrix."""

    pred_raw: np.ndarray | None = None
    failure: str | None = None
    detail: str = ""
    extras: dict[str, np.ndarray] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.failure is None and self.pred_raw is not None


def _run_guarded(fn: Callable[[], Any]) -> Any:
    """Run ``fn``; map warnings and exceptions to :class:`FitFailureError`."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = fn()
        except FitFailureError:
            raise
        except (
            np.linalg.LinAlgError,
            ValueError,
            FloatingPointError,
            OverflowError,
        ) as e:
            raise FitFailureError("solver_error", type(e).__name__) from e
    for w in caught:
        if issubclass(w.category, ConvergenceWarning):
            raise FitFailureError("not_converged", str(w.message)[:80])
    for w in caught:
        if issubclass(w.category, _FAILURE_WARNINGS):
            raise FitFailureError("numerical_warning", w.category.__name__)
    return result


def _check_prediction(pred: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    pred = np.asarray(pred, dtype=np.float64)
    if not np.all(np.isfinite(pred)):
        raise FitFailureError("nonfinite_prediction")
    ceiling = spec.PREDICTION_EXPLOSION_FACTOR * float(np.max(y_train))
    if ceiling > 0 and float(np.max(pred)) > ceiling:
        raise FitFailureError("prediction_explosion")
    return pred


def _finite_coefficients(*arrays: Any) -> None:
    for a in arrays:
        if not np.all(np.isfinite(np.asarray(a, dtype=np.float64))):
            raise FitFailureError("nonfinite_coefficients")


def _coef(values: Any) -> list[float]:
    """Plain-float coefficient / importance vector (aggregate model parameters)."""
    return [float(v) for v in np.asarray(values, dtype=np.float64).ravel()]


def apply_nonnegative_rule(raw: np.ndarray) -> tuple[np.ndarray, int]:
    """Prespecified nonnegative rule: ``max(raw, 0)``; returns the number clipped."""
    raw = np.asarray(raw, dtype=np.float64)
    return np.maximum(raw, 0.0), int((raw < 0).sum())


class FamilyFitter:
    """Base: ``fit_predict`` returns one :class:`ConfigOutcome` per requested id."""

    family: str = ""

    def fit_predict(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_test: np.ndarray,
        ctx: FitContext,
        config_ids: Sequence[str] | None = None,
    ) -> dict[str, ConfigOutcome]:
        ids = list(config_ids) if config_ids is not None else spec.grid_ids(self.family)
        out: dict[str, ConfigOutcome] = {}
        for cid in ids:
            cfg = spec.config_by_id(self.family, cid)
            try:
                out[cid] = self._one(cfg.params, x_train, y_train, x_test, ctx)
            except FitFailureError as e:
                out[cid] = ConfigOutcome(failure=e.reason, detail=e.detail)
        return out

    def _one(
        self,
        params: dict[str, Any],
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_test: np.ndarray,
        ctx: FitContext,
    ) -> ConfigOutcome:
        raise NotImplementedError


class OLSFitter(FamilyFitter):
    family = "ols"

    def _one(self, params, x_train, y_train, x_test, ctx):  # type: ignore[no-untyped-def]
        def fit() -> ConfigOutcome:
            a = np.column_stack([np.ones(len(x_train)), x_train])
            beta, _res, rank, sv = np.linalg.lstsq(a, y_train, rcond=spec.RANK_RCOND)
            _finite_coefficients(beta)
            pred = _check_prediction(
                np.column_stack([np.ones(len(x_test)), x_test]) @ beta, y_train
            )
            return ConfigOutcome(
                pred_raw=pred,
                diagnostics={
                    "rank": int(rank),
                    "n_design_columns": int(a.shape[1]),
                    "rank_deficient": bool(rank < a.shape[1]),
                    "condition_number": float(sv[0] / sv[-1]) if sv[-1] > 0 else None,
                    "coef": _coef(beta[1:]),
                    "intercept": float(beta[0]),
                },
            )

        return _run_guarded(fit)


class RidgeFitter(FamilyFitter):
    family = "ridge"

    def _one(self, params, x_train, y_train, x_test, ctx):  # type: ignore[no-untyped-def]
        def fit() -> ConfigOutcome:
            m = Ridge(alpha=params["alpha"], solver="cholesky", fit_intercept=True)
            m.fit(x_train, y_train)
            _finite_coefficients(m.coef_, m.intercept_)
            return ConfigOutcome(
                pred_raw=_check_prediction(m.predict(x_test), y_train),
                diagnostics={"coef": _coef(m.coef_), "intercept": float(m.intercept_)},
            )

        return _run_guarded(fit)


class TweedieFitter(FamilyFitter):
    family = "tweedie"

    def _one(self, params, x_train, y_train, x_test, ctx):  # type: ignore[no-untyped-def]
        def fit() -> ConfigOutcome:
            m = TweedieRegressor(
                power=params["power"],
                alpha=params["alpha"],
                link="log",
                solver="lbfgs",
                max_iter=spec.SOLVER_MAX_ITER,
                tol=spec.SOLVER_TOL,
                fit_intercept=True,
            )
            m.fit(x_train, y_train)
            _finite_coefficients(m.coef_, m.intercept_)
            return ConfigOutcome(
                pred_raw=_check_prediction(m.predict(x_test), y_train),
                diagnostics={
                    "n_iter": int(m.n_iter_),
                    "coef": _coef(m.coef_),
                    "intercept": float(m.intercept_),
                },
            )

        return _run_guarded(fit)


class RandomForestFitter(FamilyFitter):
    family = "rf"

    def _one(self, params, x_train, y_train, x_test, ctx):  # type: ignore[no-untyped-def]
        def fit() -> ConfigOutcome:
            m = RandomForestRegressor(
                n_estimators=spec.FIXED_PARAMETERS["rf"]["n_estimators"],
                criterion="squared_error",
                max_depth=params["max_depth"],
                min_samples_leaf=params["min_samples_leaf"],
                max_features=params["max_features"],
                bootstrap=True,
                n_jobs=ctx.n_jobs,
                random_state=ctx.seed,
            )
            m.fit(x_train, y_train)
            return ConfigOutcome(
                pred_raw=_check_prediction(m.predict(x_test), y_train),
                diagnostics={
                    "impurity_importance": _coef(m.feature_importances_),
                },
            )

        return _run_guarded(fit)


class HistGradientBoostingFitter(FamilyFitter):
    family = "hgb"

    def _one(self, params, x_train, y_train, x_test, ctx):  # type: ignore[no-untyped-def]
        fixed = spec.FIXED_PARAMETERS["hgb"]

        def fit() -> ConfigOutcome:
            m = HistGradientBoostingRegressor(
                loss=params["loss"],
                max_leaf_nodes=params["max_leaf_nodes"],
                learning_rate=params["learning_rate"],
                max_iter=params["max_iter"],
                min_samples_leaf=fixed["min_samples_leaf"],
                l2_regularization=fixed["l2_regularization"],
                max_depth=fixed["max_depth"],
                max_bins=fixed["max_bins"],
                early_stopping=False,
                random_state=ctx.seed,
            )
            m.fit(x_train, y_train)
            return ConfigOutcome(pred_raw=_check_prediction(m.predict(x_test), y_train))

        return _run_guarded(fit)


class TwoPartFitter(FamilyFitter):
    """Logistic part x Gamma severity part; components are shared across configs.

    The joint grid is the product of the logistic ``C`` grid and the Gamma ``alpha``
    grid.  A logistic fit depends only on ``C`` and a Gamma fit only on ``alpha``, so
    each distinct component is fitted once and combined (mathematically identical to
    refitting every joint configuration, with seven fits instead of twenty-four).
    """

    family = "two_part"

    def fit_predict(  # type: ignore[no-untyped-def]
        self, x_train, y_train, x_test, ctx, config_ids=None
    ) -> dict[str, ConfigOutcome]:
        ids = list(config_ids) if config_ids is not None else spec.grid_ids(self.family)
        cfgs = {cid: spec.config_by_id(self.family, cid).params for cid in ids}
        positive = y_train > 0
        n_pos, n_zero = int(positive.sum()), int((~positive).sum())
        logistic: dict[float, np.ndarray | FitFailureError] = {}
        gamma: dict[float, np.ndarray | FitFailureError] = {}
        coefs: dict[str, dict[float, list[float]]] = {"logistic": {}, "gamma": {}}
        for c_val in sorted({p["C"] for p in cfgs.values()}):
            logistic[c_val] = self._logistic(
                c_val, x_train, positive, x_test, n_pos, n_zero, coefs["logistic"]
            )
        for a_val in sorted({p["alpha"] for p in cfgs.values()}):
            gamma[a_val] = self._gamma(
                a_val, x_train, y_train, positive, x_test, n_pos, coefs["gamma"]
            )
        out: dict[str, ConfigOutcome] = {}
        for cid, p in cfgs.items():
            lg, gm = logistic[p["C"]], gamma[p["alpha"]]
            bad = (
                lg
                if isinstance(lg, FitFailureError)
                else gm
                if isinstance(gm, FitFailureError)
                else None
            )
            if bad is not None:
                out[cid] = ConfigOutcome(failure=bad.reason, detail=bad.detail)
                continue
            assert isinstance(lg, np.ndarray)
            assert isinstance(gm, np.ndarray)
            try:
                pred = _check_prediction(lg * gm, y_train)
            except FitFailureError as e:
                out[cid] = ConfigOutcome(failure=e.reason, detail=e.detail)
                continue
            out[cid] = ConfigOutcome(
                pred_raw=pred,
                extras={"p_positive": lg, "mu_positive": gm},
                diagnostics={
                    "coef_logistic": coefs["logistic"].get(p["C"]),
                    "coef_gamma": coefs["gamma"].get(p["alpha"]),
                },
            )
        return out

    @staticmethod
    def _logistic(c_val, x_train, positive, x_test, n_pos, n_zero, sink):  # type: ignore[no-untyped-def]
        if n_pos < spec.MIN_CLASS_COUNT or n_zero < spec.MIN_CLASS_COUNT:
            return FitFailureError(
                "degenerate_class", f"{n_zero} zeros, {n_pos} positives"
            )

        def fit() -> np.ndarray:
            m = LogisticRegression(
                C=c_val,
                penalty="l2",
                solver="lbfgs",
                max_iter=spec.SOLVER_MAX_ITER,
                tol=spec.SOLVER_TOL,
            )
            m.fit(x_train, positive.astype(int))
            _finite_coefficients(m.coef_, m.intercept_)
            sink[c_val] = _coef(m.coef_)
            p = m.predict_proba(x_test)[:, list(m.classes_).index(1)]
            if not np.all(np.isfinite(p)):
                raise FitFailureError("nonfinite_prediction")
            return np.asarray(p, dtype=np.float64)

        try:
            return _run_guarded(fit)
        except FitFailureError as e:
            return e

    @staticmethod
    def _gamma(a_val, x_train, y_train, positive, x_test, n_pos, sink):  # type: ignore[no-untyped-def]
        if n_pos < spec.MIN_POSITIVE_COUNT:
            return FitFailureError("too_few_positives", f"{n_pos} positives")

        def fit() -> np.ndarray:
            m = GammaRegressor(
                alpha=a_val,
                solver="lbfgs",
                max_iter=spec.SOLVER_MAX_ITER,
                tol=spec.SOLVER_TOL,
                fit_intercept=True,
            )
            m.fit(x_train[positive], y_train[positive])
            _finite_coefficients(m.coef_, m.intercept_)
            sink[a_val] = _coef(m.coef_)
            mu = m.predict(x_test)
            if not np.all(np.isfinite(mu)):
                raise FitFailureError("nonfinite_prediction")
            return np.asarray(mu, dtype=np.float64)

        try:
            return _run_guarded(fit)
        except FitFailureError as e:
            return e


FITTERS: Final[dict[str, FamilyFitter]] = {
    "ols": OLSFitter(),
    "ridge": RidgeFitter(),
    "two_part": TwoPartFitter(),
    "tweedie": TweedieFitter(),
    "rf": RandomForestFitter(),
    "hgb": HistGradientBoostingFitter(),
}

"""Scoring rules, interval summaries, probability scores and non-parametric baselines.

All functions are pure array code (no data access).  Aggregate summaries only: groups
with fewer than ``MIN_CELL`` persons or events are suppressed by the callers through
:func:`suppress`, and no maxima are returned.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Final

import numpy as np
from sklearn import metrics as skm

MIN_CELL: Final = 11
LOG_LOSS_CLIP: Final = 1e-12


# ------------------------------------------------------------------ point forecasts
def mean_metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float | None]:
    """RMSE, MAE, bias, aggregate ratio and the calibration regression of ``y`` on ``pred``."""
    e = pred - y
    out: dict[str, float | None] = {
        "n": float(y.size),
        "rmse": float(np.sqrt(np.mean(e**2))),
        "mae": float(np.mean(np.abs(e))),
        "bias_mean_pred_minus_obs": float(np.mean(e)),
        "aggregate_ratio_pred_over_obs": float(pred.sum() / y.sum())
        if y.sum() > 0
        else None,
        "mean_observed": float(y.mean()),
        "mean_predicted": float(pred.mean()),
    }
    if np.std(pred) > 0:
        slope, intercept = np.polyfit(pred, y, 1)
        out["calibration_slope"] = float(slope)
        out["calibration_intercept"] = float(intercept)
    else:
        out["calibration_slope"] = None
        out["calibration_intercept"] = None
    return out


def calibration_table(
    y: np.ndarray, pred: np.ndarray, groups: int = 10
) -> list[dict[str, Any]]:
    """Observed versus predicted mean in predicted-mean groups (ties broken by index)."""
    order = np.lexsort((np.arange(pred.size), pred))
    out: list[dict[str, Any]] = []
    for g, idx in enumerate(np.array_split(order, groups)):
        if idx.size < MIN_CELL:
            out.append({"group": g + 1, "n": None, "suppressed": True})
            continue
        out.append(
            {
                "group": g + 1,
                "n": int(idx.size),
                "mean_predicted": float(pred[idx].mean()),
                "mean_observed": float(y[idx].mean()),
                "observed_over_predicted": float(y[idx].sum() / pred[idx].sum())
                if pred[idx].sum() > 0
                else None,
            }
        )
    return out


# ------------------------------------------------------------------ quantile scores
def pinball(y: np.ndarray, q: np.ndarray, tau: float) -> np.ndarray:
    """Pinball (check) loss of a ``tau``-quantile prediction, per person."""
    d = y - q
    return np.where(d >= 0, tau * d, (tau - 1.0) * d)  # type: ignore[no-any-return]


def interval_score(
    y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float
) -> np.ndarray:
    """Gneiting-Raftery interval score of a central ``(1 - alpha)`` interval."""
    return (  # type: ignore[no-any-return]
        (hi - lo)
        + (2.0 / alpha) * np.maximum(lo - y, 0.0)
        + (2.0 / alpha) * np.maximum(y - hi, 0.0)
    )


def interval_summary(
    y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float
) -> dict[str, float]:
    """Marginal coverage, widths, directional misses and interval score."""
    inside = (y >= lo) & (y <= hi)
    width = hi - lo
    return {
        "nominal": 1.0 - alpha,
        "coverage": float(inside.mean()),
        "mean_width": float(width.mean()),
        "median_width": float(np.median(width)),
        "lower_miss_rate": float((y < lo).mean()),
        "upper_miss_rate": float((y > hi).mean()),
        "mean_interval_score": float(interval_score(y, lo, hi, alpha).mean()),
        "share_of_zero_width_intervals": float((width == 0).mean()),
    }


def central_levels(level: float) -> tuple[float, float]:
    return (1.0 - level) / 2.0, 1.0 - (1.0 - level) / 2.0


# ------------------------------------------------------------- binary probabilities
def binary_scores(event: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    """Brier, log loss, ROC-AUC, average precision, O/E for a probability forecast."""
    event = event.astype(np.int64)
    n_events = int(event.sum())
    pc = np.clip(p, LOG_LOSS_CLIP, 1.0 - LOG_LOSS_CLIP)
    out: dict[str, Any] = {
        "n": int(event.size),
        "n_events": n_events if n_events >= MIN_CELL else None,
        "events_suppressed": n_events < MIN_CELL,
        # prevalence and O/E would disclose a suppressed event count
        "prevalence": float(event.mean()) if n_events >= MIN_CELL else None,
        "mean_predicted": float(p.mean()),
        "observed_over_expected": (
            float(event.sum() / p.sum())
            if p.sum() > 0 and n_events >= MIN_CELL
            else None
        ),
        "brier": float(np.mean((p - event) ** 2)),
        "log_loss": float(-np.mean(event * np.log(pc) + (1 - event) * np.log(1 - pc))),
    }
    if 0 < n_events < event.size:
        out["roc_auc"] = float(skm.roc_auc_score(event, p))
        out["average_precision"] = float(skm.average_precision_score(event, p))
    else:
        out["roc_auc"] = None
        out["average_precision"] = None
    return out


def reliability(
    event: np.ndarray, p: np.ndarray, bins: int = 10, min_events: int = MIN_CELL
) -> list[dict[str, Any]]:
    """Reliability groups in increasing predicted probability.

    Adjacent quantile bins are merged until each reported bin has at least
    ``min_events`` observed events *and* ``min_events`` non-events and at least ``MIN_CELL``
    persons, so no small cell is ever reported (sparse-event safeguard).
    """
    order = np.lexsort((np.arange(p.size), p))
    chunks = [c for c in np.array_split(order, bins) if c.size]
    merged: list[np.ndarray] = []
    cur = np.zeros(0, dtype=np.int64)
    for c in chunks:
        cur = np.concatenate([cur, c])
        ev = int(event[cur].sum())
        if ev >= min_events and cur.size - ev >= min_events and cur.size >= MIN_CELL:
            merged.append(cur)
            cur = np.zeros(0, dtype=np.int64)
    if cur.size:
        if merged:
            merged[-1] = np.concatenate([merged[-1], cur])
        else:
            merged = [cur]
    out: list[dict[str, Any]] = []
    for g, idx in enumerate(merged):
        ev = int(event[idx].sum())
        if ev < min_events or idx.size - ev < min_events:
            out.append({"group": g + 1, "suppressed": True})
            continue
        out.append(
            {
                "group": g + 1,
                "n": int(idx.size),
                "mean_predicted": float(p[idx].mean()),
                "observed_rate": float(event[idx].mean()),
            }
        )
    return out


def capacity_metrics(
    event: np.ndarray, score: np.ndarray, fractions: Sequence[float]
) -> list[dict[str, Any]]:
    """Precision and recall when the top ``fraction`` of persons by score is flagged."""
    order = np.lexsort((np.arange(score.size), -score))
    n_events = int(event.sum())
    rows: list[dict[str, Any]] = []
    for f in fractions:
        k = int(np.ceil(f * score.size))
        hit = int(event[order[:k]].sum())
        rows.append(
            {
                "fraction_flagged": f,
                "n_flagged": k,
                "precision": float(hit / k) if hit >= MIN_CELL else None,
                "recall": float(hit / n_events) if n_events >= MIN_CELL else None,
                "lift_over_prevalence": float((hit / k) / (n_events / score.size))
                if n_events >= MIN_CELL and hit >= MIN_CELL
                else None,
            }
        )
    return rows


# ---------------------------------------------------------------------- tail risk
def excess_calibration(
    y: np.ndarray, q: np.ndarray, es: np.ndarray, a: float
) -> dict[str, float | None]:
    """Backtest of the exceedance identity ``E[(Y - q)+ | x] = (1 - a)(ES - q)``.

    ``q`` is the predicted ``a``-quantile and ``es`` the predicted conditional ES.
    Compared on average over persons (no conditioning on the realised outcome).
    """
    observed = np.maximum(y - q, 0.0)
    expected = (1.0 - a) * np.maximum(es - q, 0.0)
    return {
        "level": a,
        "exceedance_rate": float((y > q).mean())
        if int((y > q).sum()) >= MIN_CELL
        else None,
        "nominal_exceedance_rate": 1.0 - a,
        "mean_observed_excess": float(observed.mean()),
        "mean_expected_excess": float(expected.mean()),
        "observed_over_expected_excess": float(observed.sum() / expected.sum())
        if expected.sum() > 0
        else None,
    }


# ---------------------------------------------------------------------- baselines
class EmpiricalDistribution:
    """Empirical distribution of one training sample (a non-parametric baseline)."""

    def __init__(self, sample: np.ndarray) -> None:
        s = np.sort(np.asarray(sample, dtype=np.float64))
        if s.size == 0:
            raise ValueError("empty training sample")
        self.s = s
        self.n = s.size
        self.cs = np.concatenate([[0.0], np.cumsum(s)])
        self.total = float(self.cs[-1])
        i = np.arange(1, self.n + 1)
        self.gmd = float(2.0 / self.n**2 * np.sum((2 * i - self.n - 1) * s))

    def cdf(self, y: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.s, y, side="right") / self.n  # type: ignore[no-any-return]

    def quantile(self, u: float) -> float:
        k = max(int(np.ceil(u * self.n)) - 1, 0)
        return float(self.s[min(k, self.n - 1)])

    def exceed_prob(self, t: float) -> float:
        return float(1.0 - np.searchsorted(self.s, t, side="right") / self.n)

    def crps(self, y: np.ndarray) -> np.ndarray:
        k = np.searchsorted(self.s, y, side="right")
        below = (y * k - self.cs[k]) / self.n
        above = ((self.total - self.cs[k]) - y * (self.n - k)) / self.n
        return below + above - 0.5 * self.gmd  # type: ignore[no-any-return]

    def mean(self) -> float:
        return self.total / self.n


def fixed_dollar_group(y_prev: np.ndarray, edges: Sequence[float]) -> np.ndarray:
    """Group id of prior-year expenditure: 0 = zero, then half-open ``(e_k, e_k+1]``."""
    out = np.zeros(y_prev.size, dtype=np.int64)
    for j, e in enumerate(edges, start=1):
        out[y_prev > e] = j
    return out


class GroupedEmpirical:
    """Empirical distributions by a training-defined group (no fitted parameters)."""

    def __init__(self, y_train: np.ndarray, group_train: np.ndarray) -> None:
        self.by_group = {
            int(g): EmpiricalDistribution(y_train[group_train == g])
            for g in np.unique(group_train)
        }
        self.pooled = EmpiricalDistribution(y_train)

    def dist(self, g: int) -> EmpiricalDistribution:
        return self.by_group.get(int(g), self.pooled)

    def crps(self, y: np.ndarray, group: np.ndarray) -> np.ndarray:
        out = np.empty(y.size)
        for g in np.unique(group):
            m = group == g
            out[m] = self.dist(int(g)).crps(y[m])
        return out

    def quantile(self, u: float, group: np.ndarray) -> np.ndarray:
        out = np.empty(group.size)
        for g in np.unique(group):
            out[group == g] = self.dist(int(g)).quantile(u)
        return out

    def exceed_prob(self, t: float, group: np.ndarray) -> np.ndarray:
        out = np.empty(group.size)
        for g in np.unique(group):
            out[group == g] = self.dist(int(g)).exceed_prob(t)
        return out

    def mean(self, group: np.ndarray) -> np.ndarray:
        out = np.empty(group.size)
        for g in np.unique(group):
            out[group == g] = self.dist(int(g)).mean()
        return out


# ------------------------------------------------------------------- uncertainty
def household_bootstrap_difference(
    score_a: np.ndarray,
    score_b: np.ndarray,
    household: np.ndarray,
    *,
    draws: int,
    seed: int,
) -> dict[str, float]:
    """Paired household-resampling interval for ``mean(score_a - score_b)``.

    Descriptive only: ordinary household resampling is not a complete complex-survey
    variance estimator (strata, PSUs, weights and panel structure are ignored).
    """
    diff = score_a - score_b
    _, inverse = np.unique(household, return_inverse=True)
    n_h = int(inverse.max()) + 1
    sums = np.bincount(inverse, weights=diff, minlength=n_h)
    counts = np.bincount(inverse, minlength=n_h).astype(np.float64)
    rng = np.random.default_rng(seed)
    est = np.empty(draws)
    for b in range(draws):
        pick = rng.integers(0, n_h, n_h)
        est[b] = sums[pick].sum() / counts[pick].sum()
    return {
        "mean_difference": float(diff.mean()),
        "ci_lower_2.5": float(np.quantile(est, 0.025)),
        "ci_upper_97.5": float(np.quantile(est, 0.975)),
        "bootstrap_draws": float(draws),
    }


def suppress(n: int, value: Any) -> Any:
    """``None`` for a cell below the disclosure minimum."""
    return value if n >= MIN_CELL else None


def merge_dicts(items: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    return {k: dict(v) for k, v in items.items()}

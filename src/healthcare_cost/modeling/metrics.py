"""Prediction metrics for the model-development protocol.

All dollar metrics are in constant 2024 dollars.  The **primary** metric is the
pooled RMSE, ``sqrt((1/P) sum_p MSE_p)`` over panels ``p`` with equal panel weights
(frozen decision D2); it is *never* computed as a mean of fold RMSEs.  Panel-specific
values are always reported next to pooled ones.

Secondary metrics: MSE, MAE, signed bias, aggregate relative error, observed/expected
ratio, common-power Tweedie deviance (power 1.5, prediction floor and units below;
never used for RMSE or for cross-power comparison), Spearman rank correlation and the
share of realized spending captured by the top fraction of predicted persons under the
frozen tie convention (descending score, ties by ascending original index).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Final

import numpy as np
from scipy import stats

from healthcare_cost.evaluation import high_cost, pooling
from healthcare_cost.inference.bootstrap import ranking_order
from healthcare_cost.modeling import spec
from healthcare_cost.statistics.concentration import top_fraction_count

CAPTURE_FRACTIONS: Final = {"top_5pct": 0.05, "top_1pct": 0.01, "top_10pct": 0.10}


def panel_labels(panel: np.ndarray) -> list[str]:
    return sorted({str(p) for p in panel})


def mse_by_panel(
    y: np.ndarray,
    pred: np.ndarray,
    panel: np.ndarray,
    weights: np.ndarray | None = None,
) -> dict[str, float]:
    """(Weighted) mean squared error within every panel."""
    out: dict[str, float] = {}
    for lab in panel_labels(panel):
        m = panel == lab
        err2 = (pred[m] - y[m]) ** 2
        out[lab] = (
            float(np.average(err2, weights=weights[m]))
            if weights is not None
            else float(err2.mean())
        )
    return out


def pooled_mse(mse_panels: Mapping[str, float]) -> float:
    """Equal-panel mean of panel MSEs."""
    return float(sum(mse_panels.values()) / len(mse_panels))


def pooled_rmse(mse_panels: Mapping[str, float]) -> float:
    return pooling.pooled_rmse(dict(mse_panels))


def tweedie_deviance(
    y: np.ndarray,
    mu: np.ndarray,
    power: float = spec.DEVIANCE_POWER,
    floor: float = spec.DEVIANCE_PREDICTION_FLOOR,
) -> tuple[float, int]:
    """Mean unit Tweedie deviance for ``1 < power < 2`` and the number floored.

    ``d(y, mu) = 2 [ y^(2-p) / ((1-p)(2-p)) - y mu^(1-p) / (1-p) + mu^(2-p) / (2-p) ]``
    for ``y >= 0`` (the first term is zero at ``y = 0``).  Predictions below
    ``floor`` dollars (constant 2024) are replaced by ``floor`` **in the deviance only**,
    so a zero prediction has a finite, documented deviance.  Units: squared-dollar
    scale ``$^(2-p)`` times a constant, i.e. ``$^0.5`` per unit for ``p = 1.5``.
    """
    if not 1.0 < power < 2.0:
        raise ValueError("power must lie in (1, 2)")
    y = np.asarray(y, dtype=np.float64)
    m = np.asarray(mu, dtype=np.float64)
    n_floor = int((m < floor).sum())
    m = np.maximum(m, floor)
    with np.errstate(divide="ignore", invalid="ignore"):
        first = np.where(y > 0, y ** (2 - power) / ((1 - power) * (2 - power)), 0.0)
    unit = 2.0 * (
        first - y * m ** (1 - power) / (1 - power) + m ** (2 - power) / (2 - power)
    )
    return float(unit.mean()), n_floor


def spearman(y: np.ndarray, pred: np.ndarray) -> float | None:
    if np.ptp(pred) == 0 or np.ptp(y) == 0:
        return None
    return float(stats.spearmanr(pred, y).statistic)


def capture_share(y: np.ndarray, score: np.ndarray, fraction: float) -> float:
    """Share of realized spending in the top ``ceil(fraction * n)`` of ``score``.

    A zero total returns ``k / n`` (module convention of the frozen concentration
    code), never an invented value.
    """
    n = y.size
    k = top_fraction_count(n, fraction, "ceil")
    order = ranking_order(score)
    total = math.fsum(y.tolist())
    if total == 0.0:
        return k / n
    return math.fsum(y[order[:k]].tolist()) / total


def capture_block(
    y: np.ndarray, score: np.ndarray, fractions: Mapping[str, float] = CAPTURE_FRACTIONS
) -> dict[str, dict[str, float]]:
    """Capture of ``score`` with its perfect-hindsight and random-expectation bounds."""
    out: dict[str, dict[str, float]] = {}
    for label, f in fractions.items():
        n = y.size
        k = top_fraction_count(n, f, "ceil")
        out[label] = {
            "capacity_k": float(k),
            "model": capture_share(y, score, f),
            "perfect_hindsight": capture_share(y, y, f),
            "random_expectation": k / n,
        }
    return out


def evaluate_predictions(
    y: np.ndarray,
    pred: np.ndarray,
    panel: np.ndarray,
    *,
    pred_raw: np.ndarray | None = None,
) -> dict[str, Any]:
    """Pooled (equal-panel) and panel-specific metrics of one prediction vector."""
    if not (np.all(np.isfinite(pred)) and np.all(pred >= 0)):
        raise ValueError("predictions must be finite and nonnegative")
    labs = panel_labels(panel)
    mse_p = mse_by_panel(y, pred, panel)
    per_panel: dict[str, Any] = {}
    for lab in labs:
        m = panel == lab
        yy, pp = y[m], pred[m]
        dev, n_floor = tweedie_deviance(yy, pp)
        total = float(yy.sum())
        per_panel[lab] = {
            "n": int(m.sum()),
            "mse": mse_p[lab],
            "rmse": math.sqrt(mse_p[lab]),
            "mae": float(np.abs(pp - yy).mean()),
            "bias": float((pp - yy).mean()),
            "aggregate_relative_error": float((pp.sum() - total) / total)
            if total > 0
            else None,
            "observed_over_expected": float(total / pp.sum()) if pp.sum() > 0 else None,
            "tweedie_deviance_p1_5": dev,
            "n_prediction_floored_in_deviance": n_floor,
            "spearman": spearman(yy, pp),
        }
    dev_all, n_floor_all = tweedie_deviance(y, pred)
    total_all = float(y.sum())
    pooled = {
        "n": int(y.size),
        "mse": pooled_mse(mse_p),
        "rmse": pooled_rmse(mse_p),
        "mae": float(np.mean([per_panel[lab]["mae"] for lab in labs])),
        "bias": float(np.mean([per_panel[lab]["bias"] for lab in labs])),
        "aggregate_relative_error_person_pooled": float(
            (pred.sum() - total_all) / total_all
        )
        if total_all > 0
        else None,
        "observed_over_expected_person_pooled": float(total_all / pred.sum())
        if pred.sum() > 0
        else None,
        "tweedie_deviance_p1_5_person_pooled": dev_all,
        "n_prediction_floored_in_deviance": n_floor_all,
        "spearman_person_pooled": spearman(y, pred),
        "capture_person_pooled": capture_block(y, pred),
    }
    result: dict[str, Any] = {
        "pooled": pooled,
        "panels": per_panel,
        "capture_by_panel": {
            lab: capture_block(y[panel == lab], pred[panel == lab]) for lab in labs
        },
    }
    if pred_raw is not None:
        neg = pred_raw < 0
        clipped = mse_by_panel(y, np.maximum(pred_raw, 0.0), panel)
        raw_mse = mse_by_panel(y, pred_raw, panel)
        result["nonnegative_rule"] = {
            "negative_prediction_count": int(neg.sum()),
            "negative_prediction_prevalence": float(neg.mean()),
            "rmse_raw": pooled_rmse(raw_mse),
            "rmse_clipped": pooled_rmse(clipped),
            "rmse_change_from_clipping": pooled_rmse(clipped) - pooled_rmse(raw_mse),
        }
    return result


def weighted_bc_evaluation(
    y: np.ndarray,
    pred: np.ndarray,
    panel: np.ndarray,
    weight: np.ndarray,
    in_bc: np.ndarray,
) -> dict[str, Any]:
    """Sensitivity F: weighted and unweighted error on the *same* primary B/C rows."""
    m = in_bc & (weight > 0)
    yy, pp, pn, ww = y[m], pred[m], panel[m], weight[m]
    unweighted = mse_by_panel(yy, pp, pn)
    weighted = mse_by_panel(yy, pp, pn, ww)
    return {
        "n_rows": int(m.sum()),
        "unweighted_same_population": {
            "panel_mse": unweighted,
            "pooled_rmse": pooled_rmse(unweighted),
        },
        "survey_weighted": {
            "panel_mse": weighted,
            "pooled_rmse": pooled_rmse(weighted),
        },
        "weighted_aggregate_relative_error": {
            lab: float(
                (
                    np.sum(ww[pn == lab] * pp[pn == lab])
                    - np.sum(ww[pn == lab] * yy[pn == lab])
                )
                / np.sum(ww[pn == lab] * yy[pn == lab])
            )
            for lab in panel_labels(pn)
        },
        "note": "descriptive: no variance is estimated; weights are LONGWT of the "
        "development panel (population of persons in the analytic cohort, not insurer claims)",
    }


def two_part_diagnostics(
    y: np.ndarray, p_positive: np.ndarray, mu_positive: np.ndarray, n_bins: int = 10
) -> dict[str, Any]:
    """Brier score, probability calibration bins and positive-severity error."""
    pos = y > 0
    brier = float(np.mean((p_positive - pos.astype(float)) ** 2))
    order = np.argsort(p_positive, kind="stable")
    bins = np.array_split(order, n_bins)
    calibration = [
        {
            "n": int(b.size),
            "mean_predicted": float(p_positive[b].mean()),
            "observed_rate": float(pos[b].mean()),
        }
        for b in bins
        if b.size
    ]
    sev_err = mu_positive[pos] - y[pos]
    return {
        "brier_score": brier,
        "calibration_bins": calibration,
        "positive_severity": {
            "n_positive": int(pos.sum()),
            "rmse": float(np.sqrt(np.mean(sev_err**2))),
            "mean_ratio_predicted_over_observed": float(
                mu_positive[pos].mean() / y[pos].mean()
            ),
        },
        "note": "formal calibration assessment is reserved for Phase 5",
    }


def high_cost_discrimination(
    y: np.ndarray, score: np.ndarray, threshold: float
) -> dict[str, Any]:
    """Descriptive ranking performance for the event ``y >= threshold`` (``>=``).

    The score is a predicted *conditional mean*, not an exceedance probability.
    """
    event = high_cost.high_cost_flags(y, threshold)
    n_event = int(event.sum())
    n = y.size
    out: dict[str, Any] = {
        "threshold": float(threshold),
        "n": n,
        "n_events": n_event,
        "prevalence": n_event / n,
    }
    if n_event == 0 or n_event == n:
        out["auc"] = None
        return out
    ranks = stats.rankdata(score)
    out["auc"] = float(
        (ranks[event].sum() - n_event * (n_event + 1) / 2) / (n_event * (n - n_event))
    )
    return out

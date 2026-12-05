"""Prediction metrics for the model-development protocol.

All dollar metrics are in constant 2024 dollars.  The **primary development** metric
(amendment 002, R1) is the **person-pooled RMSE**, ``sqrt(sum_i e_i^2 / N)`` over every
evaluated person; it is *never* computed as a mean of fold or panel RMSEs.  The
equal-panel MSE ``(1/P) sum_p MSE_p`` and its square root are retained as secondary
metrics (the confirmatory holdout estimand keeps equal panel weights).  Panel-specific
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


def person_pooled_mse(y: np.ndarray, pred: np.ndarray) -> float:
    """Sum of squared errors over all persons divided by the number of persons."""
    return float(np.mean((np.asarray(pred) - np.asarray(y)) ** 2))


def person_pooled_rmse(y: np.ndarray, pred: np.ndarray) -> float:
    """Square root of the person-pooled MSE (never a mean of panel/fold RMSEs)."""
    return math.sqrt(person_pooled_mse(y, pred))


def equal_panel_mse(mse_panels: Mapping[str, float]) -> float:
    """Equal-panel mean of panel MSEs (secondary)."""
    return float(sum(mse_panels.values()) / len(mse_panels))


def equal_panel_rmse(mse_panels: Mapping[str, float]) -> float:
    """Square root of the equal-panel MSE (not the mean of the panel RMSEs)."""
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
    """Person-pooled, equal-panel (secondary) and panel-specific metrics."""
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
        "mse": person_pooled_mse(y, pred),
        "rmse": person_pooled_rmse(y, pred),
        "mae": float(np.abs(pred - y).mean()),
        "bias": float((pred - y).mean()),
        "aggregate_relative_error": float((pred.sum() - total_all) / total_all)
        if total_all > 0
        else None,
        "observed_over_expected": float(total_all / pred.sum())
        if pred.sum() > 0
        else None,
        "tweedie_deviance_p1_5": dev_all,
        "n_prediction_floored_in_deviance": n_floor_all,
        "spearman": spearman(y, pred),
        "capture": capture_block(y, pred),
    }
    equal_panel = {
        "mse": equal_panel_mse(mse_p),
        "rmse": equal_panel_rmse(mse_p),
        "mean_of_panel_rmse_not_pooled": float(
            np.mean([math.sqrt(v) for v in mse_p.values()])
        ),
        "mae": float(np.mean([per_panel[lab]["mae"] for lab in labs])),
        "bias": float(np.mean([per_panel[lab]["bias"] for lab in labs])),
        "note": "secondary; the mean of panel RMSEs is shown only to document that it "
        "is not the pooled RMSE",
    }
    result: dict[str, Any] = {
        "pooled": pooled,
        "equal_panel": equal_panel,
        "panels": per_panel,
        "capture_by_panel": {
            lab: capture_block(y[panel == lab], pred[panel == lab]) for lab in labs
        },
    }
    if pred_raw is not None:
        neg = pred_raw < 0
        rmse_raw = person_pooled_rmse(y, pred_raw)
        rmse_clipped = person_pooled_rmse(y, np.maximum(pred_raw, 0.0))
        result["nonnegative_rule"] = {
            "negative_prediction_count": int(neg.sum()),
            "negative_prediction_prevalence": float(neg.mean()),
            "rmse_raw": rmse_raw,
            "rmse_clipped": rmse_clipped,
            "rmse_change_from_clipping": rmse_clipped - rmse_raw,
        }
    return result


def weighted_bc_evaluation(
    y: np.ndarray,
    pred: np.ndarray,
    panel: np.ndarray,
    weight: np.ndarray,
    in_bc: np.ndarray,
) -> dict[str, Any]:
    """Survey-weighted B/C evaluation of stored predictions (no refit, no variance).

    Computed on the *same* amended primary B/C rows (positive ``LONGWT``) for the
    weighted and the unweighted statistics, so the two are matched.  Weighted
    aggregation is reported two ways: panel-weighted MSEs averaged with equal panel
    weight (the holdout estimand's convention; headline) and the composite weighted
    total across panels (weights summed over both panels).
    """
    m = in_bc & (weight > 0)
    yy, pp, pn, ww = y[m], pred[m], panel[m], weight[m]
    labs = panel_labels(pn)
    unweighted = mse_by_panel(yy, pp, pn)
    weighted = mse_by_panel(yy, pp, pn, ww)
    w_bias = {
        lab: float(np.average(pp[pn == lab] - yy[pn == lab], weights=ww[pn == lab]))
        for lab in labs
    }
    w_mae = {
        lab: float(
            np.average(np.abs(pp[pn == lab] - yy[pn == lab]), weights=ww[pn == lab])
        )
        for lab in labs
    }
    composite_mse = float(np.average((pp - yy) ** 2, weights=ww))
    return {
        "n_rows": int(m.sum()),
        "n_by_panel": {lab: int((pn == lab).sum()) for lab in labs},
        "unweighted_same_population": {
            "panel_mse": unweighted,
            "person_pooled_rmse": person_pooled_rmse(yy, pp),
            "equal_panel_rmse": equal_panel_rmse(unweighted),
            "mae": float(np.abs(pp - yy).mean()),
            "bias": float((pp - yy).mean()),
        },
        "survey_weighted": {
            "panel_mse": weighted,
            "equal_panel_rmse": equal_panel_rmse(weighted),
            "composite_weighted_rmse": math.sqrt(composite_mse),
            "panel_mae": w_mae,
            "equal_panel_mae": float(np.mean(list(w_mae.values()))),
            "panel_bias": w_bias,
            "equal_panel_bias": float(np.mean(list(w_bias.values()))),
        },
        "weighted_aggregate_relative_error": {
            lab: float(
                (
                    np.sum(ww[pn == lab] * pp[pn == lab])
                    - np.sum(ww[pn == lab] * yy[pn == lab])
                )
                / np.sum(ww[pn == lab] * yy[pn == lab])
            )
            for lab in labs
        },
        "note": "descriptive: no variance is estimated; weights are LONGWT of the "
        "development panel (population of persons in the analytic cohort, not insurer "
        "claims); models were fitted unweighted",
    }


def two_part_diagnostics(
    y: np.ndarray,
    p_positive: np.ndarray,
    mu_positive: np.ndarray,
    pred: np.ndarray | None = None,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Aggregate diagnostics of the two-part decomposition ``E = p x severity``.

    ``p_positive`` is the logistic part, ``mu_positive`` the Gamma part (fitted to
    positive outcomes only) evaluated for every person, and ``pred`` the combined
    (nonnegative) prediction, used to verify the identity.  Probability calibration is
    summarized by equal-count bins of the predicted probability (descriptive only; no
    calibrator is fitted; formal calibration is reserved for Phase 5).
    """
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
    expected = p_positive * mu_positive
    out: dict[str, Any] = {
        "positive_prevalence_observed": float(pos.mean()),
        "mean_predicted_probability": float(p_positive.mean()),
        "brier_score": brier,
        "brier_score_constant_prevalence_baseline": float(
            np.mean((pos.mean() - pos.astype(float)) ** 2)
        ),
        "calibration_bins": calibration,
        "positive_severity": {
            "n_positive": int(pos.sum()),
            "rmse": float(np.sqrt(np.mean(sev_err**2))),
            "mae": float(np.mean(np.abs(sev_err))),
            "bias": float(np.mean(sev_err)),
            "mean_ratio_predicted_over_observed": float(
                mu_positive[pos].mean() / y[pos].mean()
            ),
        },
        "unconditional": {
            "rmse": float(np.sqrt(np.mean((expected - y) ** 2))),
            "bias": float(np.mean(expected - y)),
        },
        "note": "formal calibration assessment is reserved for Phase 5",
    }
    if pred is not None:
        scale = max(float(np.max(np.abs(expected))), 1.0)
        out["identity_E_equals_p_times_severity"] = {
            "max_abs_deviation_dollars": float(np.max(np.abs(pred - expected))),
            "holds_to_relative_1e-9": bool(
                np.max(np.abs(pred - expected)) <= 1e-9 * scale
            ),
        }
    return out


def high_cost_discrimination(
    y: np.ndarray,
    score: np.ndarray,
    threshold: float | None = None,
    *,
    event: np.ndarray | None = None,
    fractions: Mapping[str, float] = CAPTURE_FRACTIONS,
) -> dict[str, Any]:
    """Descriptive ranking performance for a high-cost event.

    The event is ``y >= threshold`` (``>=``) unless an explicit boolean ``event`` (for
    fold-specific definitions) is given.  The score is a predicted *conditional mean*,
    not an exceedance probability, so only ranking metrics are reported: ROC-AUC
    (rank-sum identity; mid-ranks for tied scores), average precision (descending
    score, ties by ascending original index, the frozen convention), and precision and
    recall at prespecified capacities ``ceil(f n)`` with the prevalence as the baseline
    precision of a random ranking.
    """
    if event is None:
        if threshold is None:
            raise ValueError("a threshold or an event vector is required")
        event = high_cost.high_cost_flags(y, threshold)
    event = np.asarray(event, dtype=bool)
    n_event = int(event.sum())
    n = y.size
    out: dict[str, Any] = {
        "threshold": None if threshold is None else float(threshold),
        "n": n,
        "n_events": n_event,
        "prevalence": n_event / n,
    }
    if n_event == 0 or n_event == n:
        out["auc"] = None
        out["average_precision"] = None
        out["at_capacity"] = None
        return out
    ranks = stats.rankdata(score)
    out["auc"] = float(
        (ranks[event].sum() - n_event * (n_event + 1) / 2) / (n_event * (n - n_event))
    )
    order = ranking_order(score)
    hits = event[order]
    cum = np.cumsum(hits)
    positions = np.arange(1, n + 1)
    out["average_precision"] = float((cum[hits] / positions[hits]).mean())
    cap: dict[str, Any] = {}
    for label, f in fractions.items():
        k = top_fraction_count(n, f, "ceil")
        found = int(cum[k - 1])
        cap[label] = {
            "capacity_k": int(k),
            "events_in_top_k": found,
            "precision": found / k,
            "recall": found / n_event,
            "baseline_precision_prevalence": n_event / n,
        }
    out["at_capacity"] = cap
    return out

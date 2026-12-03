"""Expenditure distribution, concentration, high-cost and risk summaries.

Pure functions of numeric arrays (no I/O, no survey design), unweighted unless the
name says otherwise.  Every statistic that could reveal individual values passes
through the disclosure gates.  Nothing is trimmed, winsorized or transformed except
where a name says ``log1p``.

Conventions
-----------
* Descriptive quantiles use linear interpolation (NumPy type 7).  The
  development "95th-percentile threshold" is a *lower empirical quantile*
  (:func:`healthcare_cost.evaluation.high_cost.final_threshold`) and is labelled
  exploratory, not the frozen threshold.
* ``sd`` uses ``ddof = 1``; skewness and excess kurtosis are the biased moment
  estimators ``m3 / m2^1.5`` and ``m4 / m2^2 - 3`` (as ``scipy.stats`` with
  ``bias=True``) and are reported only for ``n >= 100``.
* Concentration uses the existing tested functions; the all-zero convention is
  reported as *undefined*, never as an observed share.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

from healthcare_cost.analysis import disclosure as dz
from healthcare_cost.evaluation import high_cost as hc
from healthcare_cost.financial_risk import measures as fr
from healthcare_cost.statistics import concentration as conc

FloatArray = NDArray[np.float64]

QUANTILE_LEVELS: Final = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
MOMENT_MIN_N: Final = 100
TOP_FRACTIONS: Final = (0.01, 0.05, 0.10, 0.20)
LORENZ_GRID: Final = tuple(np.round(np.arange(0.0, 0.9901, 0.01), 2))
RISK_LEVELS: Final = (0.90, 0.95, 0.99)


def _f(value: float | None) -> float | None:
    return None if value is None or not math.isfinite(value) else float(value)


def moment_statistics(x: ArrayLike) -> dict[str, float | None]:
    """Mean, SD (ddof 1), CV, skewness and excess kurtosis (biased moments)."""
    a = np.asarray(x, dtype=np.float64)
    n = a.size
    if n == 0:
        return dict.fromkeys(("mean", "sd", "cv", "skewness", "excess_kurtosis"))
    mean = float(a.mean())
    sd = float(a.std(ddof=1)) if n > 1 else None
    centered = a - mean
    m2 = float(np.mean(centered**2))
    skew = kurt = None
    if n >= MOMENT_MIN_N and m2 > 0:
        skew = float(np.mean(centered**3) / m2**1.5)
        kurt = float(np.mean(centered**4) / m2**2 - 3.0)
    cv = sd / mean if sd is not None and mean > 0 else None
    return {
        "mean": mean,
        "sd": sd,
        "cv": _f(cv),
        "skewness": _f(skew),
        "excess_kurtosis": _f(kurt),
    }


def distribution_summary(x: ArrayLike) -> dict[str, Any]:
    """Level, spread and shape of a nonnegative vector, disclosure-gated."""
    a = np.asarray(x, dtype=np.float64)
    n = int(a.size)
    zeros = int(np.count_nonzero(a == 0))
    out: dict[str, Any] = {
        "n": dz.safe_count(n),
        "n_zero": dz.safe_count(zeros),
        "zero_prevalence": _f(zeros / n) if n and dz.is_safe_count(zeros) else None,
    }
    if n < dz.MIN_CELL:
        return out
    mom = moment_statistics(a)
    q = dz.safe_quantiles(a, QUANTILE_LEVELS)
    median = q["p50"]
    out.update(
        {
            "mean": mom["mean"],
            "median": median,
            "sd": mom["sd"],
            "iqr": (
                q["p75"] - q["p25"]
                if q["p75"] is not None and q["p25"] is not None
                else None
            ),
            "quantiles": q,
            "skewness": mom["skewness"],
            "excess_kurtosis": mom["excess_kurtosis"],
            "mean_over_median": (
                _f(mom["mean"] / median)
                if median is not None and median > 0 and mom["mean"] is not None
                else None
            ),
            "cv": mom["cv"],
            "aggregate": float(np.sum(a)),
        }
    )
    return out


def positive_summary(x: ArrayLike) -> dict[str, Any]:
    """:func:`distribution_summary` of the strictly positive values only."""
    a = np.asarray(x, dtype=np.float64)
    pos = a[a > 0]
    summary = distribution_summary(pos)
    summary.pop("n_zero", None)
    summary.pop("zero_prevalence", None)
    summary["share_of_all_persons"] = (
        _f(pos.size / a.size) if a.size and dz.is_safe_count(pos.size) else None
    )
    return summary


# ------------------------------------------------------------------ concentration
def lorenz_points(x: ArrayLike) -> dict[str, list[float]]:
    """Lorenz curve on a fixed population grid up to the 99th percentile, plus (1, 1).

    Vertices come from :func:`lorenz_curve`, interpolated linearly (the curve is
    piecewise linear); the segment from p = 0.99 to 1 is not resolved.
    """
    pop, cum = conc.lorenz_curve(x)
    grid = np.asarray(LORENZ_GRID, dtype=np.float64)
    return {
        "population_share": [*grid.tolist(), 1.0],
        "cumulative_share": [*np.interp(grid, pop, cum).tolist(), 1.0],
    }


def concentration_summary(x: ArrayLike) -> dict[str, Any]:
    """Gini, top-fraction shares and the bottom-half share (unweighted)."""
    a = np.asarray(x, dtype=np.float64)
    if a.size < dz.MIN_CELL:
        return {"defined": None}
    defined = conc.concentration_is_defined(a)
    out: dict[str, Any] = {"defined": bool(defined)}
    if not defined:
        out["note"] = (
            "total expenditure is zero; shares undefined (convention not reported)"
        )
        return out
    n = a.size
    out["gini"] = conc.gini_coefficient(a)
    out["top_share"] = {
        f"top_{round(f * 100)}pct": conc.top_fraction_share(a, f) for f in TOP_FRACTIONS
    }
    k_half = conc.top_fraction_count(n, 0.5, "ceil")
    out["bottom_50pct_share"] = 1.0 - conc.top_k_share(a, k_half)
    pos = a[a > 0]
    out["gini_among_positive"] = (
        conc.gini_coefficient(pos) if pos.size >= dz.MIN_CELL else None
    )
    out["lorenz"] = lorenz_points(a)
    out["top_k_counts"] = {
        f"top_{round(f * 100)}pct": conc.top_fraction_count(n, f, "ceil")
        for f in TOP_FRACTIONS
    }
    return out


# ---------------------------------------------------------------------- high cost
def high_cost_block(
    x: ArrayLike, thresholds: Sequence[float] = hc.FIXED_THRESHOLDS_CONSTANT_2024
) -> dict[str, Any]:
    """Count, prevalence and expenditure share at fixed constant-dollar thresholds."""
    a = np.asarray(x, dtype=np.float64)
    total = float(a.sum())
    out: dict[str, Any] = {}
    for t in thresholds:
        flags = hc.high_cost_flags(a, float(t))
        k = int(flags.sum())
        share = float(a[flags].sum() / total) if total > 0 else None
        shown = dz.safe_count(k)
        out[f"ge_{int(t)}"] = {
            "n_high_cost": shown,
            "prevalence": _f(k / a.size) if shown is not None and a.size else None,
            "expenditure_share": _f(share) if shown is not None else None,
        }
    return out


def development_percentile_block(x: ArrayLike) -> dict[str, Any]:
    """The exploratory full-development 95th-percentile summary (not the frozen threshold)."""
    a = np.asarray(x, dtype=np.float64)
    n = a.size
    if n < dz.MIN_CELL:
        return {}
    threshold = hc.final_threshold(a)
    flags = hc.high_cost_flags(a, threshold)
    k = hc.h4_capacity(n)
    at_cutoff = int(np.count_nonzero(a == threshold))
    total = float(a.sum())
    return {
        "label": "exploratory full-development 95th percentile (lower empirical quantile); "
        "not the final frozen threshold",
        "threshold": threshold,
        "n_at_or_above_threshold": dz.safe_count(int(flags.sum())),
        "prevalence_at_or_above": float(flags.mean()),
        "expenditure_share_at_or_above": float(a[flags].sum() / total)
        if total > 0
        else None,
        "top_k_capacity": k,
        "top_k_fraction": k / n,
        "n_tied_at_threshold_value": dz.safe_count(at_cutoff),
        "note": "threshold-based and top-k definitions differ whenever values tie at the cutoff",
    }


# --------------------------------------------------------------------------- risk
def risk_block(
    x: ArrayLike, attachments: Sequence[float] = hc.FIXED_THRESHOLDS_CONSTANT_2024
) -> dict[str, Any]:
    """Individual empirical risk measures (not portfolio VaR, not a stop-loss premium)."""
    a = np.asarray(x, dtype=np.float64)
    n = a.size
    if n < dz.MIN_CELL:
        return {}
    total = fr.aggregate_expenditure(a)
    out: dict[str, Any] = {
        "aggregate": total,
        "mean": total / n,
        "variance": float(a.var(ddof=1)),
        "sd": float(a.std(ddof=1)),
        "var_individual": {},
        "es_individual": {},
        "excess_above_attachment": {},
        "note": "individual-level empirical measures of annual total expenditure; "
        "not portfolio VaR, not insurer or employer liability, not a stop-loss premium",
    }
    for level in RISK_LEVELS:
        key = f"{round(level * 100)}"
        if dz.quantile_allowed(level, n):
            out["var_individual"][key] = fr.value_at_risk(a, level)
            out["es_individual"][key] = fr.expected_shortfall(a, level)
        else:
            out["var_individual"][key] = out["es_individual"][key] = None
    for d in attachments:
        excess = fr.excess_of_loss(a, float(d))
        n_exceed = int(np.count_nonzero(a > d))
        shown = dz.safe_count(n_exceed)
        out["excess_above_attachment"][f"a_{int(d)}"] = {
            "n_exceeding": shown,
            "total_excess": float(excess.sum()) if shown is not None else None,
            "mean_excess_per_person": float(excess.mean())
            if shown is not None
            else None,
            "share_of_aggregate": (
                float(excess.sum() / total) if shown is not None and total > 0 else None
            ),
        }
    return out


def panel_arrays(
    values: Mapping[str, ArrayLike],
) -> dict[str, FloatArray]:
    """Per-panel arrays plus the observed-sample pooled concatenation."""
    arrays = {k: np.asarray(v, dtype=np.float64) for k, v in values.items()}
    pooled = np.concatenate(list(arrays.values())) if arrays else np.empty(0)
    return {**arrays, "pooled_observed_sample": pooled}


# --------------------------------------------------------------------- figure data
ECDF_GRID: Final = tuple(np.round(np.arange(0.01, 0.9901, 0.01), 2))


def linear_histogram_data(
    x: ArrayLike, upper_quantile: float = 0.95, bins: int = 30
) -> dict[str, Any]:
    """Share of persons per linear bin up to a common quantile; open final bin."""
    a = np.asarray(x, dtype=np.float64)
    pos = a[a > 0]
    if pos.size < dz.MIN_CELL * 10:
        return {}
    top = float(np.quantile(pos, upper_quantile))
    edges = np.linspace(0.0, top, bins + 1)[:-1]
    lower, counts = dz.safe_histogram(pos, edges)
    return {
        "zero_share": float(np.mean(a == 0)),
        "lower_edges": lower.tolist(),
        "share_of_positive": (counts / pos.size).tolist(),
        "open_upper_bin": True,
        "note": "positive values only; the last bin is open-ended; bins merged to hold >= 11 persons",
    }


def log_histogram_data(x: ArrayLike, bins_per_decade: int = 6) -> dict[str, Any]:
    """Share of positive persons per log10 bin; open final bin."""
    a = np.asarray(x, dtype=np.float64)
    pos = a[a > 0]
    if pos.size < dz.MIN_CELL * 10:
        return {}
    lo = math.floor(math.log10(max(float(np.quantile(pos, 0.01)), 1e-9)))
    hi = math.ceil(math.log10(float(np.quantile(pos, 0.999))))
    edges = 10.0 ** np.arange(lo, hi + 1e-9, 1.0 / bins_per_decade)
    lower, counts = dz.safe_histogram(pos, edges)
    return {
        "lower_edges": lower.tolist(),
        "share_of_positive": (counts / pos.size).tolist(),
        "zeros_excluded": True,
        "open_upper_bin": True,
    }


def ecdf_data(x: ArrayLike) -> dict[str, list[float]]:
    """ECDF as (quantile level, value) pairs on a fixed grid up to the 99th percentile."""
    a = np.asarray(x, dtype=np.float64)
    levels = [q for q in ECDF_GRID if dz.quantile_allowed(float(q), a.size)]
    return {
        "level": [float(q) for q in levels],
        "value": [float(np.quantile(a, q)) for q in levels],
    }


def ccdf_data(x: ArrayLike, points: int = 60) -> dict[str, Any]:
    """Share of persons with expenditure at or above x, truncated at 11 persons."""
    a = np.asarray(x, dtype=np.float64)
    pos = a[a > 0]
    if pos.size < dz.MIN_CELL * 10:
        return {}
    limit = dz.survival_grid_limit(a)
    start = max(float(np.quantile(pos, 0.05)), 1.0)
    if not limit > start:
        return {}
    grid = np.exp(np.linspace(math.log(start), math.log(limit), points))
    srt = np.sort(a)
    share = 1.0 - np.searchsorted(srt, grid, side="left") / a.size
    return {
        "x": grid.tolist(),
        "share_at_or_above": share.tolist(),
        "truncation": "grid stops where fewer than 11 persons remain",
    }

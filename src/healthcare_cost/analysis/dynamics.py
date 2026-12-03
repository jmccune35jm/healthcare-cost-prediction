"""Year-1 to year-2 transitions, persistence and the historical ranking baseline.

Descriptive and retrospective only: nothing here is a prediction model and nothing
supports a causal reading.  "Historical ranking" uses the first-year expenditure
itself as a fixed score; perfect hindsight (ranking by the second-year value) is an
upper bound, not a model.  Ties are broken by ascending original index, so the
ranking depends on record order whenever scores tie (disclosed, deterministic).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Final

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

from healthcare_cost.analysis import disclosure as dz
from healthcare_cost.evaluation import high_cost as hc
from healthcare_cost.inference.bootstrap import ranking_order
from healthcare_cost.statistics import concentration as conc

FloatArray = NDArray[np.float64]
RANK_FRACTIONS: Final = (0.01, 0.05, 0.10)


def _f(v: float | None) -> float | None:
    return None if v is None or not math.isfinite(v) else float(v)


# ------------------------------------------------------------------ correlations
def pearson(x: ArrayLike, y: ArrayLike) -> float | None:
    a, b = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if a.size < 3 or a.std() == 0 or b.std() == 0:
        return None
    return _f(float(np.corrcoef(a, b)[0, 1]))


def spearman(x: ArrayLike, y: ArrayLike) -> float | None:
    """Pearson correlation of average ranks (ties share the mean rank)."""
    a, b = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if a.size < 3:
        return None
    return pearson(stats.rankdata(a), stats.rankdata(b))


def correlation_block(y1: ArrayLike, y2: ArrayLike) -> dict[str, float | None]:
    a, b = np.asarray(y1, dtype=np.float64), np.asarray(y2, dtype=np.float64)
    return {
        "pearson": pearson(a, b),
        "spearman": spearman(a, b),
        "pearson_log1p": pearson(np.log1p(a), np.log1p(b)),
    }


# ------------------------------------------------------------------ transitions
Threshold = float | tuple[float, float]


def _pair(threshold: Threshold) -> tuple[float, float]:
    if isinstance(threshold, tuple):
        return float(threshold[0]), float(threshold[1])
    return float(threshold), float(threshold)


def transition_counts(
    y1: ArrayLike, y2: ArrayLike, threshold: Threshold
) -> NDArray[np.int64]:
    """``[[n00, n01], [n10, n11]]`` with rows = year-1 state, columns = year-2 state.

    ``threshold`` is one dollar amount for both years or a ``(year-1, year-2)`` pair
    (used for the within-year top-5% variant).
    """
    t1, t2 = _pair(threshold)
    f1 = hc.high_cost_flags(y1, t1)
    f2 = hc.high_cost_flags(y2, t2)
    return np.array(
        [
            [np.sum(~f1 & ~f2), np.sum(~f1 & f2)],
            [np.sum(f1 & ~f2), np.sum(f1 & f2)],
        ],
        dtype=np.int64,
    )


def transition_block(
    y1: ArrayLike,
    y2: ArrayLike,
    threshold: Threshold,
) -> dict[str, Any]:
    """Counts (with complementary suppression), rates and Y2 expenditure shares."""
    t1, t2 = _pair(threshold)
    a, b = np.asarray(y1, dtype=np.float64), np.asarray(y2, dtype=np.float64)
    counts = transition_counts(a, b, threshold)
    table = dz.suppress_table(counts, margins=True)
    n = int(counts.sum())
    out: dict[str, Any] = {
        "threshold_y1": t1,
        "threshold_y2": t2,
        "n": dz.safe_count(n),
        "counts": {
            "not_hc_y1_not_hc_y2": table[0, 0],
            "not_hc_y1_hc_y2": table[0, 1],
            "hc_y1_not_hc_y2": table[1, 0],
            "hc_y1_hc_y2": table[1, 1],
        },
        "totals_by_y1_state": {
            "not_hc_y1": (
                int(counts[0].sum()) if None not in table[0].tolist() else None
            ),
            "hc_y1": int(counts[1].sum()) if None not in table[1].tolist() else None,
        },
    }
    visible_all = all(v is not None for v in table.ravel())
    f1 = hc.high_cost_flags(a, t1)
    f2 = hc.high_cost_flags(b, t2)
    row1, row0 = int(counts[1].sum()), int(counts[0].sum())
    col1 = int(counts[:, 1].sum())
    rates: dict[str, float | None] = dict.fromkeys(
        (
            "persistence_p_hc_y2_given_hc_y1",
            "p_hc_y2_given_not_hc_y1",
            "emerging_prevalence",
            "share_of_hc_y2_not_hc_y1",
            "prevalence_y1",
            "prevalence_y2",
        )
    )
    if n and table[1, 1] is not None and row1 > 0 and dz.is_safe_count(row1):
        rates["persistence_p_hc_y2_given_hc_y1"] = int(counts[1, 1]) / row1
    if n and table[0, 1] is not None and row0 > 0:
        rates["p_hc_y2_given_not_hc_y1"] = int(counts[0, 1]) / row0
        rates["emerging_prevalence"] = int(counts[0, 1]) / n
    if (
        table[0, 1] is not None
        and col1 > 0
        and (visible_all or table[1, 1] is not None)
    ):
        rates["share_of_hc_y2_not_hc_y1"] = int(counts[0, 1]) / col1
    if visible_all:
        rates["prevalence_y1"] = float(f1.mean())
        rates["prevalence_y2"] = float(f2.mean())
    out["rates"] = rates
    total2 = float(b.sum())
    shares: dict[str, float | None] = {}
    groups = {
        "not_hc_y1_not_hc_y2": (~f1 & ~f2, (0, 0)),
        "not_hc_y1_hc_y2": (~f1 & f2, (0, 1)),
        "hc_y1_not_hc_y2": (f1 & ~f2, (1, 0)),
        "hc_y1_hc_y2": (f1 & f2, (1, 1)),
    }
    for name, (mask, idx) in groups.items():
        shares[name] = (
            float(b[mask].sum() / total2)
            if total2 > 0 and table[idx] is not None
            else None
        )
    out["y2_expenditure_share_by_group"] = shares
    return out


# --------------------------------------------------------------- baseline quantiles
def baseline_groups(y1: ArrayLike, y2: ArrayLike) -> list[dict[str, Any]]:
    """Y2 mean and median by year-1 group: zero, positive deciles, top 5% and top 1%.

    Positive deciles are formed by ranking the positive year-1 values (ties by
    index) into ten near-equal groups.  The top-5% and top-1% rows overlap the
    deciles and use the capacity rule ``k = ceil(f n)`` over *all* persons.
    """
    a, b = np.asarray(y1, dtype=np.float64), np.asarray(y2, dtype=np.float64)
    rows: list[tuple[str, NDArray[np.intp]]] = [("zero_y1", np.flatnonzero(a == 0))]
    pos_idx = np.flatnonzero(a > 0)
    order = pos_idx[np.lexsort((np.arange(pos_idx.size), a[pos_idx]))]
    for i, chunk in enumerate(np.array_split(order, 10), start=1):
        rows.append((f"positive_y1_decile_{i}", chunk))
    rank = ranking_order(a)
    for f in (0.05, 0.01):
        k = conc.top_fraction_count(a.size, f, "ceil")
        rows.append((f"top_{round(f * 100)}pct_y1_overall", rank[:k]))
    out: list[dict[str, Any]] = []
    for name, idx in rows:
        n = int(idx.size)
        shown = dz.safe_count(n)
        entry: dict[str, Any] = {"group": name, "n": shown}
        if shown:
            m1, m2 = float(a[idx].mean()), float(b[idx].mean())
            entry.update(
                {
                    "mean_y1": m1,
                    "mean_y2": m2,
                    "median_y2": (
                        float(np.median(b[idx]))
                        if dz.quantile_allowed(0.5, n)
                        else None
                    ),
                    "y2_over_y1_mean": m2 / m1 if m1 > 0 else None,
                    "share_y2_zero": float(np.mean(b[idx] == 0)),
                }
            )
        out.append(entry)
    return out


# ------------------------------------------------------------------ ranking baseline
def historical_ranking(
    y1: ArrayLike,
    y2: ArrayLike,
    fractions: Sequence[float] = RANK_FRACTIONS,
) -> dict[str, Any]:
    """Capture of year-2 expenditure by the top-k of the year-1 score.

    Compared with the uniform-random expectation ``k / n`` and with perfect
    hindsight (an upper bound, not a model).
    """
    a, b = np.asarray(y1, dtype=np.float64), np.asarray(y2, dtype=np.float64)
    n = a.size
    total = float(b.sum())
    order_hist = ranking_order(a)
    order_true = ranking_order(b)
    out: dict[str, Any] = {"n": dz.safe_count(n), "total_y2_positive": total > 0}
    for f in fractions:
        k = conc.top_fraction_count(n, f, "ceil")
        cutoff = a[order_hist[k - 1]]
        tied = int(np.count_nonzero(a == cutoff))
        hist = float(b[order_hist[:k]].sum() / total) if total > 0 else None
        hind = float(b[order_true[:k]].sum() / total) if total > 0 else None
        overlap = len(set(order_hist[:k].tolist()) & set(order_true[:k].tolist())) / k
        out[f"top_{round(f * 100)}pct"] = {
            "k": k,
            "capture_historical": hist,
            "capture_uniform_random_expectation": k / n,
            "capture_perfect_hindsight_upper_bound": hind,
            "lift_over_random": hist / (k / n) if hist is not None else None,
            "fraction_of_hindsight": (
                hist / hind if hist is not None and hind and hind > 0 else None
            ),
            "overlap_with_realized_top_k": overlap,
            "n_tied_at_cutoff_score": dz.safe_count(tied),
        }
    out["definition"] = (
        "capture = year-2 expenditure of the top-k persons ranked by year-1 expenditure "
        "(ties by ascending index) divided by total year-2 expenditure; perfect hindsight "
        "ranks by the year-2 value and is an upper bound, not a model"
    )
    return out

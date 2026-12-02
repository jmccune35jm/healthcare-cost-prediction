"""Pooling two development panels: composite weights and aggregation rules.

Equal panel weighting (decision D2)
-----------------------------------
Each development panel (HC-244 = Panel 26, HC-252 = Panel 27) is given the same
total influence.  The AHRQ documentation provides **no rule for pooling LONGWT
across panels** (it says only that VARSTR/VARPSU may be used directly for Panels
24 and later); the construction below is this project's own and must never be
described as an official AHRQ pooling rule.

Two different estimators, used for different quantities
-------------------------------------------------------
``A`` -- composite *totals* (``composite_total``).
    ``T = sum_p (1/P) sum_{i in p} LONGWT_i * x_i``.  Applying ``1/P`` (0.5 for
    two panels) makes the composite "average-panel" population: the total
    averages the panel totals.  Use for population **aggregates** (aggregate
    expenditure, aggregate prediction error, weighted counts).  A pooled total of
    two overlapping two-year windows is *not* a single calendar-year national
    estimate and must not be labeled one.

``B`` -- equal-weighted average of panel-specific means
(``equal_panel_weighted_mean``).
    ``m = (1/P) sum_p m_p`` with ``m_p = sum_i w_i x_i / sum_i w_i`` computed
    with weights normalized **within** each panel.  Use for population
    **means and mean losses** (MSE, bias, a rate, a capture share), so that a
    panel with a larger weighted population or sample does not dominate.

The composite *ratio* ``sum_p W_p m_p / sum_p W_p`` (population-size weights
``W_p``) equals ``B`` only if the panel totals are equal; it is exposed as
:func:`composite_ratio_mean` for descriptive comparison, not as the primary
estimator.

RMSE conventions
----------------
``RMSE_pooled = sqrt((1/P) sum_p MSE_p)`` (:func:`pooled_rmse`) is the primary
pooled RMSE: it is the square root of the equal-weighted mean loss, so pooled
losses stay additive.  The *average of panel RMSEs*
(:func:`mean_of_panel_rmse`) is different (Jensen's inequality makes it no
larger than the pooled RMSE) and is reported only as a descriptive alternative.

Proportional weighting by panel size (:func:`proportional_panel_mean`) is a
descriptive sensitivity only.

Variance structure
------------------
Strata/PSUs are identified by ``(VARSTR, VARPSU)`` **without** a panel
component: a cell occurring in both panels is one *shared cluster* whose
weighted total sums over both panels (:func:`pooled_design_labels`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def _vector(values: ArrayLike, name: str) -> FloatArray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a non-empty finite 1-D array")
    return arr


def _weights(values: ArrayLike, n: int, name: str) -> FloatArray:
    w = _vector(values, name)
    if w.size != n or np.any(w < 0) or not np.any(w > 0):
        raise ValueError(f"{name} must be nonnegative, positive-sum, length {n}")
    return w


def composite_weights(
    longwt_by_panel: Mapping[str, ArrayLike],
) -> dict[str, FloatArray]:
    """``LONGWT / P`` for every panel (``P`` = number of panels, 0.5 for two)."""
    if not longwt_by_panel:
        raise ValueError("at least one panel is required")
    p = len(longwt_by_panel)
    out: dict[str, FloatArray] = {}
    for panel, w in longwt_by_panel.items():
        arr = _vector(w, f"LONGWT[{panel}]")
        if np.any(arr < 0) or not np.any(arr > 0):
            raise ValueError(f"LONGWT[{panel}] must be nonnegative with positive sum")
        out[panel] = arr / p
    return out


def composite_total(
    values_by_panel: Mapping[str, ArrayLike],
    longwt_by_panel: Mapping[str, ArrayLike],
) -> float:
    """Estimator A: ``sum_p (1/P) sum_i LONGWT_i x_i`` (a composite total)."""
    if set(values_by_panel) != set(longwt_by_panel):
        raise ValueError("values and weights must cover the same panels")
    cw = composite_weights(longwt_by_panel)
    total = 0.0
    for panel, w in cw.items():
        x = _vector(values_by_panel[panel], f"values[{panel}]")
        if x.size != w.size:
            raise ValueError(f"length mismatch in panel {panel}")
        total += float(np.dot(w, x))
    return total


def normalized_weights(weights: ArrayLike) -> FloatArray:
    """Weights normalized to sum to one within one panel."""
    w = _vector(weights, "weights")
    if np.any(w < 0) or not np.any(w > 0):
        raise ValueError("weights must be nonnegative with positive sum")
    return w / w.sum()


def weighted_mean(values: ArrayLike, weights: ArrayLike) -> float:
    x = _vector(values, "values")
    return float(np.dot(normalized_weights(_weights(weights, x.size, "weights")), x))


def equal_panel_weighted_mean(
    values_by_panel: Mapping[str, ArrayLike],
    weights_by_panel: Mapping[str, ArrayLike],
) -> float:
    """Estimator B: ``(1/P) sum_p weighted_mean_p`` (within-panel normalization)."""
    if set(values_by_panel) != set(weights_by_panel) or not values_by_panel:
        raise ValueError("values and weights must cover the same non-empty panels")
    means = [
        weighted_mean(values_by_panel[p], weights_by_panel[p]) for p in values_by_panel
    ]
    return float(np.mean(means))


def composite_ratio_mean(
    values_by_panel: Mapping[str, ArrayLike],
    weights_by_panel: Mapping[str, ArrayLike],
) -> float:
    """Composite-total ratio ``sum_p W_p m_p / sum_p W_p`` (descriptive only)."""
    num = composite_total(values_by_panel, weights_by_panel)
    ones = {p: np.ones(np.asarray(v).size) for p, v in values_by_panel.items()}
    den = composite_total(ones, weights_by_panel)
    return num / den


def proportional_panel_mean(values_by_panel: Mapping[str, ArrayLike]) -> float:
    """Unweighted person-pooled mean (panels weighted by size): sensitivity only."""
    arrays = [_vector(v, f"values[{p}]") for p, v in values_by_panel.items()]
    return float(np.mean(np.concatenate(arrays)))


def equal_panel_mean(values_by_panel: Mapping[str, ArrayLike]) -> float:
    """Unweighted within-panel means averaged with equal panel weight."""
    return float(
        np.mean(
            [
                float(np.mean(_vector(v, f"values[{p}]")))
                for p, v in values_by_panel.items()
            ]
        )
    )


def pooled_rmse(mse_by_panel: Mapping[str, float]) -> float:
    """``sqrt((1/P) sum_p MSE_p)``: the primary pooled RMSE."""
    values = list(mse_by_panel.values())
    if not values or any(not math.isfinite(m) or m < 0 for m in values):
        raise ValueError("panel MSEs must be finite and nonnegative")
    return math.sqrt(sum(values) / len(values))


def mean_of_panel_rmse(mse_by_panel: Mapping[str, float]) -> float:
    """``(1/P) sum_p sqrt(MSE_p)``: a descriptive alternative, not the primary."""
    values = list(mse_by_panel.values())
    if not values or any(not math.isfinite(m) or m < 0 for m in values):
        raise ValueError("panel MSEs must be finite and nonnegative")
    return sum(math.sqrt(m) for m in values) / len(values)


def pooled_design_labels(
    varstr: Sequence[object], varpsu: Sequence[object]
) -> list[tuple[str, str]]:
    """Cluster labels ``(VARSTR, VARPSU)`` with no panel component (shared cells)."""
    if len(varstr) != len(varpsu):
        raise ValueError("varstr and varpsu must have equal length")
    return [(str(s), str(p)) for s, p in zip(varstr, varpsu, strict=True)]

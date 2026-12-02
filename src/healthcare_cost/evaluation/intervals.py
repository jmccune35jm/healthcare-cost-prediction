"""Predictive-interval and quantile-forecast metrics.

Edge cases
----------
* Intervals are **closed**: an observation equal to a bound is covered.
* ``lower <= upper`` must hold elementwise (degenerate zero-width intervals are
  allowed); otherwise ``ValueError`` is raised.
* All inputs must be finite, one-dimensional and of equal length; weights are
  optional, nonnegative, with a positive sum.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from healthcare_cost._validation import (
    FloatArray,
    as_real_scalar,
    as_vector,
    as_weights,
    check_same_length,
    weighted_mean,
)


def _prepare_interval(
    lower: ArrayLike,
    upper: ArrayLike,
    sample_weight: ArrayLike | None,
    y_true: ArrayLike | None = None,
) -> tuple[FloatArray | None, FloatArray, FloatArray, FloatArray]:
    lo = as_vector(lower, "lower")
    hi = as_vector(upper, "upper")
    y = None if y_true is None else as_vector(y_true, "y_true")
    vectors = {"lower": lo, "upper": hi}
    if y is not None:
        vectors["y_true"] = y
    n = check_same_length(**vectors)
    if np.any(lo > hi):
        raise ValueError("lower must not exceed upper for any observation")
    return y, lo, hi, as_weights(sample_weight, n)


def interval_coverage(
    y_true: ArrayLike,
    lower: ArrayLike,
    upper: ArrayLike,
    sample_weight: ArrayLike | None = None,
) -> float:
    """(Weighted) fraction of observations with ``lower <= y_true <= upper``."""
    y, lo, hi, w = _prepare_interval(lower, upper, sample_weight, y_true)
    assert y is not None
    covered = ((y >= lo) & (y <= hi)).astype(np.float64)
    return weighted_mean(covered, w)


def mean_interval_width(
    lower: ArrayLike,
    upper: ArrayLike,
    sample_weight: ArrayLike | None = None,
) -> float:
    """(Weighted) mean of ``upper - lower``."""
    _, lo, hi, w = _prepare_interval(lower, upper, sample_weight)
    return weighted_mean(hi - lo, w)


def pinball_loss(
    y_true: ArrayLike,
    y_pred_quantile: ArrayLike,
    quantile: float,
    sample_weight: ArrayLike | None = None,
) -> float:
    """(Weighted) mean quantile ("pinball") loss at level ``tau = quantile``.

    With ``d = y_true - y_pred_quantile``, the loss is
    ``tau * d`` if ``d >= 0`` (under-prediction) and ``(tau - 1) * d`` otherwise
    (over-prediction), i.e. ``max(tau * d, (tau - 1) * d)``. It is nonnegative
    and minimized in expectation by the true ``tau``-quantile. ``tau`` must
    satisfy ``0 < tau < 1``.
    """
    y = as_vector(y_true, "y_true")
    q = as_vector(y_pred_quantile, "y_pred_quantile")
    n = check_same_length(y_true=y, y_pred_quantile=q)
    tau = as_real_scalar(quantile, "quantile")
    if not 0.0 < tau < 1.0:
        raise ValueError("quantile must satisfy 0 < quantile < 1")
    w = as_weights(sample_weight, n)
    d = y - q
    return weighted_mean(np.maximum(tau * d, (tau - 1.0) * d), w)

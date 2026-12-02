"""Expenditure prediction metrics.

Sign convention (used throughout the project)
---------------------------------------------
The prediction error of observation ``i`` is ``e_i = y_pred_i - y_true_i``.

* ``e_i > 0``: **over**-prediction. ``e_i < 0``: **under**-prediction.
* ``prediction_bias`` and ``aggregate_error`` are *signed*: positive means the
  model over-predicts on balance.

Weights
-------
Every metric accepts optional nonnegative ``sample_weight``. Weighted means are
``sum(w_i * v_i) / sum(w_i)``; weighted totals are ``sum(w_i * v_i)``. Whether a
weighted or unweighted metric is the right estimand (e.g. MEPS person weights
versus sample-level fit) is a research-protocol decision, not a property of
these functions. Inputs must be finite; ``y_true`` and ``y_pred`` may be
negative except where stated (linear models can predict negative spending).
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from healthcare_cost._validation import (
    FloatArray,
    as_vector,
    as_weights,
    check_same_length,
    weighted_mean,
    weighted_sum,
)


def _prepare(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    sample_weight: ArrayLike | None,
    *,
    nonnegative_true: bool = False,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    t = as_vector(y_true, "y_true", nonnegative=nonnegative_true)
    p = as_vector(y_pred, "y_pred")
    n = check_same_length(y_true=t, y_pred=p)
    return t, p, as_weights(sample_weight, n)


def mean_absolute_error(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    sample_weight: ArrayLike | None = None,
) -> float:
    """Weighted mean of ``|y_pred - y_true|``."""
    t, p, w = _prepare(y_true, y_pred, sample_weight)
    return weighted_mean(np.abs(p - t), w)


def mean_squared_error(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    sample_weight: ArrayLike | None = None,
) -> float:
    """Weighted mean of ``(y_pred - y_true)**2``."""
    t, p, w = _prepare(y_true, y_pred, sample_weight)
    return weighted_mean((p - t) ** 2, w)


def root_mean_squared_error(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    sample_weight: ArrayLike | None = None,
) -> float:
    """Square root of :func:`mean_squared_error` (same units as expenditure)."""
    return math.sqrt(mean_squared_error(y_true, y_pred, sample_weight))


def prediction_bias(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    sample_weight: ArrayLike | None = None,
) -> float:
    """Signed mean error ``mean(y_pred - y_true)``; positive = over-prediction."""
    t, p, w = _prepare(y_true, y_pred, sample_weight)
    return weighted_mean(p - t, w)


def aggregate_error(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    sample_weight: ArrayLike | None = None,
) -> float:
    """Signed aggregate forecast error ``sum(w * y_pred) - sum(w * y_true)``.

    Positive means the aggregate forecast exceeds the observed aggregate. Unlike
    :func:`prediction_bias` this is a *total*, not a per-person mean, so it
    scales with sample size or weight total.
    """
    t, p, w = _prepare(y_true, y_pred, sample_weight)
    return weighted_sum(p, w) - weighted_sum(t, w)


def aggregate_ratio_status(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    sample_weight: ArrayLike | None = None,
) -> Literal["defined", "zero_over_zero", "undefined"]:
    """Classify the relative aggregate error without changing its value.

    * ``"defined"``: the observed aggregate is nonzero; the ratio is a genuine
      relative error (which may itself be a meaningful ``0.0``).
    * ``"zero_over_zero"``: observed and predicted aggregates are both exactly
      zero; :func:`relative_aggregate_error` returns the convention ``0.0``.
    * ``"undefined"``: observed aggregate is zero but the prediction is not;
      :func:`relative_aggregate_error` returns ``nan``.
    """
    t, p, w = _prepare(y_true, y_pred, sample_weight, nonnegative_true=True)
    if weighted_sum(t, w) != 0.0:
        return "defined"
    return "zero_over_zero" if weighted_sum(p, w) == 0.0 else "undefined"


def relative_aggregate_error(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    sample_weight: ArrayLike | None = None,
) -> float:
    """Aggregate error divided by the observed aggregate.

    ``(sum(w*y_pred) - sum(w*y_true)) / sum(w*y_true)``. ``y_true`` must be
    nonnegative so the denominator is a genuine total.

    Zero-denominator behaviour (observed aggregate exactly 0):

    * predicted aggregate also exactly 0  ->  ``0.0``;
    * predicted aggregate nonzero          ->  ``nan`` (relative error is
      undefined; no infinite or sentinel value is invented).

    Mathematically the relative error is undefined whenever the observed
    aggregate is zero, including 0/0. The ``0.0`` returned for 0/0 is a
    *convention* (a forecast of zero for a zero total has zero absolute error),
    not a measured relative error. Use :func:`aggregate_ratio_status` to tell a
    genuinely defined ratio apart from the 0/0 convention and from the
    undefined x/0 case when reporting.
    """
    t, p, w = _prepare(y_true, y_pred, sample_weight, nonnegative_true=True)
    actual = weighted_sum(t, w)
    predicted = weighted_sum(p, w)
    if actual == 0.0:
        return 0.0 if predicted == 0.0 else math.nan
    return (predicted - actual) / actual

"""Aggregate expenditure, Value at Risk, Expected Shortfall, excess of loss.

These are *mathematical utilities* that act on a supplied vector of amounts.
They are not empirical estimators of any population quantity and encode no
claim about who bears the expenditure: total healthcare expenditure is not
insurer-paid claims or an employer's financial liability.

Distribution and convention
---------------------------
A (possibly weighted) sample ``x_1..x_n`` with nonnegative weights ``w_i`` and
total weight ``W`` defines the discrete distribution with CDF

    F(t) = (1/W) * sum_i w_i * 1{x_i <= t}.

Larger values are worse ("loss" orientation). The quantile function is the
*lower* (left-continuous) generalized inverse

    Q(u) = inf{ t : F(t) >= u },    0 < u < 1.

* ``value_at_risk(x, alpha) = Q(alpha)``. With unit weights this is the order
  statistic ``x_(ceil(n * alpha))`` (Hyndman-Fan type 1).
* ``expected_shortfall(x, alpha) = (1 / (1 - alpha)) * integral_alpha^1 Q(u) du``
  (Acerbi-Tasche integrated-quantile definition). Because ``Q`` is a step
  function this equals the weight-fractional tail average: an observation
  straddling the alpha boundary contributes only the portion of its probability
  mass above alpha. This is coherent on discrete data and remains correct with
  ties and atoms, unlike the naive "mean of observations >= VaR".

Exactness
---------
Tail probabilities are compared with exact rational arithmetic. ``alpha`` is
read through its shortest decimal representation (``0.95`` means ``95/100``) and
sample weights through their exact binary values, so the boundary index
``ceil(n * alpha)`` never suffers floating-point drift, and results do not depend
on summation order. Only the final result is rounded to a ``float``.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from numpy.typing import ArrayLike

from healthcare_cost._validation import (
    FloatArray,
    as_exact_fraction,
    as_real_scalar,
    as_vector,
    as_weights,
    weighted_sum,
)


def aggregate_expenditure(
    expenditures: ArrayLike,
    sample_weight: ArrayLike | None = None,
) -> float:
    """Return ``sum_i w_i * x_i`` (unit weights if ``sample_weight`` is None).

    Values must be finite; nonnegativity is deliberately *not* enforced because
    the same operation aggregates signed quantities such as prediction errors
    and unconstrained model outputs. With survey weights this is the weighted
    population total, which depends on the weight definition; with unit weights
    it is a sample total.
    """
    x = as_vector(expenditures, "expenditures")
    w = as_weights(sample_weight, x.size)
    return weighted_sum(x, w)


def _sorted_distribution(
    losses: ArrayLike,
    alpha: object,
    sample_weight: ArrayLike | None,
) -> tuple[FloatArray, list[Fraction], Fraction]:
    """Validate inputs; return values ascending, exact weights, and alpha.

    The sort is stable, so ties keep input order. Tie order is immaterial to the
    results (equal values are interchangeable) but makes the procedure
    deterministic.
    """
    x = as_vector(losses, "losses")
    w = as_weights(sample_weight, x.size)
    a = as_exact_fraction(alpha, "alpha")
    if not 0 < a < 1:
        raise ValueError("alpha must satisfy 0 < alpha < 1")
    order = np.argsort(x, kind="stable")
    exact_weights = [Fraction(float(v)) for v in w[order]]
    return x[order], exact_weights, a


def value_at_risk(
    losses: ArrayLike,
    alpha: float,
    sample_weight: ArrayLike | None = None,
) -> float:
    """Empirical Value at Risk: the lower ``alpha``-quantile ``Q(alpha)``.

    Parameters
    ----------
    losses
        Finite amounts; larger is worse. Negative values are permitted.
    alpha
        Confidence level, ``0 < alpha < 1`` (e.g. ``0.95``).
    sample_weight
        Optional nonnegative weights with positive sum.

    Notes
    -----
    Returns the smallest observed value ``t`` with ``F(t) >= alpha``. With unit
    weights and ``n`` observations this is ``x_(ceil(n * alpha))``; e.g. for
    ``n = 10`` and ``alpha = 0.9`` it is the 9th smallest value, so the worst
    observation is excluded exactly when ``alpha * n`` is an integer. The result
    is always an observed value. Observations with zero weight are never
    returned.
    """
    xs, ws, a = _sorted_distribution(losses, alpha, sample_weight)
    threshold = a * sum(ws, Fraction(0))
    cumulative = Fraction(0)
    for value, weight in zip(xs.tolist(), ws, strict=True):
        cumulative += weight
        if cumulative >= threshold:
            return float(value)
    raise AssertionError("unreachable: total weight always reaches alpha * W")


def expected_shortfall(
    losses: ArrayLike,
    alpha: float,
    sample_weight: ArrayLike | None = None,
) -> float:
    """Empirical Expected Shortfall via the integrated quantile definition.

    ``ES_alpha = (1 / (1 - alpha)) * integral_alpha^1 Q(u) du``, computed exactly
    for the weighted empirical distribution as

        ES = sum_j x_(j) * m_j / ((1 - alpha) * W),
        m_j = max(0, C_j - max(C_{j-1}, alpha * W)),

    where ``C_j`` is the cumulative weight through the j-th smallest value and
    ``m_j`` is the part of observation j's weight lying above the alpha
    boundary. Hence ``ES_alpha >= VaR_alpha`` always, ``ES_alpha`` is
    non-decreasing in alpha, and ties and discrete atoms are handled without
    special cases.

    Example: ``n = 10`` unit weights, ``alpha = 0.85``. The tail has mass 1.5
    observations: half of ``x_(9)`` and all of ``x_(10)``, so
    ``ES = (0.5 * x_(9) + x_(10)) / 1.5``.
    """
    xs, ws, a = _sorted_distribution(losses, alpha, sample_weight)
    total_weight = sum(ws, Fraction(0))
    threshold = a * total_weight
    tail_mass = Fraction(0)
    weighted_tail_total = Fraction(0)
    previous = Fraction(0)
    for value, weight in zip(xs.tolist(), ws, strict=True):
        current = previous + weight
        portion = current - max(previous, threshold)
        if portion > 0:
            tail_mass += portion
            weighted_tail_total += Fraction(value) * portion
        previous = current
    # tail_mass == (1 - alpha) * W by construction.
    return float(weighted_tail_total / tail_mass)


def excess_of_loss(expenditures: ArrayLike, attachment: float) -> FloatArray:
    """Illustrative per-person excess-of-loss amount ``max(x - attachment, 0)``.

    Parameters
    ----------
    expenditures
        Finite, nonnegative amounts.
    attachment
        Finite, nonnegative attachment point (deductible/retention).

    Notes
    -----
    This is the pure layer function with no upper limit, coinsurance, per-claim
    versus annual-aggregate distinction, or benefit design. It is an
    illustration of tail exposure above a threshold, not an insurer's, plan
    sponsor's or employer's payment, and not a price.
    """
    x = as_vector(expenditures, "expenditures", nonnegative=True)
    d = as_real_scalar(attachment, "attachment")
    if d < 0:
        raise ValueError("attachment must be nonnegative")
    return np.maximum(x - d, 0.0)

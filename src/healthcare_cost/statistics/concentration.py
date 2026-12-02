"""Expenditure concentration: top-k share, Lorenz curve, Gini coefficient.

These are descriptive functions of a vector of nonnegative expenditures, using
*unweighted* sample units. Survey-weighted concentration measures are not
implemented in Phase 1; their definition is a Phase 2 protocol decision.

Zero-total convention (computational, not an observed share)
-------------------------------------------------------------
If every expenditure is zero the share of the total held by any subgroup is
mathematically undefined (0/0): there is no expenditure to concentrate. The
project adopts the *equal-shares* convention so that the functions stay total
and numerically well behaved: each unit is assigned ``1/n`` of the (empty)
total. Consequently ``top_k_share`` is ``k / n``, the Lorenz curve is the
diagonal (line of equality) and the Gini coefficient is ``0.0``. No NaN is
returned for this case.

These values are *conventions*, not measurements. Empirical reporting must not
present them as observed concentration: call :func:`concentration_is_defined`
first and report an undefined/not-applicable status when it is ``False``. A
Gini of ``0.0`` from a population that genuinely has equal positive
expenditures is a meaningful zero; a Gini of ``0.0`` from an all-zero
population is the convention. The two are distinguishable only through
:func:`concentration_is_defined`.

Ties
----
Shares, the Lorenz curve and the Gini coefficient depend only on the multiset of
values, so ties cannot change them. Where *identities* matter (``top_k_indices``)
ties are broken by original position: among equal values the smaller index
ranks first. The ordering is therefore fully deterministic.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from healthcare_cost._validation import (
    FloatArray,
    as_count,
    as_exact_fraction,
    as_vector,
)

RoundingRule = Literal["ceil", "floor", "nearest"]


def concentration_is_defined(expenditures: ArrayLike) -> bool:
    """Return ``True`` iff the total expenditure is strictly positive.

    When ``False``, ``top_k_share``, ``lorenz_curve`` and ``gini_coefficient``
    return documented conventions rather than observed shares (see module
    docstring). Additive helper; it does not change any other function.
    """
    x = as_vector(expenditures, "expenditures", nonnegative=True)
    return math.fsum(x.tolist()) > 0.0


def top_k_indices(values: ArrayLike, k: int) -> NDArray[np.intp]:
    """Indices of the ``k`` largest values, largest first.

    Ties are broken by ascending original index (stable ordering), so the result
    is deterministic. ``0 <= k <= n``; ``k = 0`` returns an empty array. Values
    may be any finite reals.
    """
    x = as_vector(values, "values")
    kk = as_count(k, "k")
    if not 0 <= kk <= x.size:
        raise ValueError(f"k must satisfy 0 <= k <= {x.size}; got {kk}")
    return np.argsort(-x, kind="stable")[:kk]


def top_k_share(expenditures: ArrayLike, k: int) -> float:
    """Share of total expenditure held by the ``k`` highest spenders.

    ``sum of the k largest values / sum of all values``, with ``0 <= k <= n``.
    If ties straddle the cut, the share is unaffected because tied values are
    equal. A zero total returns ``k / n`` (see module convention).
    """
    x = as_vector(expenditures, "expenditures", nonnegative=True)
    kk = as_count(k, "k")
    if not 0 <= kk <= x.size:
        raise ValueError(f"k must satisfy 0 <= k <= {x.size}; got {kk}")
    total = math.fsum(x.tolist())
    if total == 0.0:
        return kk / x.size
    top = np.sort(x)[::-1][:kk]
    return math.fsum(top.tolist()) / total


def top_fraction_count(
    n: int,
    fraction: float,
    rounding: RoundingRule = "ceil",
) -> int:
    """Number of units in the top ``fraction`` of ``n`` units.

    ``k = round(fraction * n)`` under an explicit rule, evaluated in exact
    rational arithmetic (``fraction`` is read via its shortest decimal form, so
    ``0.07`` with ``n = 100`` is exactly 7, not 8):

    * ``"ceil"`` (default): smallest integer ``>= fraction * n``. Any positive
      fraction selects at least one unit.
    * ``"floor"``: largest integer ``<= fraction * n``.
    * ``"nearest"``: round half **up** (``floor(fraction * n + 1/2)``).

    ``0 <= fraction <= 1`` and ``n >= 1``.
    """
    nn = as_count(n, "n")
    if nn < 1:
        raise ValueError("n must be at least 1")
    f = as_exact_fraction(fraction, "fraction")
    if not 0 <= f <= 1:
        raise ValueError("fraction must satisfy 0 <= fraction <= 1")
    exact = f * nn
    if rounding == "ceil":
        return math.ceil(exact)
    if rounding == "floor":
        return math.floor(exact)
    if rounding == "nearest":
        return math.floor(exact + Fraction(1, 2))
    raise ValueError("rounding must be 'ceil', 'floor' or 'nearest'")


def top_fraction_share(
    expenditures: ArrayLike,
    fraction: float,
    rounding: RoundingRule = "ceil",
) -> float:
    """Share of total expenditure held by the top ``fraction`` of units.

    Equivalent to ``top_k_share(x, top_fraction_count(n, fraction, rounding))``.
    """
    x = as_vector(expenditures, "expenditures", nonnegative=True)
    k = top_fraction_count(x.size, fraction, rounding)
    return top_k_share(x, k)


def lorenz_curve(expenditures: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Empirical Lorenz curve vertices ``(population_share, cumulative_share)``.

    Units are sorted by expenditure ascending. Both arrays have ``n + 1``
    entries beginning at ``(0, 0)`` and ending at ``(1, 1)``; the curve is the
    piecewise-linear interpolation between vertices:

        p_i = i / n,    L_i = (x_(1) + ... + x_(i)) / (x_(1) + ... + x_(n)).

    A zero total returns the line of equality ``L_i = p_i``.
    """
    x = np.sort(as_vector(expenditures, "expenditures", nonnegative=True))
    n = x.size
    population = np.arange(n + 1, dtype=np.float64) / n
    cumulative = np.concatenate(([0.0], np.cumsum(x)))
    if cumulative[-1] == 0.0:
        return population, population.copy()
    return population, cumulative / cumulative[-1]


def gini_coefficient(expenditures: ArrayLike) -> float:
    """Sample Gini coefficient of nonnegative expenditures.

    ``G = sum_i sum_j |x_i - x_j| / (2 * n**2 * mean(x))``, which equals twice the
    area between the line of equality and the empirical Lorenz curve. It is
    computed from ascending order statistics ``x_(1) <= ... <= x_(n)`` as

        G = sum_i (2 * i - n - 1) * x_(i) / (n * sum_i x_i),

    an algebraically identical form that avoids the O(n^2) double sum. The
    numerator and denominator are evaluated in exact rational arithmetic and
    rounded once, so identical values give exactly ``0.0`` and the result always
    lies in ``[0, (n - 1) / n]`` with no clipping. (Cost is O(n log n) plus
    exact-fraction arithmetic; fast enough for survey-sized vectors but not
    tuned for very many resamples.)

    This is the plain (biased) sample version: its maximum is ``(n - 1) / n``
    (all expenditure held by one unit), not 1; no ``n / (n - 1)`` correction is
    applied. A single unit, or an all-zero vector, returns ``0.0``.
    """
    x = np.sort(as_vector(expenditures, "expenditures", nonnegative=True))
    n = x.size
    exact = [Fraction(v) for v in x.tolist()]
    total = sum(exact, Fraction(0))
    if total == 0:
        return 0.0
    numerator = sum(
        ((2 * i - n - 1) * v for i, v in enumerate(exact, start=1)), Fraction(0)
    )
    return float(numerator / (n * total))

"""High-cost outcome definitions (decision D9): thresholds and capacities.

Definitions
-----------
*Fixed thresholds*: $25,000, $50,000 and $100,000 in **constant 2024 dollars**
(the registry's ``ATTACHMENTS_CONSTANT_2024``).  A person is high-cost iff
``expenditure >= threshold`` (closed at the threshold).

*Development-defined percentile threshold*: the 95th percentile with the Phase 1
**lower empirical quantile** convention,
``Q(0.95) = x_(ceil(0.95 n))`` (Hyndman-Fan type 1), on unweighted persons,
in constant 2024 dollars, ``high-cost iff expenditure >= Q``.

* In cross-validation the threshold is estimated from the **training fold only**
  (:func:`fold_local_thresholds`); a validation-fold value never influences the
  threshold applied to that fold.
* For the final holdout the threshold is estimated once from the full
  development population and frozen *before* any holdout access
  (:func:`final_threshold`).
* **This module never computes the empirical percentile on real data.**  It is
  exercised only on synthetic input.

These outcome definitions are distinct from the H4 capacity rule: H4 ranks
persons and takes the top ``k = ceil(0.05 n)`` (:func:`h4_capacity`); descriptive
capacities are the top 1% and top 10% (:func:`descriptive_capacities`).  Ties are
resolved by ascending original index.  Threshold-based classification analyses
are secondary or exploratory.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final

import numpy as np
from numpy.typing import ArrayLike

from healthcare_cost._validation import as_vector
from healthcare_cost.financial_risk.measures import value_at_risk
from healthcare_cost.statistics.concentration import top_fraction_count

FIXED_THRESHOLDS_CONSTANT_2024: Final[tuple[int, ...]] = (25_000, 50_000, 100_000)
PERCENTILE_LEVEL: Final = 0.95
H4_CAPACITY_FRACTION: Final = 0.05
DESCRIPTIVE_CAPACITY_FRACTIONS: Final[tuple[float, ...]] = (0.01, 0.10)


def high_cost_flags(expenditure: ArrayLike, threshold: float) -> np.ndarray:
    """``expenditure >= threshold`` (inclusive)."""
    x = as_vector(expenditure, "expenditure", nonnegative=True)
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and nonnegative")
    return x >= threshold


def training_fold_threshold(
    training_expenditure: ArrayLike, level: float = PERCENTILE_LEVEL
) -> float:
    """Lower empirical ``level`` quantile of the *training* values."""
    x = as_vector(training_expenditure, "training_expenditure", nonnegative=True)
    return value_at_risk(x, level)


def fold_local_thresholds(
    expenditure: ArrayLike,
    fold_ids: Sequence[int],
    level: float = PERCENTILE_LEVEL,
) -> dict[int, float]:
    """For every fold ``f``, the threshold computed from folds ``!= f`` only."""
    x = as_vector(expenditure, "expenditure", nonnegative=True)
    folds = np.asarray(list(fold_ids))
    if folds.shape != x.shape:
        raise ValueError("fold_ids must match expenditure")
    unique = sorted({int(f) for f in folds})
    if len(unique) < 2:
        raise ValueError("at least two folds are required")
    return {f: training_fold_threshold(x[folds != f], level) for f in unique}


def final_threshold(
    development_expenditure: ArrayLike, level: float = PERCENTILE_LEVEL
) -> float:
    """Threshold from the full development population (frozen pre-holdout)."""
    return training_fold_threshold(development_expenditure, level)


def h4_capacity(n: int) -> int:
    """H4 primary capacity ``k = ceil(0.05 n)`` (exact arithmetic)."""
    return top_fraction_count(n, H4_CAPACITY_FRACTION, "ceil")


def descriptive_capacities(n: int) -> Mapping[str, int]:
    """Top-1% and top-10% capacities, ``ceil`` rule, descriptive only."""
    return {
        f"top_{round(f * 100)}pct": top_fraction_count(n, f, "ceil")
        for f in DESCRIPTIVE_CAPACITY_FRACTIONS
    }

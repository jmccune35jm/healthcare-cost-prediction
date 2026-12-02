"""Holm step-down multiplicity adjustment (family-wise error control)."""

from __future__ import annotations

import math
from collections.abc import Mapping


def holm_adjust(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values.

    Sort ascending (ties broken by name, so the result is deterministic);
    ``adj_(j) = max_{i <= j} min(1, (m - i + 1) * p_(i))``.  Controls the
    family-wise error rate at any ``alpha`` when rejecting ``adj <= alpha``,
    under arbitrary dependence between the tests.
    """
    if not p_values:
        raise ValueError("p_values must not be empty")
    for name, p in p_values.items():
        if not isinstance(p, int | float) or math.isnan(p) or not 0.0 <= p <= 1.0:
            raise ValueError(f"p-value for {name!r} must lie in [0, 1]")
    ordered = sorted(p_values.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(ordered)
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, (name, p) in enumerate(ordered):
        running = max(running, min(1.0, (m - rank) * float(p)))
        adjusted[name] = running
    return {name: adjusted[name] for name in p_values}


def holm_reject(p_values: Mapping[str, float], alpha: float = 0.05) -> dict[str, bool]:
    """Holm decisions: reject iff the Holm-adjusted p-value is ``<= alpha``."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must satisfy 0 < alpha < 1")
    adjusted = holm_adjust(p_values)
    return {name: adjusted[name] <= alpha for name in p_values}

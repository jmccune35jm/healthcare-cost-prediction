"""Mean-anchored two-part distributions (Phase 6, Construction B).

For a two-part distribution with positive-expenditure probability ``p`` and positive
severity ``Z`` the anchored variable is ``Y = B a Z`` with ``B ~ Bernoulli(p)`` and

    a = target / (p E[Z]),        E[Y] = p a E[Z] = target.

Support stays nonnegative.  The positive-expenditure probability ``p`` is preserved
whenever the (nonnegative) target is positive.  A nonpositive target is not attainable
by a nonnegative variable with positive mass: the target is set to ``max(target, 0)``;
a target of exactly zero then forces a point mass at zero (``P(Y=0) = 1``), so ``p`` is
NOT preserved for those persons, and a negative raw target changes the mean (the
returned report records both counts).  No arbitrary positive floor is imposed.

Scaling keeps the family: a log-normal severity becomes ``log Z' ~ N(m + log a,
sigma^2)``; a Gamma severity keeps its shape and its scale is multiplied by ``a``.
"""

from __future__ import annotations

from typing import Any, Final

import numpy as np

from healthcare_cost.financial_risk import spec
from healthcare_cost.financial_risk.marginals import TwoPartMarginals
from healthcare_cost.uncertainty import dists

DENOMINATOR_FLOOR: Final = spec.ANCHOR_RULES["denominator_floor"]
UNRELIABLE_SHARE: Final = 0.005


def anchor(
    base: TwoPartMarginals, target: np.ndarray
) -> tuple[TwoPartMarginals, dict[str, Any]]:
    """Mean-anchor ``base`` to ``target``; returns the anchored marginals and a report."""
    target = np.asarray(target, dtype=np.float64)
    if target.shape != (base.n,):
        raise ValueError("one target per person is required")
    p = 1.0 - base.dist.p0
    ez = base.dist.positive.mean()
    target_eff = np.where(np.isfinite(target), np.maximum(target, 0.0), np.nan)
    denom = p * ez
    finite = np.isfinite(denom) & np.isfinite(target_eff)
    zero_target = finite & (target_eff == 0.0)
    attainable = finite & (target_eff > 0.0) & (denom > DENOMINATOR_FLOOR)
    failed = ~(zero_target | attainable)  # keeps the native distribution
    a = np.ones(base.n)
    a[attainable] = target_eff[attainable] / denom[attainable]
    if not np.all(np.isfinite(a)) or np.any(a <= 0.0):
        raise ValueError("non-finite or non-positive scale factor")
    p0_new = np.where(zero_target, 1.0, base.dist.p0)
    pos = base.dist.positive
    new_pos: dists.PositivePart
    if base.kind == "lognormal":
        assert isinstance(pos, dists.LogNormalPart)
        new_pos = dists.LogNormalPart(pos.m + np.log(a), pos.sigma)
    else:
        assert isinstance(pos, dists.GammaMixture)
        new_pos = dists.GammaMixture(pos.shapes, pos.scale * a, np.ones((base.n, 1)))
    anchored = TwoPartMarginals(dists.MixedDistribution(p0_new, new_pos), base.kind)
    mean_new = anchored.mean()
    ok = attainable | zero_target
    expected = np.where(zero_target, 0.0, target_eff)
    err = float(
        np.max(np.abs(mean_new[ok] - expected[ok]) / np.maximum(expected[ok], 1.0))
        if ok.any()
        else 0.0
    )
    share_failed = float(failed.mean())
    a_att = a[attainable]
    qs = (1, 5, 50, 95, 99)
    report: dict[str, Any] = {
        "n_persons": int(base.n),
        "share_target_zero_or_negative_raw": float(
            np.mean(np.isfinite(target) & (target <= 0.0))
        ),
        "share_negative_raw_target_mean_changed": float(
            np.mean(np.isfinite(target) & (target < 0.0))
        ),
        "share_zero_effective_target_point_mass_at_zero": float(zero_target.mean()),
        "share_native_fallback": share_failed,
        "anchoring_reliable": share_failed <= UNRELIABLE_SHARE,
        "scale_factor_quantiles": {str(q): float(np.percentile(a_att, q)) for q in qs}
        if a_att.size
        else {},
        "share_scale_factor_above_10": float(np.mean(a_att > 10.0))
        if a_att.size
        else 0.0,
        "share_scale_factor_below_0.1": float(np.mean(a_att < 0.1))
        if a_att.size
        else 0.0,
        "max_relative_mean_error": err,
        "total_native_mean": float(base.mean().sum()),
        "total_target_effective": float(np.nansum(np.where(ok, expected, 0.0))),
        "total_anchored_mean": float(mean_new.sum()),
        "total_raw_target": float(np.nansum(target)),
    }
    return anchored, report

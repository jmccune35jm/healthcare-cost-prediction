"""Household dependence: randomized PIT residuals and latent intraclass correlation.

For a mixed predictive distribution (atom at zero) the randomized probability integral
transform ``V = F(y-) + W (F(y) - F(y-))`` with ``W ~ Uniform(0, 1)`` independent of
everything is exactly uniform when the predictive law is correct.  At ``y = 0`` the
interval is ``(0, P0)``, so the randomization inside the atom discards pair
information: the latent correlation estimated from residuals is attenuated for persons
with zero expenditure.  The attenuation at the observed zero share is measured in the
synthetic validation and disclosed; no correction is applied.

The latent correlation of the household factor copula is estimated by the one-way
analysis-of-variance intraclass correlation of ``z = Phi^-1(V)`` with households as
clusters (unbalanced design).  It is a latent-scale quantity and is not the Pearson
correlation of expenditures, nor a statement about employer-plan correlation.
"""

from __future__ import annotations

import math
from typing import Any, Final

import numpy as np
from scipy import special

CLIP: Final = 1e-12


def randomized_pit(
    cdf_at_y: np.ndarray,
    cdf_below_y: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """``V = F(y-) + W (F(y) - F(y-))`` clipped to ``[CLIP, 1 - CLIP]``."""
    lo = np.asarray(cdf_below_y, dtype=np.float64)
    hi = np.asarray(cdf_at_y, dtype=np.float64)
    if lo.shape != hi.shape or np.any(hi < lo - 1e-12):
        raise ValueError("F(y) must be at least F(y-)")
    w = rng.random(hi.shape)
    return np.clip(lo + w * (hi - lo), CLIP, 1.0 - CLIP)  # type: ignore[no-any-return]


def mixed_cdf_pair(dist: Any, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(F(y), F(y-))`` of a :class:`MixedDistribution` at observed outcomes."""
    y = np.asarray(y, dtype=np.float64)
    f_at = dist.cdf(y)
    f_below = np.where(y > 0, f_at, 0.0)  # continuous positive part: no atom above 0
    return f_at, f_below


def latent_scores(v: np.ndarray) -> np.ndarray:
    return special.ndtri(v)  # type: ignore[no-any-return]


def intraclass_correlation(z: np.ndarray, cluster: np.ndarray) -> float | None:
    """One-way ANOVA ICC for an unbalanced design (``None`` if not estimable)."""
    z = np.asarray(z, dtype=np.float64)
    _, inv = np.unique(cluster, return_inverse=True)
    n_k = np.bincount(inv)
    k = n_k.size
    n = z.size
    if k < 2 or n <= k:
        return None
    sums = np.bincount(inv, weights=z)
    means = sums / n_k
    grand = z.mean()
    ssb = float(np.sum(n_k * (means - grand) ** 2))
    ssw = float(np.sum((z - means[inv]) ** 2))
    msb = ssb / (k - 1)
    msw = ssw / (n - k)
    n0 = (n - float(np.sum(n_k**2)) / n) / (k - 1)
    denom = msb + (n0 - 1.0) * msw
    if denom <= 0 or n0 <= 1.0:
        return None
    return (msb - msw) / denom  # type: ignore[no-any-return]


def estimate_latent_correlation(
    cdf_at_y: np.ndarray,
    cdf_below_y: np.ndarray,
    cluster: np.ndarray,
    *,
    seed_words: tuple[int, ...],
    replicates: int,
    bootstrap_draws: int,
) -> dict[str, Any]:
    """Replicate-averaged ICC with a household-cluster bootstrap interval."""
    ss = np.random.SeedSequence(list(seed_words))
    children = ss.spawn(replicates + 1)
    zs = [
        latent_scores(randomized_pit(cdf_at_y, cdf_below_y, np.random.default_rng(c)))
        for c in children[:replicates]
    ]
    _, inv = np.unique(cluster, return_inverse=True)
    n_k = np.bincount(inv)
    point_each = [intraclass_correlation(z, inv) for z in zs]
    ok = [p for p in point_each if p is not None]
    estimate = float(np.mean(ok)) if ok else None
    # cluster bootstrap: resample households; each resampled household keeps its members
    order = np.argsort(inv, kind="stable")
    starts = np.concatenate([[0], np.cumsum(n_k)[:-1]])
    rng = np.random.default_rng(children[-1])
    k = n_k.size
    boots: list[float] = []
    for _ in range(bootstrap_draws):
        pick = rng.integers(0, k, k)
        lens = n_k[pick]
        total = int(lens.sum())
        offs = np.repeat(np.cumsum(lens) - lens, lens)
        idx = order[np.repeat(starts[pick], lens) + (np.arange(total) - offs)]
        cl = np.repeat(np.arange(k), lens)
        vals = [intraclass_correlation(z[idx], cl) for z in zs]
        vals_ok = [v for v in vals if v is not None]
        if vals_ok:
            boots.append(float(np.mean(vals_ok)))
    lo, hi = (
        (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))
        if len(boots) > 20
        else (None, None)
    )
    multi = int(np.sum(n_k >= 2))
    return {
        "estimate": estimate,
        "replicate_estimates_min": float(min(ok)) if ok else None,
        "replicate_estimates_max": float(max(ok)) if ok else None,
        "bootstrap_interval_95": [lo, hi],
        "bootstrap_draws": bootstrap_draws,
        "randomization_replicates": replicates,
        "n_persons": int(zs[0].size) if zs else 0,
        "n_households": int(k),
        "n_multi_member_households": multi,
        "interval_width": (hi - lo) if lo is not None and hi is not None else None,
    }


def supported(est: dict[str, Any], min_multi: int, max_width: float) -> bool:
    w = est.get("interval_width")
    return bool(
        est.get("estimate") is not None
        and est["n_multi_member_households"] >= min_multi
        and w is not None
        and w <= max_width
    )


def equicorrelation_eigenvalues(sizes: np.ndarray, rho: float) -> tuple[float, float]:
    """Extreme eigenvalues over household blocks ``(1-rho) I + rho J`` of sizes ``sizes``."""
    sizes = np.asarray(sizes)
    big = 1.0 + (sizes.max() - 1.0) * rho
    small = 1.0 - rho if sizes.max() > 1 else 1.0
    return float(min(big, small)), float(max(big, small))


def is_positive_definite(sizes: np.ndarray, rho: float) -> bool:
    lo, _ = equicorrelation_eigenvalues(sizes, rho)
    return lo > 0 and math.isfinite(lo)

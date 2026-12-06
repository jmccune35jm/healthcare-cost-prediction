"""Individual marginal distributions with an aggregate-simulation interface (Phase 6).

Every marginal is a distribution of nonnegative expenditure with one law per person.
The interface used by the aggregate simulator is

* ``mean()``, ``variance()``                  analytic individual moments
* ``expected_excess(t)``                       analytic ``E[(Y - t)+]`` per person
* ``p_zero()``                                 ``P(Y = 0)`` per person
* ``sample_direct(rng, reps)``                 independent draws, shape ``(n, reps)``
* ``ppf_matrix(U)``                            lower-quantile transform of uniforms ``U``
                                               (``Q(u) = inf{y: F(y) >= u}``), the building
                                               block of copula sampling

Parametric marginals wrap the frozen Phase 5 :class:`MixedDistribution` (two-part Gamma
and log-normal); empirical marginals (baselines B0 and B1) are the empirical
distributions of full-development outcomes (no fitted parameters).  Nothing here is
fitted and no person-level quantity leaves memory.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

import numpy as np
from scipy import special

from healthcare_cost.uncertainty import dists

TINY: Final = 1e-300
ONE_MINUS: Final = 1.0 - 1e-16


class MarginalError(ValueError):
    """Invalid marginal parameters or an unsupported operation."""


class TwoPartMarginals:
    """``P(Y=0)=p0``; ``Y|Y>0`` log-normal (``kind='lognormal'``) or Gamma (``'gamma'``)."""

    def __init__(self, dist: dists.MixedDistribution, kind: str) -> None:
        if kind not in ("lognormal", "gamma"):
            raise MarginalError(f"unknown positive-part kind {kind!r}")
        self.dist, self.kind = dist, kind
        self.n = dist.n
        pos = dist.positive
        if kind == "lognormal":
            if not isinstance(pos, dists.LogNormalPart):
                raise MarginalError("lognormal kind needs a LogNormalPart")
        else:
            if not (isinstance(pos, dists.GammaMixture) and pos.shapes.size == 1):
                raise MarginalError("gamma kind needs a single-component GammaMixture")

    # ------------------------------------------------------------- analytic moments
    @property
    def p0(self) -> np.ndarray:
        return self.dist.p0

    def p_zero(self) -> np.ndarray:
        return self.dist.p0

    def mean(self) -> np.ndarray:
        return self.dist.mean()

    def variance(self) -> np.ndarray:
        return self.dist.variance()

    def expected_excess(self, t: float) -> np.ndarray:
        return self.dist.expected_excess(t)

    def exceed_prob(self, t: float) -> np.ndarray:
        return self.dist.exceed_prob(t)

    def subset(self, idx: np.ndarray) -> TwoPartMarginals:
        """Marginals of a subset of persons (rows ``idx``), same law."""
        pos = self.dist.positive
        if self.kind == "lognormal":
            assert isinstance(pos, dists.LogNormalPart)
            new_pos: dists.PositivePart = dists.LogNormalPart(
                pos.m[idx], pos.sigma[idx]
            )
        else:
            assert isinstance(pos, dists.GammaMixture)
            new_pos = dists.GammaMixture(
                pos.shapes, pos.scale[idx], np.ones((idx.size, 1))
            )
        return TwoPartMarginals(
            dists.MixedDistribution(self.dist.p0[idx], new_pos), self.kind
        )

    # ------------------------------------------------------------------- sampling
    def sample_direct(self, rng: np.random.Generator, reps: int) -> np.ndarray:
        positive = rng.random((self.n, reps)) >= self.dist.p0[:, None]
        pos = self.dist.positive
        if self.kind == "lognormal":
            assert isinstance(pos, dists.LogNormalPart)
            z = rng.lognormal(pos.m[:, None], pos.sigma[:, None], (self.n, reps))
        else:
            assert isinstance(pos, dists.GammaMixture)
            z = rng.gamma(pos.shapes[0], pos.scale[:, None], (self.n, reps))
        return np.where(positive, z, 0.0)  # type: ignore[no-any-return]

    def _positive_ppf(self, v: np.ndarray) -> np.ndarray:
        pos = self.dist.positive
        if self.kind == "lognormal":
            assert isinstance(pos, dists.LogNormalPart)
            return np.exp(pos.m[:, None] + pos.sigma[:, None] * special.ndtri(v))  # type: ignore[no-any-return]
        assert isinstance(pos, dists.GammaMixture)
        return pos.scale[:, None] * special.gammaincinv(pos.shapes[0], v)  # type: ignore[no-any-return]

    def ppf_matrix(self, u: np.ndarray) -> np.ndarray:
        """Lower-quantile transform: ``0`` where ``u <= p0``, else the severity quantile."""
        if u.shape[0] != self.n:
            raise MarginalError("uniform matrix must have one row per person")
        p0 = self.dist.p0[:, None]
        denom = np.where(p0 < 1.0, 1.0 - p0, 1.0)
        v = np.clip((u - p0) / denom, TINY, ONE_MINUS)
        return np.where(u > p0, self._positive_ppf(v), 0.0)  # type: ignore[no-any-return]


class EmpiricalMarginals:
    """Group-wise empirical distributions (baseline B1) or one pooled one (baseline B0).

    ``pools[g]`` is the sorted outcome sample of group ``g``; person ``i`` follows the
    empirical distribution of its group ``groups[i]``.  Quantiles use the lower
    convention ``Q(u) = x_(ceil(u n))``; draws are uniform resampling from the pool.
    """

    def __init__(self, groups: np.ndarray, pools: Mapping[int, np.ndarray]) -> None:
        self.groups = np.asarray(groups, dtype=np.int64)
        self.n = int(self.groups.size)
        self.pools = {
            int(g): np.sort(np.asarray(p, dtype=np.float64)) for g, p in pools.items()
        }
        missing = set(np.unique(self.groups).tolist()) - set(self.pools)
        if missing:
            raise MarginalError(f"no pool for groups {sorted(missing)}")
        for g, p in self.pools.items():
            if p.size == 0:
                raise MarginalError(f"empty pool for group {g}")
        self._cum = {
            g: np.concatenate([[0.0], np.cumsum(p)]) for g, p in self.pools.items()
        }
        self._members = {
            g: np.flatnonzero(self.groups == g) for g in np.unique(self.groups)
        }

    def _by_group(self, fn: Any) -> np.ndarray:
        out = np.empty(self.n)
        for g, members in self._members.items():
            out[members] = fn(self.pools[int(g)], self._cum[int(g)])
        return out

    def mean(self) -> np.ndarray:
        return self._by_group(lambda p, c: c[-1] / p.size)

    def variance(self) -> np.ndarray:
        return self._by_group(lambda p, c: float(np.mean(p**2) - (c[-1] / p.size) ** 2))

    def p_zero(self) -> np.ndarray:
        return self._by_group(lambda p, c: float(np.mean(p == 0.0)))

    def expected_excess(self, t: float) -> np.ndarray:
        def f(p: np.ndarray, c: np.ndarray) -> float:
            k = int(np.searchsorted(p, t, side="right"))
            return float((c[-1] - c[k] - t * (p.size - k)) / p.size)

        return self._by_group(f)

    def exceed_prob(self, t: float) -> np.ndarray:
        return self._by_group(
            lambda p, c: float((p.size - np.searchsorted(p, t, side="right")) / p.size)
        )

    def subset(self, idx: np.ndarray) -> EmpiricalMarginals:
        return EmpiricalMarginals(self.groups[idx], self.pools)

    def sample_direct(self, rng: np.random.Generator, reps: int) -> np.ndarray:
        out = np.empty((self.n, reps))
        for g, members in self._members.items():
            pool = self.pools[int(g)]
            out[members] = pool[rng.integers(0, pool.size, (members.size, reps))]
        return out

    def ppf_matrix(self, u: np.ndarray) -> np.ndarray:
        if u.shape[0] != self.n:
            raise MarginalError("uniform matrix must have one row per person")
        out = np.empty(u.shape)
        for g, members in self._members.items():
            pool = self.pools[int(g)]
            idx = np.clip(
                np.ceil(u[members] * pool.size).astype(np.int64) - 1, 0, pool.size - 1
            )
            out[members] = pool[idx]
        return out

"""Predictive distributions of nonnegative expenditure with an atom at zero (Phase 5).

Every candidate is a *mixed* distribution on ``[0, inf)``::

    P(Y = 0) = P0,        Y | Y > 0  ~  Z   (a continuous positive part)

with ``Z`` a Gamma, a log-normal, or a finite mixture of Gamma components with a
common scale (the compound Poisson-Gamma of the Tweedie model with 1 < power < 2).
All parameters are arrays with one entry per person; evaluation arguments broadcast.

Closed forms used throughout (``F`` = CDF of ``Z``, ``pm(q) = E[Z; Z <= q]``):

* ``E|Z - y|     = E Z - y + 2 (y F(y) - pm(y))``
* mixed CRPS     ``= E|Y - y| - E|Y - Y'| / 2`` with
  ``E|Y - y| = P0 y + (1 - P0) E|Z - y|`` and
  ``E|Y - Y'| = 2 P0 (1 - P0) E Z + (1 - P0)^2 E|Z - Z'|``
* Gamma(a, s) ``E|Z - Z'| = 2 s Gamma(a + 1/2) / (sqrt(pi) Gamma(a))``; two Gamma
  components with a common scale: ``s (a + b) E|2B - 1|`` with ``B ~ Beta(a, b)``;
  log-normal ``E|Z - Z'| = 2 E Z (2 Phi(sigma / sqrt 2) - 1)``
* individual expected shortfall (integrated-quantile definition, valid with an atom)
  ``ES_a = (1/(1-a)) int_a^1 Q(u) du = (1-P0)/(1-a) * (E Z - pm(q_v))`` with
  ``v = max((a - P0)/(1 - P0), 0)`` and ``q_v`` the ``v``-quantile of ``Z``

The quantile function follows the lower convention ``Q(u) = inf{y : F(y) >= u}``.

Nothing here is fitted; fitting lives in :mod:`healthcare_cost.uncertainty.fitters`.
"""

from __future__ import annotations

import math
from typing import Any, Final, Protocol

import numpy as np
from scipy import special, stats

PROB_FLOOR: Final = 1e-12  # numerical floor for probabilities inside logarithms
POISSON_TAIL: Final = 1e-13  # truncation of the compound Poisson count distribution
MAX_POISSON_TERMS: Final = 400
BISECTION_STEPS: Final = 60


class DistributionError(ValueError):
    """Invalid distribution parameters or an unsupported operation."""


class IncompleteDistributionError(NotImplementedError):
    """The object defines quantiles only (no complete distribution)."""


def _arr(x: Any, n: int | None = None) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if n is not None and a.ndim == 0:
        a = np.full(n, float(a))
    return a


# ------------------------------------------------------------------ positive parts
class PositivePart:
    """A continuous distribution on ``(0, inf)`` with one parameter set per person."""

    n: int

    def mean(self) -> np.ndarray:
        raise NotImplementedError

    def second_moment(self) -> np.ndarray:
        raise NotImplementedError

    def cdf(self, y: Any) -> np.ndarray:
        raise NotImplementedError

    def logpdf(self, y: Any) -> np.ndarray:
        raise NotImplementedError

    def partial_mean(self, q: Any) -> np.ndarray:
        """``E[Z; Z <= q]``."""
        raise NotImplementedError

    def gmd(self) -> np.ndarray:
        """``E|Z - Z'|`` for independent copies."""
        raise NotImplementedError

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        raise NotImplementedError

    def ppf(self, u: Any) -> np.ndarray:
        """Quantile function by bracketed bisection on the CDF (generic fallback)."""
        u = np.broadcast_to(_arr(u, self.n), (self.n,)).copy()
        if np.any((u < 0) | (u >= 1)):
            raise DistributionError("quantile levels must lie in [0, 1)")
        sd = np.sqrt(np.maximum(self.second_moment() - self.mean() ** 2, 0.0))
        hi = np.maximum(self.mean() + 10.0 * sd, 1e-12)
        for _ in range(200):
            short = self.cdf(hi) < u
            if not short.any():
                break
            hi = np.where(short, hi * 2.0, hi)
        lo = np.zeros(self.n)
        for _ in range(BISECTION_STEPS + 20):
            mid = 0.5 * (lo + hi)
            ge = self.cdf(mid) >= u
            hi = np.where(ge, mid, hi)
            lo = np.where(ge, lo, mid)
        return hi

    def abs_dev(self, y: Any) -> np.ndarray:
        """``E|Z - y|``."""
        y = _arr(y, self.n)
        return self.mean() - y + 2.0 * (y * self.cdf(y) - self.partial_mean(y))


class GammaMixture(PositivePart):
    """``Z | component k ~ Gamma(shape[k], scale_i)`` with weights ``w_ik`` (rows sum 1)."""

    def __init__(self, shapes: Any, scale: Any, weights: Any) -> None:
        self.shapes = np.asarray(shapes, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)
        self.weights = np.asarray(weights, dtype=np.float64)
        self.n = int(self.scale.size)
        if self.weights.shape != (self.n, self.shapes.size):
            raise DistributionError("weights must be (n, n_components)")
        if not (np.all(self.shapes > 0) and np.all(self.scale > 0)):
            raise DistributionError("Gamma shapes and scales must be positive")
        if not np.allclose(self.weights.sum(axis=1), 1.0, atol=1e-9):
            raise DistributionError("mixture weights must sum to one")
        self._gmd_table: np.ndarray | None = None

    def mean(self) -> np.ndarray:
        return self.scale * (self.weights @ self.shapes)

    def second_moment(self) -> np.ndarray:
        return self.scale**2 * (self.weights @ (self.shapes * (self.shapes + 1.0)))

    def cdf(self, y: Any) -> np.ndarray:
        y = np.maximum(_arr(y, self.n), 0.0)
        x = (y / self.scale)[:, None]
        return np.sum(self.weights * special.gammainc(self.shapes[None, :], x), axis=1)

    def logpdf(self, y: Any) -> np.ndarray:
        y = _arr(y, self.n)
        if np.any(y <= 0):
            raise DistributionError("log density needs y > 0")
        a = self.shapes[None, :]
        ly = np.log(y)[:, None]
        comp = (
            (a - 1.0) * ly
            - (y / self.scale)[:, None]
            - a * np.log(self.scale)[:, None]
            - special.gammaln(a)
        )
        with np.errstate(divide="ignore"):
            logw = np.log(self.weights)
        return special.logsumexp(logw + comp, axis=1)  # type: ignore[no-any-return]

    def partial_mean(self, q: Any) -> np.ndarray:
        q = np.maximum(_arr(q, self.n), 0.0)
        x = (q / self.scale)[:, None]
        a = self.shapes[None, :]
        return self.scale * np.sum(self.weights * a * special.gammainc(a + 1.0, x), 1)

    def _table(self) -> np.ndarray:
        """``M[k, l] = (a_k + a_l) E|2B - 1|`` with ``B ~ Beta(a_k, a_l)``."""
        if self._gmd_table is None:
            a = self.shapes[:, None]
            b = self.shapes[None, :]
            i_ab = special.betainc(a, b, 0.5)
            i_a1b = special.betainc(a + 1.0, b, 0.5)
            e_abs = 2.0 * a / (a + b) - 1.0 + 2.0 * (i_ab - 2.0 * a / (a + b) * i_a1b)
            self._gmd_table = (a + b) * e_abs
        return self._gmd_table

    def gmd(self) -> np.ndarray:
        w = self.weights
        return self.scale * np.einsum("ik,kl,il->i", w, self._table(), w)

    def ppf(self, u: Any) -> np.ndarray:
        if self.shapes.size == 1:
            u = np.broadcast_to(_arr(u, self.n), (self.n,))
            if np.any((u < 0) | (u >= 1)):
                raise DistributionError("quantile levels must lie in [0, 1)")
            return self.scale * special.gammaincinv(self.shapes[0], u)  # type: ignore[no-any-return]
        return super().ppf(u)

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        cum = np.cumsum(self.weights, axis=1)
        cum[:, -1] = 1.0
        u = rng.random((self.n, size))
        k = np.minimum((u[:, :, None] > cum[:, None, :]).sum(axis=2), cum.shape[1] - 1)
        return rng.gamma(self.shapes[k], self.scale[:, None])  # type: ignore[no-any-return]


class LogNormalPart(PositivePart):
    """``log Z ~ Normal(m_i, sigma)`` (``sigma`` a scalar or per-person array)."""

    def __init__(self, m: Any, sigma: Any) -> None:
        self.m = np.asarray(m, dtype=np.float64)
        self.n = int(self.m.size)
        self.sigma = _arr(sigma, self.n)
        if not (np.all(self.sigma > 0) and np.all(np.isfinite(self.m))):
            raise DistributionError("log-normal needs finite m and sigma > 0")

    def mean(self) -> np.ndarray:
        return np.exp(self.m + self.sigma**2 / 2.0)

    def second_moment(self) -> np.ndarray:
        return np.exp(2.0 * self.m + 2.0 * self.sigma**2)

    def cdf(self, y: Any) -> np.ndarray:
        y = _arr(y, self.n)
        with np.errstate(divide="ignore"):
            z = (np.log(np.maximum(y, 0.0)) - self.m) / self.sigma
        return np.where(y > 0, special.ndtr(z), 0.0)

    def logpdf(self, y: Any) -> np.ndarray:
        y = _arr(y, self.n)
        if np.any(y <= 0):
            raise DistributionError("log density needs y > 0")
        ly = np.log(y)
        return (  # type: ignore[no-any-return]
            -ly
            - np.log(self.sigma)
            - 0.5 * math.log(2.0 * math.pi)
            - (ly - self.m) ** 2 / (2.0 * self.sigma**2)
        )

    def partial_mean(self, q: Any) -> np.ndarray:
        q = _arr(q, self.n)
        with np.errstate(divide="ignore"):
            z = (np.log(np.maximum(q, 0.0)) - self.m - self.sigma**2) / self.sigma
        return np.where(q > 0, self.mean() * special.ndtr(z), 0.0)

    def gmd(self) -> np.ndarray:
        return 2.0 * self.mean() * (2.0 * special.ndtr(self.sigma / math.sqrt(2.0)) - 1)

    def ppf(self, u: Any) -> np.ndarray:
        u = np.broadcast_to(_arr(u, self.n), (self.n,))
        if np.any((u < 0) | (u >= 1)):
            raise DistributionError("quantile levels must lie in [0, 1)")
        with np.errstate(divide="ignore"):
            return np.where(  # type: ignore[no-any-return]
                u > 0, np.exp(self.m + self.sigma * special.ndtri(u)), 0.0
            )

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        return rng.lognormal(self.m[:, None], self.sigma[:, None], (self.n, size))


# ------------------------------------------------------------------ mixed (atom at 0)
class MixedDistribution:
    """``P(Y = 0) = p0``; ``Y | Y > 0 ~ positive``."""

    def __init__(self, p0: Any, positive: PositivePart) -> None:
        self.positive = positive
        self.n = positive.n
        self.p0 = np.clip(_arr(p0, self.n), 0.0, 1.0)
        if self.p0.shape != (self.n,) or not np.all(np.isfinite(self.p0)):
            raise DistributionError("p0 must be finite with one value per person")

    # ----- moments
    def mean(self) -> np.ndarray:
        return (1.0 - self.p0) * self.positive.mean()

    def variance(self) -> np.ndarray:
        second = (1.0 - self.p0) * self.positive.second_moment()
        return np.maximum(second - self.mean() ** 2, 0.0)  # type: ignore[no-any-return]

    def p_zero(self) -> np.ndarray:
        return self.p0

    # ----- distribution function
    def cdf(self, y: Any) -> np.ndarray:
        y = _arr(y, self.n)
        inside = self.p0 + (1.0 - self.p0) * self.positive.cdf(np.maximum(y, 0.0))
        return np.where(y < 0, 0.0, inside)

    def exceed_prob(self, t: Any) -> np.ndarray:
        """``P(Y > t)`` (equal to ``P(Y >= t)`` for ``t > 0``: no atom there)."""
        t = _arr(t, self.n)
        return np.where(
            t < 0, 1.0, (1.0 - self.p0) * (1.0 - self.positive.cdf(np.maximum(t, 0.0)))
        )

    def quantile(self, u: Any) -> np.ndarray:
        u = np.broadcast_to(_arr(u, self.n), (self.n,)).astype(np.float64)
        if np.any((u < 0) | (u >= 1)):
            raise DistributionError("quantile levels must lie in [0, 1)")
        denom = np.where(self.p0 < 1.0, 1.0 - self.p0, 1.0)
        v = np.clip((u - self.p0) / denom, 0.0, 1.0 - 1e-15)
        q = self.positive.ppf(v)
        return np.where(u <= self.p0, 0.0, q)  # type: ignore[no-any-return]

    # ----- scoring rules
    def crps(self, y: Any) -> np.ndarray:
        """Continuous ranked probability score (mixed measure, ``y >= 0``)."""
        y = _arr(y, self.n)
        if np.any(y < 0):
            raise DistributionError("outcomes must be nonnegative")
        z = self.positive
        q = 1.0 - self.p0
        e_abs_y = self.p0 * y + q * z.abs_dev(y)
        e_pair = 2.0 * self.p0 * q * z.mean() + q**2 * z.gmd()
        return e_abs_y - 0.5 * e_pair  # type: ignore[no-any-return]

    def log_score(self, y: Any) -> np.ndarray:
        """Negative-orientation log score ``-log f(y)`` on the mixed reference measure."""
        y = _arr(y, self.n)
        p0 = np.clip(self.p0, PROB_FLOOR, 1.0 - PROB_FLOOR)
        out = np.empty(self.n)
        zero = y == 0
        out[zero] = -np.log(p0[zero])
        pos = ~zero
        if pos.any():
            sub = _Subset(self.positive, pos)
            out[pos] = -(np.log(1.0 - p0[pos]) + sub.logpdf(y[pos]))
        return out

    # ----- tail functionals
    def expected_excess(self, t: Any) -> np.ndarray:
        """``E[(Y - t)+]`` for ``t >= 0``."""
        t = np.maximum(_arr(t, self.n), 0.0)
        z = self.positive
        inner = z.mean() - z.partial_mean(t) - t * (1.0 - z.cdf(t))
        return (1.0 - self.p0) * inner  # type: ignore[no-any-return]

    def expected_shortfall(self, a: float) -> np.ndarray:
        """Individual conditional expected shortfall at level ``a`` (integrated quantile)."""
        if not 0.0 <= a < 1.0:
            raise DistributionError("a must lie in [0, 1)")
        denom = np.where(self.p0 < 1.0, 1.0 - self.p0, 1.0)
        v = np.clip((a - self.p0) / denom, 0.0, 1.0 - 1e-15)
        z = self.positive
        q = np.where(v > 0, z.ppf(v), 0.0)
        return (1.0 - self.p0) / (1.0 - a) * (z.mean() - z.partial_mean(q))  # type: ignore[no-any-return]

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        pos = rng.random((self.n, size)) >= self.p0[:, None]
        return np.where(pos, self.positive.sample(rng, size), 0.0)  # type: ignore[no-any-return]


class _Subset:
    """Row-subset view of a positive part (for density evaluation on y > 0 only)."""

    def __init__(self, part: PositivePart, mask: np.ndarray) -> None:
        self.part, self.mask = part, mask

    def logpdf(self, y: np.ndarray) -> np.ndarray:
        full = np.ones(self.part.n)
        full[self.mask] = y
        return self.part.logpdf(full)[self.mask]


# ---------------------------------------------------------------- constructors
def two_part_gamma(p_positive: Any, mu_positive: Any, phi: float) -> MixedDistribution:
    """Logistic part x Gamma severity with mean ``mu`` and dispersion ``phi``.

    shape ``k = 1/phi``, scale ``mu phi``: ``E Z = mu``, ``Var Z = phi mu^2``.
    """
    if not (math.isfinite(phi) and phi > 0):
        raise DistributionError("Gamma dispersion must be positive and finite")
    mu = np.asarray(mu_positive, dtype=np.float64)
    pos = GammaMixture([1.0 / phi], mu * phi, np.ones((mu.size, 1)))
    return MixedDistribution(1.0 - _arr(p_positive, mu.size), pos)


def two_part_lognormal(p_positive: Any, m: Any, sigma: float) -> MixedDistribution:
    """Logistic part x log-normal severity (``log Z ~ N(m, sigma^2)``)."""
    m = np.asarray(m, dtype=np.float64)
    return MixedDistribution(1.0 - _arr(p_positive, m.size), LogNormalPart(m, sigma))


def poisson_terms(lam: np.ndarray) -> int:
    """Smallest term count ``N`` with ``P(Poisson(max lam) > N) < POISSON_TAIL``."""
    lam_max = float(np.max(lam))
    n = 4
    while n < MAX_POISSON_TERMS and stats.poisson.sf(n, lam_max) > POISSON_TAIL:
        n = int(n * 1.25) + 1
    if stats.poisson.sf(n, lam_max) > POISSON_TAIL * 1e3:
        raise DistributionError(
            f"compound Poisson count needs more than {MAX_POISSON_TERMS} terms"
        )
    return min(n, MAX_POISSON_TERMS)


def tweedie_cpg(mu: Any, power: float, phi: float) -> MixedDistribution:
    """Compound Poisson-Gamma (Tweedie, ``1 < power < 2``) with mean ``mu``.

    ``lambda = mu^(2-p) / (phi (2-p))``, ``alpha = (2-p)/(p-1)``,
    ``gamma = phi (p-1) mu^(p-1)``; ``Y = sum_{j<=N} G_j``, ``N ~ Poisson(lambda)``,
    ``G_j ~ Gamma(alpha, scale=gamma)``.  ``P0 = exp(-lambda)``, ``E Y = mu``,
    ``Var Y = phi mu^p`` (checked in the tests against independent simulation).
    """
    if not (1.0 < power < 2.0):
        raise DistributionError("compound Poisson-Gamma needs 1 < power < 2")
    if not (math.isfinite(phi) and phi > 0):
        raise DistributionError("Tweedie dispersion must be positive and finite")
    mu = np.asarray(mu, dtype=np.float64)
    if not (np.all(np.isfinite(mu)) and np.all(mu > 0)):
        raise DistributionError("Tweedie means must be positive and finite")
    lam = mu ** (2.0 - power) / (phi * (2.0 - power))
    alpha = (2.0 - power) / (power - 1.0)
    gamma = phi * (power - 1.0) * mu ** (power - 1.0)
    nmax = poisson_terms(lam)
    k = np.arange(1, nmax + 1, dtype=np.float64)
    log_w = (
        k[None, :] * np.log(lam)[:, None]
        - lam[:, None]
        - special.gammaln(k + 1.0)[None, :]
        - np.log(-np.expm1(-lam))[:, None]
    )
    w = np.exp(log_w)
    w /= w.sum(axis=1, keepdims=True)  # truncation error below POISSON_TAIL
    return MixedDistribution(np.exp(-lam), GammaMixture(k * alpha, gamma, w))


# ----------------------------------------------------------------- quantile sets
class QuantileSet:
    """Predicted conditional quantiles at fixed levels (an *incomplete* distribution).

    Crossing is repaired by sorting each row (monotone rearrangement) and values are
    clipped at zero.  Quantiles between the levels are interpolated linearly in the
    level; outside ``[min(levels), max(levels)]`` nothing is defined (no tail model),
    so ``quantile`` raises :class:`IncompleteDistributionError` there.
    """

    def __init__(self, levels: Any, values: Any) -> None:
        self.levels = np.asarray(levels, dtype=np.float64)
        raw = np.asarray(values, dtype=np.float64)
        if raw.ndim != 2 or raw.shape[1] != self.levels.size:
            raise DistributionError("quantile values must be (n, n_levels)")
        if np.any(np.diff(self.levels) <= 0):
            raise DistributionError("levels must be strictly increasing")
        self.n = int(raw.shape[0])
        self.n_crossing_rows = int(np.sum(np.any(np.diff(raw, axis=1) < 0, axis=1)))
        self.values = np.sort(np.maximum(raw, 0.0), axis=1)

    def at_level(self, level: float) -> np.ndarray:
        j = np.flatnonzero(np.isclose(self.levels, level))
        if j.size != 1:
            raise IncompleteDistributionError(f"level {level} is not predicted")
        return self.values[:, int(j[0])]

    def quantile(self, u: float) -> np.ndarray:
        if not (self.levels[0] - 1e-12 <= u <= self.levels[-1] + 1e-12):
            raise IncompleteDistributionError(
                "level outside the predicted range: no tail model is specified"
            )
        out = np.empty(self.n)
        for i in range(self.n):
            out[i] = np.interp(u, self.levels, self.values[i])
        return out

    def mean(self) -> np.ndarray:
        raise IncompleteDistributionError("quantile regression defines no mean")

    def cdf(self, y: Any) -> np.ndarray:
        raise IncompleteDistributionError("quantile regression defines no CDF")

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        raise IncompleteDistributionError("quantile regression defines no sampler")


class PredictiveDistribution(Protocol):
    """Interface Phase 6 may rely on (a complete conditional predictive law)."""

    n: int

    def mean(self) -> np.ndarray: ...
    def variance(self) -> np.ndarray: ...
    def p_zero(self) -> np.ndarray: ...
    def cdf(self, y: Any) -> np.ndarray: ...
    def quantile(self, u: Any) -> np.ndarray: ...
    def exceed_prob(self, t: Any) -> np.ndarray: ...
    def expected_excess(self, t: Any) -> np.ndarray: ...
    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray: ...

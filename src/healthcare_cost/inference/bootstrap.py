"""Paired cluster bootstrap for frozen holdout predictions.

Scope and honesty
-----------------
This module implements the *procedure* approved in principle for the frozen
holdout evaluation and validates it on synthetic data only.  It is a
**household-cluster bootstrap of a fixed set of frozen predictions**.  It is *not*
a complex-survey variance estimator: it ignores MEPS stratification, primary
sampling units and weight variability, and it conditions on the frozen model.  A
separate stratum-aware PSU-level robustness procedure (Rao-Wu rescaling, see
:func:`rao_wu_multiplier_chunks`) exists for exactly that reason.

Resampling unit and pairing
---------------------------
Clusters (households) are resampled with replacement; every member of a drawn
household is retained together, so unequal household sizes are handled by
construction (a household of size ``s`` drawn ``c`` times contributes ``c * s``
person-copies).  Every statistic of every hypothesis in a family is evaluated on
the *same* multiplier matrix in the same chunk, so comparisons are paired both
within a hypothesis (two competing predictors, same resample) and across
hypotheses (a joint resample).

Statistics (positive = the candidate improves on the baseline)
--------------------------------------------------------------
* RMSE hypotheses: ``theta = RMSE_baseline - RMSE_candidate``.
* Ranking hypothesis (H4): ``theta = capture_model - capture_historical`` where
  ``capture`` is the share of the resample's total expenditure held by the top
  ``ceil(f * n_resample)`` persons of the resample under that ranking.  The
  ranking order of the distinct persons is fixed by the frozen predictions
  (descending prediction, ties broken by ascending original index); what is
  recomputed in every replicate is the resample size, the capacity, the
  denominator and the numerator.  Duplicated draws of one person are adjacent in
  the ranking, so a capacity boundary may split a block of copies: exactly the
  required number of copies is taken.  A replicate with zero total expenditure
  has no defined capture share; it contributes ``theta = 0`` and is flagged.

p-values
--------
Two one-sided procedures are implemented (the alternative is ``theta > 0``):

* ``centered``: the shift (null-centered) bootstrap.  Replicates are re-centered
  at the observed estimate, ``theta*_b - theta_hat``, which approximates the null
  distribution of ``theta_hat`` under a pure location shift;
  ``p = (1 + #{b : theta*_b - theta_hat >= theta_hat}) / (B + 1)``.
* ``studentized``: bootstrap-t.  ``t*_b = (theta*_b - theta_hat) / se*_b`` with a
  cluster-robust delta-method standard error ``se*_b`` computed *inside every
  replicate*, ``p = (1 + #{b : t*_b >= t_obs}) / (B + 1)``.  Replicates whose
  ``se*_b`` is undefined or zero are counted as exceedances (conservative) and
  reported.

The ``(1 + count) / (B + 1)`` convention keeps ``p > 0`` and is exactly valid
for a randomization test; for the bootstrap it is the standard finite-replicate
convention.  The raw proportion of bootstrap estimates below zero is *not*
used as a p-value anywhere.

Randomness
----------
Replicates are generated in fixed chunks of :data:`REPLICATE_CHUNK`; chunk ``j``
uses ``PCG64(SeedSequence([seed, j]))``.  Output is therefore a deterministic
function of ``(seed, n_replicates, cluster count)`` for a fixed NumPy version.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Final, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]

BOOTSTRAP_SEED: Final = 2026120202
N_FINAL_REPLICATES: Final = 20_000
REPLICATE_CHUNK: Final = 250
H4_CAPACITY_FRACTION: Final = Fraction(1, 20)

Method = Literal["centered", "studentized"]


# --------------------------------------------------------------------------
# clusters
# --------------------------------------------------------------------------
class ClusterIndex:
    """Maps persons (in their original order) to resampling clusters."""

    def __init__(self, labels: Sequence[Hashable]) -> None:
        arr = np.asarray(list(labels))
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("cluster labels must be a non-empty 1-D sequence")
        unique, inverse = np.unique(arr, return_inverse=True)
        self.labels = unique
        self.person_cluster: IntArray = inverse.astype(np.int64).reshape(-1)
        self.n_persons = int(arr.size)
        self.n_clusters = int(unique.size)
        self.sizes: IntArray = np.bincount(
            self.person_cluster, minlength=self.n_clusters
        ).astype(np.int64)
        self._order = np.argsort(self.person_cluster, kind="stable")
        self._starts = np.concatenate(([0], np.cumsum(self.sizes)[:-1])).astype(
            np.int64
        )

    def sum_by_cluster(self, values: FloatArray) -> FloatArray:
        return np.bincount(
            self.person_cluster, weights=values, minlength=self.n_clusters
        )

    def sum_by_cluster_rows(self, matrix: FloatArray) -> FloatArray:
        """Row-wise cluster sums of a ``(replicates, persons)`` matrix."""
        return np.add.reduceat(matrix[:, self._order], self._starts, axis=1)

    def expand(self, multipliers: NDArray[np.generic]) -> NDArray[np.generic]:
        """``(replicates, clusters)`` -> ``(replicates, persons)``."""
        return multipliers[:, self.person_cluster]


def _chunk_sizes(n_replicates: int, chunk: int) -> Iterator[tuple[int, int]]:
    if n_replicates < 1 or chunk < 1:
        raise ValueError("n_replicates and chunk must be positive")
    done = 0
    index = 0
    while done < n_replicates:
        size = min(chunk, n_replicates - done)
        yield index, size
        done += size
        index += 1


def _generator(seed: int, chunk_index: int) -> np.random.Generator:
    return np.random.Generator(
        np.random.PCG64(np.random.SeedSequence([seed, chunk_index]))
    )


def household_multiplier_chunks(
    n_clusters: int,
    n_replicates: int,
    *,
    seed: int = BOOTSTRAP_SEED,
    chunk: int = REPLICATE_CHUNK,
) -> Iterator[IntArray]:
    """Multinomial cluster-draw counts: each row sums to ``n_clusters``."""
    if n_clusters < 2:
        raise ValueError("a cluster bootstrap needs at least two clusters")
    probabilities = np.full(n_clusters, 1.0 / n_clusters)
    for index, size in _chunk_sizes(n_replicates, chunk):
        rng = _generator(seed, index)
        yield rng.multinomial(n_clusters, probabilities, size=size).astype(np.int64)


def rao_wu_multiplier_chunks(
    stratum_of_cluster: ArrayLike,
    n_replicates: int,
    *,
    seed: int = BOOTSTRAP_SEED,
    chunk: int = REPLICATE_CHUNK,
) -> Iterator[FloatArray]:
    """Rao-Wu rescaled bootstrap multipliers for PSU clusters within strata.

    In a stratum with ``n_h >= 2`` PSUs, ``n_h - 1`` PSUs are drawn with
    replacement and the multiplier of PSU ``j`` is ``n_h / (n_h - 1) * m_j``
    (``m_j`` = number of times drawn).  A stratum with a single PSU cannot be
    resampled and keeps multiplier 1 (zero replicate variance): callers must
    apply the lonely-PSU rule from :mod:`healthcare_cost.inference.lonely_psu`
    to the replicate deviations rather than leave that zero in place.
    """
    strata = np.asarray(stratum_of_cluster)
    if strata.ndim != 1 or strata.size == 0:
        raise ValueError("stratum_of_cluster must be a non-empty 1-D array")
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    for index, size in _chunk_sizes(n_replicates, chunk):
        rng = _generator(seed, index)
        multipliers = np.ones((size, strata.size), dtype=np.float64)
        for columns in groups:
            n_h = columns.size
            if n_h < 2:
                continue
            counts = rng.multinomial(n_h - 1, np.full(n_h, 1.0 / n_h), size=size)
            multipliers[:, columns] = counts * (n_h / (n_h - 1))
        yield multipliers


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class StatChunk:
    """Replicate (or observed) statistic values for one hypothesis.

    ``degenerate`` marks replicates whose standard error is undefined/zero or
    whose resample has zero total expenditure; ``zero_total`` is the latter.
    """

    theta: FloatArray
    se: FloatArray
    degenerate: BoolArray
    zero_total: BoolArray


Statistic = Callable[[NDArray[np.generic]], StatChunk]


def _vector(values: ArrayLike, name: str, n: int | None = None) -> FloatArray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D array")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    if n is not None and arr.size != n:
        raise ValueError(f"{name} must have length {n}")
    return arr


def _weights(base_weight: ArrayLike | None, n: int) -> FloatArray:
    if base_weight is None:
        return np.ones(n)
    w = _vector(base_weight, "base_weight", n)
    if np.any(w < 0) or not np.any(w > 0):
        raise ValueError("base_weight must be nonnegative with a positive sum")
    return w


def rmse_difference_statistic(
    idx: ClusterIndex,
    y: ArrayLike,
    pred_baseline: ArrayLike,
    pred_candidate: ArrayLike,
    *,
    base_weight: ArrayLike | None = None,
) -> Statistic:
    """``theta = RMSE_baseline - RMSE_candidate`` with a cluster delta-method SE.

    With multipliers ``c_k`` (cluster ``k`` drawn ``c_k`` times) and cluster sums
    ``n_k``, ``S0_k``, ``S1_k`` of weights and weighted squared errors,
    ``RMSE_j = sqrt(sum c_k S_jk / sum c_k n_k)``.  The influence total of one
    copy of cluster ``k`` is
    ``T_k = (S0_k - MSE0 n_k) / (2 RMSE0 N) - (S1_k - MSE1 n_k) / (2 RMSE1 N)``
    and ``Var = G/(G-1) * sum_k c_k T_k^2`` with ``G = sum c_k`` (the SE is only
    meaningful for integer multipliers; it is used by the bootstrap-t).
    """
    n = idx.n_persons
    yv = _vector(y, "y", n)
    pb = _vector(pred_baseline, "pred_baseline", n)
    pc = _vector(pred_candidate, "pred_candidate", n)
    w = _weights(base_weight, n)
    n_k = idx.sum_by_cluster(w)
    s0 = idx.sum_by_cluster(w * (yv - pb) ** 2)
    s1 = idx.sum_by_cluster(w * (yv - pc) ** 2)

    def statistic(multipliers: NDArray[np.generic]) -> StatChunk:
        m = np.asarray(multipliers, dtype=np.float64)
        total = m @ n_k
        a0 = m @ s0
        a1 = m @ s1
        with np.errstate(divide="ignore", invalid="ignore"):
            mse0 = a0 / total
            mse1 = a1 / total
            r0 = np.sqrt(mse0)
            r1 = np.sqrt(mse1)
            theta = r0 - r1
            t_k = (s0[None, :] - mse0[:, None] * n_k[None, :]) / (2 * r0 * total)[
                :, None
            ] - (s1[None, :] - mse1[:, None] * n_k[None, :]) / (2 * r1 * total)[:, None]
            g = m.sum(axis=1)
            variance = g / (g - 1.0) * np.einsum("rk,rk->r", m, t_k * t_k)
            se = np.sqrt(variance)
        bad = ~np.isfinite(se) | (se <= 0) | ~np.isfinite(theta)
        return StatChunk(
            theta=np.where(np.isfinite(theta), theta, 0.0),
            se=se,
            degenerate=bad,
            zero_total=np.zeros(m.shape[0], dtype=bool),
        )

    return statistic


def mse_difference_statistic(
    idx: ClusterIndex,
    y: ArrayLike,
    pred_baseline: ArrayLike,
    pred_candidate: ArrayLike,
    *,
    base_weight: ArrayLike | None = None,
) -> Statistic:
    """``theta = MSE_baseline - MSE_candidate``: the paired loss differential.

    ``sign(MSE_b - MSE_c) = sign(RMSE_b - RMSE_c)``, so a one-sided test of this
    linear (ratio-of-sums) statistic tests *exactly the same hypothesis* as the
    RMSE difference, with a statistic that does not pass heavy-tailed squared
    errors through a square root (a Diebold-Mariano-type loss differential).
    The influence total of one copy of cluster ``k`` is ``(D_k - theta n_k) / N``
    with ``D_k = S0_k - S1_k``.
    """
    n = idx.n_persons
    yv = _vector(y, "y", n)
    pb = _vector(pred_baseline, "pred_baseline", n)
    pc = _vector(pred_candidate, "pred_candidate", n)
    w = _weights(base_weight, n)
    n_k = idx.sum_by_cluster(w)
    d_k = idx.sum_by_cluster(w * ((yv - pb) ** 2 - (yv - pc) ** 2))

    def statistic(multipliers: NDArray[np.generic]) -> StatChunk:
        m = np.asarray(multipliers, dtype=np.float64)
        total = m @ n_k
        theta = (m @ d_k) / total
        t_k = (d_k[None, :] - theta[:, None] * n_k[None, :]) / total[:, None]
        g = m.sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            se = np.sqrt(g / (g - 1.0) * np.einsum("rk,rk->r", m, t_k * t_k))
        bad = ~np.isfinite(se) | (se <= 0) | ~np.isfinite(theta)
        return StatChunk(
            theta=np.where(np.isfinite(theta), theta, 0.0),
            se=se,
            degenerate=bad,
            zero_total=np.zeros(m.shape[0], dtype=bool),
        )

    return statistic


def ranking_order(prediction: ArrayLike) -> IntArray:
    """Persons by descending prediction; ties by ascending original index."""
    p = _vector(prediction, "prediction")
    return np.lexsort((np.arange(p.size), -p)).astype(np.int64)


def capture_difference_statistic(
    idx: ClusterIndex,
    y: ArrayLike,
    pred_model: ArrayLike,
    pred_historical: ArrayLike,
    *,
    fraction: Fraction = H4_CAPACITY_FRACTION,
    base_weight: ArrayLike | None = None,
    capacity: Literal["recompute", "fixed"] = "recompute",
) -> Statistic:
    """``theta = capture_model - capture_historical`` (H4 convention).

    ``capacity="recompute"`` (the frozen convention) recomputes
    ``k = ceil(fraction * n_resample)`` in every replicate with exact integer
    arithmetic (integer multipliers, unit base weights).  With non-integer
    multipliers or base weights the capacity is the exact *mass*
    ``fraction * sum(weights)`` with the boundary person split fractionally.
    ``capacity="fixed"`` keeps the observed-sample capacity in every replicate
    and exists only to diagnose capacity-boundary instability.
    """
    n = idx.n_persons
    yv = _vector(y, "y", n)
    if np.any(yv < 0):
        raise ValueError("y must be nonnegative")
    pm = _vector(pred_model, "pred_model", n)
    ph = _vector(pred_historical, "pred_historical", n)
    if not 0 < fraction < 1:
        raise ValueError("fraction must satisfy 0 < fraction < 1")
    base = None if base_weight is None else _weights(base_weight, n)
    order_model = ranking_order(pm)
    order_hist = ranking_order(ph)
    num, den = fraction.numerator, fraction.denominator
    cluster_of = idx.person_cluster

    def statistic(multipliers: NDArray[np.generic]) -> StatChunk:
        m = np.asarray(multipliers)
        integer_mode = np.issubdtype(m.dtype, np.integer) and base is None
        copies = m[:, cluster_of]
        w = copies if base is None else copies * base[None, :]
        mass = w.sum(axis=1)
        if integer_mode:
            observed_mass = n
            if capacity == "fixed":
                k = np.full(m.shape[0], (num * observed_mass + den - 1) // den)
            else:
                k = (num * mass + den - 1) // den
        else:
            observed_mass = float(n if base is None else base.sum())
            k = (
                np.full(m.shape[0], float(fraction) * observed_mass)
                if (capacity == "fixed")
                else float(fraction) * mass
            )

        def selected(order: IntArray) -> FloatArray:
            ordered = w[:, order]
            before = np.cumsum(ordered, axis=1) - ordered
            take = np.clip(k[:, None] - before, 0, ordered)
            out = np.empty(take.shape, dtype=np.float64)
            out[:, order] = take
            return out

        sel_model = selected(order_model)
        sel_hist = selected(order_hist)
        total = w @ yv
        zero_total = total <= 0
        safe_total = np.where(zero_total, 1.0, total)
        diff = sel_model - sel_hist
        theta = np.where(zero_total, 0.0, (diff @ yv) / safe_total)
        contributions = yv[None, :] * (diff - theta[:, None] * w) / safe_total[:, None]
        cluster_totals = idx.sum_by_cluster_rows(contributions)
        draws = np.asarray(m, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            per_copy = np.where(draws > 0, cluster_totals**2 / draws, 0.0)
            g = draws.sum(axis=1)
            se = np.sqrt(g / (g - 1.0) * per_copy.sum(axis=1))
        bad = zero_total | ~np.isfinite(se) | (se <= 0)
        return StatChunk(theta=theta, se=se, degenerate=bad, zero_total=zero_total)

    return statistic


# --------------------------------------------------------------------------
# p-values and intervals
# --------------------------------------------------------------------------
def centered_p_value(
    theta_observed: float, theta_boot: ArrayLike, *, deviation_scale: float = 1.0
) -> float:
    """One-sided shift-bootstrap p-value for ``H1: theta > 0``.

    ``p = (1 + #{b: s * (theta*_b - theta_hat) >= theta_hat}) / (B + 1)`` with
    ``s = deviation_scale`` (1 for the household bootstrap; the lonely-PSU
    inflation ``sqrt(L / (L - L_s))`` for the Rao-Wu robustness procedure).
    """
    draws = _vector(theta_boot, "theta_boot")
    if not (math.isfinite(deviation_scale) and deviation_scale > 0):
        raise ValueError("deviation_scale must be positive and finite")
    exceed = int(
        np.count_nonzero(deviation_scale * (draws - theta_observed) >= theta_observed)
    )
    return (1 + exceed) / (draws.size + 1)


def studentized_p_value(
    theta_observed: float,
    se_observed: float,
    theta_boot: ArrayLike,
    se_boot: ArrayLike,
) -> float:
    """One-sided bootstrap-t p-value for ``H1: theta > 0``.

    An undefined or zero observed SE gives ``p = 1`` (no evidence can be
    claimed).  Replicates with undefined/zero ``se*`` count as exceedances.
    """
    draws = _vector(theta_boot, "theta_boot")
    ses = np.asarray(se_boot, dtype=np.float64)
    if ses.shape != draws.shape:
        raise ValueError("theta_boot and se_boot must have the same shape")
    if not (math.isfinite(se_observed) and se_observed > 0):
        return 1.0
    t_obs = theta_observed / se_observed
    usable = np.isfinite(ses) & (ses > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_boot = np.where(usable, (draws - theta_observed) / ses, np.inf)
    exceed = int(np.count_nonzero(~usable | (t_boot >= t_obs)))
    return (1 + exceed) / (draws.size + 1)


def _lower_quantile(sorted_values: FloatArray, p: float) -> float:
    b = sorted_values.size
    index = max(0, math.ceil(round(p * b, 9)) - 1)
    return float(sorted_values[min(index, b - 1)])


def percentile_interval(
    theta_boot: ArrayLike, level: float = 0.95
) -> tuple[float, float]:
    """Equal-tailed percentile interval (lower empirical quantile convention)."""
    if not 0 < level < 1:
        raise ValueError("level must satisfy 0 < level < 1")
    draws = np.sort(_vector(theta_boot, "theta_boot"))
    alpha = 1.0 - level
    return _lower_quantile(draws, alpha / 2), _lower_quantile(draws, 1 - alpha / 2)


def studentized_interval(
    theta_observed: float,
    se_observed: float,
    theta_boot: ArrayLike,
    se_boot: ArrayLike,
    level: float = 0.95,
) -> tuple[float, float]:
    """Bootstrap-t interval ``[theta - q_hi * se, theta - q_lo * se]``."""
    if not 0 < level < 1:
        raise ValueError("level must satisfy 0 < level < 1")
    draws = _vector(theta_boot, "theta_boot")
    ses = np.asarray(se_boot, dtype=np.float64)
    usable = np.isfinite(ses) & (ses > 0)
    if not usable.any() or not (math.isfinite(se_observed) and se_observed > 0):
        return (math.nan, math.nan)
    t = np.sort((draws[usable] - theta_observed) / ses[usable])
    alpha = 1.0 - level
    q_lo = _lower_quantile(t, alpha / 2)
    q_hi = _lower_quantile(t, 1 - alpha / 2)
    return theta_observed - q_hi * se_observed, theta_observed - q_lo * se_observed


# --------------------------------------------------------------------------
# paired family driver
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class HypothesisResult:
    """One hypothesis: estimate, one-sided p-value and unadjusted 95% interval."""

    name: str
    estimate: float
    se: float
    p_value: float
    method: str
    interval: tuple[float, float]
    interval_method: str
    n_replicates: int
    n_degenerate: int
    n_zero_total: int
    observed_degenerate: bool


@dataclass(frozen=True)
class Draws:
    theta: FloatArray
    se: FloatArray
    degenerate: BoolArray
    zero_total: BoolArray


def collect_draws(
    chunks: Iterator[NDArray[np.generic]],
    statistics: Mapping[str, Statistic],
) -> dict[str, Draws]:
    """Evaluate every statistic on the *same* multiplier chunks (paired)."""
    parts: dict[str, list[StatChunk]] = {name: [] for name in statistics}
    for multipliers in chunks:
        for name, statistic in statistics.items():
            parts[name].append(statistic(multipliers))
    return {
        name: Draws(
            theta=np.concatenate([c.theta for c in cs]),
            se=np.concatenate([c.se for c in cs]),
            degenerate=np.concatenate([c.degenerate for c in cs]),
            zero_total=np.concatenate([c.zero_total for c in cs]),
        )
        for name, cs in parts.items()
    }


def summarize(
    name: str,
    observed: StatChunk,
    draws: Draws,
    *,
    method: Method,
    level: float = 0.95,
) -> HypothesisResult:
    theta = float(observed.theta[0])
    se = float(observed.se[0])
    if method == "centered":
        p = centered_p_value(theta, draws.theta)
        interval = percentile_interval(draws.theta, level)
        interval_method = "percentile"
    elif method == "studentized":
        se_boot = np.where(draws.degenerate, np.nan, draws.se)
        p = studentized_p_value(theta, se, draws.theta, se_boot)
        interval = studentized_interval(theta, se, draws.theta, se_boot, level)
        interval_method = "bootstrap-t"
    else:
        raise ValueError("method must be 'centered' or 'studentized'")
    return HypothesisResult(
        name=name,
        estimate=theta,
        se=se,
        p_value=p,
        method=method,
        interval=interval,
        interval_method=interval_method,
        n_replicates=int(draws.theta.size),
        n_degenerate=int(np.count_nonzero(draws.degenerate)),
        n_zero_total=int(np.count_nonzero(draws.zero_total)),
        observed_degenerate=bool(observed.degenerate[0]),
    )


def run_hypothesis_family(
    idx: ClusterIndex,
    statistics: Mapping[str, Statistic],
    *,
    method: Method = "studentized",
    n_replicates: int = N_FINAL_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
    level: float = 0.95,
) -> dict[str, HypothesisResult]:
    """Household-cluster bootstrap of a hypothesis family on joint resamples."""
    if not statistics:
        raise ValueError("statistics must not be empty")
    observed_multiplier = np.ones((1, idx.n_clusters), dtype=np.int64)
    observed = {name: s(observed_multiplier) for name, s in statistics.items()}
    draws = collect_draws(
        household_multiplier_chunks(idx.n_clusters, n_replicates, seed=seed),
        statistics,
    )
    return {
        name: summarize(name, observed[name], draws[name], method=method, level=level)
        for name in statistics
    }

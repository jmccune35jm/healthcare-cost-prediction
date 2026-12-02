"""Candidate PSU-level inference procedures for the Phase 2D investigation.

Every candidate works on **PSU totals** of a ratio statistic
``theta = sum_c N_c / sum_c D_c``, conditional on frozen predictions:

* H1-H3 (mean paired squared-error difference): ``N_c = sum_{i in c} d_i`` with
  ``d_i = e_comparator,i^2 - e_candidate,i^2`` and ``D_c`` = persons in PSU ``c``.
  ``theta > 0`` is equivalent to ``RMSE_comparator > RMSE_candidate``.
* H4 (top-k expenditure capture difference with the rankings and the top-k sets
  fixed): ``N_c = sum_{i in c} y_i a_i`` with ``a_i = 1[i in model top-k] -
  1[i in historical top-k]`` and ``D_c = sum_{i in c} y_i``.  This **conditions on
  the top-k sets**; it ignores the variability of the boundary and of
  ``k = ceil(0.05 n)`` across samples.  The only procedure that recomputes
  ranking, capacity, ties and the denominator in every replicate is the person-level
  Rao-Wu procedure of Phase 2C (:func:`healthcare_cost.inference.confirmatory.
  evaluate_psu_robustness`); the aggregate procedures here are approximations whose
  adequacy is itself a validation question.

Candidates
----------
``lin_t``    linearized (Taylor) stratified-PSU variance with a Student-t
             reference on the design degrees of freedom ``C - L``  (candidate B).
``wild``     null-imposed stratified wild-cluster multiplier (Rademacher) on
             stratum-centered PSU scores, unstudentized (candidate C).
``wild_t``   the same, studentized per replicate (candidate C, bootstrap-t).
``rw_obs``   Rao-Wu PSU bootstrap, deviations centered at the observed
             statistic (the Phase 2C robustness convention).
``rw_mean``  Rao-Wu PSU bootstrap, deviations centered at the replicate mean
             (candidate A, "improved null centering").

All p-values are one-sided for ``theta > 0``.  Singleton strata are handled by the
frozen ``average`` lonely-PSU convention: contributions are inflated by
``L / (L - L_s)`` (never assigned zero silently); if every stratum is a singleton
the procedures raise.  Nothing here uses survey weights (estimand A).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

from healthcare_cost.inference.bootstrap import (
    ranking_order,
    rao_wu_multiplier_chunks,
)
from healthcare_cost.inference.lonely_psu import lonely_scale_factor

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

METHODS: Final = ("lin_t", "wild", "wild_t", "rw_obs", "rw_mean")
CAPACITY_FRACTION: Final = Fraction(1, 20)


# ----------------------------------------------------------------- special functions
def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (modified Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 400):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return h


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """``I_x(a, b)`` for ``a, b > 0`` and ``0 <= x <= 1``."""
    if not (a > 0 and b > 0) or not 0.0 <= x <= 1.0:
        raise ValueError("require a, b > 0 and 0 <= x <= 1")
    if x in (0.0, 1.0):
        return x
    log_front = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    front = math.exp(log_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def student_t_sf(t: float, df: float) -> float:
    """Upper-tail probability ``P(T > t)`` of Student's t with ``df`` d.o.f."""
    if not (math.isfinite(df) and df > 0):
        raise ValueError("df must be positive and finite")
    if math.isnan(t):
        raise ValueError("t must not be NaN")
    if math.isinf(t):
        return 0.0 if t > 0 else 1.0
    tail = 0.5 * regularized_incomplete_beta(df / 2.0, 0.5, df / (df + t * t))
    return tail if t > 0 else 1.0 - tail


# ----------------------------------------------------------------------- structure
@dataclass(frozen=True)
class SurveyStructure:
    """PSUs ordered by stratum, with the person-to-PSU map and lonely handling."""

    psu_of_person: IntArray
    stratum_of_psu: IntArray
    n_psu_in_stratum: IntArray
    starts: IntArray
    lonely_scale: float
    n_lonely: int

    @property
    def n_psus(self) -> int:
        return int(self.stratum_of_psu.size)

    @property
    def n_strata(self) -> int:
        return int(self.n_psu_in_stratum.size)

    @property
    def design_df(self) -> int:
        """Design degrees of freedom: PSUs minus strata."""
        return self.n_psus - self.n_strata


def build_structure(stratum: ArrayLike, psu: ArrayLike) -> SurveyStructure:
    """Structure from per-person stratum and PSU labels (PSU ids are cell labels)."""
    s = np.asarray(stratum)
    p = np.asarray(psu)
    if s.ndim != 1 or s.shape != p.shape or s.size == 0:
        raise ValueError("stratum and psu must be non-empty 1-D arrays of equal length")
    cells = np.char.add(np.char.add(s.astype(str), "\x1f"), p.astype(str))
    unique_cells, inverse = np.unique(cells, return_inverse=True)
    stratum_labels = np.array([c.split("\x1f")[0] for c in unique_cells])
    strata_unique, stratum_index = np.unique(stratum_labels, return_inverse=True)
    perm = np.argsort(stratum_index, kind="stable")
    rank = np.empty(perm.size, dtype=np.int64)
    rank[perm] = np.arange(perm.size)
    stratum_of_psu = stratum_index[perm].astype(np.int64)
    counts = np.bincount(stratum_of_psu, minlength=strata_unique.size).astype(np.int64)
    starts = np.r_[0, np.cumsum(counts)[:-1]].astype(np.int64)
    return SurveyStructure(
        psu_of_person=rank[inverse].astype(np.int64),
        stratum_of_psu=stratum_of_psu,
        n_psu_in_stratum=counts,
        starts=starts,
        lonely_scale=lonely_scale_factor(counts.tolist()),
        n_lonely=int(np.count_nonzero(counts == 1)),
    )


def psu_totals(structure: SurveyStructure, values: ArrayLike) -> FloatArray:
    v = np.asarray(values, dtype=np.float64)
    if v.shape != structure.psu_of_person.shape:
        raise ValueError("values must have one entry per person")
    return np.bincount(structure.psu_of_person, weights=v, minlength=structure.n_psus)


# --------------------------------------------------------------- statistic builders
def mse_difference_totals(
    structure: SurveyStructure,
    y: ArrayLike,
    pred_comparator: ArrayLike,
    pred_candidate: ArrayLike,
) -> tuple[FloatArray, FloatArray]:
    """``(N_c, D_c)`` for ``theta = MSE_comparator - MSE_candidate``."""
    yv = np.asarray(y, dtype=np.float64)
    d = (yv - np.asarray(pred_comparator, dtype=np.float64)) ** 2 - (
        yv - np.asarray(pred_candidate, dtype=np.float64)
    ) ** 2
    return psu_totals(structure, d), psu_totals(structure, np.ones(yv.size))


def top_k_membership(score: ArrayLike, fraction: Fraction) -> FloatArray:
    """0/1 membership of the top ``k = ceil(fraction * n)`` (ties by index)."""
    s = np.asarray(score, dtype=np.float64)
    k = -(-fraction.numerator * s.size // fraction.denominator)
    member = np.zeros(s.size, dtype=np.float64)
    member[ranking_order(s)[:k]] = 1.0
    return member


def capture_difference_totals(
    structure: SurveyStructure,
    y: ArrayLike,
    historical_score: ArrayLike,
    model_score: ArrayLike,
    *,
    fraction: Fraction = CAPACITY_FRACTION,
) -> tuple[FloatArray, FloatArray]:
    """``(N_c, D_c)`` for ``theta = capture_model - capture_historical`` (sets fixed)."""
    yv = np.asarray(y, dtype=np.float64)
    if np.any(yv < 0):
        raise ValueError("y must be nonnegative")
    a = top_k_membership(model_score, fraction) - top_k_membership(
        historical_score, fraction
    )
    return psu_totals(structure, yv * a), psu_totals(structure, yv)


# ----------------------------------------------------------------------- variances
def stratified_sum_of_squares(
    scores: FloatArray, structure: SurveyStructure
) -> FloatArray:
    """``sum_h n_h/(n_h-1) sum_j (z_hj - zbar_h)^2`` times the lonely inflation.

    ``scores`` has PSUs on the last axis (ordered by stratum); leading axes are
    replicates.  Singleton strata contribute zero here and are covered by the
    ``L/(L - L_s)`` average-rule inflation.
    """
    n = structure.n_psu_in_stratum
    sums = np.add.reduceat(scores, structure.starts, axis=-1)
    centered = scores - np.repeat(sums / n, n, axis=-1)
    ss = np.add.reduceat(centered**2, structure.starts, axis=-1)
    factor = np.where(n > 1, n / np.maximum(n - 1, 1), 0.0)
    return (ss * factor).sum(axis=-1) * structure.lonely_scale


def ratio_scores(
    n_totals: FloatArray, d_totals: FloatArray, theta: float
) -> FloatArray:
    return (n_totals - theta * d_totals) / d_totals.sum()


def observed_ratio(n_totals: FloatArray, d_totals: FloatArray) -> float:
    denominator = float(d_totals.sum())
    if denominator <= 0:
        raise ValueError("denominator total must be positive")
    return float(n_totals.sum()) / denominator


# --------------------------------------------------------------------------- tests
def p_linearized_t(
    n_totals: FloatArray, d_totals: FloatArray, structure: SurveyStructure
) -> float:
    theta = observed_ratio(n_totals, d_totals)
    v = float(
        stratified_sum_of_squares(ratio_scores(n_totals, d_totals, theta), structure)
    )
    if not v > 0:
        return 1.0 if theta <= 0 else 0.0
    return student_t_sf(theta / math.sqrt(v), structure.design_df)


def _null_scores(
    n_totals: FloatArray, d_totals: FloatArray, structure: SurveyStructure
) -> FloatArray:
    """Restricted (``theta = 0``) PSU scores centered within strata (unscaled)."""
    r = n_totals / d_totals.sum()
    n = structure.n_psu_in_stratum
    sums = np.add.reduceat(r, structure.starts)
    return r - np.repeat(sums / n, n)


def p_wild(
    n_totals: FloatArray,
    d_totals: FloatArray,
    structure: SurveyStructure,
    rng: np.random.Generator,
    n_replicates: int,
    *,
    studentize: bool,
) -> float:
    """Null-imposed stratified Rademacher wild-cluster bootstrap p-value."""
    theta = observed_ratio(n_totals, d_totals)
    centered = _null_scores(n_totals, d_totals, structure)
    n = structure.n_psu_in_stratum
    scale = np.repeat(np.where(n > 1, np.sqrt(n / np.maximum(n - 1, 1)), 0.0), n)
    inflation = math.sqrt(structure.lonely_scale)
    v = rng.integers(0, 2, size=(n_replicates, structure.n_psus)).astype(np.float64)
    v = 2.0 * v - 1.0
    t_star = inflation * (v @ (centered * scale))
    if not studentize:
        exceed = int(np.count_nonzero(t_star >= theta))
        return (1 + exceed) / (n_replicates + 1)
    v_obs = float(
        stratified_sum_of_squares(ratio_scores(n_totals, d_totals, theta), structure)
    )
    if not v_obs > 0:
        return 1.0 if theta <= 0 else 0.0
    se_star = np.sqrt(stratified_sum_of_squares(v * centered, structure))
    with np.errstate(divide="ignore", invalid="ignore"):
        t_boot = np.where(se_star > 0, t_star / se_star, np.inf)
    exceed = int(np.count_nonzero(t_boot >= theta / math.sqrt(v_obs)))
    return (1 + exceed) / (n_replicates + 1)


def p_rao_wu(
    n_totals: FloatArray,
    d_totals: FloatArray,
    structure: SurveyStructure,
    n_replicates: int,
    seed: int,
    *,
    center: str,
) -> float:
    """Rao-Wu PSU bootstrap p-value; ``center`` is ``"observed"`` or ``"mean"``."""
    if center not in {"observed", "mean"}:
        raise ValueError("center must be 'observed' or 'mean'")
    theta = observed_ratio(n_totals, d_totals)
    multipliers = np.vstack(
        list(
            rao_wu_multiplier_chunks(
                structure.stratum_of_psu, n_replicates, seed=seed, chunk=500
            )
        )
    )
    denominator = multipliers @ d_totals
    valid = denominator > 0
    theta_star = np.where(
        valid, (multipliers @ n_totals) / np.where(valid, denominator, 1), 0.0
    )
    reference = theta if center == "observed" else float(theta_star.mean())
    deviation = math.sqrt(structure.lonely_scale) * (theta_star - reference)
    exceed = int(np.count_nonzero(deviation >= theta))
    return (1 + exceed) / (n_replicates + 1)


def p_values_for(
    n_totals: FloatArray,
    d_totals: FloatArray,
    structure: SurveyStructure,
    *,
    n_replicates: int,
    seed: int,
    methods: tuple[str, ...] = METHODS,
) -> dict[str, float]:
    """All requested candidate p-values for one ratio statistic."""
    unknown = set(methods) - set(METHODS)
    if unknown:
        raise ValueError(f"unknown methods: {sorted(unknown)}")
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 7])))
    out: dict[str, float] = {}
    for m in methods:
        if m == "lin_t":
            out[m] = p_linearized_t(n_totals, d_totals, structure)
        elif m == "wild":
            out[m] = p_wild(
                n_totals, d_totals, structure, rng, n_replicates, studentize=False
            )
        elif m == "wild_t":
            out[m] = p_wild(
                n_totals, d_totals, structure, rng, n_replicates, studentize=True
            )
        elif m == "rw_obs":
            out[m] = p_rao_wu(
                n_totals, d_totals, structure, n_replicates, seed, center="observed"
            )
        else:
            out[m] = p_rao_wu(
                n_totals, d_totals, structure, n_replicates, seed, center="mean"
            )
    return out


# ------------------------------------------------------------- Monte Carlo summaries
def wilson_interval(
    successes: int, n: int, z: float = 1.959963984540054
) -> tuple[float, float]:
    """Wilson 95% interval for a binomial proportion."""
    if n < 1 or not 0 <= successes <= n:
        raise ValueError("require 0 <= successes <= n and n >= 1")
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def rate_summary(flags: ArrayLike) -> dict[str, float]:
    """Rejection rate with Monte Carlo standard error and Wilson 95% interval."""
    f = np.asarray(flags, dtype=bool)
    n = int(f.size)
    k = int(f.sum())
    lo, hi = wilson_interval(k, n)
    p = k / n
    return {
        "rate": p,
        "n": n,
        "mc_se": math.sqrt(p * (1 - p) / n),
        "wilson_low": lo,
        "wilson_high": hi,
    }


def holm_rejections(p_matrix: ArrayLike, alpha: float = 0.05) -> NDArray[np.bool_]:
    """Row-wise Holm step-down rejections for a ``(n_sims, m)`` p-value matrix."""
    p = np.asarray(p_matrix, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] < 1 or np.any((p < 0) | (p > 1)) or np.isnan(p).any():
        raise ValueError("p_matrix must be a (n, m) array of p-values in [0, 1]")
    n, m = p.shape
    order = np.argsort(p, axis=1, kind="stable")
    sorted_p = np.take_along_axis(p, order, axis=1)
    adjusted = np.minimum(1.0, sorted_p * (m - np.arange(m))[None, :])
    adjusted = np.maximum.accumulate(adjusted, axis=1)
    reject_sorted = adjusted <= alpha
    reject = np.zeros((n, m), dtype=bool)
    np.put_along_axis(reject, order, reject_sorted, axis=1)
    return reject


def familywise_error(
    p_matrix: ArrayLike, true_null: ArrayLike, alpha: float = 0.05
) -> dict[str, float]:
    """P(at least one Holm rejection among the true nulls), with MC uncertainty."""
    mask = np.asarray(true_null, dtype=bool)
    p = np.asarray(p_matrix, dtype=np.float64)
    if mask.shape != (p.shape[1],):
        raise ValueError("true_null must have one entry per hypothesis")
    if not mask.any():
        raise ValueError("no true null hypothesis: familywise error is undefined")
    reject = holm_rejections(p, alpha)
    return rate_summary(reject[:, mask].any(axis=1))

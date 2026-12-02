"""The pre-specified confirmatory family H1-H4 on frozen predictions.

Frozen conventions (see ``configs/research_specification_v1.json``):

* effect sizes: H1-H3 ``RMSE_baseline - RMSE_candidate``; H4
  ``capture_model - capture_historical``; positive = improvement;
* one-sided alternatives ``theta > 0``;
* **test statistics**: H1-H3 are tested on the paired squared-error differential
  ``MSE_baseline - MSE_candidate`` (same hypothesis as the RMSE difference
  because ``sign(MSE_b - MSE_c) = sign(RMSE_b - RMSE_c)``), H4 on the capture
  difference; both with the *centered* (shift) cluster bootstrap, because the
  synthetic validation found the bootstrap-t and the RMSE-difference shift test
  anti-conservative with heavy-tailed outcomes (see the validation report);
* all four hypotheses share one set of household resamples (joint, paired);
* family-wise control: Holm at alpha = 0.05 on the four one-sided p-values;
* reported intervals: two-sided 95% *marginal percentile* intervals of the
  effect size, **unadjusted for multiplicity** (they can disagree with the
  Holm decisions and must be labeled as such).

No function here reads data; it consumes arrays supplied by the caller.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from numpy.typing import ArrayLike

from healthcare_cost.inference.bootstrap import (
    BOOTSTRAP_SEED,
    H4_CAPACITY_FRACTION,
    N_FINAL_REPLICATES,
    ClusterIndex,
    Statistic,
    capture_difference_statistic,
    centered_p_value,
    collect_draws,
    household_multiplier_chunks,
    mse_difference_statistic,
    percentile_interval,
    rao_wu_multiplier_chunks,
    rmse_difference_statistic,
)
from healthcare_cost.inference.lonely_psu import lonely_scale_factor
from healthcare_cost.inference.multiplicity import holm_adjust

HYPOTHESES = ("H1", "H2", "H3", "H4")
ALPHA = 0.05


@dataclass(frozen=True)
class FamilyInputs:
    """Frozen predictions and cluster labels for one evaluation sample."""

    y: ArrayLike
    household: Sequence[str]
    h1: tuple[ArrayLike, ArrayLike]  # (without prior-year block, with block)
    h2: tuple[ArrayLike, ArrayLike]  # (linear benchmark, selected actuarial)
    h3: tuple[ArrayLike, ArrayLike]  # (selected actuarial, selected nonlinear)
    h4: tuple[ArrayLike, ArrayLike]  # (prior-year ranking, model ranking)


@dataclass(frozen=True)
class FamilyHypothesis:
    name: str
    effect: float
    effect_label: str
    p_value: float
    holm_adjusted_p: float
    reject_holm: bool
    interval_unadjusted_95: tuple[float, float]
    interval_method: str
    test_statistic: str
    zero_total_replicates: int


def evaluate_confirmatory_family(
    inputs: FamilyInputs,
    *,
    n_replicates: int = N_FINAL_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
    fraction: Fraction = H4_CAPACITY_FRACTION,
    alpha: float = ALPHA,
) -> dict[str, FamilyHypothesis]:
    idx = ClusterIndex(list(inputs.household))
    statistics: dict[str, Statistic] = {}
    for name in ("H1", "H2", "H3"):
        base, cand = getattr(inputs, name.lower())
        statistics[f"{name}:effect"] = rmse_difference_statistic(
            idx, inputs.y, base, cand
        )
        statistics[f"{name}:test"] = mse_difference_statistic(idx, inputs.y, base, cand)
    hist, model = inputs.h4
    h4 = capture_difference_statistic(idx, inputs.y, model, hist, fraction=fraction)
    statistics["H4:effect"] = h4
    statistics["H4:test"] = h4
    observed_multiplier = np.ones((1, idx.n_clusters), dtype=np.int64)
    observed = {k: s(observed_multiplier) for k, s in statistics.items()}
    draws = collect_draws(
        household_multiplier_chunks(idx.n_clusters, n_replicates, seed=seed),
        statistics,
    )
    p_values = {
        name: centered_p_value(
            float(observed[f"{name}:test"].theta[0]), draws[f"{name}:test"].theta
        )
        for name in HYPOTHESES
    }
    adjusted = holm_adjust(p_values)
    out: dict[str, FamilyHypothesis] = {}
    for name in HYPOTHESES:
        effect_key = f"{name}:effect"
        out[name] = FamilyHypothesis(
            name=name,
            effect=float(observed[effect_key].theta[0]),
            effect_label=(
                "capture_model - capture_historical"
                if name == "H4"
                else "RMSE_baseline - RMSE_candidate"
            ),
            p_value=p_values[name],
            holm_adjusted_p=adjusted[name],
            reject_holm=adjusted[name] <= alpha,
            interval_unadjusted_95=percentile_interval(draws[effect_key].theta, 0.95),
            interval_method="percentile (marginal, unadjusted)",
            test_statistic=(
                "capture difference" if name == "H4" else "MSE_baseline - MSE_candidate"
            ),
            zero_total_replicates=int(np.count_nonzero(draws[effect_key].zero_total)),
        )
    return out


def family_p_values(results: Mapping[str, FamilyHypothesis]) -> dict[str, float]:
    return {name: r.p_value for name, r in results.items()}


@dataclass(frozen=True)
class PsuDesign:
    """Stratum and PSU labels, one per person (same order as ``FamilyInputs``)."""

    stratum: Sequence[str]
    psu: Sequence[str]


@dataclass(frozen=True)
class PsuRobustness:
    """Stratum-aware PSU-level robustness result for one hypothesis.

    This is a *robustness check*, not a design-based variance estimator for the
    confirmatory decision: it resamples PSUs within strata (Rao-Wu rescaling) and
    treats frozen predictions as fixed; weights are not used; singleton strata
    are held fixed and the replicate deviations are inflated by the average-rule
    factor ``sqrt(L / (L - L_s))``.
    """

    name: str
    p_value: float
    holm_adjusted_p: float
    reject_holm: bool
    sd_replicates: float
    n_strata: int
    n_lonely_strata: int
    deviation_scale: float


def evaluate_psu_robustness(
    inputs: FamilyInputs,
    design: PsuDesign,
    *,
    n_replicates: int = N_FINAL_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
    fraction: Fraction = H4_CAPACITY_FRACTION,
    alpha: float = ALPHA,
) -> dict[str, PsuRobustness]:
    """Rao-Wu PSU-within-stratum robustness analysis of the same four tests."""
    y = np.asarray(inputs.y, dtype=np.float64)
    if len(design.stratum) != y.size or len(design.psu) != y.size:
        raise ValueError("design labels must have one entry per person")
    cell = [f"{s}\x1f{p}" for s, p in zip(design.stratum, design.psu, strict=True)]
    idx = ClusterIndex(cell)
    stratum_of_cluster = np.array([str(label).split("\x1f")[0] for label in idx.labels])
    psus_per_stratum = [
        int(np.count_nonzero(stratum_of_cluster == s))
        for s in np.unique(stratum_of_cluster)
    ]
    scale = lonely_scale_factor(psus_per_stratum) ** 0.5
    n_lonely = sum(1 for c in psus_per_stratum if c == 1)

    statistics: dict[str, Statistic] = {}
    for name in ("H1", "H2", "H3"):
        base, cand = getattr(inputs, name.lower())
        statistics[name] = mse_difference_statistic(idx, y, base, cand)
    hist, model = inputs.h4
    statistics["H4"] = capture_difference_statistic(
        idx, y, model, hist, fraction=fraction
    )
    observed_multiplier = np.ones((1, idx.n_clusters), dtype=np.float64)
    observed = {k: s(observed_multiplier) for k, s in statistics.items()}
    draws = collect_draws(
        rao_wu_multiplier_chunks(stratum_of_cluster, n_replicates, seed=seed),
        statistics,
    )
    p_values = {
        name: centered_p_value(
            float(observed[name].theta[0]), draws[name].theta, deviation_scale=scale
        )
        for name in HYPOTHESES
    }
    adjusted = holm_adjust(p_values)
    return {
        name: PsuRobustness(
            name=name,
            p_value=p_values[name],
            holm_adjusted_p=adjusted[name],
            reject_holm=adjusted[name] <= alpha,
            sd_replicates=float(np.std(draws[name].theta, ddof=1) * scale),
            n_strata=len(psus_per_stratum),
            n_lonely_strata=n_lonely,
            deviation_scale=scale,
        )
        for name in HYPOTHESES
    }

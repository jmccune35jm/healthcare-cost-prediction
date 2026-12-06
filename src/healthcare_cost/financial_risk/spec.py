"""Single source of truth for the Phase 6 financial-risk protocol constants.

The protocol builder and verifier read everything from this module, so the written
protocol cannot drift from the code.  Nothing here is chosen after seeing empirical
aggregate results: every size, level, margin, attachment, replication rule and seed is
fixed from the Phase 6 prompt and from mathematical or computational arguments
(documented in ``docs/financial_risk_protocol.md``).

All dollar amounts are constant 2024 dollars.  Total expenditure is not employer-paid
claims; hypothetical populations are not insured employer groups; expected excess is a
mathematical exposure measure, not a stop-loss premium.
"""

from __future__ import annotations

import hashlib
from typing import Any, Final

PROTOCOL_ID: Final = "financial-risk-protocol-v1"
PROTOCOL_PATH: Final = "configs/financial_risk_protocol_v1.json"
DOC_PATH: Final = "docs/financial_risk_protocol.md"
TAG: Final = "financial-risk-protocol-v1"
AUTHORIZATION_PATH: Final = "configs/phase6_authorization.json"
RUNS_DIR: Final = "artifacts/financial_risk_runs"
DEFAULT_RUN_ID: Final = "phase6_run1"
PHASE5_RUN_ID: Final = "phase5_run1"

MAX_WORKERS: Final = 2
MAX_THREADS: Final = 2

# ----------------------------------------------------------------------- seeds
POPULATION_SEED: Final = 2026120601
SIM_SEED: Final = 2026120602
DEPENDENCE_SEED: Final = 2026120603
PARAMETER_SEED: Final = 2026120604
COMPOSITION_SEED: Final = 2026120605
RISK_BOOTSTRAP_SEED: Final = 2026120606
ANCHOR_BOOTSTRAP_SEED: Final = 2026120607

# ------------------------------------------------------------------ populations
SIZES: Final = (100, 500, 1000, 5000, 10000)
#: household-preserving greedy fill: households in a seeded random order are added
#: whole while they fit; a household that would overshoot the target is skipped, never
#: split; the realized size is recorded
POPULATION_RULE: Final = "household_preserving_greedy_fill_without_replacement"

# ------------------------------------------------------------------ simulation
#: one random stream per (unit, block); a block is the indivisible unit of randomness,
#: so results do not depend on how blocks are grouped into chunks
BLOCK_REPS: Final = 500
MIN_REPS: Final = 20_000
EXTENSION_REPS: Final = 20_000
#: frozen convergence rule on the base scenario of each unit: stop at the first
#: multiple of EXTENSION_REPS (starting at MIN_REPS) at which both relative standard
#: errors are met or the size-specific cap is reached (a reached cap is reported)
CONVERGENCE: Final[dict[str, Any]] = {
    "es99_relative_se": 0.02,
    "var99_relative_se": 0.015,
    "evaluated_on": "aggregate expenditure S of the base scenario",
}
MAX_REPS_BY_SIZE: Final = {
    100: 200_000,
    500: 200_000,
    1000: 200_000,
    5000: 60_000,
    10000: 40_000,
}
RISK_BOOTSTRAP_DRAWS: Final = 200
CHUNK_ELEMENTS: Final = 5_000_000  # people x replications held at once (memory bound)
VAR_LEVELS: Final = (0.95, 0.99)
ES_LEVELS: Final = (0.95, 0.99)
REPORT_QUANTILES: Final = (0.05, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
MAX_QUANTILE_LEVEL: Final = 0.99
TRACKED_PAIRS: Final = 400  # household pairs whose Pearson correlation is accumulated
EXACT_TOLERANCE: Final = 1e-9  # relative tolerance of accounting identities
ANALYTIC_MEAN_Z: Final = 5.0  # |MC mean - analytic| must be within this many MC SEs

# ------------------------------------------------------------------ financial scale
BUDGET_MARGINS: Final = (0.0, 0.05, 0.10, 0.15, 0.20)
INDIVIDUAL_ATTACHMENTS: Final = (25_000.0, 50_000.0, 100_000.0, 250_000.0)
EXPLORATORY_ATTACHMENT: Final = 250_000.0
AGGREGATE_ATTACHMENT_FRACTIONS: Final = (1.10, 1.20, 1.25, 1.50)
LEVEL_SHOCKS: Final = (0.0, 0.05, 0.10, 0.20)
FACTOR_TAUS: Final = (0.05, 0.10)
TAIL_STRESS_THRESHOLD: Final = 50_000.0
TAIL_STRESS_KAPPAS: Final = (1.25, 1.50)
HYPOTHETICAL_RHO: Final = 0.30
UNSUPPORTED_FALLBACK_RHO: Final = 0.10

# ------------------------------------------------------------ models / dependence
NATIVE_MODELS: Final = ("D2", "D1", "B1", "B0")
ANCHORED_MODELS: Final = ("D2_ols", "D2_ridge", "D1_ols", "D1_ridge")
MODEL_ROLES: Final = {
    "D2": "primary complete distributional candidate (two-part log-normal, native)",
    "D1": "alternative distributional candidate (two-part Gamma, native)",
    "B1": "mandatory baseline: prior-year grouped empirical distribution",
    "B0": "additional baseline: unconditional empirical distribution",
    "D2_ols": "mean-anchored sensitivity: D2 rescaled to original OLS predictions",
    "D2_ridge": "mean-anchored sensitivity: D2 rescaled to original ridge predictions",
    "D1_ols": "mean-anchored sensitivity: D1 rescaled to original OLS predictions",
    "D1_ridge": "mean-anchored sensitivity: D1 rescaled to original ridge predictions",
}
EXCLUDED_FROM_AGGREGATION: Final = {
    "D3_tweedie_cpg": "severe zero-mass misspecification (the implied P(Y=0) is far above the observed zero share; see reports/phase5_reconciliation.md); an empirical misspecification, not an implementation defect; historical results retained; power grid not widened; not refitted",
    "D4_hgb_quantile": "quantile-only comparator: no complete distribution is constructed from its finite quantile set",
}
DEPENDENCES: Final = ("indep", "hh_hat", "hh_hyp")
DEPENDENCE_ROLES: Final = {
    "indep": "independent expenditures (reference assumption, not an empirical description)",
    "hh_hat": "household latent-Gaussian-copula, latent correlation estimated from development out-of-fold residuals (or the labelled fallback)",
    "hh_hyp": f"household latent-Gaussian-copula with hypothetical latent correlation {HYPOTHETICAL_RHO}",
}

#: derived scenarios computed from the same simulated draws (mathematically identical
#: inputs are reused); keys are scenario ids
SCENARIO_BASE: Final = "base"


def level_id(shock: float) -> str:
    return f"level_{round(shock * 100)}"


def factor_id(tau: float) -> str:
    return f"factor_{tau:.2f}"


def tail_id(kappa: float) -> str:
    return f"tail_{kappa:.2f}"


def derived_scenarios(*, shocks: bool, tail: bool) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [{"id": SCENARIO_BASE, "kind": "level", "value": 0.0}]
    if shocks:
        out += [
            {"id": level_id(s), "kind": "level", "value": s}
            for s in LEVEL_SHOCKS
            if s > 0
        ]
        out += [{"id": factor_id(t), "kind": "factor", "value": t} for t in FACTOR_TAUS]
    if tail:
        out += [
            {"id": tail_id(k), "kind": "tail", "value": k} for k in TAIL_STRESS_KAPPAS
        ]
    return out


# ----------------------------------------------------------------- unit matrix
def _unit(
    model: str,
    dep: str,
    n: int,
    *,
    shocks: bool = False,
    tail: bool = False,
    tier: str = "core",
) -> dict[str, Any]:
    return {
        "id": f"{model}|{dep}|N{n}",
        "model": model,
        "dependence": dep,
        "n": n,
        "shocks": shocks,
        "tail": tail,
        "tier": tier,
    }


def unit_matrix() -> list[dict[str, Any]]:
    """The frozen core scenario matrix (priority order) and optional extensions."""
    units: list[dict[str, Any]] = []
    # 1. native D2 independent reference, every population size
    units += [_unit("D2", "indep", n, shocks=True, tail=True) for n in SIZES]
    # 2. native D1 and baselines, independent
    for n in (1000, 5000):
        units += [
            _unit("D1", "indep", n, tail=True),
            _unit("B1", "indep", n),
            _unit("B0", "indep", n),
        ]
    # 3. household dependence (estimated latent correlation), every size for D2
    units += [_unit("D2", "hh_hat", n, shocks=True) for n in SIZES]
    for n in (1000, 5000):
        units += [_unit("D1", "hh_hat", n), _unit("B1", "hh_hat", n)]
    units += [_unit("D2", "hh_hyp", n) for n in (1000, 5000)]
    # 8. mean-anchored model-risk sensitivities (independent)
    for n in (1000, 5000):
        units += [_unit(m, "indep", n) for m in ANCHORED_MODELS]
    # optional extensions (run only if the computational budget remains)
    units += [_unit(m, "hh_hat", 1000, tier="optional") for m in ANCHORED_MODELS]
    units += [_unit(m, "indep", 500, tier="optional") for m in ("D1", "B1", "B0")]
    return units


def core_units() -> list[dict[str, Any]]:
    return [u for u in unit_matrix() if u["tier"] == "core"]


def unit_seed(unit_id: str) -> int:
    digest = hashlib.sha256(f"{SIM_SEED}|{unit_id}".encode("ascii")).digest()
    return int.from_bytes(digest[:8], "big")


def max_reps(n: int) -> int:
    return MAX_REPS_BY_SIZE[n]


# ---------------------------------------------------------- mean anchoring rules
ANCHOR_RULES: Final[dict[str, Any]] = {
    "construction": "Y = B a Z with B ~ Bernoulli(p), a = target / (p E[Z]); for the lognormal severity m' = m + log a (sigma unchanged), for the Gamma severity scale' = a scale (shape unchanged)",
    "target_predictions": "original (uncalibrated) OLS and ridge predictions of the full-development refit; Phase 5 calibrated predictions are not used",
    "negative_or_zero_target": "target' = max(target, 0); a target' of exactly 0 gives a point mass at zero (P(Y=0)=1) and the positive-expenditure probability is NOT preserved for those persons; the share of such persons is reported",
    "denominator_floor": 1e-9,
    "denominator_rule": "if p E[Z] <= 1e-9 or any quantity is non-finite while target' > 0, the person keeps the native distribution (flagged, counted, never silently repaired); a share of such persons above 0.5% marks the construction as 'anchoring not reliable'",
    "no_arbitrary_floor": "no positive floor is imposed on targets or scale factors",
    "extreme_scale_factors": "reported (quantiles of a, shares a > 10 and a < 0.1), never capped",
    "reported_changes": [
        "predictive variance",
        "P(Y>t) tail probabilities",
        "expected excess",
        "aggregate mean",
    ],
    "coherence_check": "E[Y] equals target' for every anchored person to relative 1e-9, P(Y>=0)=1",
}

#: acceptance criteria for a mean-anchored distribution, frozen before any anchored
#: candidate is evaluated; passing makes a construction eligible for HUMAN promotion
#: review only -- no construction is promoted automatically
ANCHOR_CRITERIA: Final[dict[str, Any]] = {
    "evaluation": "primary household-grouped nested out-of-fold evaluation (phase5_run1 primary), pooled",
    "AC1_crps": "pooled CRPS may exceed the native construction of the same family by at most 2.0% (relative)",
    "AC1_max_relative_increase": 0.02,
    "AC2_coverage": "|coverage of the 90% central interval - 0.90| may exceed the native value by at most 0.02 (absolute)",
    "AC2_max_absolute_increase": 0.02,
    "AC3_mean_accuracy": "pooled RMSE of the implied mean must not exceed that of the native construction",
    "AC4_zero_mass": "|mean predicted P(Y>0) - observed share positive| must be at most 0.01",
    "AC4_max_absolute_difference": 0.01,
    "AC5_excess": "at 50,000 and 100,000 the |log(observed/expected excess)| may exceed the native value by at most log(1.25)",
    "AC5_max_log_increase": 0.22314355131420976,
    "excess_calibration_definition": "sum over persons of (y - A)+ divided by the sum over persons of E[(Y - A)+ | x]; >1 means the model understates excess",
    "event_calibration_definition": "O/E = observed event count divided by the sum of predicted probabilities; <1 means the model OVERpredicts the events",
    "outcome": "all five pass -> 'eligible for human promotion review (not promoted)'; otherwise 'retained as a model-risk sensitivity only'",
    "primary_distribution_unchanged": "D2 native remains the primary distribution regardless of the outcome",
}
ANCHOR_THRESHOLDS: Final = (25_000.0, 50_000.0, 100_000.0, 250_000.0)
ANCHOR_INTERVAL_LEVELS: Final = (0.50, 0.80, 0.90, 0.95)

# ------------------------------------------------------------ dependence estimation
DEPENDENCE_ESTIMATION: Final[dict[str, Any]] = {
    "data": "primary household-grouped nested out-of-fold predictive distributions D2 (primary) and D1 (sensitivity) of phase5_run1; every household lies in one outer fold",
    "residual": "randomized probability integral transform V = F(y-) + W (F(y) - F(y-)), W ~ Uniform(0,1) independent of everything; at y = 0 this is uniform on (0, P0); V clipped to [1e-12, 1-1e-12]; latent z = Phi^-1(V)",
    "estimator": "one-way analysis-of-variance intraclass correlation of z with households as clusters (unbalanced design), averaged over randomization replicates",
    "randomization_replicates": 10,
    "bootstrap": "household-cluster bootstrap, 500 draws; 95% percentile interval of the replicate-averaged estimator",
    "bootstrap_draws": 500,
    "support_rule": "supported if at least 500 households have two or more evaluated members and the bootstrap 95% interval is no wider than 0.10; otherwise the labelled fallback latent correlation is used",
    "min_multi_member_households": 500,
    "max_interval_width": 0.10,
    "used_value": "max(estimate, 0) of the primary D2 estimate, applied identically to D1, B1 (identical dependence across models)",
    "zero_atoms": "randomization inside the atom loses pair information, so the estimate is attenuated for persons with zero expenditure; the attenuation at the observed zero share is measured in synthetic validation and disclosed (no correction is applied)",
    "latent_vs_pearson": "the latent correlation is not the Pearson correlation of expenditures; the Pearson correlation of simulated within-household pairs is reported separately",
    "psd": "equicorrelation within household blocks: eigenvalues 1 + (m-1) rho and 1 - rho, positive definite for 0 <= rho < 1 (verified numerically)",
    "scope": "household dependence only; employer-plan correlation is not inferred from households or survey PSUs",
}

# ---------------------------------------------------- parameter / composition uncertainty
PARAMETER_UNCERTAINTY: Final[dict[str, Any]] = {
    "method": "household-cluster nonparametric bootstrap refit of the D2 two-part model (logistic and ridge on log y) on full-development rows; hyperparameters (logistic C, ridge alpha) held at their Phase 5 full-development selections; each refit predicts every development row",
    "resampling_unit": "household",
    "refits": 40,
    "functionals": "analytic (independence) expected aggregate expenditure, aggregate standard deviation and aggregate expected excess at 50,000 and 100,000 for the common populations N=1000 and N=5000, evaluated per refit",
    "not_included": "uncertainty of hyperparameter selection and of the Phase 4 mean model; the bootstrap of fixed predictions is not parameter uncertainty and is not used",
    "deferral_rule": "if the wall-clock budget is reached the refit sensitivity is reported as deferred (primary intervals then stay conditional on fitted parameters)",
}
COMPOSITION_UNCERTAINTY: Final[dict[str, Any]] = {
    "method": "household-preserving resampling of populations: independent seeded random household orders, greedy fill without replacement, analytic independence functionals of the native D2 full-development distributions",
    "compositions": 300,
    "sizes": (500, 1000, 5000),
    "functionals": "expected aggregate expenditure per person, aggregate standard deviation per person, aggregate expected excess per person at 50,000 and 100,000",
    "not_combined": "composition spread is a separate object from within-population predictive uncertainty and is never added to a simulation interval",
    "pool_limit": "the development pool has about 14.7 thousand persons: populations of 5,000 draw about a third of it and of 10,000 about two thirds, so composition replicates overlap heavily and composition spread understates what an independent population source would show; N = 10,000 is therefore not evaluated; composition spread is a lower bound for heterogeneity of populations of that size",
    "psu_aware": "not evaluated (no valid design-based method is available here)",
    "survey_sampling_uncertainty": "not estimated (estimand F)",
}

# --------------------------------------------------------- budget / limits
PLANNING_TARGET_MINUTES: Final = (60, 90)
WALL_BUDGET_MINUTES: Final = 90
MEMORY_NOTE: Final = "at most CHUNK_ELEMENTS person-replications per array (about 40 MB per float64 array); a handful of arrays are alive at once"

# ------------------------------------------------------------ interface versions
UNIT_SCHEMA: Final = "financial-risk-unit-v1"

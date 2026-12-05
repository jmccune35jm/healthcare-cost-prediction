"""Single source of truth for the Phase 5 predictive-uncertainty protocol constants.

The protocol builder and verifier read everything from this module, so the written
protocol cannot drift from the code.  Nothing here fits anything; every grid, level and
tolerance is fixed from mathematical and implementation arguments (documented in
``docs/predictive_uncertainty_protocol.md``), never from empirical performance.
"""

from __future__ import annotations

from typing import Any, Final

from healthcare_cost.modeling import spec as m4

PROTOCOL_ID: Final = "predictive-uncertainty-protocol-v1"
PROTOCOL_PATH: Final = "configs/predictive_uncertainty_protocol_v1.json"
DOC_PATH: Final = "docs/predictive_uncertainty_protocol.md"
TAG: Final = "predictive-uncertainty-protocol-v1"
AUTHORIZATION_PATH: Final = "configs/phase5_authorization.json"
RUNS_DIR: Final = "artifacts/uncertainty_runs"
DEFAULT_RUN_ID: Final = "phase5_run1"
PHASE4_RUN_ID: Final = "phase4b_run1"

MAX_WORKERS: Final = 2
MAX_THREADS: Final = 2
MODEL_SEED5: Final = 2026120505  # model seed of the Phase 5 fits
BOOTSTRAP_SEED: Final = 2026120506
BOOTSTRAP_DRAWS: Final = 500

# --------------------------------------------------------------------- scenarios
#: scenario -> Phase 4 scenario whose frozen units supply selected hyperparameters
#: and outer-refit mean predictions; families are those that scenario fitted
SCENARIOS: Final[dict[str, dict[str, Any]]] = {
    "primary": {
        "phase4_scenario": "primary",
        "fold_scheme": "household",
        "policy": "primary",
        "mean_families": ("ols", "ridge", "two_part", "tweedie", "rf", "hgb"),
        "role": "primary development evaluation (household 5-fold nested)",
    },
    "psu_grouped": {
        "phase4_scenario": "psu_grouped",
        "fold_scheme": "psu",
        "policy": "primary",
        "mean_families": ("ols", "two_part", "tweedie", "hgb"),
        "role": "sensitivity: PSU-grouped folds (restricted roster)",
    },
    "panel26_to_panel27": {
        "phase4_scenario": "panel26_to_panel27",
        "fold_scheme": "temporal",
        "policy": "primary",
        "mean_families": ("ols", "ridge", "two_part", "tweedie", "rf", "hgb"),
        "role": "sensitivity: every decision on Panel 26 only, evaluated on Panel 27",
    },
    "full_development": {
        "phase4_scenario": "full_development_selection",
        "fold_scheme": "full",
        "policy": "primary",
        "mean_families": ("ols", "ridge", "two_part", "tweedie", "rf", "hgb"),
        "role": "post-evaluation full-development candidates (in-sample, not evidence)",
    },
}
SCENARIO_ORDER: Final = (
    "primary",
    "psu_grouped",
    "panel26_to_panel27",
    "full_development",
)

# --------------------------------------------------------- mean calibration (B)
CAL_IDENTITY: Final = "identity"
CAL_MULTIPLICATIVE: Final = "multiplicative"
CAL_AFFINE: Final = "affine"
CAL_ISOTONIC: Final = "isotonic"
#: simplicity order (simplest first) -- also the tie-break order
CAL_CANDIDATES: Final = (CAL_IDENTITY, CAL_MULTIPLICATIVE, CAL_AFFINE, CAL_ISOTONIC)
#: a non-identity calibrator must lower the cross-validated MSE of the training
#: cross-fitted predictions by at least this relative amount to replace the identity
CAL_IDENTITY_TOLERANCE: Final = 0.01
CAL_SELECTION_OBJECTIVE: Final = (
    "person-pooled mean squared error of the 3-fold (inner fold ids, household "
    "groups) cross-validated calibrated cross-fitted training predictions"
)

# ------------------------------------------------------ distributional candidates
D1: Final = "D1_two_part_gamma"
D2: Final = "D2_two_part_lognormal"
D3: Final = "D3_tweedie_cpg"
D4: Final = "D4_hgb_quantile"
DIST_CANDIDATES: Final = (D1, D2, D3, D4)
COMPLETE_DISTRIBUTIONS: Final = (D1, D2, D3)
#: Phase 4 families whose *selected configuration* each candidate carries forward
CARRY_FORWARD: Final = {D1: "two_part", D2: "two_part", D3: "tweedie", D4: None}
LOGNORMAL_ALPHA_GRID: Final = (100.0, 10.0, 1.0)  # simplest (most regularised) first
QUANTILE_LEVELS: Final = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
QUANTILE_GRID: Final = (
    {"id": "q_leaves4_iter100", "max_leaf_nodes": 4, "max_iter": 100},
    {"id": "q_leaves8_iter200", "max_leaf_nodes": 8, "max_iter": 200},
)
QUANTILE_FIXED: Final = {
    "loss": "quantile",
    "learning_rate": 0.05,
    "min_samples_leaf": m4.FIXED_PARAMETERS["hgb"]["min_samples_leaf"],
    "l2_regularization": m4.FIXED_PARAMETERS["hgb"]["l2_regularization"],
    "max_bins": m4.FIXED_PARAMETERS["hgb"]["max_bins"],
    "early_stopping": False,
    "preprocessing_kind": "tree",
}
SELECTION_OBJECTIVES: Final = {
    D1: "none (Phase 4 two-part configuration carried forward); dispersion estimated",
    D2: "inner 3-fold mean CRPS of the two-part log-normal predictive distribution",
    D3: "none (Phase 4 Tweedie configuration carried forward); dispersion estimated",
    D4: "inner 3-fold mean pinball loss averaged over the eight quantile levels",
}
#: dispersion estimators (training data only; degrees of freedom = design columns + 1)
DISPERSION: Final = {
    D1: "Pearson sum((y - mu)^2 / mu^2) / (n_positive - p) on training positives",
    D2: "residual variance of log y on training positives with ridge effective df",
    D3: "Pearson sum((y - mu)^2 / mu^power) / (n - p) on training rows",
}

# ------------------------------------------------------- intervals / high cost / tail
INTERVAL_LEVELS: Final = (0.50, 0.80, 0.90, 0.95)
INTERVAL_LEVELS_QUANTILE_MODEL: Final = (0.50, 0.80, 0.90)  # 0.95 needs 0.025/0.975
HIGH_COST_THRESHOLDS: Final = (25_000.0, 50_000.0, 100_000.0)
HIGH_COST_TRAINING_PERCENTILE: Final = 0.95
CAPACITY_FRACTIONS: Final = (0.01, 0.05, 0.10)
TAIL_LEVELS: Final = (0.90, 0.95, 0.99)
EXPECTED_SHORTFALL_LEVELS: Final = (0.95, 0.99)
PRIOR_YEAR_EDGES: Final = (0.0, 500.0, 2000.0, 10000.0)  # baseline B1 groups
COVERAGE_GROUP_QUANTILES: Final = 5  # predicted-mean quintiles
BASELINES: Final = ("B0_training_marginal", "B1_prior_year_group_empirical")

# -------------------------------------------------------------------- fit budget
#: per-fit seconds (Phase 4B recorded compute / fits by family) are used only for the
#: planning estimate; Phase 5 never changes a grid because of time
PLANNING_TARGET_MINUTES: Final = (60, 90)


def model_seed5(outer: int, slot: int) -> int:
    return (MODEL_SEED5 + 100_003 * outer + 10_007 * slot) % (2**31 - 1)


def units_for(scenario: str) -> list[str]:
    """Unit names of one scenario: one calibration unit per family, one per candidate."""
    return [f"cal_{f}" for f in SCENARIOS[scenario]["mean_families"]] + [
        f"dist_{d}" for d in DIST_CANDIDATES
    ]

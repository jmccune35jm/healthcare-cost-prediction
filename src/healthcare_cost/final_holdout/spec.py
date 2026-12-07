"""Single source of truth for the Phase 7A final-holdout protocol constants.

The protocol builder and verifier read everything from here, so the written protocol
cannot drift from the code.  Nothing here reads data.  Every definition below is
inherited from a frozen record (research specification v1, amendments 001 and 002, the
Phase 4, 5 and 6 protocols) or is a mechanical implementation choice documented in
``docs/final_holdout_protocol.md``; none was chosen after seeing any holdout result
(no holdout record has ever been parsed).
"""

from __future__ import annotations

from typing import Any, Final

PROTOCOL_ID: Final = "final-holdout-protocol-v1"
PROTOCOL_PATH: Final = "configs/final_holdout_protocol_v1.json"
DOC_PATH: Final = "docs/final_holdout_protocol.md"
MANIFEST_PATH: Final = "configs/final_model_artifact_manifest.json"
CHECKLIST_PATH: Final = "docs/final_holdout_execution_checklist.md"
AUTH_TEMPLATE_PATH: Final = "configs/final_holdout_authorization_template.json"
AUTHORIZATION_PATH: Final = "configs/phase7_authorization.json"  # must NOT exist in 7A
PROPOSED_CHECKLIST_PATH: Final = "docs/phase7_proposed_holdout_checklist.md"
SYNTHETIC_REPORT_PATH: Final = "reports/final_holdout_synthetic_validation.json"
PREFLIGHT_PATH: Final = "reports/phase7a_preflight.json"
RECONCILIATION_PATH: Final = "reports/phase7a_reconciliation.json"
AMENDMENT_PROPOSAL_PATH: Final = "docs/research_spec_amendment_003_proposal.md"
TAG: Final = "final-holdout-protocol-v1"
RUNS_DIR: Final = "artifacts/final_holdout_runs"
FITTED_DIR: Final = "artifacts/final_models"
PHASE6_CHECKPOINT: Final = "3930552"
PHASE6_TREE: Final = "8df21b1"
LOCK_DATE: Final = "2026-12-06"

MAX_WORKERS: Final = 2
MAX_THREADS: Final = 2

# ------------------------------------------------------------------------ the holdout
HOLDOUT_SOURCE: Final = "HC-257"
HOLDOUT_PANEL: Final = 28
HOLDOUT_YEARS: Final = (2023, 2024)
HOLDOUT_ARCHIVE: Final[dict[str, Any]] = {
    "path": "data/raw/meps/h257/h257dat.zip",
    "sha256": "07727bb87e8400cbf735ee539b738e5eee668ebe010668f3eb3031561b526cb8",
    "size_bytes": 4593805,
    "member": "h257.dat",
    "member_size_bytes": 72244696,
    "member_crc32": "6e3d8b39",
    "layout_file": "data/raw/meps/h257/h257su.txt",
    "layout_file_sha256": (
        "b5ad465bec26b94fe3df9b1f25923208a4f2a85afedb1695997193ffa5f15c74"
    ),
    "extract_destination": "data/processed/meps_holdout/h257",
}
#: fields the predictor stage may never read (the second-year outcomes)
OUTCOME_FIELDS: Final = ("TOTEXPY2", "TOTPRVY2")
#: fields read in the predictor stage that are not model inputs (cohort and design)
STRUCTURE_FIELDS: Final = (
    "DUID",
    "YEARIND",
    "ALL5RDS",
    "DIED",
    "ENTRSRVY",
    "LONGWT",
    "VARSTR",
    "VARPSU",
    "TOTEXPY1",
    "PRVEVY1",
)

# ------------------------------------------------------------- final fitted procedures
#: role -> (policy, family, selected configuration id).  The configurations are the
#: accepted full-development selections (reports/model_development.json) and are
#: verified against the stored Phase 4 units by the artifact manifest builder.
PROCEDURES: Final[dict[str, dict[str, str]]] = {
    "primary_ols": {
        "policy": "primary",
        "family": "ols",
        "config": "ols|",
        "stage": "overall (H4 candidate, traditional full-feature)",
    },
    "traditional_reduced": {
        "policy": "no_prior_year_expenditure",
        "family": "ols",
        "config": "ols|",
        "stage": "H1 comparator (traditional, 35 predictors)",
    },
    "actuarial": {
        "policy": "primary",
        "family": "tweedie",
        "config": "tweedie|alpha=1.0,power=1.1",
        "stage": "actuarial (H2 candidate, H3 comparator)",
    },
    "nonlinear": {
        "policy": "primary",
        "family": "hgb",
        "config": "hgb|loss=poisson,max_leaf_nodes=8,learning_rate=0.03,max_iter=300",
        "stage": "nonlinear (H3 candidate)",
    },
    "ridge": {
        "policy": "primary",
        "family": "ridge",
        "config": "ridge|alpha=1000.0",
        "stage": "stabilized descriptive mean candidate (never confirmatory)",
    },
}
#: Phase 4 unit directories (scenario, family) holding each role's accepted selection
PHASE4_UNITS: Final = {
    "primary_ols": ("full_development_selection", "ols"),
    "traditional_reduced": ("full_development_h1_reduced", "ols"),
    "actuarial": ("full_development_selection", "tweedie"),
    "nonlinear": ("full_development_selection", "hgb"),
    "ridge": ("full_development_selection", "ridge"),
}
#: distribution candidates carried forward with the Phase 4 full-development selection
DISTRIBUTION_CARRY: Final = {"two_part": "two_part|C=0.1,alpha=1.0"}
PHASE4_RUN_ID: Final = "phase4b_run1"
PHASE5_RUN_ID: Final = "phase5_run1"
FULL_SCHEME: Final = "full"
FEATURE_POLICY_COUNTS: Final = {"primary": 54, "no_prior_year_expenditure": 35}

# ----------------------------------------------------------------------- hypotheses
HYPOTHESES: Final[dict[str, dict[str, Any]]] = {
    "H1": {
        "status": "confirmatory (formal inference conditional on C1-C9)",
        "baseline": "traditional_reduced",
        "candidate": "primary_ols",
        "question": "incremental predictive value of access to prior-year expenditure "
        "information under the approved traditional model-selection procedure",
    },
    "H2": {
        "status": "confirmatory (formal inference conditional on C1-C9)",
        "baseline": "primary_ols",
        "candidate": "actuarial",
        "question": "selected actuarial procedure against the predefined OLS comparator",
    },
    "H3": {
        "status": "confirmatory (formal inference conditional on C1-C9)",
        "baseline": "actuarial",
        "candidate": "nonlinear",
        "question": "selected nonlinear procedure against the selected actuarial "
        "procedure",
    },
    "H4": {
        "status": "descriptive (placeholder p = 1 in the Holm family; never tested)",
        "baseline": "prior_year_ranking",
        "candidate": "primary_ols",
        "question": "predictive ranking of the frozen overall conditional-mean "
        "procedure against ranking by historical (prior-year) expenditure",
    },
    "H5": {
        "status": "descriptive",
        "baseline": None,
        "candidate": "primary_ols",
        "question": "aggregate expenditure forecasting accuracy (aggregate relative "
        "error and observed/expected)",
    },
}
EFFECT_DEFINITION: Final = (
    "RMSE_baseline - RMSE_candidate (positive favors the candidate)"
)
TEST_STATISTIC: Final = (
    "theta = MSE_baseline - MSE_candidate = sum_c N_c / sum_c D_c, N_c = sum over "
    "persons in PSU c of (e_baseline^2 - e_candidate^2), D_c = persons in PSU c"
)
CAPTURE_FRACTIONS: Final = {"top_5pct": 0.05, "top_1pct": 0.01, "top_10pct": 0.10}
PRINCIPAL_CAPACITY: Final = "top_5pct"
BOOTSTRAP_REPLICATES: Final = 20_000  # descriptive robustness (spec D4, amendment 001)

# --------------------------------------------------------------------------- money
FIXED_THRESHOLDS: Final = (25_000.0, 50_000.0, 100_000.0)
EXPLORATORY_ATTACHMENT: Final = 250_000.0
ATTACHMENTS: Final = (*FIXED_THRESHOLDS, EXPLORATORY_ATTACHMENT)
PERCENTILE_LEVEL: Final = 0.95
THRESHOLD_CONVENTION: Final = (
    "lower empirical quantile (Hyndman-Fan type 1), x_(ceil(0.95 n)) of full-"
    "development TOTEXPY2 in constant 2024 dollars; event is y >= threshold"
)
COMPLETE_DISTRIBUTIONS: Final = ("D2_two_part_lognormal", "D1_two_part_gamma")
DIAGNOSTIC_DISTRIBUTIONS: Final = ("D3_tweedie_cpg",)
QUANTILE_ONLY_DISTRIBUTIONS: Final = ("D4_hgb_quantile",)

# ---------------------------------------------------------------- disclosure / safety
MIN_CELL: Final = 11
MIN_GROUP: Final = 100
MAX_PREDICTION_FACTOR: Final = 10.0  # frozen Phase 4 explosion factor
OUTPUT_DIR_NAME: Final = "final_outputs"

# ------------------------------------------------------------------ lifecycle states
STATES: Final = (
    "SEALED",
    "AUTHORIZED",
    "ARCHIVE_VERIFIED",
    "EXTRACTED",
    "PREDICTORS_READ",
    "PREDICTIONS_SEALED",
    "OUTCOMES_READ",
    "EVALUATED",
    "REPORTED",
)
OPERATIONS: Final = (
    "verify_protocol_and_artifact_digests",
    "verify_explicit_human_authorization",
    "verify_hc257_archive_checksum",
    "extract_authorized_member_only",
    "structural_validation",
    "apply_frozen_eligibility_and_feature_transforms",
    "generate_and_seal_predictions_before_outcome_scoring",
    "evaluate_frozen_metrics_and_hypotheses",
    "disclosure_reviewed_aggregate_reports",
    "immutable_execution_receipts",
)
PROHIBITED_OPERATIONS: Final = (
    "refit_or_retune_any_model_using_holdout_records",
    "learn_preprocessing_from_holdout_records",
    "select_models_thresholds_calibrators_or_capacities_using_holdout_outcomes",
    "evaluate_any_unlisted_metric_as_confirmatory",
    "open_any_other_source",
    "publish_or_push",
    "report_person_level_values",
)

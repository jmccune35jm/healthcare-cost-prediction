"""Build the FROZEN research specification v1 (Phase 2C).

The builder is a pure function of committed artifacts: the proposed
specification (kept byte-for-byte), the variable registry, the aggregate cohort
counts, the synthetic inference validation report, the structural report and the
frozen statistical code.  It contains no timestamp, so rebuilding from unchanged
inputs reproduces the committed file exactly.  Nothing here reads a person-level
record, and the specification stores no empirical expenditure statistic.

This is the *initial research-design freeze*.  Model-development,
uncertainty-modeling and final-holdout details are explicitly deferred (see
``frozen_vs_deferred``); each will be frozen by its own later protocol.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from healthcare_cost.data import registry as reg
from healthcare_cost.data.acquisition import write_json_atomic
from healthcare_cost.data.cohorts import COHORT_DEFINITIONS
from healthcare_cost.data.specification import (
    FOLD_SEED,
    MODEL_SEED,
    SIMULATION_SEED,
    canonical_digest,
)
from healthcare_cost.inference.bootstrap import (
    BOOTSTRAP_SEED,
    N_FINAL_REPLICATES,
    REPLICATE_CHUNK,
)

SPEC_VERSION = "v1"
FREEZE_TAG = "research-spec-v1"
FREEZE_DATE = "2026-12-02"
PHASE_2B_CHECKPOINT = "0897a39ee73097205941ebe984de36ff7528e281"
PROPOSED_SPEC_DIGEST = (
    "a45f36c4fdc4dbf85a71f651a188b1c8669f4ae67daf7e152f60903caa9536e4"
)
OUTPUT_PATH = "configs/research_specification_v1.json"

# Files whose bytes are recorded in ``provenance`` (relative to the project root).
PROVENANCE_FILES = {
    "variable_registry": "configs/variable_registry.json",
    "data_sources": "configs/data_sources.json",
    "price_index_config": "configs/price_index.json",
    "documentation_checksums": "configs/documentation_checksums.json",
    "data_manifest": "configs/data_manifest.json",
    "research_specification_proposed": "configs/research_specification_proposed.json",
    "structural_report": "reports/structural_verification.json",
    "cohort_counts_report": "reports/cohort_counts_phase2c.json",
    "inference_synthetic_validation_report": "reports/inference_synthetic_validation.json",
    "requirements_lock": "requirements.lock",
}

# Statistical code that defines the frozen estimators; a change needs an amendment.
FROZEN_CODE_MODULES = (
    "src/healthcare_cost/data/cohorts.py",
    "src/healthcare_cost/data/households.py",
    "src/healthcare_cost/data/price_index.py",
    "src/healthcare_cost/evaluation/metrics.py",
    "src/healthcare_cost/evaluation/pooling.py",
    "src/healthcare_cost/evaluation/high_cost.py",
    "src/healthcare_cost/inference/bootstrap.py",
    "src/healthcare_cost/inference/confirmatory.py",
    "src/healthcare_cost/inference/lonely_psu.py",
    "src/healthcare_cost/inference/multiplicity.py",
)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inner_fold_seed(outer_fold: int) -> int:
    """Seed of the inner (tuning) fold assignment inside outer fold ``outer_fold``."""
    if isinstance(outer_fold, bool) or not isinstance(outer_fold, int):
        raise ValueError("outer_fold must be an integer")
    if not 0 <= outer_fold < 5:
        raise ValueError("outer_fold must be in 0..4")
    return FOLD_SEED * 10 + outer_fold


def _load(root: Path, rel: str) -> Any:
    return json.loads((root / rel).read_text(encoding="utf-8"))


def _policy_block(registry: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for policy in (
        "primary",
        "demographic_ablation",
        "no_prior_year_expenditure",
        "demographic_sensitivity",
        "condition_flag_sensitivity",
    ):
        iso = reg.verify_policy_isolation(registry, policy)
        features = list(reg.feature_set(registry, policy))
        out[policy] = {
            "n_features": len(features),
            "features": features,
            "isolation_verified": True,
            "n_unresolved_timing": iso["n_unresolved_timing"],
        }
    primary = set(out["primary"]["features"])
    for derived in ("demographic_ablation", "no_prior_year_expenditure"):
        out[derived]["removed_relative_to_primary"] = sorted(
            primary - set(out[derived]["features"])
        )
    for extended in ("demographic_sensitivity", "condition_flag_sensitivity"):
        out[extended]["added_relative_to_primary"] = sorted(
            set(out[extended]["features"]) - primary
        )
    return out


def _fairness_audit(registry: Mapping[str, Any]) -> list[str]:
    return list(reg.policy_members(registry, "fairness_audit"))


def _cohort_block(counts: Mapping[str, Any]) -> dict[str, Any]:
    pooled = counts["pooled_development"]
    persons: dict[str, int] = {}
    households: dict[str, int] = {}
    for name, entry in pooled.items():
        persons[name] = entry["persons"]
        households[name] = entry["households"]
    by_panel = {
        src: {
            "records": p["records"],
            "persons": p["cohort_persons"],
            "households": p["cohort_households"],
            "longwt_total_millions": p["cohort_longwt_total_millions"],
            "design_structure": p["cohort_design_structure"],
            "structure": p["structure"],
        }
        for src, p in counts["panels"].items()
    }
    return {
        "definitions": {
            name: dict(defn) for name, defn in sorted(COHORT_DEFINITIONS.items())
        },
        "rule_provenance": {
            "R3": "proposed (YEARIND == 1 and LONGWT > 0); every R3 person has the second-year outcome defined and a positive longitudinal weight",
            "R7": "documented AHRQ analytic example ALL5RDS == 1 or (DIED == 1 and YEARIND == 1)",
        },
        "applicability_guard": "TOTEXPY1 and TOTEXPY2 must be applicable (not a reserved code); a reserved or negative code is never recoded to zero",
        "structural_counts_pooled_development": {
            "persons": persons,
            "households": households,
            "pooled_design": {
                name: {
                    k: v for k, v in entry.items() if k not in ("persons", "households")
                }
                for name, entry in pooled.items()
            },
        },
        "structural_counts_by_panel": by_panel,
        "counts_scope": "aggregate structural counts and weight totals only; no expenditure statistic",
        "common_population_analysis": {
            "purpose": "separate the effect of the eligibility rule from the effect of the weighting estimand when A and B/C are compared",
            "populations": {
                "A_R3": "estimand A primary population",
                "BC_R7_within_R3": "estimand B/C primary population (R7 intersected with the A guards)",
                "A_not_BC": "persons in A but not in BC (R3 and not R7): reported as a structural count only",
                "BC_all5rds_sensitivity": "B/C restricted to ALL5RDS == 1 (excludes decedents); the subset that has an AHRQ-documented weighted population",
            },
            "design": "Every unweighted (A) metric is also reported on BC; every weighted (B/C) metric is also reported on A (as a descriptive sensitivity, with the A weights unchanged). Differences between A-on-A and A-on-BC isolate the eligibility effect; differences between A-on-BC and B-on-BC isolate the weighting effect.",
            "inference_scope": "no inference is attached to the cross-population comparisons",
        },
        "eligibility_conditions_verified": {
            "1_R3_requires_applicable_Y1_information_and_Y2_outcomes": "holds: the A guard requires applicable TOTEXPY1 and TOTEXPY2",
            "2_no_unnecessary_complete_case_or_all_five_round_restriction_for_A": "holds: A does not require ALL5RDS; no complete-case rule on predictors (a very large share of persons has a reserved code in at least one primary predictor, so a complete-case rule would be a large, undocumented selection)",
            "3_R7_consistent_with_documented_weighted_population": "holds with a documented limitation: AHRQ states a weighted population only for ALL5RDS == 1; R7 equals that population plus decedents observed in both years, so no external total is available for R7. BC_all5rds_sensitivity is the pre-specified check",
            "4_inapplicable_expenditure_never_zero": "holds: reserved codes are never recoded to zero and the TOTEXP applicability guard is part of the cohort definition",
            "5_future_dependent_criteria_disclosed": "holds: each cohort definition lists its future-dependent criteria",
            "6_predictor_missingness_does_not_exclude": "holds: predictor reserved codes are recoded to missing with an indicator inside the training fold; they never exclude a person",
        },
        "limitation": "All cohort rules select on presence in the second year (and R7 on later-round participation or death); estimates describe persons observed in both years, not everyone alive at a forecast origin.",
    }


def _survey_block() -> dict[str, Any]:
    return {
        "design_variables": {
            "weight": "LONGWT",
            "stratum": "VARSTR",
            "psu": "VARPSU",
            "household_key": "Pnn:DUID as text",
        },
        "pooling": {
            "decision": "D2: equal panel weighting (approved)",
            "status": "project construction; the AHRQ longitudinal documentation gives no rule for combining LONGWT across panels and none is claimed",
            "estimator_A_composite_totals": {
                "formula": "T = sum_p (1/P) sum_{i in p} LONGWT_i * x_i, P = 2 (so w_i = 0.5 * LONGWT_i)",
                "use": "population aggregates (aggregate expenditure, aggregate prediction error, weighted counts)",
                "interpretation": "average-panel total of two overlapping two-year windows; not a single calendar-year national estimate",
            },
            "estimator_B_equal_weighted_panel_means": {
                "formula": "m = (1/P) sum_p m_p, m_p = sum_{i in p} w_i x_i / sum_{i in p} w_i (weights normalized within each panel)",
                "use": "population means and mean losses (MSE, bias, rates, capture shares)",
            },
            "pooled_rmse": "sqrt((1/P) sum_p MSE_p); never the average of panel RMSEs (which is reported only as a descriptive alternative)",
            "composite_ratio_mean": "sum_p W_p m_p / sum_p W_p equals estimator B only when the panel weighted totals are equal; descriptive only",
            "proportional_weighting": "descriptive sensitivity only",
        },
        "variance_structure": {
            "shared_cells": "strata and PSUs are identified by (VARSTR, VARPSU) without a panel component, as the documentation directs for Panels 24 and later; a cell present in both panels is one shared cluster whose weighted total sums over both panels",
            "household_nesting": "no household is observed in two (VARSTR, VARPSU) cells",
        },
        "variance_by_estimand": {
            "A": "paired household-cluster bootstrap, sample-conditional; NOT a complete complex-survey variance estimator (ignores stratification, PSU clustering and weights); stratum-aware PSU-level Rao-Wu robustness required",
            "B_and_C": "secondary: design-based Taylor linearization with the lonely-PSU rule below; Rao-Wu rescaled bootstrap for ranking- or threshold-based statistics",
            "D": "simulation intervals; no standard error is reported",
        },
        "lonely_psu": {
            "decision": "D6",
            "applies_to": "secondary survey-weighted linearization variance only (not to the household bootstrap)",
            "primary_rule": "average",
            "formula": "V = sum_h V_h with V_h = n_h/(n_h - 1) * sum_j (y_hj - ybar_h)^2 for strata with n_h >= 2; each stratum with n_h == 1 contributes the mean of the contributions of the non-lonely strata",
            "sensitivity_rule": "centered: a lone PSU total is centered at the grand mean of all PSU totals, V_h = (y_h1 - ybar_grand)^2",
            "never": [
                "assume the lone PSU is a certainty unit",
                "silently assign a lonely stratum zero variance",
            ],
            "error_if_no_non_singleton_stratum": True,
            "domain_estimation": "use full-sample stratum and PSU labels; a domain with a lone PSU is flagged, not dropped",
            "guidance_status": "AHRQ's official handling of single-PSU strata was not found in the retrieved documentation; the rule is a documented project choice with a centered sensitivity, and it is not claimed to reproduce any package to the last digit",
            "compatibility": "the pooled development structure has no single-PSU stratum, so the rule is not expected to bind on development data; it matters for domains and for holdout subsets and is chosen without inspecting holdout design variables",
        },
    }


def _outcomes_block() -> dict[str, Any]:
    return {
        "primary": {
            "variable": "TOTEXPY2",
            "meaning": "total payments from all sources for care in the second calendar year (not charges, not insurer claims, not employer liability)",
            "unit": "constant 2024 US dollars",
            "reserved_codes_recoded_to_missing": [-15, -9, -8, -7, -1],
            "applicability": "any negative value is inapplicable and never zero",
        },
        "secondary_exploratory": {
            "decision": "D3",
            "variable": "TOTPRVY2",
            "meaning": "amount paid by private insurance in the second year; not insurer liability or claims cost",
            "population": "primary cohort restricted to PRVEVY1 == 1 (any private insurance at any time in the first year; verified from the documentation) with an applicable TOTPRVY2",
            "never_conditioned_on": "second-year coverage",
            "zeros": "retained; a zero is a recorded zero payment and may reflect no private coverage in the second year",
            "role": "exploratory only; no confirmatory hypothesis, no change to the H1-H4 family",
            "interpretation": "retained-private-spend among first-year privately insured persons observed in both years, not a premium or claims-cost estimand",
        },
        "never_outcomes": ["TOTTCHY1", "TOTTCHY2"],
        "zero_semantics": "a zero is a recorded sum of zero payments; it cannot be separated from no use",
    }


def _high_cost_block() -> dict[str, Any]:
    return {
        "decision": "D9",
        "unit": "constant 2024 US dollars",
        "fixed_thresholds": [25_000, 50_000, 100_000],
        "development_percentile": {
            "level": 0.95,
            "quantile_rule": "lower empirical quantile (value at risk convention): the smallest observed value v with empirical CDF F(v) >= 0.95",
            "computed_in_phase_2c": False,
            "cross_validation": "recomputed from the training fold only, never from the validation fold",
            "final": "computed once on the full development data and frozen before the holdout is opened",
        },
        "classification": "an outcome at or above the threshold is high-cost (>=)",
        "h4_capacity": {
            "primary_fraction": "1/20",
            "rule": "k = ceil(0.05 n), computed exactly; n = persons with applicable outcome and predictors",
            "descriptive_fractions": ["1/100", "1/10"],
            "ties": "ascending original index",
        },
    }


def _monetary_block(price_index: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "index": "BEA NIPA Table 2.5.4 line 37 'Health', series DHLTRG (2017 = 100), preserved from configs/price_index.json",
        "annual_values": dict(price_index["observations"]),
        "config_status_note": f"configs/price_index.json status is {price_index['status']!r}; the file is hash-pinned in provenance, which is what freezes its values",
        "formula": "amount_2024 = nominal * I_2024 / I_t, t = the variable's own calendar year",
        "primary_unit": "constant 2024 US dollars",
        "sensitivities": ["nominal dollars"],
        "applies_to": "dollar-denominated variables only (never counts, probabilities, categories)",
        "realized_inflation_as_predictor": False,
        "interpretation": "retrospective common-dollar evaluation, not a real-time forecast of nominal spending; BEA revises these indexes, so the retrieved vintage is part of the frozen provenance",
        "config": "configs/price_index.json",
    }


def _model_block() -> dict[str, Any]:
    return {
        "decision": "D5",
        "libraries_approved": {
            "scikit-learn": "approved for use; NOT installed by Phase 2C",
            "statsmodels": "approved for use; NOT installed by Phase 2C",
            "prohibited": ["XGBoost", "LightGBM", "TensorFlow", "PyTorch"],
            "installation": "a later phase adds them to the hash-pinned lock only when first needed",
        },
        "candidate_families": {
            "M0_history_ranking": "rank by TOTEXPY1 (H4 comparator only; not a regression model)",
            "M1_ols": "ordinary least squares, untransformed outcome, identity link",
            "M2_tweedie_glm": "log-link Tweedie GLM (power selected on development)",
            "M3_two_part": "logit for any spending times a Gamma log-link severity model",
            "M4_machine_learning": "one gradient-boosting family from scikit-learn (HistGradientBoostingRegressor or GradientBoostingRegressor); the exact estimator is fixed in the model-development protocol",
        },
        "cross_validation": {
            "outer_folds": 5,
            "inner_folds": 3,
            "unit": "household (Pnn:DUID); all members of a household share a fold",
            "outer_assignment": "SHA-256 of 'seed|n_folds|key' mod n_folds, seed 2026120201",
            "inner_assignment": "the same rule with n_folds = 3 and seed = 20261202010 + outer_fold (0..4), applied to the households of the outer training set",
            "outcome_independent": True,
            "stratification": "none; fold balance by panel and size is reported, not enforced",
            "limitation": "shared PSUs across households and panels are not respected by the folds; CV error is therefore optimistic to an unknown degree",
        },
        "tuning_budget": {
            "max_configurations_per_tuned_family": 12,
            "max_workers": 2,
            "planning_budget_hours": 2,
            "thread_caps": "OMP/OPENBLAS/MKL <= 2",
        },
        "selection": {
            "traditional_winner": "lowest development nested-CV RMSE among M1, M2, M3 (ties: the simpler model)",
            "overall_winner": "lowest development nested-CV RMSE among the traditional winner and M4",
            "metric_for_selection": "pooled RMSE (square root of the equal-weighted mean of panel MSEs)",
            "selection_data": "development only; the holdout never influences any choice",
            "tweedie_power": "chosen on development CV deviance; one common power reused for all comparisons",
        },
        "preprocessing": "fitted inside each training fold only; reserved codes recoded to missing plus a missing-indicator; no information from validation or holdout rows",
        "model_seed": MODEL_SEED,
        "hyperparameter_grids": "DEFERRED to the pre-fitting model-development protocol",
        "nothing_fitted": True,
    }


def _hypotheses_block() -> dict[str, Any]:
    return {
        "confirmatory_family": ["H1", "H2", "H3", "H4"],
        "estimand": "A (unweighted, household-clustered), evaluated on the single holdout panel HC-257 once after the final freeze",
        "population": "A_R3 (the estimand-A cohort)",
        "outcome": "TOTEXPY2 in constant 2024 dollars",
        "direction": "one-sided: the candidate has smaller RMSE (larger captured share for H4) than its comparator",
        "common_loss": "squared error on constant-dollar outcomes",
        "H1": {
            "claim": "prior-year expenditure and utilization information improves prediction",
            "candidate": "the traditional winner fitted with the full primary policy (54 features)",
            "comparator": "the same model class fitted with the no_prior_year_expenditure policy (35 features): ALL expenditure-derived first-year variables removed, utilization counts retained",
            "contrast": "MSE(comparator) - MSE(candidate) > 0",
        },
        "H2": {
            "claim": "actuarial (GLM or two-part) models improve on ordinary linear regression",
            "candidate": "the better of M2 and M3 chosen on development",
            "comparator": "M1 (OLS)",
            "contrast": "MSE(M1) - MSE(candidate) > 0",
        },
        "H3": {
            "claim": "machine learning improves on the traditional winner",
            "candidate": "M4",
            "comparator": "the traditional winner",
            "contrast": "MSE(traditional winner) - MSE(M4) > 0",
        },
        "H4": {
            "claim": "model ranking captures more realized spending in the top 5% than ranking on prior-year expenditure",
            "candidate": "ranking by the predicted conditional mean of the overall winner",
            "comparator": "ranking by TOTEXPY1 (M0)",
            "metric": "share of realized TOTEXPY2 captured by the top k persons",
            "capacity": "k = ceil(0.05 n), recomputed from n in every bootstrap resample",
            "denominator": "sum of realized TOTEXPY2 over all n evaluated persons (recomputed per resample)",
            "contrast": "share(candidate) - share(comparator) > 0",
            "ties": "ascending original index; duplicated households adjacent; a partial copy is taken at the boundary",
            "descriptive_only": ["top 1%", "top 10%"],
        },
        "H5": "descriptive only (aggregate relative error); no test",
        "metric_relationship": "RMSE(comparator) > RMSE(candidate) if and only if MSE(comparator) > MSE(candidate); the test statistic is the MSE difference and RMSE differences are reported descriptively",
        "multiplicity": {
            "method": "Holm step-down",
            "family_wise_alpha": 0.05,
            "m": 4,
        },
        "fixed_before_scoring": [
            "models and tuning outputs",
            "all thresholds, k and the Tweedie power",
            "code version",
            "this specification",
        ],
        "development_estimates": "out-of-fold development estimates are descriptive and selection-biased; never confirmatory",
        "secondary_outcome": "no hypothesis is added for TOTPRVY2",
    }


def _inference_block(validation: Mapping[str, Any]) -> dict[str, Any]:
    hb = validation["household_bootstrap"]

    def rate(key: str, field: str = "reject_at_0.05") -> float:
        return round(float(hb[key][field]["rate"]), 3)

    scenarios = ("moderate_tail", "heavy_tail", "extreme_tail")
    summary: dict[str, Any] = {}
    for scen in scenarios:
        summary[scen] = {
            "type_I_mse_centered": rate(f"{scen}|null|mse|centered"),
            "type_I_capture_centered": rate(f"{scen}|null|capture|centered"),
            "null_interval_coverage_mse": rate(
                f"{scen}|null|mse|centered", "interval_covers_zero"
            ),
            "power_mse_centered": rate(f"{scen}|alternative|mse|centered"),
            "power_capture_centered": rate(f"{scen}|alternative|capture|centered"),
            "type_I_mse_studentized_not_adopted": rate(f"{scen}|null|mse|studentized"),
        }
    return {
        "decision": "D4",
        "name": "paired household-cluster bootstrap on frozen holdout predictions",
        "no_refitting": True,
        "unit": "household (Pnn:DUID)",
        "replicates": N_FINAL_REPLICATES,
        "seed": BOOTSTRAP_SEED,
        "replicate_chunk": REPLICATE_CHUNK,
        "resampling": "multinomial household draws in chunks of 250 replicates, PCG64(SeedSequence([seed, chunk_index])); the same multiplier matrix is used for every statistic (pairing)",
        "statistics": {
            "H1_H2_H3": "difference of mean squared errors between comparator and candidate",
            "H4": "difference in captured share (candidate - comparator), with the ranking fixed, capacity and denominator recomputed per resample",
        },
        "hypothesis_direction": "one-sided, 'candidate better'",
        "null_centering": "bootstrap deviations theta*_b - theta_hat are used as the null distribution (shift to zero)",
        "p_value": "p = (1 + #{b : theta*_b - theta_hat >= theta_hat}) / (B + 1) for the 'candidate better' sign; resamples with a degenerate statistic are counted as exceedances",
        "p_value_never": "the raw proportion of replicates below zero is not used as a p-value",
        "multiplicity": "Holm step-down at alpha = 0.05 over H1-H4",
        "intervals": {
            "type": "two-sided 95% percentile intervals (lower empirical quantile convention)",
            "label": "marginal and UNADJUSTED for multiplicity; descriptive",
        },
        "studentization": "investigated on synthetic data and rejected: studentized (bootstrap-t) tests were more anti-conservative than the centered percentile test in the validation scenarios",
        "h4_recompute": "ranking is fixed by the frozen predictions; per resample n, k = ceil(0.05 n) and the denominator are recomputed; zero-total resamples get theta = 0 and are flagged and counted; boundary instability is quantified by the spread of k",
        "assumptions": [
            "households are independent clusters conditional on the frozen models",
            "holdout households are a sample whose dependence through stratum and PSU is not modeled by the primary procedure",
            "the frozen predictions do not depend on any holdout record",
            "the test targets estimand A (unweighted); no sampling weights enter",
        ],
        "psu_robustness": {
            "required": True,
            "procedure": "Rao-Wu rescaled bootstrap over PSU clusters within strata (n_h - 1 draws rescaled by n_h/(n_h - 1)); singleton strata are held fixed and the remaining deviations are inflated by sqrt(L/(L - L_s))",
            "applies_to": "the same four statistics, with centered p-values and Holm at 0.05",
            "label_rule": "a rejection is labeled 'robust to PSU clustering' only if the PSU analysis also rejects after Holm; otherwise it is reported as 'household-bootstrap only'",
            "is_not": "a full design-based variance estimator",
            "holdout_design_variables": "first inspected by this analysis, only after the final freeze and holdout approval",
        },
        "what_it_does_not_cover": [
            "model-fitting variance",
            "all survey dependence (stratification, PSU clustering and weighting)",
            "calendar-year-level shocks (one holdout panel)",
        ],
        "not_claimed": "an ordinary household bootstrap is not presented as a complete complex-survey variance estimator",
        "synthetic_validation": {
            "report": "reports/inference_synthetic_validation.json",
            "data": "synthetic only; no MEPS value used",
            "design": "500 simulations x 399 replicates per scenario, 3600 clustered households; null and alternative; acceptance band for one-sided type-I error at 0.05: [0.03, 0.07]",
            "primary_procedure_results": summary,
            "household_vs_psu_dependence": [
                {
                    "psu_effect_sd": entry["psu_effect_sd"],
                    "household_bootstrap_reject_rate": round(
                        entry["household_reject_at_0.05"]["rate"], 3
                    ),
                    "psu_rao_wu_reject_rate": round(
                        entry["psu_rao_wu_reject_at_0.05"]["rate"], 3
                    ),
                }
                for entry in validation["psu_robustness"]
            ],
            "final_replicate_check": "two full B = 20000 runs (seeds 2026120202 and 2026120302) at 3600 households completed with no zero-total resamples; the procedure is deterministic for a fixed seed",
            "reading": "type-I error of the centered household bootstrap is within or near the acceptance band when loss differentials are independent across households; it is anti-conservative when they are positively dependent within PSUs, and the Rao-Wu robustness analysis reduces but does not remove that excess. Power is limited under heavy-tailed outcomes.",
        },
        "empirical_inference_authorized": False,
    }


def _accounting_block(structural: Mapping[str, Any]) -> dict[str, Any]:
    checks = {}
    for src, panel in structural["panels"].items():
        for key, val in panel["accounting_identities"].items():
            if key.startswith("TOTEXP_equals"):
                checks[f"{src}|{key}"] = {
                    "checked": val["checked"],
                    "discrepant_records": val["discrepant_records"],
                    "discrepant_abs_gt_1_dollar": val["discrepant_abs_gt_1_dollar"],
                    "max_abs_discrepancy_dollars": val["max_abs_discrepancy_dollars"],
                }
    return {
        "decision": "official TOTEXPY2 is retained as the outcome (not a recomputed sum of sources)",
        "status": "UNRESOLVED",
        "finding": "TOTEXP differs from the sum of its ten source components in a minority of records, by at most four dollars in both development files",
        "documentation_search": "the AHRQ codebook, the longitudinal documentation and the layouts retrieved for HC-244, HC-252 and HC-256 were searched for rounding, imputation or perturbation language; none explains the discrepancy",
        "cause": "unknown; rounding is NOT asserted",
        "checks_aggregate": checks,
        "consequence": "the maximum absolute discrepancy of four dollars is immaterial against the dollar thresholds but the identity is not claimed to hold exactly",
    }


def build_frozen_specification(root: Path) -> dict[str, Any]:
    """Return the frozen specification as a dict (including ``integrity``)."""
    registry = _load(root, PROVENANCE_FILES["variable_registry"])
    counts = _load(root, PROVENANCE_FILES["cohort_counts_report"])
    validation = _load(root, PROVENANCE_FILES["inference_synthetic_validation_report"])
    structural = _load(root, PROVENANCE_FILES["structural_report"])
    price_index = _load(root, PROVENANCE_FILES["price_index_config"])
    proposed = _load(root, PROVENANCE_FILES["research_specification_proposed"])

    policies = _policy_block(registry)
    fairness = _fairness_audit(registry)
    registry_sha = file_sha256(root / PROVENANCE_FILES["variable_registry"])
    spec: dict[str, Any] = {
        "document": "research_specification_v1",
        "schema_version": 1,
        "version": SPEC_VERSION,
        "status": "FROZEN",
        "frozen": True,
        "freeze_scope": "initial research-design freeze",
        "freeze_date": FREEZE_DATE,
        "freeze_tag": FREEZE_TAG,
        "fully_specified": False,
        "base_checkpoint_phase_2b": PHASE_2B_CHECKPOINT,
        "supersedes": {
            "document": "configs/research_specification_proposed.json",
            "version": proposed["version"],
            "status_at_supersession": proposed["status"],
            "digest_sha256": PROPOSED_SPEC_DIGEST,
            "preserved_unmodified": True,
        },
        "statement": "Frozen research design for the healthcare-cost prediction study. It fixes cohorts, units, estimands, feature policies, inference, thresholds and governance. It does not fix hyperparameter grids, the uncertainty-modeling protocol or the final holdout protocol, each of which is frozen by a later versioned protocol. No empirical statistic, model, holdout record or realized percentile is part of this specification.",
        "design": {
            "id": proposed["design"]["id"],
            "description": proposed["design"]["description"],
            "datasets": proposed["design"]["datasets"],
            "holdout_label": proposed["design"]["holdout_label"],
            "calendar_structure": proposed["design"]["calendar_structure"],
            "claims_not_made": proposed["design"]["claims_not_made"],
            "not_downloaded_and_not_authorized": ["HC-225", "HC-234", "HC-036"],
            "limitations": proposed["design"]["limitations"],
        },
        "decision_resolutions": {
            "D1": "approved: R3 for estimand A and R7 for estimands B/C, each with the TOTEXPY1/TOTEXPY2 applicability guard; common-population analysis and ALL5RDS-only sensitivity pre-specified",
            "D2": "approved: equal panel weighting; estimator A (composite totals) and estimator B (equal-weighted panel means) kept distinct; pooled RMSE = sqrt of the mean panel MSE; proportional weighting descriptive only",
            "D3": "approved: TOTPRVY2 among PRVEVY1 == 1, exploratory only, no coverage conditioning, zeros retained",
            "D4": "approved with limitations: paired household-cluster bootstrap with centered one-sided p-values, B = 20000, Holm; mandatory Rao-Wu PSU robustness; synthetic validation reported",
            "D5": "approved: scikit-learn and statsmodels candidate families; 5 outer and 3 inner household folds; at most 12 configurations per tuned family; grids deferred",
            "D6": "approved: 'average' lonely-PSU rule for secondary linearization variance with a 'centered' sensitivity",
            "D7": "approved: all 14 condition flags excluded from primary and retained as condition_flag_sensitivity; demographic ablation added",
            "D8": "approved: socioeconomic variables sensitivity-only; race, ethnicity, nativity and language fairness-audit-only",
            "D9": "approved: fixed thresholds 25k/50k/100k constant 2024 dollars plus a development 95th-percentile threshold (lower empirical quantile); >= convention; training-fold-only inside CV",
        },
        "cohorts": _cohort_block(counts),
        "survey": _survey_block(),
        "outcomes": _outcomes_block(),
        "predictors": {
            "registry": PROVENANCE_FILES["variable_registry"],
            "registry_sha256": registry_sha,
            "registry_status": registry["status"],
            "policies": policies,
            "primary_feature_count": policies["primary"]["n_features"],
            "fairness_audit_only": {
                "variables": fairness,
                "rule": "used only to stratify evaluation; never a model input; never a feature set",
            },
            "socioeconomic_variables": "sensitivity-only (demographic_sensitivity); never in primary",
            "condition_flags": "all 14 excluded from primary; condition_flag_sensitivity evaluates them",
            "age_sex_region": "AGEY1X, SEX and REGIONY1 are in primary",
            "demographic_ablation": "removes AGEY1X, SEX and REGIONY1 together as a block",
            "default_admission": registry["default_admission"],
            "retrospective_limitations": proposed["predictors"]["timing_findings"]
            + [
                "the annual condition flags are an 'ever diagnosed' record assembled during the panel and their timing relative to a forecast origin is unresolved (hence excluded from primary)",
                "first-year variables are measured after the first year ends; the design is retrospective and not a real-time forecast",
            ],
        },
        "high_cost": _high_cost_block(),
        "monetary_units": _monetary_block(price_index),
        "model_development": _model_block(),
        "hypotheses": _hypotheses_block(),
        "inference": _inference_block(validation),
        "accounting_discrepancy": _accounting_block(structural),
        "financial_risk_simulation": {
            "estimand": "D (hypothetical portfolio)",
            "design_status": "design frozen; uncertainty-modeling protocol deferred; nothing estimated",
            "portfolio_sizes": proposed["financial_risk_simulation"]["portfolio_sizes"],
            "boundaries": proposed["financial_risk_simulation"]["boundaries"]
            + [
                "the common-shock scenarios are assumptions, not estimates",
                "development-sample parameters carry sampling and model error that the deferred uncertainty protocol must propagate",
            ],
            "simulation_seed": SIMULATION_SEED,
            "replications": proposed["financial_risk_simulation"]["simulation"][
                "replications"
            ],
            "excess_of_loss": proposed["financial_risk_simulation"]["excess_of_loss"],
            "risk_measures": proposed["financial_risk_simulation"]["risk_measures"],
            "dependence": proposed["financial_risk_simulation"]["dependence"],
            "trend_scenarios_per_year": proposed["financial_risk_simulation"][
                "trend_scenarios_per_year"
            ],
        },
        "governance": {
            "holdout": {
                "source": "HC-257",
                "state": "sealed",
                "archive_sha256": proposed["design"]["datasets"]["HC-257"][
                    "archive_sha256"
                ],
                "extraction_authorized": False,
                "parsing_authorized": False,
                "inspection_authorized": False,
                "mechanism": "default-deny AccessPolicy; a holdout source can never receive a grant under the current policy code",
                "required_to_open": [
                    "human approval of the final model-development, uncertainty and holdout protocols",
                    "a final-freeze tag for each of those protocols",
                    "a reviewed change to the access policy",
                ],
                "holdout_design_variables": "not inspected; the lonely-PSU rule and the PSU robustness procedure were fixed without them",
            },
            "no_person_level_data_in_repository": True,
            "no_remote_push_or_hosted_ci": True,
            "software_release_tag": None,
            "amendment_policy": {
                "rule": "this file is immutable; any change is a separate, versioned amendment file (configs/amendments/research_specification_v1_amendment_NNN.json) that names the clause changed, the reason, and the approving human, is registered in configs/specification_manifest.json with its own digest, and never rewrites v1",
                "forbidden": [
                    "editing this file in place",
                    "changing a frozen statistical module without an approved amendment",
                    "opening the holdout under any amendment that is not explicitly approved for it",
                ],
            },
        },
        "reproducibility": {
            "python": "3.12.6",
            "numpy": "2.5.5",
            "requirements_lock_sha256": file_sha256(
                root / PROVENANCE_FILES["requirements_lock"]
            ),
            "thread_caps": "OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS <= 2",
            "seeds": {
                "fold_assignment": FOLD_SEED,
                "bootstrap": BOOTSTRAP_SEED,
                "simulation": SIMULATION_SEED,
                "model": MODEL_SEED,
                "inner_fold_rule": "20261202010 + outer_fold",
            },
            "determinism": "all randomized procedures take an explicit seed; the bootstrap is reproducible chunk by chunk",
        },
        "provenance": {
            name: file_sha256(root / rel)
            for name, rel in sorted(PROVENANCE_FILES.items())
        },
        "provenance_note": "the variable registry was amended in Phase 2C (status 'frozen' and two derived policies); its hash therefore differs from the Phase 2B value recorded in the proposed specification, which is preserved unmodified",
        "code_provenance": {
            rel: file_sha256(root / rel) for rel in FROZEN_CODE_MODULES
        },
        "limitations": [
            "retrospective later-cohort holdout, not a prospective evaluation",
            "two development outcome years and one holdout year; calendar-year shocks are not estimable",
            "the household bootstrap does not capture all survey dependence; it is anti-conservative when loss differentials are positively dependent within PSUs",
            "R7 has no AHRQ-documented weighted population; only ALL5RDS == 1 does",
            "pooled composite weights are a project construction with no documented AHRQ rule",
            "cohort rules select on presence in the second year (survivorship)",
            "MEPS total expenditure is not insurer-paid claims or employer liability; no pricing, underwriting or reserving claim is made",
            "the TOTEXP accounting discrepancy of up to four dollars is unexplained",
            "folds do not respect PSUs shared across households or panels",
            "no open-source or Creative Commons license is assigned to MEPS data",
        ],
        "frozen_vs_deferred": {
            "frozen_now": [
                "cohort definitions, applicability guards and structural counts",
                "dataset hashes, holdout restrictions and the sealed state of HC-257",
                "outcomes, monetary policy and price-index provenance",
                "feature policies and variable lists",
                "estimands, units, pooling estimators and lonely-PSU rule",
                "fold construction, seeds and tuning budget",
                "hypotheses H1-H5, family, metrics, selection chain",
                "high-cost thresholds and conventions",
                "inference procedure, replicates, seed, multiplicity and robustness label rule",
                "financial-risk boundaries and the simulation design outline",
                "reproducibility environment and frozen statistical code",
            ],
            "deferred": {
                "model_development_protocol": [
                    "hyperparameter grids and exact estimator classes",
                    "Tweedie power grid details and convergence rules",
                    "missing-indicator and encoding specifics",
                    "run order and logging",
                ],
                "uncertainty_modeling_protocol": [
                    "parameter-uncertainty propagation for the financial-risk simulation",
                    "bootstrap refit design and the model-family set used for D",
                ],
                "final_holdout_protocol": [
                    "the exact scoring script and its freeze",
                    "the access-policy change that opens HC-257",
                    "the PSU-robustness run on holdout design variables",
                ],
            },
            "no_ambiguity_blocking_freeze": True,
        },
    }
    spec["integrity"] = {
        "algorithm": "sha256 of canonical JSON (sorted keys, compact separators, ascii) of all top-level fields except integrity",
        "spec_digest_sha256": canonical_digest(spec),
        "is_freeze_digest": True,
    }
    return spec


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path(OUTPUT_PATH))
    args = parser.parse_args(argv)
    spec = build_frozen_specification(args.root)
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite the frozen specification: {args.out}")
    write_json_atomic(args.out, spec)
    print(f"wrote {args.out} (digest {spec['integrity']['spec_digest_sha256']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

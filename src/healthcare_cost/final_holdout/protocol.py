"""Final holdout protocol (Phase 7A): build, render, verify and gated freeze.

Assembled from the code's own constants (``final_holdout.spec``), the committed
governance records and the committed artifact manifest, so the written protocol cannot
drift from the implementation; the verifier rebuilds it and compares section by section.
``PROPOSED`` until the synthetic validation report passes; ``freeze`` then produces the
``FROZEN`` document and the operator creates the annotated, unsigned, local tag
``final-holdout-protocol-v1``.  This module never creates a tag, remote or release, never
reads a holdout record and issues no authorization.  No cryptographic signature is claimed.

Commands::

    python -m healthcare_cost.final_holdout.protocol build   [--write]
    python -m healthcare_cost.final_holdout.protocol verify  [--check-git]
    python -m healthcare_cost.final_holdout.protocol freeze  --approve-digest <sha256>
    python -m healthcare_cost.final_holdout.protocol render  [--write]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path
from typing import Any, Final

from healthcare_cost.data import specification as spec_mod
from healthcare_cost.data.access import AccessPolicy, SealedHoldoutError
from healthcare_cost.final_holdout import artifacts, guard, spec
from healthcare_cost.financial_risk import protocol as protocol6
from healthcare_cost.governance import amendment_002 as a2
from healthcare_cost.governance import amendment_approval as aa
from healthcare_cost.governance import spec_integrity as si
from healthcare_cost.inference import conditions
from healthcare_cost.modeling import protocol as protocol4
from healthcare_cost.uncertainty import protocol as protocol5

PROTOCOL_PATH: Final = spec.PROTOCOL_PATH
DOC_PATH: Final = spec.DOC_PATH
CODE_DIR: Final = "src/healthcare_cost/final_holdout"
#: modules whose bytes define the ORIGINAL authorized executor identity (Phase 7A/7B).  The
#: frozen protocol, its template and its verifier are bound to exactly this list.
EXECUTOR_MODULES: Final = (
    "spec",
    "frame",
    "fit",
    "evaluate",
    "receipts",
    "guard",
    "executor",
    "artifacts",
    "run",
)
ORIGINAL_EXECUTOR_MODULES: Final = EXECUTOR_MODULES
#: Phase 7B-R1 additions that define the corrected executor identity (the original modules
#: are unchanged).  The default executor identity is original + corrected modules, so an
#: authorization that names only the original identity can no longer start any code path.
R1_EXECUTOR_MODULES: Final = (
    "r1_fingerprint",
    "r1_manifest",
    "r1_executor",
    "r1_run",
)
CORRECTED_EXECUTOR_MODULES: Final = (*ORIGINAL_EXECUTOR_MODULES, *R1_EXECUTOR_MODULES)
#: Phase 7B-R3 additions (durable bound resume).  The R1 identity above is unchanged and
#: stays the identity of the consumed R1 authorization; the R3 identity is the corrected
#: identity plus these modules.  No earlier module is modified.
R3_EXECUTOR_MODULES: Final = (
    "r3_ownership",
    "r3_executor",
    "r3_run",
)
R3_CORRECTED_EXECUTOR_MODULES: Final = (
    *CORRECTED_EXECUTOR_MODULES,
    *R3_EXECUTOR_MODULES,
)
#: frozen earlier code the final executor reuses unchanged (hashed file by file)
DEPENDENCY_DIRS: Final = (
    "src/healthcare_cost/modeling",
    "src/healthcare_cost/uncertainty",
    "src/healthcare_cost/inference",
    "src/healthcare_cost/data",
    "src/healthcare_cost/evaluation",
    "src/healthcare_cost/statistics",
    "src/healthcare_cost/analysis",
)
RECON_REPORT: Final = spec.RECONCILIATION_PATH
PREFLIGHT_REPORT: Final = spec.PREFLIGHT_PATH
PHASE6_REPORT: Final = "reports/financial_risk.json"

PROHIBITIONS: Final = (
    "extract, parse, summarize, inspect record contents of, construct features from or evaluate HC-257 during Phase 7A",
    "issue or activate a holdout access authorization in Phase 7A",
    "call authorize_holdout, grant_extract or grant_parse for HC-257 except in denial tests",
    "use actual holdout records as test fixtures",
    "refit, retune, recalibrate or reselect any model, preprocessing object, threshold, capacity or calibrator using holdout records or outcomes",
    "estimate any threshold, bin boundary or percentile from holdout outcomes",
    "evaluate any metric not listed in this protocol as confirmatory",
    "substitute random forest for the selected hist-gradient-boosting procedure",
    "combine OLS means with D2 variances or quantiles (mean anchoring was rejected, AC4 failed)",
    "publish the repository, add a remote or push",
    "move an existing tag or claim cryptographic signing that was not performed",
    "open any holdout member other than the single authorized member",
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(root: Path, rel: str) -> Any:
    return json.loads((root / rel).read_text("utf-8"))


def _digest_of(hashes: dict[str, str]) -> str:
    blob = json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(blob).hexdigest()


def executor_modules_digest(
    root: Path, modules: Sequence[str] = CORRECTED_EXECUTOR_MODULES
) -> tuple[str, dict[str, str]]:
    """Executor identity.  The default is the CORRECTED identity (Phase 7B-R1); pass
    ``ORIGINAL_EXECUTOR_MODULES`` to obtain the identity named by the original protocol
    and authorization."""
    hashes = {f"{m}.py": _sha(root / CODE_DIR / f"{m}.py") for m in modules}
    return _digest_of(hashes), hashes


def dependency_hashes(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for d in DEPENDENCY_DIRS:
        for p in sorted((root / d).glob("*.py")):
            out[str(p.relative_to(root))] = _sha(p)
    return out


# ------------------------------------------------------------------------- sections
def _objectives() -> dict[str, Any]:
    return {
        "hypotheses": {h: dict(v) for h, v in spec.HYPOTHESES.items()},
        "directional_confirmatory": ["H1", "H2", "H3"],
        "descriptive": ["H4", "H5"],
        "no_new_confirmatory_hypothesis": True,
        "effect_definition": spec.EFFECT_DEFINITION,
        "test_statistic": spec.TEST_STATISTIC,
        "direction": "a positive effect or statistic favors the candidate (the named hypothesis); the linearized statistic and the RMSE effect always carry the same sign and the executor stops if they disagree",
        "interpretation": "failure to demonstrate superiority is not proof of equivalence or inferiority; formal claims exist only for H1-H3 and only when every condition C1-C9 holds",
        "population": "estimand A (unweighted): YEARIND = 1, LONGWT > 0 and applicable first- and second-year total expenditure, one confirmation panel",
    }


def _procedures_section(root: Path) -> dict[str, Any]:
    manifest = _read(root, spec.MANIFEST_PATH)
    return {
        "roles": {r: dict(p) for r, p in sorted(spec.PROCEDURES.items())},
        "baselines": {
            "historical_mean": "constant: mean of full-development TOTEXPY2 (constant 2024 dollars)",
            "prior_year_persistence": "prediction = first-year total expenditure in constant 2024 dollars",
        },
        "distribution_candidates": {
            "primary": "D2_two_part_lognormal",
            "alternative": "D1_two_part_gamma",
            "mandatory_baseline": "B1_prior_year_group_empirical",
            "baseline": "B0_training_marginal",
            "diagnostic_only": "D3_tweedie_cpg",
            "quantile_only": "D4_hgb_quantile",
            "carried_forward_two_part_configuration": spec.DISTRIBUTION_CARRY[
                "two_part"
            ],
        },
        "calibrated_ols": "descriptive only: the Phase 5 calibration of the OLS prediction (cross-fitted on the three inner folds of the development rows), never selected or substituted after holdout access",
        "construction": manifest["construction"],
        "manifest_path": spec.MANIFEST_PATH,
        "manifest_file_sha256": _sha(root / spec.MANIFEST_PATH),
        "manifest_digest_sha256": manifest["integrity"]["manifest_digest_sha256"],
        "development_dataset_digest_sha256": manifest["development_dataset"][
            "digest_sha256"
        ],
        "no_retraining": "no model is retrained, tuned or recalibrated on holdout records; the refit at execution trains on development rows only and must reproduce every development-part digest of the manifest before any holdout prediction is released",
        "hgb_selection_instability": manifest["hgb_selection_instability"]["statement"],
        "hyperparameters_not_inferred_from_outer_folds": True,
        "missing_artifact_rule": "an artifact missing at execution is reconstructed with the exact frozen development-only procedure and verified against the manifest before any holdout access",
    }


def _features_section(root: Path) -> dict[str, Any]:
    manifest = _read(root, spec.MANIFEST_PATH)
    return {
        "policies": {
            p: {
                "n_predictors": v["n_predictors"],
                "columns_digest_sha256": v["columns_digest_sha256"],
            }
            for p, v in sorted(manifest["feature_policies"].items())
        },
        "registry_sha256": _sha(root / "configs/variable_registry.json"),
        "ordering": "registry order of the policy; the executor verifies the predictor stage columns against the development columns",
        "learned_preprocessing": "none on holdout: imputation indicators, scaling, encoding and every other learned object are fitted on the development training rows only and applied to holdout rows",
        "missingness_and_codes": "documented reserved codes of the holdout layout make the cell missing with its code retained; a column absent from the layout is structurally unavailable (code -2); an undocumented negative value is retained as written and counted (never reinterpreted)",
        "unknown_categorical_levels": "a categorical level unseen in development is passed through the frozen encoder unchanged (all-zero indicators for unseen levels); no level is created or merged after access",
        "unseen_valid_values": "valid numeric values outside the development range are kept; monotone transformations and scaling are the frozen ones; predictions above the frozen explosion ceiling stop execution",
        "invalid_or_unavailable_predictors": "a predictor that cannot be parsed is coded PARSE_FAILURE and handled as missing; a predictor outside the frozen registry stops execution",
        "nonfinite_predictions": "any nonfinite holdout prediction stops execution (no contrast is computed on an incomplete prediction set)",
        "negative_predictions": "frozen Phase 4 convention: predictions are floored at zero (nonnegative rule); raw predictions are retained for diagnostics",
        "audit_only_variables": "evaluation-only: never enter any model, threshold or boundary; used only for subgroup descriptions",
        "annual_condition_flags": "not promoted; the condition-flag sensitivity policy is not evaluated",
        "monetary": {
            "currency": "constant 2024 dollars",
            "price_index_file_sha256": _sha(root / "configs/price_index.json"),
            "conversion": "each monetary value is converted with the factor of its own calendar year (first year for first-year amounts, second year for outcomes); realized future inflation is never a predictor",
        },
    }


def _eligibility_section() -> dict[str, Any]:
    return {
        "estimand_a": "YEARIND = 1, LONGWT > 0, applicable first-year and second-year total expenditure (nonnegative as written)",
        "primary_b_c": "estimand A intersected with ALL5RDS = 1",
        "sensitivity": "expanded R7 B/C cohort (second-year decedents retained) is reported as a sensitivity only",
        "secondary_private_payment": "exploratory and descriptive only (no private-payment model exists, no test, no hypothesis): estimand A restricted to PRVEVY1 = 1 with an applicable TOTPRVY2; observed mean, observed share of total expenditure and the LONGWT-weighted mean are reported; second-year coverage is never conditioned on; counts below 11 are suppressed",
        "candidate_rule": "persons are admitted to the prediction stage by the outcome-independent part of estimand A (first-year fields and design fields only); the second-year applicability guard is applied after predictions are sealed and cannot change a prediction",
        "no_holdout_counts_in_7a": "no holdout cohort count has been or will be computed in Phase 7A; official documented counts supplied in the authorization are used only as structural expectations at execution",
        "post_authorization_checks": "record counts, layout contiguity, feature columns, the documented ALL5RDS case count and the documented weighted population, stop on mismatch",
        "weights": "single confirmation panel: LONGWT is used as written; the two-panel equal-weight pooling factor is NOT applied; weighted summaries are descriptive and no complex-survey variance is claimed",
        "secondary_exploratory_status": "exploratory",
    }


def _inference_section() -> dict[str, Any]:
    return {
        "source": "research specification v1 as amended by amendment 001 (approved) and amendment 002; frozen inference modules",
        "statistic": spec.TEST_STATISTIC,
        "variance": "stratified PSU-clustered linearized (ratio) variance of the PSU totals with the frozen lonely-PSU scaling; unweighted",
        "design_df": "number of PSUs minus number of strata",
        "t_reference": "Student t with the design df; one-sided p-value for theta > 0",
        "null": "theta <= 0 (the candidate is not better); alternative theta > 0",
        "conditions": list(conditions.CONDITION_CODES),
        "condition_policy": dict(conditions.POLICY_RECORD),
        "failure": "a comparison failing any condition is reported descriptively (p-value shown as a diagnostic only) and enters the Holm family with the non-rejecting placeholder p = 1; the method is never switched",
        "strata_and_psu_identifiers": "VARSTR and VARPSU as written",
        "degenerate_variance": "a zero or nonfinite variance fails condition C3 and the comparison is descriptive",
        "design_not_inspected": "the holdout design is not inspected before authorization; any design property is first observed during the authorized evaluation",
        "interval": {
            "formal": "two-sided 95 percent linearized t interval on the squared-loss difference theta = MSE_baseline - MSE_candidate (the construction of amendment 001); it is marginal and unadjusted for multiplicity",
            "not_dollar_rmse": "the interval is NOT a dollar-RMSE interval and is never described as one; the dollar RMSE difference is a point estimate",
            "descriptive_rmse_interval": "household-cluster percentile bootstrap interval of the RMSE difference (descriptive only)",
        },
        "descriptive_diagnostics": {
            "household_bootstrap": {
                "replicates": spec.BOOTSTRAP_REPLICATES,
                "label": "descriptive only; ignores stratification and PSU clustering",
            },
            "rao_wu": {
                "replicates": spec.BOOTSTRAP_REPLICATES,
                "label": "descriptive only; no nominal error control is claimed",
            },
        },
        "no_independent_sample_tests": "independent-sample t-tests and rank tests are never applied to paired predictions",
        "h4": "descriptive: fixed top-k capture does not account for uncertainty in the ranking cutoff; never a formal claim",
    }


def _multiplicity_section() -> dict[str, Any]:
    return {
        "family": "four-slot Holm over H1, H2, H3 and H4 at alpha = 0.05 (amendment 001)",
        "h4_placeholder": "H4 holds the inactive placeholder p = 1 and is never described as tested",
        "unavailable_comparison": "a comparison that cannot be tested keeps its slot with the placeholder p = 1 (the family is never shrunk)",
        "display": "every slot is displayed with its slot status; adjusted p-values are shown only for tested slots",
        "alpha": conditions.ALPHA,
        "amendment_required": False,
        "amendment_note": "no change to the frozen multiplicity design is made or needed",
    }


def _metrics_section() -> dict[str, Any]:
    return {
        "mean_table": [
            "RMSE",
            "MSE",
            "MAE",
            "signed error",
            "aggregate relative error",
            "observed/expected",
            "common-power Tweedie deviance (evaluation-only floor)",
            "Spearman rank correlation",
            "expenditure capture",
            "observed and predicted aggregates",
            "absolute and relative RMSE reduction against both mandatory baselines",
        ],
        "primary_mean_model": "primary_ols (uncalibrated)",
        "descriptive_mean_models": [
            "ridge",
            "calibrated_ols",
            "traditional_reduced",
            "actuarial",
            "nonlinear",
        ],
        "no_post_holdout_selection": True,
        "h4_capture": {
            "capacities": dict(spec.CAPTURE_FRACTIONS),
            "principal": spec.PRINCIPAL_CAPACITY,
            "k": "k = ceil(capacity fraction x n) in exact arithmetic",
            "ties": "ascending original index (frozen)",
            "reported": [
                "exact capacity",
                "captured expenditure",
                "share",
                "absolute percentage-point and relative improvement over prior-year ranking",
                "uniform-random expectation using the actual k/n",
                "perfect hindsight",
                "fraction of hindsight",
            ],
            "no_capacity_optimization": True,
            "not_savings": "capture of realized expenditure is not a savings estimate",
        },
        "high_cost_discrimination": {
            "thresholds": [
                "fixed 25,000",
                "fixed 50,000",
                "fixed 100,000",
                "full-development lower-empirical 95th percentile",
            ],
            "event": "y >= threshold (inclusive)",
            "metrics": [
                "prevalence",
                "ROC-AUC",
                "average precision",
                "precision and recall at the capacities",
            ],
            "scores": "mean predictions are ranking scores, not probabilities; no dedicated classifier is fitted",
            "sparse_rule": "fewer than 11 events or non-events: metrics suppressed; undefined metrics reported as None",
        },
        "thresholds": {
            "fixed_dollars": list(spec.FIXED_THRESHOLDS),
            "exploratory_attachment": spec.EXPLORATORY_ATTACHMENT,
            "development_percentile": "lower empirical 95th percentile of full-development TOTEXPY2 in constant 2024 dollars (see the manifest); never estimated on the holdout",
        },
    }


def _distribution_section() -> dict[str, Any]:
    return {
        "primary": "D2_two_part_lognormal",
        "alternative": "D1_two_part_gamma",
        "mandatory_baseline": "B1_prior_year_group_empirical",
        "baseline": "B0_training_marginal",
        "diagnostic_only": "D3_tweedie_cpg (no distribution scores)",
        "quantile_only": "D4_hgb_quantile (no full-distribution scores; no invented 95 percent interval)",
        "fitted_parameters": "exact full-development fitted parameters (manifest); no recalibration, no refit",
        "scores": [
            "CRPS",
            "mixed log score",
            "common-level pinball loss",
            "implied mean RMSE",
            "aggregate bias",
            "zero-probability calibration",
            "positive-expenditure Brier score",
            "high-cost probability calibration",
            "interval coverage and width",
            "tail exceedance rates",
            "expected-excess calibration",
        ],
        "implementation": "the unchanged Phase 5 scoring and summary functions (uncertainty.evaluate and uncertainty.scoring) applied to the holdout predictions; numerical safeguards are preserved; undefined or infinite scores are reported transparently",
        "anchoring": {
            "status": "excluded",
            "reason": "the frozen AC4 criterion failed in Phase 6; anchored distributions are not evaluated and stay a documented rejected sensitivity; OLS means are never combined with D2 variances or quantiles",
        },
    }


def _financial_section() -> dict[str, Any]:
    return {
        "quantities": [
            "aggregate bias",
            "individual high-cost event frequency",
            "expected excess",
            "observed versus expected aggregate excess",
            "retained and excess identities",
            "conditional-quantile calibration",
            "upper-tail exceedance",
        ],
        "attachments": list(spec.ATTACHMENTS),
        "exploratory_attachment": spec.EXPLORATORY_ATTACHMENT,
        "interpretation": "observed/expected below 1 means the model overpredicts; undefined denominators are reported as undefined",
        "limits": "one aggregate realization does not validate a 95 or 99 percent portfolio quantile; no dependence or shock parameter is refit on the holdout; no new scenario matrix is run; total expenditure is not insurer-paid claims",
    }


def _calibration_section() -> dict[str, Any]:
    return {
        "decile_calibration": "bins formed from the holdout predictions of the evaluated model alone (ties by ascending index); no outcome is used to choose a boundary",
        "prior_year_groups": "fixed dollar edges (Phase 5)",
        "predicted_quintiles": "from the holdout predictions of primary_ols alone",
        "audit_groups": "valid levels of evaluation-only variables with at most 12 levels, plus missing; evaluation-only",
        "suppression": "groups below 100 persons are suppressed with complementary suppression of the smallest remaining group when exactly one group is hidden",
        "claims": "no causal discrimination or regulatory-compliance claim is made",
    }


def _workflow_section() -> dict[str, Any]:
    return {
        "steps": [
            "verify protocol, executor and manifest digests",
            "verify the explicit human authorization naming the exact digests",
            "verify the HC-257 archive checksum, size, member name, size and CRC-32 (metadata only)",
            "extract only the authorized member",
            "structural validation of the predictor stage",
            "apply the frozen eligibility and feature transforms",
            "generate and hash-seal predictions before any outcome is read",
            "read outcomes and evaluate the frozen metrics and hypotheses",
            "disclosure-reviewed aggregate reports",
            "immutable hash-chained receipts at every step",
        ],
        "states": list(spec.STATES),
        "operations": list(spec.OPERATIONS),
        "isolation": {
            "predictor_stage": "field-level allowlist projection: the second-year outcome fields cannot be read; an attempt raises",
            "prediction_stage": "receives only the predictor table; the holdout outcome is NaN in the modeling table so any use is visible",
            "outcome_stage": "reads only the outcome fields after the predictions are sealed",
            "limitation": "the one fixed-width file contains predictors and outcomes together; the isolation is by projection and code boundary and is not physical separation",
        },
        "outputs": "aggregate reports only; person-level values never leave memory; cells below 11 are suppressed",
        "receipts": "append-only, read-only files, each naming the SHA-256 of the previous receipt",
    }


def _recovery_section() -> dict[str, Any]:
    return {
        "distinctions": {
            "first_access": "first extraction of the authorized member (recorded in the EXTRACTED receipt)",
            "prediction_generation": "refit and sealed predictions (once)",
            "outcome_evaluation": "reading outcomes and scoring (once)",
            "report_regeneration": "re-rendering reports from the recorded result; allowed after completion",
            "deterministic_verification_rerun": "recomputation from the sealed predictions; must reproduce the recorded result digest; allowed after completion",
        },
        "untouched": "the holdout is no longer untouched after the first authorized access; this is recorded and never reset",
        "resume": "an interrupted execution may resume only under the same protocol digest, the same artifacts and the same authorization; a second start is refused",
        "no_new_protocol": "no new protocol may be created after results are described as independent confirmation",
        "post_access_defects": [
            "preserve all receipts",
            "stop for human review",
            "document the exposure",
            "distinguish mechanical corrections from methodological changes",
            "never silently reset the holdout state",
            "never retrain automatically",
        ],
    }


def _code_section(root: Path) -> dict[str, Any]:
    digest, hashes = executor_modules_digest(root, ORIGINAL_EXECUTOR_MODULES)
    return {
        "executor_modules_digest_sha256": digest,
        "files": hashes,
        "dependency_files_sha256": dependency_hashes(root),
    }


def _synthetic_section(root: Path) -> dict[str, Any]:
    path = root / spec.SYNTHETIC_REPORT_PATH
    if not path.is_file():
        return {
            "passed": False,
            "report": spec.SYNTHETIC_REPORT_PATH,
            "reason": "report missing",
        }
    rep = json.loads(path.read_text("utf-8"))
    return {
        "report": spec.SYNTHETIC_REPORT_PATH,
        "report_sha256": _sha(path),
        "passed": bool(rep.get("passed")),
        "n_checks": len(rep.get("checks", [])),
        "statement": "synthetic validation checks mechanics against known answers on synthetic data only; no holdout record was used",
    }


def _reconciliation_section(root: Path) -> dict[str, Any]:
    rep = _read(root, RECON_REPORT)
    return {
        "report": RECON_REPORT,
        "report_sha256": _sha(root / RECON_REPORT),
        "unresolved_items": rep["unresolved_items"],
        "amendment_required": rep["amendment_required"],
        "amendment_note": rep["amendment_note"],
        "selected_procedures_match_locked_roles": rep["selected_procedures"]["match"],
        "hypothesis_definitions_agree_with_model_development_protocol": rep[
            "hypothesis_definitions"
        ]["all_agree"],
        "decisions": {r["id"]: r["resolution"] for r in rep["decisions"]},
        "amendment_001_historical_assertion": rep["amendment_001_historical_assertion"],
    }


def build_protocol(root: Path) -> dict[str, Any]:
    approved = _read(root, aa.APPROVED_PATH)
    amend2 = _read(root, a2.APPROVED_PATH)
    p4 = _read(root, protocol4.PROTOCOL_PATH)
    p5 = _read(root, protocol5.PROTOCOL_PATH)
    p6 = _read(root, protocol6.PROTOCOL_PATH)
    doc: dict[str, Any] = {
        "document": "final_holdout_protocol",
        "protocol_id": spec.PROTOCOL_ID,
        "schema_version": 1,
        "status": "PROPOSED",
        "phase": "7A",
        "date": spec.LOCK_DATE,
        "parent": {
            "research_specification_digest_sha256": si.FROZEN_V1_DIGEST,
            "research_specification_tag": si.FREEZE_TAG,
            "amendment_001_digest_sha256": approved["integrity"][
                "amendment_digest_sha256"
            ],
            "amendment_002_digest_sha256": amend2["integrity"][
                "amendment_digest_sha256"
            ],
            "model_development_protocol_digest_sha256": p4["integrity"][
                "protocol_digest_sha256"
            ],
            "model_development_protocol_tag": protocol4.PROTOCOL_TAG,
            "predictive_uncertainty_protocol_digest_sha256": p5["integrity"][
                "protocol_digest_sha256"
            ],
            "predictive_uncertainty_protocol_tag": "predictive-uncertainty-protocol-v1",
            "financial_risk_protocol_digest_sha256": p6["integrity"][
                "protocol_digest_sha256"
            ],
            "financial_risk_protocol_tag": protocol6.spec.TAG,
            "phase6_checkpoint": spec.PHASE6_CHECKPOINT,
            "phase6_tree": spec.PHASE6_TREE,
            "phase6_results_sha256": _sha(root / PHASE6_REPORT),
            "phase7a_preflight_sha256": _sha(root / PREFLIGHT_REPORT),
            "phase7a_reconciliation_sha256": _sha(root / RECON_REPORT),
            "proposed_checklist_sha256": _sha(root / spec.PROPOSED_CHECKLIST_PATH),
        },
        "lock_files": {n: _sha(root / n) for n in protocol4.LOCK_FILES},
        "libraries": {lib: metadata.version(lib) for lib in artifacts.LIBRARIES},
        "authorized_scope": {
            "phase_7a": "preparation, validation and freeze of this protocol with synthetic data only",
            "holdout": "HC-257 remains sealed; this protocol grants no access",
            "phase_7b": "requires a separate explicit human authorization naming this protocol's digest (template: configs/final_holdout_authorization_template.json, inactive)",
        },
        "holdout_identity": {
            "source_id": spec.HOLDOUT_SOURCE,
            "panel": spec.HOLDOUT_PANEL,
            "years": list(spec.HOLDOUT_YEARS),
            "archive_sha256": spec.HOLDOUT_ARCHIVE["sha256"],
            "archive_size_bytes": spec.HOLDOUT_ARCHIVE["size_bytes"],
            "member": spec.HOLDOUT_ARCHIVE["member"],
            "member_size_bytes": spec.HOLDOUT_ARCHIVE["member_size_bytes"],
            "member_crc32": spec.HOLDOUT_ARCHIVE["member_crc32"],
            "documented_layout_file_sha256": spec.HOLDOUT_ARCHIVE["layout_file_sha256"],
        },
        "prohibited": list(PROHIBITIONS),
        "reconciliation": _reconciliation_section(root),
        "objectives": _objectives(),
        "final_procedures": _procedures_section(root),
        "feature_policies": _features_section(root),
        "eligibility_and_weights": _eligibility_section(),
        "inference": _inference_section(),
        "multiplicity": _multiplicity_section(),
        "metrics": _metrics_section(),
        "distribution_evaluation": _distribution_section(),
        "financial_risk": _financial_section(),
        "calibration_and_subgroups": _calibration_section(),
        "workflow": _workflow_section(),
        "recovery_and_post_access_policy": _recovery_section(),
        "disclosure": {
            "min_cell": spec.MIN_CELL,
            "min_group": spec.MIN_GROUP,
            "rules": "cells below 11 suppressed; no person-level values; the executor refuses to write a report that fails the frozen disclosure audit",
        },
        "interpretation": {
            "expenditure": "MEPS total expenditure is not insurer-paid or employer-paid claims",
            "population": "one survey panel is not an employer portfolio; no pricing, underwriting or savings claim is made",
            "holdout_result": "a single evaluation: it is evidence about generalization to a later panel under the frozen procedures, not proof of causal or regulatory claims",
        },
        "reproducibility": {
            "workers": spec.MAX_WORKERS,
            "threads": spec.MAX_THREADS,
            "execution_environment": "OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2",
        },
        "synthetic_validation": _synthetic_section(root),
        "code_reference": _code_section(root),
        "freeze": None,
    }
    doc["integrity"] = {
        "protocol_digest_sha256": spec_mod.canonical_digest(doc),
        "digest_convention": "sha256 of canonical JSON (sorted keys, compact separators, ascii) of every top-level field except 'integrity'",
        "is_freeze_digest": False,
    }
    return doc


def build_authorization_template(root: Path) -> dict[str, Any]:
    """The INACTIVE template; names the protocol digest of the *current* protocol file."""
    proto = _read(root, PROTOCOL_PATH)
    return guard.build_template(
        protocol_digest=proto["integrity"]["protocol_digest_sha256"],
        executor_digest=executor_modules_digest(root, ORIGINAL_EXECUTOR_MODULES)[0],
    )


# ------------------------------------------------------------------- rendering
def _fmt(v: Any) -> str:
    return json.dumps(v, sort_keys=True) if isinstance(v, dict | list) else str(v)


def _render_section(title: str, value: Any, depth: int = 2) -> list[str]:
    lines = [f"{'#' * depth} {title}", ""]
    if isinstance(value, dict):
        for k, v in value.items():
            if isinstance(v, dict | list) and len(json.dumps(v)) > 160:
                lines.append(f"- **{k}**:")
                lines.append("")
                lines.append("  ```json")
                lines.append(
                    "  " + json.dumps(v, indent=1, sort_keys=True).replace("\n", "\n  ")
                )
                lines.append("  ```")
            else:
                lines.append(f"- **{k}**: {_fmt(v)}")
    elif isinstance(value, list):
        lines.extend(f"- {_fmt(v)}" for v in value)
    else:
        lines.append(str(value))
    lines.append("")
    return lines


def render_doc(doc: dict[str, Any]) -> str:
    lines = [
        f"# Final holdout protocol ({doc['protocol_id']})",
        "",
        f"**Status: {doc['status']}.** Phase {doc['phase']}, {doc['date']}. "
        "This protocol defines the single final evaluation on the sealed holdout HC-257. "
        "**It authorizes nothing**: HC-257 has not been extracted, parsed, inspected, "
        "summarized or evaluated, and access remains default-deny until a separate explicit "
        "human authorization naming this protocol's digest exists.",
        "",
        f"Protocol digest (sha256): `{doc['integrity']['protocol_digest_sha256']}`",
        "",
        "No cryptographic signature is claimed; a freeze is a canonical digest plus an "
        "ordinary annotated unsigned local tag.",
        "",
    ]
    skip = {
        "document",
        "protocol_id",
        "schema_version",
        "status",
        "phase",
        "date",
        "integrity",
    }
    for key, value in doc.items():
        if key in skip:
            continue
        lines.extend(_render_section(key.replace("_", " "), value))
    return "\n".join(lines).rstrip() + "\n"


# ------------------------------------------------------------------ verification
def _git(root: Path, *args: str) -> tuple[int, bytes]:
    out = subprocess.run(["git", *args], cwd=root, capture_output=True, check=False)
    return out.returncode, out.stdout


def verify_protocol(root: Path, *, check_git: bool = False) -> list[str]:
    """All problems found (empty list = verified)."""
    problems: list[str] = []
    path = root / PROTOCOL_PATH
    if not path.is_file():
        return ["protocol file missing"]
    doc = json.loads(path.read_text("utf-8"))
    if spec_mod.canonical_digest(doc) != doc.get("integrity", {}).get(
        "protocol_digest_sha256"
    ):
        problems.append("protocol digest does not recompute")
    status = doc.get("status")
    if status not in ("PROPOSED", "FROZEN"):
        problems.append(f"unknown status {status!r}")
    if not si.verify_specification(root).ok:
        problems.append("frozen specification does not verify")
    if not aa.verify_approved_amendment(root).ok:
        problems.append("amendment 001 does not verify")
    if not a2.verify_amendment(root).ok:
        problems.append("amendment 002 does not verify")
    if protocol4.verify_protocol(root)["problems"]:
        problems.append("model-development protocol does not verify")
    if protocol5.verify_protocol(root):
        problems.append("predictive-uncertainty protocol does not verify")
    if protocol6.verify_protocol(root):
        problems.append("financial-risk protocol does not verify")
    for n in protocol4.LOCK_FILES:
        if doc.get("lock_files", {}).get(n) != _sha(root / n):
            problems.append(f"lock file {n} differs from the protocol record")
    problems += [f"manifest: {p}" for p in artifacts.verify_manifest(root)]
    rebuilt = build_protocol(root)
    skip = {"integrity", "status", "freeze", "date"}
    for key in rebuilt:
        if key in skip:
            continue
        if json.dumps(rebuilt[key], sort_keys=True) != json.dumps(
            doc.get(key), sort_keys=True
        ):
            problems.append(f"section {key!r} differs from the code's constants")
    config = _read(root, "configs/data_sources.json")
    try:
        AccessPolicy.from_sources_config(config, authorized=("HC-244",)).grant(
            "HC-257", "parse"
        )
        problems.append("holdout access is not denied")
    except SealedHoldoutError:
        pass
    if (root / spec.AUTHORIZATION_PATH).exists() and status != "FROZEN":
        problems.append("an authorization exists for a protocol that is not frozen")
    tmpl_path = root / spec.AUTH_TEMPLATE_PATH
    if not tmpl_path.is_file():
        problems.append("inactive authorization template missing")
    else:
        tmpl = json.loads(tmpl_path.read_text("utf-8"))
        if (
            tmpl.get("active") is not False
            or tmpl.get("document") != "phase7_authorization_template"
        ):
            problems.append("authorization template is not inactive")
        if status == "FROZEN" and tmpl.get("protocol_digest_sha256") != doc.get(
            "integrity", {}
        ).get("protocol_digest_sha256"):
            problems.append(
                "authorization template does not name the frozen protocol digest"
            )
        if tmpl.get("integrity", {}).get(
            "authorization_digest_sha256"
        ) != guard.authorization_digest(tmpl):
            problems.append("authorization template digest does not recompute")
        if tmpl.get("archive_sha256") != spec.HOLDOUT_ARCHIVE["sha256"]:
            problems.append("authorization template does not name the archive digest")
    doc_path = root / DOC_PATH
    if not doc_path.is_file() or doc_path.read_text("utf-8") != render_doc(doc):
        problems.append("protocol document does not match the protocol JSON")
    if status == "FROZEN":
        if not doc.get("synthetic_validation", {}).get("passed"):
            problems.append("a FROZEN protocol requires a passing synthetic validation")
        if not doc.get("freeze"):
            problems.append("a FROZEN protocol must carry its freeze record")
        if check_git:
            code, kind = _git(root, "cat-file", "-t", f"refs/tags/{spec.TAG}")
            if code != 0 or kind.strip() != b"tag":
                problems.append("annotated tag missing")
            else:
                for rel in (PROTOCOL_PATH, DOC_PATH, spec.MANIFEST_PATH):
                    code, content = _git(root, "show", f"{spec.TAG}:{rel}")
                    if code != 0 or content != (root / rel).read_bytes():
                        problems.append(f"{rel} differs from its tag content")
    return problems


def freeze_protocol(root: Path, approved_digest: str) -> dict[str, Any]:
    problems = verify_protocol(root)
    if problems:
        raise ValueError("protocol does not verify: " + "; ".join(problems))
    doc = _read(root, PROTOCOL_PATH)
    if doc["status"] != "PROPOSED":
        raise ValueError("only a PROPOSED protocol can be frozen")
    if not doc["synthetic_validation"].get("passed"):
        raise ValueError("synthetic validation has not passed")
    if approved_digest != doc["integrity"]["protocol_digest_sha256"]:
        raise ValueError("approved digest does not match the proposed protocol digest")
    frozen = {k: v for k, v in doc.items() if k != "integrity"}
    frozen["status"] = "FROZEN"
    frozen["freeze"] = {
        "proposed_protocol_digest_sha256": approved_digest,
        "frozen_on": spec.LOCK_DATE,
        "tag": spec.TAG,
        "signature": "none (no signing key configured; the tag is an ordinary annotated local tag)",
    }
    frozen["integrity"] = {
        "protocol_digest_sha256": spec_mod.canonical_digest(frozen),
        "digest_convention": doc["integrity"]["digest_convention"],
        "is_freeze_digest": True,
    }
    return frozen


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--write", action="store_true")
    v = sub.add_parser("verify")
    v.add_argument("--check-git", action="store_true")
    f = sub.add_parser("freeze")
    f.add_argument("--approve-digest", required=True)
    r = sub.add_parser("render")
    r.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    root: Path = args.root
    if args.command == "build":
        doc = build_protocol(root)
        if args.write:
            if (root / PROTOCOL_PATH).exists() and _read(root, PROTOCOL_PATH)[
                "status"
            ] == "FROZEN":
                print("refusing to overwrite a FROZEN protocol")
                return 2
            _write(
                root / PROTOCOL_PATH, json.dumps(doc, indent=2, sort_keys=True) + "\n"
            )
            _write(root / DOC_PATH, render_doc(_read(root, PROTOCOL_PATH)))
        print(doc["integrity"]["protocol_digest_sha256"])
        return 0
    if args.command == "render":
        doc = _read(root, PROTOCOL_PATH)
        if args.write:
            _write(root / DOC_PATH, render_doc(doc))
        return 0
    if args.command == "verify":
        problems = verify_protocol(root, check_git=args.check_git)
        print(json.dumps({"problems": problems, "ok": not problems}, indent=1))
        return 0 if not problems else 1
    frozen = freeze_protocol(root, args.approve_digest)
    _write(root / PROTOCOL_PATH, json.dumps(frozen, indent=2, sort_keys=True) + "\n")
    _write(root / DOC_PATH, render_doc(_read(root, PROTOCOL_PATH)))
    print(frozen["integrity"]["protocol_digest_sha256"])
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Model-development protocol: build, verify and (gated) freeze.

The protocol JSON is assembled from the code's own constants (``spec``, ``budget``)
and from committed governance records, so it cannot drift from the implementation; the
verifier rebuilds it and compares section by section.  The status is ``PROPOSED``
until every *blocking* decision is resolved (an approved amendment where the protocol
departs from frozen specification text) **and** the synthetic validation report passes;
only then may :func:`freeze_protocol` produce a ``FROZEN`` document, after which the
annotated local tag ``model-development-protocol-v1`` is created by the operator (this
module never creates a tag, remote or release).

Commands::

    python -m healthcare_cost.modeling.protocol build   [--write]
    python -m healthcare_cost.modeling.protocol verify  [--check-git]
    python -m healthcare_cost.modeling.protocol freeze  --approve-digest <sha256>

No cryptographic signature is claimed.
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
from healthcare_cost.governance import amendment_approval as aa
from healthcare_cost.governance import spec_integrity as si
from healthcare_cost.modeling import budget, spec

PROTOCOL_PATH: Final = "configs/model_development_protocol_v1.json"
SYNTHETIC_REPORT: Final = "reports/model_pipeline_synthetic_validation.json"
BENCHMARK_REPORT: Final = "reports/model_pipeline_benchmark.json"
PROTOCOL_ID: Final = "model-development-protocol-v1"
PROTOCOL_TAG: Final = "model-development-protocol-v1"
LOCK_DATE: Final = "2026-12-04"
CODE_GLOB: Final = "src/healthcare_cost/modeling/*.py"
LOCK_FILES: Final = (
    "requirements.lock",
    "requirements-phase3.lock",
    "requirements-phase4.lock",
)
#: sections whose mismatch is a *staleness warning* (regenerate) rather than tampering
VOLATILE_SECTIONS: Final = ("code_reference", "synthetic_validation", "budget")
LIBRARIES: Final = ("numpy", "pandas", "scipy", "scikit-learn", "statsmodels")

PROHIBITIONS: Final = (
    "fitting any model on real MEPS records during Phase 4A",
    "empirical hyperparameter search in Phase 4A",
    "portfolio or aggregate-risk simulation",
    "any access to HC-257 (extract, parse, inspect, summarize) or a holdout feature pipeline",
    "winsorizing, trimming or capping any outcome, predictor or prediction",
    "log-outcome models without a separately approved retransformation",
    "XGBoost, LightGBM, PyTorch or TensorFlow",
    "quantile regression, predictive distributions or severity-distribution fitting (Phase 5)",
    "naive t tests or confirmatory superiority claims from development cross-validation",
    "committing person-level predictions, identifiers, fold assignments, serialized models or raw arrays",
    "changing the frozen specification, amendment 001, the frozen inference modules or the frozen EDA results",
    "downloading HC-225, HC-234 or HC-036; modifying the consumer-credit-risk repository",
)

PREPROCESSING: Final[dict[str, Any]] = {
    "principle": "every transformation is fitted on training rows only (inside each inner "
    "training fold and, separately, on the full outer-training set); validation, "
    "evaluation and holdout rows never enter any fitted quantity",
    "reserved_codes": {
        "-1,-2": "structural (not in universe / inapplicable)",
        "-7,-8,-9,-15": "ordinary item missing",
        "-99": "parse failure; treated as ordinary missing and counted",
        "other negative values": "legitimate values (for example negative family income carries code 0 and is valid)",
    },
    "kinds": {
        "linear": "OLS and ridge: one-hot categories (reference = most frequent training level, ties to the smallest code), structural and ordinary-missing as separate levels (categorical) or indicators (numeric), training-median imputation, log1p copy of nonnegative dollar variables, standardization, constant-column removal, exact-redundancy pruning",
        "glm": "two-part logistic and Gamma parts and Tweedie: the linear treatment except that nonnegative dollar and count predictors enter only as log1p (no raw-scale column); a mathematical/implementation decision because exp(linear predictor) is numerically unstable on raw heavy-tailed leverage",
        "tree": "random forest and HGB: ordered codes numeric for binary and ordinal variables, nominal variables one-hot, same missingness treatment, no scaling, no log1p, no redundancy pruning",
    },
    "rare_and_unseen_levels": f"levels with fewer than {spec.MIN_COLUMN_COUNT} training rows are pooled into one rare column; levels unseen in training map to the rare column if it exists, else to the reference level; counts are recorded",
    "indicators": f"structural / ordinary-missing indicators exist only when the training fold has at least {spec.MIN_COLUMN_COUNT} rows in that state",
    "constant_features": "columns constant in the training rows are dropped and listed",
    "deterministic_column_order": "feature-policy order (sorted harmonized names); within a variable: value, structural indicator, missing indicator, one-hot levels sorted numerically then M then S, log1p",
    "accounting_redundancy": {
        "known_identities": "TOTEXPY1 equals the sum of the ten service-type expenditures exactly; the eight registered payment sources sum to TOTEXPY1 within rounding (not an exact dependency)",
        "linear_and_glm_rule": f"sequential Gram-Schmidt on the standardized design in a fixed priority order (accounting totals {list(spec.REDUNDANCY_LAST)} last); a column is dropped when at most {spec.REDUNDANCY_TOLERANCE:g} of its variance is unexplained by accepted columns",
        "information_retained": "dropping an exactly redundant column removes no information from the linear span; near-redundant payment sources are retained (rounding information) and handled by the least-squares minimum-norm / ridge / penalized solvers",
        "tree_rule": "no pruning: exact dependence does not harm axis-aligned trees and an accounting total is a useful single split variable",
    },
    "transformations": "log1p only for nonnegative dollar (and, for the log-link kind, count) predictors, applied without any evaluation-fold information; no outcome transformation of any kind",
    "no_global_steps": "no global complete-case analysis, imputation, scaling or encoding before cross-validation; numeric category codes are never used as continuous predictors in linear/GLM kinds",
}

SAFEGUARDS: Final[dict[str, Any]] = {
    "no_winsorizing_trimming_or_caps": True,
    "nonnegative_rule": "final prediction = max(raw, 0); raw predictions are retained; negative-prediction prevalence and the RMSE effect of clipping are reported",
    "finite_prediction_rule": "every prediction must be finite; otherwise the configuration fit is invalid (never silently repaired)",
    "failure_reasons": list(spec.FAILURE_REASONS),
    "convergence": f"lbfgs, max_iter {spec.SOLVER_MAX_ITER}, tol {spec.SOLVER_TOL:g}; any ConvergenceWarning is a failure",
    "overflow_and_explosion": f"a raw prediction above {spec.PREDICTION_EXPLOSION_FACTOR:g} x the largest training outcome marks the fit invalid (numerical failure flag, not a cap)",
    "degenerate_classes": f"logistic part needs at least {spec.MIN_CLASS_COUNT} zeros and {spec.MIN_CLASS_COUNT} positives; Gamma part needs at least {spec.MIN_POSITIVE_COUNT} positives",
    "unregularized_gamma": "alpha = 0 is a candidate; if it fails under the rules above it is excluded and recorded (not tuned around)",
    "ols_rank_deficiency": f"minimum-norm least squares (numpy gelsd, rcond {spec.RANK_RCOND:g}); rank and condition number recorded; not a failure",
    "configuration_failure_policy": "a configuration that fails in any inner fold is excluded from selection in that entire outer fold (identical treatment of all three inner folds)",
    "refit_failure_policy": "if the selected configuration fails to refit on the full outer-training set, the next configuration in the same deterministic ranking is used and the fallback is recorded; if none succeeds the family-fold FAILED",
    "family_failure_policy": "a family that FAILED in any outer fold is removed from every procedure roster in all folds (roster identical across folds) and recorded; OLS failing is a procedure failure; failed predictions are never replaced by the historical mean",
    "tolerances": {
        "selection_tie_relative": spec.TIE_RELATIVE_TOLERANCE,
        "repeat_run_relative": spec.RELATIVE_REPRODUCIBILITY_TOLERANCE,
        "cross_platform_relative_documented": spec.CROSS_PLATFORM_TOLERANCE,
    },
}

SELECTION: Final[dict[str, Any]] = {
    "score": "pooled inner-validation equal-panel MSE: mean over panels of the panel MSE computed on all inner-validation observations pooled over the three inner folds (not a mean of fold RMSEs); selection on MSE equals selection on RMSE",
    "tie_rule": f"candidates within a relative {spec.TIE_RELATIVE_TOLERANCE:g} of the best score are tied; the simplest wins",
    "configuration_order_simplest_first": {
        f: [c.id for c in spec.GRIDS[f]] for f in spec.GRIDS
    },
    "family_simplicity_order": list(spec.FAMILY_SIMPLICITY_ORDER),
    "hyperparameter_selection": "within one family, inside one outer fold, from inner scores",
    "family_selection": "inside one outer fold, from the inner score of each family's own selected configuration (same inner folds); distinct call from hyperparameter selection; outer performance is never used",
    "procedures": {k: list(v) for k, v in spec.PROCEDURES.items()},
    "limitation": "inner scores of the selected configurations are selection-biased, and families with larger grids benefit more; comparisons are made only on honest outer predictions",
}

HYPOTHESES: Final[dict[str, Any]] = {
    "common": "descriptive development-CV contrasts only; positive difference favours the candidate; no p-value, no naive t test, no confirmatory claim",
    "H1": {
        "candidate": "procedure 'traditional' under the primary policy (54 variables)",
        "comparator": "the same procedure, selected independently inside each training partition, under no_prior_year_expenditure (35 variables: all 19 expenditure-derived variables removed, utilization counts retained)",
        "contrast": "MSE(reduced) - MSE(primary) on identical outer evaluation rows",
        "variant_frozen_wording": "reduced policy forced to the model class the primary procedure chose in the same outer fold, hyperparameters tuned independently",
    },
    "H2": {
        "candidate": "procedure 'actuarial' (Tweedie or two-part Gamma; family and hyperparameters nested)",
        "comparator": "frozen M1 (OLS), the predefined linear comparator (ridge is descriptive only and does not replace it)",
        "contrast": "MSE(OLS) - MSE(actuarial)",
    },
    "H3": {
        "candidate": "procedure 'nonlinear' (HGB or random forest; family and hyperparameters nested)",
        "comparator": "procedure 'actuarial' (nested)",
        "contrast": "MSE(actuarial) - MSE(nonlinear)",
        "variant_frozen_wording": "frozen M4 (HGB alone) against the traditional winner (procedure 'traditional')",
    },
    "H4": {
        "candidate": "ranking by the procedure 'overall' conditional mean (all five families, nested)",
        "comparator": "ranking by prior-year expenditure TOTEXPY1 (frozen M0 history ranking)",
        "metric": "share of realized TOTEXPY2 captured by the top k = ceil(f n) persons; f = 5% primary, 1% and 10% sensitivities; ties by ascending original index",
        "references": "perfect hindsight and random expectation (k/n) are reported; capture results never alter RMSE-based selection",
    },
    "H5": "descriptive aggregate relative error and observed/expected ratio per panel; no test",
}

METRICS: Final[dict[str, Any]] = {
    "primary": "pooled RMSE in constant 2024 dollars = sqrt(mean over panels of panel MSE)",
    "secondary": [
        "MSE",
        "MAE (equal-panel mean of panel MAEs)",
        "signed bias",
        "aggregate relative error and observed/expected ratio (panel-specific and person-pooled)",
        f"common-power Tweedie deviance, power {spec.DEVIANCE_POWER}, predictions floored at ${spec.DEVIANCE_PREDICTION_FLOOR:g} (constant 2024) in the deviance only; never used for RMSE, selection or cross-power comparison",
        "Spearman rank correlation (person-pooled and by panel)",
        "capture of realized spending at 5% (primary), 1% and 10% with perfect-hindsight and random-expectation bounds",
    ],
    "two_part_diagnostics": "Brier score, probability calibration bins, positive-severity error (formal calibration reserved for Phase 5)",
    "pooling_rule": "pooled and panel-specific values are always both reported; a mean of fold RMSEs is never reported as pooled RMSE",
    "weighted_evaluation": "sensitivity F: weighted (LONGWT) and unweighted metrics on the same primary B/C rows; descriptive",
    "high_cost": {
        "fixed_thresholds_constant_2024": list(spec_mod.ATTACHMENTS_CONSTANT_2024),
        "inclusive_rule": ">=",
        "percentile": "lower empirical 95th percentile computed from the corresponding outer-training partition only (never the EDA development percentile)",
        "use": "predicted conditional means are descriptive ranking scores, not exceedance probabilities; no dedicated classifiers",
    },
}

INFERENCE: Final = (
    "Amendment 001 and the frozen inference modules are preserved unchanged: PSU-clustered "
    "stratified linearized t on paired squared-error differences, one-sided, design df "
    "(#PSU - #strata) >= 100, finite strictly positive variance, influential-PSU diagnostics, "
    "Holm m = 4 with the H4 placeholder p = 1, descriptive fallback. Development "
    "cross-validation is exploratory and selection-biased; any uncertainty display is "
    "labelled conditional and descriptive. Final H1-H3 inference is reserved for HC-257."
)

RECONCILIATION: Final[list[dict[str, Any]]] = [
    {
        "id": "U1",
        "topic": "H3 candidate and comparator",
        "frozen_text": "candidate M4 (one gradient-boosting family); comparator the traditional winner (best of M1, M2, M3)",
        "protocol_text": "candidate: nested-selected nonlinear (HGB or RF); comparator: nested-selected actuarial (Tweedie or two-part); the frozen wording is reported as a variant",
        "approval_required": "amendment 002",
        "blocks_freeze": True,
    },
    {
        "id": "U2",
        "topic": "Tweedie power selection",
        "frozen_text": "power chosen on development CV deviance; one common power reused for all comparisons",
        "protocol_text": "power is a hyperparameter selected jointly with alpha on inner-validation RMSE (MSE); no cross-power deviance comparison; common evaluation deviance power 1.5",
        "approval_required": "amendment 002",
        "blocks_freeze": True,
    },
    {
        "id": "U3",
        "topic": "candidate model families",
        "frozen_text": "M0-M4 only (M4: one gradient-boosting family)",
        "protocol_text": "adds RandomForestRegressor to the nonlinear roster and ridge as a descriptive linear benchmark (outside every selection set)",
        "approval_required": "amendment 002",
        "blocks_freeze": True,
    },
    {
        "id": "U4",
        "topic": "H1 operationalization",
        "frozen_text": "the same model class fitted with the reduced policy",
        "protocol_text": "same selection procedure run independently under the reduced policy; the frozen wording is reported as a variant",
        "approval_required": "amendment 002",
        "blocks_freeze": True,
    },
    {
        "id": "U5",
        "topic": "preprocessing refinement",
        "frozen_text": "reserved codes recoded to missing plus a missing-indicator, fitted in training folds",
        "protocol_text": "structural and ordinary missingness kept distinct; log1p-only dollar/count inputs for log-link models; deterministic redundancy pruning",
        "approval_required": "clarification recorded; approval requested but not blocking",
        "blocks_freeze": False,
    },
    {
        "id": "U6",
        "topic": "temporal sensitivity inner-fold seed",
        "frozen_text": "inner seed rule defined for outer folds 0-4 only",
        "protocol_text": f"sensitivity B uses protocol-defined inner seed {spec.TEMPORAL_INNER_FOLD_SEED}",
        "approval_required": "none (new seed in an unused range); disclosed",
        "blocks_freeze": False,
    },
    {
        "id": "U7",
        "topic": "Phase 3 interpretation text (accounting identity)",
        "frozen_text": "Phase 3 prose: total equals the sum of eight sources 'within one dollar for every person'",
        "protocol_text": "in cohort A about 20% of person-years have a nonzero payment-source residual and about 2% fall outside +-1 dollar (none reaches 5 dollars); the ten- and eight-source identities are the same residual; clarified in docs/phase4a_eda_reconciliation.md without editing frozen EDA outputs",
        "approval_required": "amendment of the EDA prose only if a correction is wanted",
        "blocks_freeze": False,
    },
]

ARTIFACTS: Final[dict[str, Any]] = {
    "location": "artifacts/model_runs/<run_id>/<scenario>/outer<k>/<family>/ (git-ignored)",
    "files": {
        "unit.json": "aggregate unit summary (scores, selections, failures, counts); no person-level values",
        "arrays.npz": "evaluation row indices and predictions; never committed",
        "receipt.json": "written last and atomically: unit key, context digest, file checksums",
    },
    "context_digest_fields": [
        "protocol digest",
        "specification digest",
        "amendment digest",
        "dataset digest",
        "feature-policy digest",
        "fold-assignment digest",
        "modeling-code digest",
        "lock hash",
        "seeds",
        "grids",
        "family roster",
    ],
    "stale_policy": "a checkpoint whose receipt does not verify or whose context digest differs is refused (StaleArtifactError), never silently reused",
    "tracked_content": "only disclosure-reviewed aggregates (cells below 11 suppressed, no maxima, no quantile above the 99th percentile)",
    "timeout_and_resume": "wall-clock deadline checked between units; completed units remain valid; the same command resumes; no grid, fold or family is changed on resume",
}

REPRODUCIBILITY: Final[dict[str, Any]] = {
    "python": "CPython 3.12.6",
    "seeds": {
        "outer_folds": spec.OUTER_FOLD_SEED,
        "inner_folds_base": spec.INNER_FOLD_SEED_BASE,
        "model": spec.MODEL_SEED,
        "temporal_inner": spec.TEMPORAL_INNER_FOLD_SEED,
        "per_fit": "(model_seed + 100003 * outer + 10007 * slot) mod (2**31 - 1); slot 0-2 inner folds, 3 the outer refit",
    },
    "workers_and_threads": f"at most {spec.MAX_WORKERS} workers and {spec.MAX_THREADS} native threads",
    "repeat_run": f"same machine and lock: predictions agree to a relative {spec.RELATIVE_REPRODUCIBILITY_TOLERANCE:g}",
    "cross_platform": f"documented relative tolerance {spec.CROSS_PLATFORM_TOLERANCE:g}; not asserted by tests",
}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_files(root: Path) -> list[Path]:
    return sorted(root.glob(CODE_GLOB))


def modeling_code_digest(root: Path) -> tuple[str, dict[str, str]]:
    hashes = {str(f.relative_to(root)): _sha256_file(f) for f in code_files(root)}
    text = json.dumps(hashes, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("ascii")).hexdigest(), hashes


def _read(root: Path, rel: str) -> Any:
    return json.loads((root / rel).read_text(encoding="utf-8"))


def _families_section() -> dict[str, Any]:
    classes = {
        "mean": "training-fold mean of TOTEXPY2 (no parameters tuned)",
        "persistence": "prediction = TOTEXPY1 in constant 2024 dollars (no parameters; zeros preserved)",
        "ols": "numpy.linalg.lstsq on [1, X] (identity link, untransformed outcome); statsmodels OLS used only for diagnostics and independent cross-checks",
        "ridge": "sklearn.linear_model.Ridge(solver='cholesky'); descriptive additional linear benchmark",
        "two_part": "sklearn LogisticRegression (L2, lbfgs) x GammaRegressor (log link, lbfgs, positives only)",
        "tweedie": "sklearn.linear_model.TweedieRegressor(link='log', lbfgs); power is a hyperparameter",
        "rf": "sklearn.ensemble.RandomForestRegressor (squared-error splitting, 200 trees, n_jobs=2)",
        "hgb": "sklearn.ensemble.HistGradientBoostingRegressor (no early stopping, no row-level internal validation)",
    }
    out: dict[str, Any] = {}
    for label, (family, frozen) in spec.PROTOCOL_LABELS.items():
        grid = spec.GRIDS.get(family)
        out[family] = {
            "protocol_label": label,
            "frozen_specification_label": frozen,
            "implementation": classes[family],
            "preprocessing_kind": spec.PREPROCESSING_KIND.get(family, "none"),
            "fixed_parameters": spec.FIXED_PARAMETERS.get(family, {}),
            "configurations": len(grid) if grid else 0,
            "configuration_ids": [c.id for c in grid] if grid else [],
            "selection_roles": [p for p, r in spec.PROCEDURES.items() if family in r],
        }
    out["two_part"]["joint_grid_note"] = (
        "logistic C x Gamma alpha = 12 joint configurations tuned on unconditional RMSE; a logistic fit depends only on C and a Gamma fit only on alpha, so seven component fits give all 12 predictions"
    )
    out["tweedie"]["power_note"] = (
        "powers 1.1/1.5/1.9 are tuned jointly with alpha on validation RMSE; deviances are not compared across powers; common evaluation-deviance power is 1.5"
    )
    out["hgb"]["loss_note"] = (
        "squared_error and poisson (log link; nonnegative-mean compatible and valid with zeros); gamma loss is not used because it requires positive outcomes"
    )
    return out


def _policies_section(root: Path) -> dict[str, Any]:
    from healthcare_cost.data.registry import feature_set

    registry = _read(root, "configs/variable_registry.json")
    out: dict[str, Any] = {}
    for p in spec.FEATURE_POLICIES:
        cols = list(feature_set(registry, p))
        out[p] = {
            "n_variables": len(cols),
            "column_digest_sha256": hashlib.sha256(
                json.dumps(cols).encode("ascii")
            ).hexdigest(),
        }
    out["fairness_audit"] = "audit-only variables; never a feature input"
    return out


def _sensitivities_section() -> list[dict[str, Any]]:
    out = []
    for sc in spec.SCENARIO_PLAN:
        item = dict(sc)
        item["families"] = list(spec.SCENARIO_FAMILIES.get(sc["name"], ()))
        item["outer_folds"] = budget.scenario_outer_folds(sc["fold_scheme"])
        out.append(item)
    return out


def _budget_section(root: Path) -> dict[str, Any]:
    out: dict[str, Any] = {
        "planning_budget_hours": spec.PLANNING_BUDGET_HOURS,
        "workers": spec.MAX_WORKERS,
        "max_configurations_per_family": spec.MAX_CONFIGS_PER_FAMILY,
        "fit_counts": budget.plan_fit_counts(),
        "synthetic_timing": None,
    }
    bench = root / BENCHMARK_REPORT
    if bench.is_file():
        rep = json.loads(bench.read_text("utf-8"))
        out["synthetic_timing"] = {
            "report": BENCHMARK_REPORT,
            "report_sha256": _sha256_file(bench),
            "estimate": rep.get("estimate"),
        }
    return out


def _synthetic_section(root: Path) -> dict[str, Any]:
    path = root / SYNTHETIC_REPORT
    if not path.is_file():
        return {"report": SYNTHETIC_REPORT, "present": False, "passed": False}
    rep = json.loads(path.read_text("utf-8"))
    return {
        "report": SYNTHETIC_REPORT,
        "present": True,
        "report_sha256": _sha256_file(path),
        "passed": bool(rep.get("all_passed")),
        "n_checks": rep.get("n_checks"),
    }


def build_protocol(root: Path) -> dict[str, Any]:
    """Assemble the PROPOSED protocol from the code's constants and committed records."""
    approved = _read(root, aa.APPROVED_PATH)
    p3 = _read(root, "configs/exploratory_analysis_protocol.json")
    digest, hashes = modeling_code_digest(root)
    unresolved = [r["id"] for r in RECONCILIATION if r["blocks_freeze"]]
    doc: dict[str, Any] = {
        "document": "model_development_protocol",
        "protocol_id": PROTOCOL_ID,
        "schema_version": 1,
        "status": "PROPOSED",
        "phase": "4A",
        "date": LOCK_DATE,
        "parent": {
            "research_specification_digest_sha256": si.FROZEN_V1_DIGEST,
            "research_specification_tag": si.FREEZE_TAG,
            "amendment_001_digest_sha256": approved["integrity"][
                "amendment_digest_sha256"
            ],
            "amendment_001_tag": aa.AMENDMENT_TAG,
            "exploratory_protocol_digest_sha256": p3["integrity"][
                "protocol_digest_sha256"
            ],
            "phase3_checkpoint": "542d868",
        },
        "lock_files": {name: _sha256_file(root / name) for name in LOCK_FILES},
        "libraries": {lib: metadata.version(lib) for lib in LIBRARIES},
        "authorized_scope": {
            "phase_4a": "synthetic-data implementation and validation only",
            "phase_4b": "development-panel (HC-244, HC-252) fitting after protocol freeze and a separate human authorization file naming the protocol digest",
            "holdout": "HC-257 stays sealed; no holdout feature pipeline exists; access is default-deny",
        },
        "prohibited": list(PROHIBITIONS),
        "target": {
            "outcome": "TOTEXPY2 in constant 2024 dollars (amount x I_2024 / I_year)",
            "population": "frozen cohort A (primary fitting and evaluation); weighted evaluation on the amended primary B/C population (A and ALL5RDS == 1)",
            "training_objective": "unweighted",
            "survey_weighting": "secondary, descriptive; weighted and unweighted metrics are reported on the same B/C population when comparing the effect of weighting",
            "excluded": "no future information or design variables as features; secondary private-insurance modeling is not part of model selection; total expenditure is not insurer-paid claims or employer liability",
        },
        "feature_policies": _policies_section(root),
        "families": _families_section(),
        "preprocessing": PREPROCESSING,
        "safeguards": SAFEGUARDS,
        "cross_validation": {
            "outer": f"{spec.N_OUTER_FOLDS} household-grouped folds; SHA-256 of 'seed|n_folds|Pnn:DUID' mod 5, seed {spec.OUTER_FOLD_SEED}; identical for every procedure; no stratification",
            "inner": f"{spec.N_INNER_FOLDS} folds by the same rule on the outer-training households, seed {spec.INNER_FOLD_SEED_BASE} + outer fold",
            "psu_grouped_sensitivity": "shared (VARSTR, VARPSU) cells hashed with the PSU fold seed; households checked to nest",
            "temporal_sensitivity": "train and select on Panel 26 only (inner folds by household, protocol seed), evaluate once on Panel 27",
            "per_outer_fold": [
                "restrict to outer-training households",
                "build inner folds",
                "fit preprocessing per inner training fold",
                "evaluate every configuration",
                "select by the frozen rule",
                "refit on the full outer-training set (preprocessing refitted)",
                "predict the outer evaluation fold",
                "store predictions in deterministic row order",
            ],
            "honesty": "every evaluated observation receives exactly one outer prediction per procedure; outer performance never selects anything",
        },
        "selection": SELECTION,
        "hypotheses": HYPOTHESES,
        "metrics": METRICS,
        "inference": INFERENCE,
        "sensitivities": _sensitivities_section(),
        "budget": _budget_section(root),
        "artifacts": ARTIFACTS,
        "reproducibility": REPRODUCIBILITY,
        "frozen_spec_reconciliation": RECONCILIATION,
        "unresolved_decisions": unresolved,
        "synthetic_validation": _synthetic_section(root),
        "code_reference": {
            "modeling_code_digest_sha256": digest,
            "files": hashes,
        },
        "freeze": None,
    }
    doc["integrity"] = {
        "protocol_digest_sha256": spec_mod.canonical_digest(doc),
        "digest_convention": "sha256 of canonical JSON (sorted keys, compact separators, ascii) of every top-level field except 'integrity'",
        "is_freeze_digest": False,
    }
    return doc


def _git(root: Path, *args: str) -> tuple[int, bytes]:
    out = subprocess.run(["git", *args], cwd=root, capture_output=True, check=False)
    return out.returncode, out.stdout


def verify_protocol(
    root: Path, *, protocol_path: str = PROTOCOL_PATH, check_git: bool = False
) -> dict[str, Any]:
    """Verify the protocol file; returns ``{problems, warnings, status, digest}``."""
    problems: list[str] = []
    warnings: list[str] = []
    path = root / protocol_path
    if not path.is_file():
        return {
            "problems": ["protocol file missing"],
            "warnings": [],
            "status": None,
            "digest": None,
        }
    doc = json.loads(path.read_text("utf-8"))
    stored = doc.get("integrity", {}).get("protocol_digest_sha256")
    if spec_mod.canonical_digest(doc) != stored:
        problems.append("protocol digest does not recompute")
    status = doc.get("status")
    if status not in ("PROPOSED", "FROZEN"):
        problems.append(f"unknown status {status!r}")
    # governance parents
    spec_report = si.verify_specification(root)
    if not spec_report.ok:
        problems.append("frozen specification does not verify")
    amend_report = aa.verify_approved_amendment(root)
    if not amend_report.ok:
        problems.append("amendment 001 does not verify")
    parent = doc.get("parent", {})
    if parent.get("research_specification_digest_sha256") != si.FROZEN_V1_DIGEST:
        problems.append("specification digest differs from the pinned frozen digest")
    approved = _read(root, aa.APPROVED_PATH)
    if (
        parent.get("amendment_001_digest_sha256")
        != approved["integrity"]["amendment_digest_sha256"]
    ):
        problems.append("amendment 001 digest differs from the approved record")
    for name in LOCK_FILES:
        if doc.get("lock_files", {}).get(name) != _sha256_file(root / name):
            problems.append(f"lock file {name} differs from the protocol record")
    # rebuild: structural sections must equal the code's constants
    rebuilt = build_protocol(root)
    skip = {"integrity", "status", "freeze", "date", "unresolved_decisions"}
    for key in rebuilt:
        if key in skip:
            continue
        if json.dumps(rebuilt[key], sort_keys=True) != json.dumps(
            doc.get(key), sort_keys=True
        ):
            (warnings if key in VOLATILE_SECTIONS else problems).append(
                f"section {key!r} differs from the code's constants"
                + (
                    " (regenerate after code or report changes)"
                    if key in VOLATILE_SECTIONS
                    else ""
                )
            )
    if doc.get("unresolved_decisions") != rebuilt["unresolved_decisions"]:
        problems.append("unresolved decisions differ from the reconciliation list")
    # installed libraries
    for lib, ver in doc.get("libraries", {}).items():
        if metadata.version(lib) != ver:
            warnings.append(
                f"installed {lib} {metadata.version(lib)} differs from protocol {ver}"
            )
    # holdout seal
    config = _read(root, "configs/data_sources.json")
    try:
        AccessPolicy.from_sources_config(config, authorized=("HC-244",)).grant(
            "HC-257", "parse"
        )
        problems.append("holdout access is not denied")
    except SealedHoldoutError:
        pass
    if status == "FROZEN":
        if doc.get("unresolved_decisions"):
            problems.append("a FROZEN protocol cannot have unresolved decisions")
        if not doc.get("synthetic_validation", {}).get("passed"):
            problems.append("a FROZEN protocol requires a passing synthetic validation")
        if not doc.get("freeze"):
            problems.append("a FROZEN protocol must carry its freeze record")
        if warnings and any("differs from the code" in w for w in warnings):
            problems.append("code or reports changed since the freeze")
        if check_git:
            code, kind = _git(root, "cat-file", "-t", f"refs/tags/{PROTOCOL_TAG}")
            if code != 0 or kind.strip() != b"tag":
                problems.append("annotated tag missing")
            else:
                code, content = _git(root, "show", f"{PROTOCOL_TAG}:{protocol_path}")
                if code != 0 or content != path.read_bytes():
                    problems.append("protocol differs from its tag content")
    return {
        "problems": problems,
        "warnings": warnings,
        "status": status,
        "digest": stored,
    }


def freeze_protocol(
    root: Path, approved_digest: str, *, protocol_path: str = PROTOCOL_PATH
) -> dict[str, Any]:
    """Return the FROZEN document for a verified PROPOSED protocol (does not write)."""
    report = verify_protocol(root, protocol_path=protocol_path)
    if report["problems"]:
        raise ValueError("protocol does not verify: " + "; ".join(report["problems"]))
    doc = json.loads((root / protocol_path).read_text("utf-8"))
    if doc["status"] != "PROPOSED":
        raise ValueError("only a PROPOSED protocol can be frozen")
    if doc["unresolved_decisions"]:
        raise ValueError(
            f"unresolved blocking decisions: {doc['unresolved_decisions']}"
        )
    if not doc["synthetic_validation"].get("passed"):
        raise ValueError("synthetic validation has not passed")
    if approved_digest != doc["integrity"]["protocol_digest_sha256"]:
        raise ValueError("approved digest does not match the proposed protocol digest")
    frozen = {k: v for k, v in doc.items() if k != "integrity"}
    frozen["status"] = "FROZEN"
    frozen["freeze"] = {
        "proposed_protocol_digest_sha256": approved_digest,
        "frozen_on": LOCK_DATE,
        "tag": PROTOCOL_TAG,
        "signature": "none (no signing key configured; the tag is an ordinary annotated tag)",
    }
    frozen["integrity"] = {
        "protocol_digest_sha256": spec_mod.canonical_digest(frozen),
        "digest_convention": doc["integrity"]["digest_convention"],
        "is_freeze_digest": True,
    }
    return frozen


def _write_json(path: Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="ascii",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--write", action="store_true")
    v = sub.add_parser("verify")
    v.add_argument("--check-git", action="store_true")
    f = sub.add_parser("freeze")
    f.add_argument("--approve-digest", required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    root: Path = args.root
    if args.command == "build":
        doc = build_protocol(root)
        if args.write:
            _write_json(root / PROTOCOL_PATH, doc)
        print(
            f"status={doc['status']} digest={doc['integrity']['protocol_digest_sha256']}"
        )
        print("unresolved:", ",".join(doc["unresolved_decisions"]) or "none")
        return 0
    if args.command == "verify":
        rep = verify_protocol(root, check_git=args.check_git)
        for w in rep["warnings"]:
            print("WARNING:", w)
        for p in rep["problems"]:
            print("PROBLEM:", p)
        print(f"status={rep['status']} digest={rep['digest']} ok={not rep['problems']}")
        return 0 if not rep["problems"] else 1
    try:
        frozen = freeze_protocol(root, args.approve_digest)
    except ValueError as e:
        print("refused:", e)
        return 2
    _write_json(root / PROTOCOL_PATH, frozen)
    print(f"FROZEN digest={frozen['integrity']['protocol_digest_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

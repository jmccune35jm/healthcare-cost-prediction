"""Predictive-uncertainty protocol (Phase 5B): build, render, verify and gated freeze.

The protocol JSON is assembled from the code's own constants (``spec``, ``dists``) and
from committed governance records, so it cannot drift from the implementation; the
verifier rebuilds it and compares section by section.  ``PROPOSED`` until the synthetic
validation report passes; ``freeze`` then produces the ``FROZEN`` document, after which
the annotated local tag ``predictive-uncertainty-protocol-v1`` is created by the operator
(this module never creates a tag, remote or release).  No cryptographic signature is
claimed.

Commands::

    python -m healthcare_cost.uncertainty.protocol build   [--write]
    python -m healthcare_cost.uncertainty.protocol verify  [--check-git]
    python -m healthcare_cost.uncertainty.protocol freeze  --approve-digest <sha256>
    python -m healthcare_cost.uncertainty.protocol render  [--write]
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
from healthcare_cost.governance import amendment_002 as a2
from healthcare_cost.governance import amendment_approval as aa
from healthcare_cost.governance import spec_integrity as si
from healthcare_cost.modeling import protocol as protocol4
from healthcare_cost.uncertainty import dists, scoring
from healthcare_cost.uncertainty import spec as s5

PROTOCOL_PATH: Final = s5.PROTOCOL_PATH
DOC_PATH: Final = s5.DOC_PATH
SYNTHETIC_REPORT: Final = "reports/predictive_uncertainty_synthetic_validation.json"
OLS_PROTOCOL: Final = "configs/ols_stability_diagnostic_protocol_v1.json"
OLS_RESULT: Final = "reports/ols_stability_diagnostics.json"
LOCK_DATE: Final = "2026-12-05"
CODE_DIR: Final = "src/healthcare_cost/uncertainty"
#: modules that *define the statistical procedure* (hashes form the code digest); the
#: executor layer (store, guard, executor, protocol, evaluation, report, synthetic
#: validation, Phase 5A tooling) is deliberately outside this list
PROCEDURE_MODULES: Final = (
    "calibration",
    "dists",
    "fitters",
    "nested",
    "scoring",
    "spec",
)
PROHIBITIONS: Final = (
    "opening, extracting, parsing, inspecting or summarizing HC-257 (sealed holdout)",
    "final holdout evaluation or any holdout feature pipeline",
    "aggregate portfolio simulation, dependence models or stop-loss pricing (Phase 6)",
    "modifying the 11 frozen Phase 4 procedure modules, the Phase 3 code-locked files, "
    "research-spec-v1, amendments 001/002, the frozen model-development protocol",
    "overwriting any Phase 4 artifact or prediction",
    "committing person-level records, identifiers, predictions, fold membership or "
    "serialized models",
    "any remote, push, paid API, cloud service, employer data or protected health information",
    "claims that a predictive interval is a confidence interval for the mean, that a "
    "conditional mean is a probability, or that an individual quantile or expected "
    "shortfall sums to an aggregate risk measure",
)
OBJECTIVES: Final[list[dict[str, str]]] = [
    {
        "id": "A",
        "name": "conditional mean E[Y|X]",
        "phase": "5 (Phase 4 procedures; unchanged)",
    },
    {"id": "B", "name": "calibration of the conditional mean", "phase": "5"},
    {"id": "C", "name": "positive-expenditure probability P(Y>0|X)", "phase": "5"},
    {"id": "D", "name": "positive-expenditure severity E[Y|Y>0,X]", "phase": "5"},
    {"id": "E", "name": "high-cost exceedance probability P(Y>=t|X)", "phase": "5"},
    {"id": "F", "name": "individual predictive intervals", "phase": "5"},
    {"id": "G", "name": "full conditional predictive distributions", "phase": "5"},
    {
        "id": "H",
        "name": "aggregate predictive distributions",
        "phase": "6 (prohibited here)",
    },
]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def procedure_code_digest(root: Path) -> tuple[str, dict[str, str]]:
    hashes = {
        f"{m}.py": _sha256_file(root / CODE_DIR / f"{m}.py") for m in PROCEDURE_MODULES
    }
    blob = json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(blob).hexdigest(), hashes


def _read(root: Path, rel: str) -> Any:
    return json.loads((root / rel).read_text("utf-8"))


# ---------------------------------------------------------------------- budget
def fit_count_estimate(root: Path) -> dict[str, Any]:
    """Planned estimator fits and a time estimate from Phase 4B recorded cost per fit."""
    rec = _read(root, "reports/phase4b_engineering_reconciliation.json")
    fams = rec["units_by_scenario"]["primary"]["families"]
    per_fit = {
        f: v["compute_seconds"] / v["estimator_fits"]
        for f, v in fams.items()
        if v["estimator_fits"]
    }
    n_q = len(s5.QUANTILE_LEVELS)
    n_inner = 3
    out: dict[str, Any] = {
        "per_fit_seconds_from_phase4b_primary": {
            k: round(v, 4) for k, v in sorted(per_fit.items())
        },
        "assumptions": [
            "calibration unit: 3 inner cross-fit fits of the carried configuration (two-part: logistic + Gamma component fits per inner fold)",
            "D1: 1 two-part fit set; D3: 1 Tweedie fit; D2: 3 logistic + 3x3 ridge(log y) inner fits + 2 final fits; D4: 2 configurations x 3 inner folds x 8 levels + 8 final fits",
            "quantile gradient-boosting fits are costed like Phase 4 hgb fits; ridge(log y) like OLS fits",
        ],
        "scenarios": {},
    }
    total_min = 0.0
    total_fits = 0
    for name in s5.SCENARIO_ORDER:
        sc = s5.SCENARIOS[name]
        n_outer = {"household": 5, "psu": 5, "temporal": 1, "full": 1}[
            sc["fold_scheme"]
        ]
        fits = 0
        seconds = 0.0
        for f in sc["mean_families"]:
            k = 2 * n_inner if f == "two_part" else n_inner
            fits += k * n_outer
            seconds += k * n_outer * per_fit[f if f in per_fit else "ols"]
        d_fits = {
            s5.D1: 2,
            s5.D3: 1,
            s5.D2: n_inner + 3 * n_inner + 2,
            s5.D4: len(s5.QUANTILE_GRID) * n_inner * n_q + n_q,
        }
        per = {
            s5.D1: per_fit["two_part"],
            s5.D3: per_fit["tweedie"],
            s5.D2: per_fit["ols"],
            s5.D4: per_fit["hgb"],
        }
        for d, k in d_fits.items():
            fits += k * n_outer
            seconds += k * n_outer * per[d]
        out["scenarios"][name] = {
            "outer_folds": n_outer,
            "units": n_outer * len(s5.units_for(name)),
            "estimated_model_fits": fits,
            "estimated_minutes": round(seconds / 60.0, 1),
        }
        total_fits += fits
        total_min += seconds / 60.0
    out["total_estimated_model_fits"] = total_fits
    out["total_estimated_minutes"] = round(total_min, 1)
    out["planning_target_minutes"] = list(s5.PLANNING_TARGET_MINUTES)
    out["deferral_rules"] = [
        "run order: primary, full_development, psu_grouped, panel26_to_panel27",
        "if a wall-clock budget is reached the executor stops between units and the same command resumes; a sensitivity scenario may be deferred and is then reported as deferred",
        "no grid, level, tolerance or candidate is changed because of time",
    ]
    return out


# ------------------------------------------------------------------- sections
def _synthetic_section(root: Path) -> dict[str, Any]:
    path = root / SYNTHETIC_REPORT
    if not path.is_file():
        return {"passed": False, "report": SYNTHETIC_REPORT, "reason": "report missing"}
    rep = json.loads(path.read_text("utf-8"))
    return {
        "report": SYNTHETIC_REPORT,
        "report_sha256": _sha256_file(path),
        "passed": bool(rep.get("passed")),
        "n_checks": len(rep.get("checks", [])),
        "statement": "synthetic validation checks mechanics, nesting and coherence; it does not prove validity for the MEPS population",
    }


def _mean_section() -> dict[str, Any]:
    return {
        "primary": "original frozen conditional-mean procedure (full-development selection: OLS) remains primary; H1-H3 preserved; H4 descriptive",
        "ridge": "approved additional stabilized candidate; does not replace OLS or the H2 comparator",
        "families": list(s5.SCENARIOS["primary"]["mean_families"]),
        "grids": "no Phase 4 grid is expanded; grid-edge selections remain documented limitations",
        "reuse": "Phase 4 selected configuration (chosen inside each outer-training partition) and Phase 4 outer-refit predictions are reused; Phase 4 artifacts are read, never written",
    }


def _calibration_section() -> dict[str, Any]:
    return {
        "candidates": list(s5.CAL_CANDIDATES),
        "definitions": {
            "identity": "g(p) = max(p, 0); mandatory comparator",
            "multiplicative": "g(p) = c p, c = sum(y)/sum(p); identity (flagged) when sum(p) <= 0; a zero aggregate calibrated prediction is therefore impossible unless every base prediction is zero",
            "affine": "g(p) = max(a + b p, 0), b >= 0 (monotone); constant mean when the least-squares slope is negative",
            "isotonic": "pool-adjacent-violators monotone regression clipped at 0",
        },
        "selection_objective": s5.CAL_SELECTION_OBJECTIVE,
        "identity_tolerance_relative_cv_mse": s5.CAL_IDENTITY_TOLERANCE,
        "tie_rule": "relative 1e-6, simpler candidate wins (identity < multiplicative < affine < isotonic)",
        "architecture": [
            "per outer fold: re-fit the Phase 4 selected configuration on the three inner-training folds of the outer-training rows (same seeds and preprocessing as Phase 4) to obtain cross-fitted training predictions",
            "integrity check: the pooled MSE of the cross-fitted predictions must reproduce the stored Phase 4 inner selection score",
            "fit every calibrator on (cross-fitted prediction, outcome) of training rows only; select by 3-fold cross-validated MSE with the identity tolerance",
            "apply to the stored Phase 4 outer-refit prediction of the untouched evaluation fold",
            "uncalibrated predictions are preserved; calibrated candidates are separate from H1-H3",
        ],
        "documented_difference": "cross-fitted predictions come from models trained on two thirds of the outer-training rows, evaluation predictions from the full refit; the distributional difference is recorded per unit",
        "stacking_caveat": "calibrator fits on cross-fitted predictions are not fully independent across rows because each row's model trained on the other inner folds",
        "outcomes": "primary selection objective is the mean objective; bias and calibration slope/intercept and group calibration are secondary and never select",
    }


def _distribution_section() -> dict[str, Any]:
    return {
        "candidates": {
            s5.D1: {
                "law": "P(Y>0|x) logistic; Y|Y>0,x ~ Gamma(shape 1/phi, scale mu(x) phi)",
                "mean": "E[Y|x] = P(Y>0|x) mu(x)",
                "hyperparameters": "Phase 4 two-part configuration (C, alpha) selected in the same outer-training partition is carried forward",
                "dispersion": s5.DISPERSION[s5.D1],
            },
            s5.D2: {
                "law": "P(Y>0|x) logistic (carried C); log Y|Y>0,x ~ Normal(m(x), sigma^2), m ridge regression on log y",
                "mean": "E[Y|Y>0,x] = exp(m + sigma^2/2) (explicit retransformation; exp(m) is the median, not the mean)",
                "hyperparameters": {"ridge_alpha_grid": list(s5.LOGNORMAL_ALPHA_GRID)},
                "selection_objective": s5.SELECTION_OBJECTIVES[s5.D2],
                "dispersion": s5.DISPERSION[s5.D2],
            },
            s5.D3: {
                "law": "compound Poisson-Gamma: N~Poisson(lambda), Y=sum of N Gamma(alpha, gamma); lambda=mu^(2-p)/(phi(2-p)), alpha=(2-p)/(p-1), gamma=phi(p-1)mu^(p-1); 1<p<2",
                "properties": "P(Y=0)=exp(-lambda), E[Y]=mu, Var[Y]=phi mu^p",
                "hyperparameters": "Phase 4 Tweedie configuration (power, alpha) selected in the same outer-training partition is carried forward",
                "dispersion": s5.DISPERSION[s5.D3],
                "numerics": f"count distribution truncated where the Poisson tail is below {dists.POISSON_TAIL}; at most {dists.MAX_POISSON_TERMS} terms, otherwise the unit fails (no fallback)",
            },
            s5.D4: {
                "law": "gradient-boosting quantile regression, one model per level; an INCOMPLETE distribution (no CDF, mean, CRPS or exceedance probability)",
                "levels": list(s5.QUANTILE_LEVELS),
                "grid": [dict(g) for g in s5.QUANTILE_GRID],
                "fixed": dict(s5.QUANTILE_FIXED),
                "selection_objective": s5.SELECTION_OBJECTIVES[s5.D4],
                "crossing_rule": "each row of predicted quantiles is sorted (monotone rearrangement) and clipped at zero; the share of rows needing repair is recorded",
                "interpolation": "linear in the level between predicted levels; no tail model: levels outside [0.05, 0.99] are undefined",
                "intervals": f"central intervals available only at {list(s5.INTERVAL_LEVELS_QUANTILE_MODEL)} (95% needs the 0.025 and 0.975 levels, which the specified level set does not contain)",
            },
        },
        "carry_forward": dict(s5.CARRY_FORWARD),
        "complete_distributions": list(s5.COMPLETE_DISTRIBUTIONS),
        "baselines": {
            s5.BASELINES[
                0
            ]: "empirical distribution of the training outcomes (unconditional)",
            s5.BASELINES[
                1
            ]: f"empirical distribution of training outcomes within prior-year expenditure groups with edges {list(s5.PRIOR_YEAR_EDGES)} (0 | (0,500] | (500,2000] | (2000,10000] | >10000); no fitted parameters",
        },
        "coherence_checks": [
            "nonnegative support and mass at zero in [0,1]",
            "valid probabilities and monotone CDF / quantile function",
            "finite means and variances",
            "closed-form quantities agree with independent numerical integration and simulation",
            "E[Y|X] = P(Y>0|X) E[Y|Y>0,X] for two-part models",
            "carried-forward models reproduce the Phase 4 mean prediction",
        ],
        "failure_policy": "a failed fit, non-finite or invalid parameter, or an over-long compound Poisson sum fails the unit with a recorded reason; no historical-mean or other fallback; failures are reported",
        "numerical_safeguards": {
            "probability_floor_in_logs": dists.PROB_FLOOR,
            "poisson_tail": dists.POISSON_TAIL,
            "max_poisson_terms": dists.MAX_POISSON_TERMS,
            "quantile_bisection_steps": dists.BISECTION_STEPS + 20,
            "quantile_level_domain": "[0, 1)",
        },
    }


def _scoring_section() -> dict[str, Any]:
    return {
        "primary_proper_rule": "CRPS of the mixed predictive distribution (computed in closed form; checked against quadrature)",
        "secondary_proper_rule": "log score on the mixed reference measure (counting mass at zero + Lebesgue), probabilities floored at 1e-12",
        "point_and_calibration": [
            "RMSE",
            "MAE",
            "bias",
            "aggregate ratio",
            "calibration slope and intercept",
            "decile calibration (cells < 11 suppressed)",
        ],
        "intervals": {
            "levels": list(s5.INTERVAL_LEVELS),
            "definition": "central interval [Q(alpha/2), Q(1-alpha/2)] with lower-quantile convention Q(u)=inf{y: F(y)>=u}; with an atom at zero the lower bound is 0 when alpha/2 <= P(Y=0); coverage counts y in [lower, upper] inclusive",
            "scores": [
                "marginal coverage",
                "mean and median width",
                "lower and upper miss rates",
                "Gneiting-Raftery interval score",
                "share of zero-width intervals",
            ],
            "coverage_groups": [
                "predicted-mean quintiles (pooled out-of-fold)",
                f"prior-year expenditure groups (edges {list(s5.PRIOR_YEAR_EDGES)})",
                "panel",
                "supported audit-only demographic groups (groups below 100 persons suppressed)",
            ],
            "conformal": "not performed: household/PSU dependence and the survey design make exchangeability assumptions unsafe; deferred and disclosed",
            "interpretation": "predictive intervals for an individual outcome, not confidence intervals for a mean",
        },
        "quantile_levels": list(s5.QUANTILE_LEVELS),
        "pinball": "mean pinball loss at every level",
        "tail_levels": list(s5.TAIL_LEVELS),
    }


def _high_cost_section() -> dict[str, Any]:
    return {
        "thresholds_constant_2024_dollars": list(s5.HIGH_COST_THRESHOLDS),
        "training_percentile_threshold": s5.HIGH_COST_TRAINING_PERCENTILE,
        "event": "Y >= t; for a distribution with no atom at t > 0 the strict and inclusive definitions give the same model probability; realised ties at exactly t are counted and disclosed",
        "scores": [
            "prevalence",
            "mean predicted probability",
            "observed over expected",
            "Brier",
            "log loss",
            "ROC-AUC",
            "average precision",
            "reliability groups",
            "precision/recall/lift at flagged fractions "
            + str(list(s5.CAPACITY_FRACTIONS)),
        ],
        "baselines": [
            "constant training prevalence",
            "prior-year expenditure ranking (discrimination only)",
            "conditional-mean prediction ranking (discrimination only)",
        ],
        "no_dedicated_classifiers": True,
        "sparse_event_safeguards": "events < 11 suppressed; reliability bins merged until each has >= 11 events and >= 11 non-events; pooled out-of-fold evaluation reported alongside per-panel",
    }


def _tail_section() -> dict[str, Any]:
    return {
        "levels": list(s5.TAIL_LEVELS),
        "expected_shortfall_levels": list(s5.EXPECTED_SHORTFALL_LEVELS),
        "expected_shortfall_definition": "individual conditional ES_a = (1/(1-a)) int_a^1 Q(u) du (integrated-quantile definition, valid with an atom at zero)",
        "evaluation": "exceedance rate; upper pinball; exceedance-identity backtest E[(Y-q)+|x] = (1-a)(ES-q), averaged over persons; no conditioning on realised outcomes",
        "not_done": "no extreme-value-theory model; individual quantiles and ES are never summed to an aggregate risk measure",
    }


def _scenarios_section() -> list[dict[str, Any]]:
    out = []
    for name in s5.SCENARIO_ORDER:
        sc = s5.SCENARIOS[name]
        out.append(
            {
                "name": name,
                "phase4_scenario": sc["phase4_scenario"],
                "fold_scheme": sc["fold_scheme"],
                "mean_families": list(sc["mean_families"]),
                "role": sc["role"],
            }
        )
    out.append(
        {
            "name": "weighted_descriptive_evaluation",
            "role": "survey-weighted descriptive summaries of stored primary out-of-fold results on the amended B/C population with equal-panel weighting; no refit",
        }
    )
    return out


def build_protocol(root: Path) -> dict[str, Any]:
    approved = _read(root, aa.APPROVED_PATH)
    amend2 = _read(root, a2.APPROVED_PATH)
    p4 = _read(root, protocol4.PROTOCOL_PATH)
    digest, hashes = procedure_code_digest(root)
    ols_doc = _read(root, OLS_PROTOCOL)
    doc: dict[str, Any] = {
        "document": "predictive_uncertainty_protocol",
        "protocol_id": s5.PROTOCOL_ID,
        "schema_version": 1,
        "status": "PROPOSED",
        "phase": "5B",
        "date": LOCK_DATE,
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
            "phase4b_checkpoint": "7180800",
            "ols_stability_protocol_digest_sha256": ols_doc["integrity"][
                "protocol_digest_sha256"
            ],
            "ols_stability_results_sha256": _sha256_file(root / OLS_RESULT),
        },
        "lock_files": {n: _sha256_file(root / n) for n in protocol4.LOCK_FILES},
        "libraries": {lib: metadata.version(lib) for lib in protocol4.LIBRARIES},
        "authorized_scope": {
            "phase_5": "development-panel (HC-244, HC-252) calibration and predictive-distribution fitting after this protocol is frozen and a separate authorization file naming its digest (configs/phase5_authorization.json); development only",
            "holdout": "HC-257 stays sealed; no holdout feature pipeline exists; access is default-deny",
        },
        "prohibited": list(PROHIBITIONS),
        "objectives": OBJECTIVES,
        "data": {
            "sources": ["HC-244", "HC-252"],
            "cohort": "frozen cohort A (fitting and evaluation); weighted descriptive evaluation on amended B/C",
            "outcome": "TOTEXPY2 in constant 2024 dollars; total expenditure is not insurer-paid claims or employer liability",
            "feature_policy": "primary (unchanged; audit-only variables are never features)",
        },
        "mean_candidates": _mean_section(),
        "calibration": _calibration_section(),
        "distributions": _distribution_section(),
        "scoring": _scoring_section(),
        "high_cost": _high_cost_section(),
        "tail_risk": _tail_section(),
        "scenarios": _scenarios_section(),
        "folds": "Phase 4 folds reused unchanged: household outer folds (seed 2026120201), inner folds (seed 20261202010 + outer), PSU-grouped and Panel 26 -> 27 schemes, full-development scheme (inner seed base + 5)",
        "uncertainty_quantification": {
            "bootstrap": f"paired household resampling of score differences, {s5.BOOTSTRAP_DRAWS} draws, seed {s5.BOOTSTRAP_SEED}; descriptive only (ordinary household bootstrap is not a complete complex-survey variance estimator)",
            "weights": "survey weights used only for descriptive evaluation, never for fitting",
        },
        "budget": fit_count_estimate(root),
        "artifacts": {
            "location": s5.RUNS_DIR
            + "/<run_id>/<scenario>/outer<k>/<unit>/ (git-ignored)",
            "files": [
                "unit.json (aggregate)",
                "arrays.npz (evaluation rows and parameters)",
                "receipt.json (checksums + context digest, written last, atomic)",
            ],
            "manifest": "append-only hash-chained started/finished records; reconstruction never overwrites",
            "context": "protocol, specification, amendments, Phase 4 protocol and context digest, dataset hash, feature-policy digest, fold digest, procedure code digest, lock hash, seeds",
            "committed": "aggregate reports and figures only; no person-level predictions, identifiers, fold membership, individual distributions or serialized models",
        },
        "reproducibility": {
            "workers": s5.MAX_WORKERS,
            "threads": s5.MAX_THREADS,
            "seeds": {"model": s5.MODEL_SEED5, "bootstrap": s5.BOOTSTRAP_SEED},
            "same_machine_relative_tolerance": 1e-8,
            "cross_platform_relative_tolerance": 1e-6,
        },
        "disclosure": {
            "min_cell": scoring.MIN_CELL,
            "rules": "cells below 11 suppressed; no maxima; no quantile above the 99th percentile; no individual-level distributions",
        },
        "phase6_interface": {
            "methods": [
                "mean",
                "variance",
                "p_zero",
                "cdf",
                "quantile",
                "exceed_prob",
                "expected_excess",
                "sample",
            ],
            "complete_distributions": list(s5.COMPLETE_DISTRIBUTIONS),
            "quantile_model": "provides quantiles at its levels only (incomplete)",
            "requirements_for_phase6": [
                "a dependence model across persons (households, plans, common shocks) is required; independent sampling of individual distributions understates aggregate variance",
                "claims-versus-total-expenditure bridge for any insurer or employer layer",
                "tail extrapolation beyond the 99th percentile for stop-loss attachment points",
                "separate holdout protocol before any final evaluation",
            ],
        },
        "interpretation_limits": [
            "development-only, nested out-of-fold evidence; no confirmatory claim",
            "no claim of savings, employer claims, guarantee or pricing",
            "dispersion is constant (Gamma, Tweedie) or homoscedastic on the log scale (log-normal): conditional heteroscedasticity beyond the mean model is not modelled",
            "comparisons among calibration candidates and distributions on the same outer folds are selection-affected once any is chosen; Phase 4 selections of configurations remain selection-affected relative to them only through carried-forward hyperparameters chosen inside each training partition",
        ],
        "synthetic_validation": _synthetic_section(root),
        "code_reference": {"procedure_code_digest_sha256": digest, "files": hashes},
        "freeze": None,
    }
    doc["integrity"] = {
        "protocol_digest_sha256": spec_mod.canonical_digest(doc),
        "digest_convention": "sha256 of canonical JSON (sorted keys, compact separators, ascii) of every top-level field except 'integrity'",
        "is_freeze_digest": False,
    }
    return doc


# ------------------------------------------------------------------- rendering
def _fmt(v: Any) -> str:
    return json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else str(v)


def render_doc(doc: dict[str, Any]) -> str:
    lines = [
        "# Predictive Uncertainty Protocol (Phase 5B)",
        "",
        f"Protocol `{doc['protocol_id']}` — status **{doc['status']}**; "
        f"digest `{doc['integrity']['protocol_digest_sha256']}`.",
        "",
        "This document is rendered from `configs/predictive_uncertainty_protocol_v1.json`; "
        "the JSON is authoritative. Development data (HC-244, HC-252) only; HC-257 stays sealed.",
        "",
        "## 1. Objectives",
        "",
        "| id | quantity | phase |",
        "| --- | --- | --- |",
    ]
    for o in doc["objectives"]:
        lines.append(f"| {o['id']} | {o['name']} | {o['phase']} |")
    lines += [
        "",
        "A conditional mean is not a probability and an individual predictive interval is not a confidence interval for the mean.",
        "",
    ]
    lines += ["## 2. Prohibitions", ""] + [f"- {p}" for p in doc["prohibited"]] + [""]
    m = doc["mean_candidates"]
    lines += (
        ["## 3. Mean candidates (objective A)", ""]
        + [f"- **{k}**: {_fmt(v)}" for k, v in m.items()]
        + [""]
    )
    c = doc["calibration"]
    lines += ["## 4. Mean calibration (objective B)", ""]
    lines += [f"- **candidates**: {', '.join(c['candidates'])}"]
    lines += [f"- **{k}**: {v}" for k, v in c["definitions"].items()]
    lines += [
        f"- **selection objective**: {c['selection_objective']}",
        f"- **identity tolerance**: {c['identity_tolerance_relative_cv_mse']}",
        f"- **tie rule**: {c['tie_rule']}",
        "",
        "Leakage-safe architecture:",
        "",
    ]
    lines += [f"{i}. {s}" for i, s in enumerate(c["architecture"], 1)]
    lines += [
        "",
        f"Documented difference: {c['documented_difference']}.",
        f"Stacking caveat: {c['stacking_caveat']}.",
        "",
    ]
    d = doc["distributions"]
    lines += ["## 5. Distributional candidates (objectives C, D, E, F, G)", ""]
    for name, spec_d in d["candidates"].items():
        lines.append(f"### {name}")
        lines += [f"- **{k}**: {_fmt(v)}" for k, v in spec_d.items()]
        lines.append("")
    lines += (
        ["### Baselines", ""]
        + [f"- **{k}**: {v}" for k, v in d["baselines"].items()]
        + [""]
    )
    lines += ["### Coherence checks", ""] + [f"- {x}" for x in d["coherence_checks"]]
    lines += [
        "",
        f"Failure policy: {d['failure_policy']}.",
        f"Numerical safeguards: {_fmt(d['numerical_safeguards'])}.",
        "",
    ]
    s = doc["scoring"]
    lines += ["## 6. Scoring and intervals", ""]
    lines += [
        f"- **primary proper rule**: {s['primary_proper_rule']}",
        f"- **secondary proper rule**: {s['secondary_proper_rule']}",
        f"- **point/calibration**: {', '.join(s['point_and_calibration'])}",
    ]
    lines += [
        f"- **intervals**: {_fmt(s['intervals'])}",
        f"- **pinball**: {s['pinball']} at levels {s['quantile_levels']}",
        "",
    ]
    h = doc["high_cost"]
    lines += (
        ["## 7. High-cost probabilities (objective E)", ""]
        + [f"- **{k}**: {_fmt(v)}" for k, v in h.items()]
        + [""]
    )
    t = doc["tail_risk"]
    lines += (
        ["## 8. Individual tail-risk diagnostics", ""]
        + [f"- **{k}**: {_fmt(v)}" for k, v in t.items()]
        + [""]
    )
    lines += ["## 9. Scenarios and sensitivities", ""]
    for sc in doc["scenarios"]:
        lines.append(f"- **{sc['name']}**: {sc['role']}")
    lines += ["", f"Folds: {doc['folds']}.", ""]
    b = doc["budget"]
    lines += [
        "## 10. Budget and execution",
        "",
        f"- planning target: {b['planning_target_minutes']} minutes; estimated total **{b['total_estimated_model_fits']} model fits, {b['total_estimated_minutes']} minutes** (from Phase 4B recorded cost per fit)",
    ]
    for n, v in b["scenarios"].items():
        lines.append(
            f"  - {n}: {v['units']} units, ~{v['estimated_model_fits']} fits, ~{v['estimated_minutes']} min"
        )
    lines += [f"- {r}" for r in b["deferral_rules"]]
    lines += ["", "## 11. Artifacts, reproducibility, disclosure", ""]
    lines += [f"- **{k}**: {_fmt(v)}" for k, v in doc["artifacts"].items()]
    lines += [
        f"- **reproducibility**: {_fmt(doc['reproducibility'])}",
        f"- **disclosure**: {_fmt(doc['disclosure'])}",
        f"- **uncertainty quantification**: {_fmt(doc['uncertainty_quantification'])}",
        "",
    ]
    lines += (
        ["## 12. Phase 6 interface and requirements", ""]
        + [f"- **{k}**: {_fmt(v)}" for k, v in doc["phase6_interface"].items()]
        + [""]
    )
    lines += (
        ["## 13. Interpretation limits", ""]
        + [f"- {x}" for x in doc["interpretation_limits"]]
        + [""]
    )
    sv = doc["synthetic_validation"]
    lines += [
        "## 14. Synthetic validation and code reference",
        "",
        f"- synthetic validation passed: **{sv.get('passed')}** ({sv.get('n_checks', 0)} checks); {sv.get('statement', '')}",
        f"- procedure code digest: `{doc['code_reference']['procedure_code_digest_sha256']}`",
    ]
    lines += [f"  - `{k}`: `{v}`" for k, v in doc["code_reference"]["files"].items()]
    lines += ["", f"Parent governance: {_fmt(doc['parent'])}", ""]
    if doc.get("freeze"):
        lines += ["## 15. Freeze record", "", _fmt(doc["freeze"]), ""]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------- verification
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
    for n in protocol4.LOCK_FILES:
        if doc.get("lock_files", {}).get(n) != _sha256_file(root / n):
            problems.append(f"lock file {n} differs from the protocol record")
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
    doc_path = root / DOC_PATH
    if not doc_path.is_file() or doc_path.read_text("utf-8") != render_doc(doc):
        problems.append("protocol document does not match the protocol JSON")
    if status == "FROZEN":
        if not doc.get("synthetic_validation", {}).get("passed"):
            problems.append("a FROZEN protocol requires a passing synthetic validation")
        if not doc.get("freeze"):
            problems.append("a FROZEN protocol must carry its freeze record")
        if check_git:
            code, kind = _git(root, "cat-file", "-t", f"refs/tags/{s5.TAG}")
            if code != 0 or kind.strip() != b"tag":
                problems.append("annotated tag missing")
            else:
                for rel, p in ((PROTOCOL_PATH, path), (DOC_PATH, doc_path)):
                    code, content = _git(root, "show", f"{s5.TAG}:{rel}")
                    if code != 0 or content != p.read_bytes():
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
        "frozen_on": LOCK_DATE,
        "tag": s5.TAG,
        "signature": "none (no signing key configured; the tag is an ordinary annotated tag)",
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
            # render from the JSON as stored (tuples became lists): what the verifier does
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
    if args.command == "freeze":
        frozen = freeze_protocol(root, args.approve_digest)
        _write(
            root / PROTOCOL_PATH, json.dumps(frozen, indent=2, sort_keys=True) + "\n"
        )
        _write(root / DOC_PATH, render_doc(_read(root, PROTOCOL_PATH)))
        print(frozen["integrity"]["protocol_digest_sha256"])
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())

"""Financial-risk protocol (Phase 6): build, render, verify and gated freeze.

Assembled from the code's own constants (``financial_risk.spec``) and committed
governance records, so the written protocol cannot drift from the implementation; the
verifier rebuilds it and compares section by section.  ``PROPOSED`` until the synthetic
validation report passes; ``freeze`` then produces the ``FROZEN`` document and the
operator creates the annotated, unsigned, local tag ``financial-risk-protocol-v1``.
This module never creates a tag, remote or release.  No cryptographic signature is
claimed.

Commands::

    python -m healthcare_cost.financial_risk.protocol build   [--write]
    python -m healthcare_cost.financial_risk.protocol verify  [--check-git]
    python -m healthcare_cost.financial_risk.protocol freeze  --approve-digest <sha256>
    python -m healthcare_cost.financial_risk.protocol render  [--write]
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
from healthcare_cost.financial_risk import spec
from healthcare_cost.governance import amendment_002 as a2
from healthcare_cost.governance import amendment_approval as aa
from healthcare_cost.governance import spec_integrity as si
from healthcare_cost.modeling import protocol as protocol4
from healthcare_cost.uncertainty import protocol as protocol5
from healthcare_cost.uncertainty import scoring

PROTOCOL_PATH: Final = spec.PROTOCOL_PATH
DOC_PATH: Final = spec.DOC_PATH
SYNTHETIC_REPORT: Final = "reports/financial_risk_synthetic_validation.json"
RECONCILIATION_REPORT: Final = "reports/phase5_reconciliation.json"
PHASE5_REPORT: Final = "reports/predictive_uncertainty.json"
LOCK_DATE: Final = "2026-12-06"
CODE_DIR: Final = "src/healthcare_cost/financial_risk"
#: modules that *define the statistical procedure* (hashes form the code digest); the
#: executor layer (guard, store, executor, protocol, report, render, preflight,
#: reconcile5, synthetic validation, rerun check, run) is deliberately outside this list
PROCEDURE_MODULES: Final = (
    "spec",
    "marginals",
    "anchoring",
    "simulate",
    "dependence",
    "population",
    "inputs",
    "anchor_validation",
    "refit",
)
PROHIBITIONS: Final = (
    "opening, extracting, parsing, inspecting or summarizing HC-257 (sealed holdout)",
    "final holdout evaluation, a holdout feature pipeline, or beginning Phase 7",
    "modifying the frozen Phase 4 procedure modules, the Phase 3 code-locked files, "
    "research-spec-v1, amendments 001/002, the frozen model-development protocol, the "
    "frozen predictive-uncertainty protocol or its six procedure modules",
    "overwriting any Phase 4 or Phase 5 artifact or prediction; moving or deleting an existing tag",
    "committing person-level records, identifiers, populations, memberships, predictions, "
    "models or arrays; reports hold aggregates only",
    "any remote, push, paid API, cloud service, employer data or protected health information",
    "estimating aggregate VaR or ES by summing individual VaR or ES values",
    "selecting a distribution, scenario, perturbation or model after seeing which is "
    "favourable, capping or flooring expenditures, or reducing replication counts or "
    "scenarios silently",
    "claims of commercial pricing validity, employer savings, recommended funding amounts, "
    "stop-loss premiums, or that hypothetical stress scenarios are probabilities or forecasts",
    "claims that total expenditure is insurer-paid claims or employer liability, that "
    "survey-weighted national estimates are employer portfolios, that the household "
    "bootstrap is a complete complex-survey variance estimator, or that a Monte Carlo "
    "range is a confidence interval",
)

ESTIMANDS: Final[list[dict[str, str]]] = [
    {
        "id": "A",
        "name": "expected expenditure of a fixed hypothetical population",
        "object": "E[S] = sum of the individual model means (analytic) for a fixed, common population of development persons",
        "phase6": "reported for every population size, model and anchor",
    },
    {
        "id": "B",
        "name": "conditional aggregate predictive uncertainty",
        "object": "distribution of S = sum Y_i given the fitted conditional distributions and the stated dependence, for the fixed population (Monte Carlo)",
        "phase6": "primary simulated object",
    },
    {
        "id": "C",
        "name": "population-composition uncertainty",
        "object": "variation of aggregate functionals over household-preserving random compositions of the same size",
        "phase6": "composition resampling sensitivity (analytic independence functionals)",
    },
    {
        "id": "D",
        "name": "parameter and model uncertainty",
        "object": "variation of aggregate functionals over household-bootstrap refits of the D2 model, and across model families",
        "phase6": "bounded refit sensitivity; model-family comparison; conditional on hyperparameters",
    },
    {
        "id": "E",
        "name": "systematic shocks",
        "object": "common level and common-factor changes applied to every person",
        "phase6": "hypothetical stress scenarios (not forecasts); not estimated from data",
    },
    {
        "id": "F",
        "name": "survey sampling uncertainty",
        "object": "design-based variability of national MEPS estimates",
        "phase6": "NOT estimated: development persons are not an employer group and MEPS weights are not used in simulation",
    },
    {
        "id": "G",
        "name": "hypothetical excess exposure",
        "object": "L_i = max(Y_i - A, 0) per person above fixed dollar attachments, and aggregate attachments on S",
        "phase6": "mathematical exposure measure, not a stop-loss premium; no loads",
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
        "statement": "synthetic validation checks mechanics against known answers; it does not prove validity for the MEPS population",
    }


def _models_section() -> dict[str, Any]:
    return {
        "native": {k: spec.MODEL_ROLES[k] for k in spec.NATIVE_MODELS},
        "mean_anchored_sensitivities": {
            k: spec.MODEL_ROLES[k] for k in spec.ANCHORED_MODELS
        },
        "excluded_from_aggregation": dict(spec.EXCLUDED_FROM_AGGREGATION),
        "mean_models": {
            "original_ols": "primary mean predictor (Phase 4); the anchor for the OLS anchored sensitivities",
            "ridge": "separately identified stabilized mean candidate; the anchor for the ridge anchored sensitivities",
            "note": "OLS and ridge are never merged or substituted for one another; neither is calibrated here",
        },
        "hypotheses": "H1-H3 (Phase 4 primary hypotheses) are preserved unchanged and untouched by Phase 6; H4 remains descriptive",
        "distribution_source": "full-development refits of Phase 5 (phase5_run1), evaluated on every development row; B1/B0 are the empirical prior-year-group and unconditional distributions of all development outcomes",
        "b1_interface_verified": "B1 provides a complete sampling interface (resampling from group pools, lower-quantile inverse, analytic moments and excess) validated against scoring.GroupedEmpirical in the synthetic validation",
        "d4": "quantile-only comparator: no complete distribution is constructed from its finite quantile set",
    }


def _populations_section() -> dict[str, Any]:
    return {
        "sizes": list(spec.SIZES),
        "source": "development persons of HC-244 and HC-252 (cohort A) with their covariates; a sampled MEPS person set is not an employer group",
        "rule": spec.POPULATION_RULE,
        "household_preserving": "households are never split; a household that would overshoot the target is skipped; the realized size is recorded (it may fall short of the target by less than the largest household)",
        "common_composition": "one fixed population per size (seed words POPULATION_SEED, N) shared by every core unit of that size, so models, dependence structures and shocks are compared on identical persons",
        "seeds": {"population": spec.POPULATION_SEED},
        "membership_records": "kept in memory only; never written to a committed file",
        "dollars": "constant 2024 dollars; total expenditure is not insurer-paid claims or employer liability",
    }


def _shocks_section() -> dict[str, Any]:
    return {
        "level": {
            "values": list(spec.LEVEL_SHOCKS),
            "definition": "Y -> (1 + s) Y applied identically to every person and replication; stress scenarios, not forecasts; the mean scales by 1 + s, the coefficient of variation is unchanged",
        },
        "common_factor": {
            "taus": list(spec.FACTOR_TAUS),
            "definition": "Y -> M Y with M = exp(tau G - tau^2 / 2), G ~ N(0,1) common to the population within a replication",
            "mean_preserving": True,
            "variance": "Var(MS) = exp(tau^2)(Var(S) + E[S]^2) - E[S]^2 for independent S",
            "tau_source": "hypothetical stress values; a common-shock distribution is not estimated from two years of data",
        },
        "tail_stress": {
            "threshold": spec.TAIL_STRESS_THRESHOLD,
            "kappas": list(spec.TAIL_STRESS_KAPPAS),
            "definition": "Y -> min(Y, t0) + kappa (Y - t0)+ : a hypothetical upper-tail severity transformation that CHANGES the mean (disclosed in every table); not a forecast; applied only to the independent D1 and D2 units",
        },
        "double_counting": "a derived scenario is a transformation of the same draws, never a sum of independent shocks; level shocks and the factor are not combined; shocks are not added to a dependence structure that already represents them",
        "computation": "derived scenarios reuse the draws of their unit; analytic expected excess is reported for level and tail scenarios, none exists for the factor scenario",
    }


def _measures_section() -> dict[str, Any]:
    return {
        "statistics": [
            "mean",
            "standard deviation",
            "coefficient of variation",
            "median",
            "selected quantiles",
            "VaR at 95% and 99%",
            "ES at 95% and 99%",
            "per-person average and its uncertainty",
        ],
        "quantiles": list(spec.REPORT_QUANTILES),
        "max_quantile_level": spec.MAX_QUANTILE_LEVEL,
        "var_convention": "VaR_a(S) = inf{x : F(x) >= a} (lower quantile) of the simulated aggregate",
        "es_convention": "integrated-quantile ES_a = (1/(1-a)) int_a^1 Q(u) du, exact with ties and atoms; matches financial_risk.measures",
        "never": "aggregate VaR/ES are computed from the simulated aggregate, never by summing individual VaR or ES",
        "levels": {"var": list(spec.VAR_LEVELS), "es": list(spec.ES_LEVELS)},
        "diversification": "CV(S) and per-person risk by population size under independent, household-dependent and shocked scenarios; CV proportional to 1/sqrt(N) is verified for independent homogeneous cases only; heterogeneity (dominant persons) and systematic dependence keep relative risk from vanishing, and the share of the aggregate carried by the largest single expenditure is reported",
    }


def _budget_section() -> dict[str, Any]:
    return {
        "model_implied": {
            "margins": list(spec.BUDGET_MARGINS),
            "definition": "B = (1 + m) E[S] with E[S] the model-implied expected aggregate of the same population and model",
            "statistics": [
                "P(S > B)",
                "E[(S - B)+]",
                "E[(S - B)+ | S > B]",
            ],
        },
        "external": "a common externally specified budget: (1 + m) times the observed total expenditure of the same persons (model-free reference), so models are compared against one number",
        "not": "these are budget-exceedance diagnostics for hypothetical populations; they are not recommended funding amounts",
    }


def _attachment_section() -> dict[str, Any]:
    return {
        "individual": {
            "attachments": list(spec.INDIVIDUAL_ATTACHMENTS),
            "exploratory": spec.EXPLORATORY_ATTACHMENT,
            "definition": "L_i = max(Y_i - A, 0); R = sum min(Y_i, A); identity S = R + L verified in every replication to relative 1e-9",
            "statistics": [
                "expected number of persons exceeding A",
                "P(at least one exceedance)",
                "E[L], SD(L), VaR and ES of L",
                "expected retained R and excess share of the total",
                "excess per person and per exceedance",
                "analytic versus Monte Carlo expected excess",
            ],
            "not": "expected excess is a mathematical exposure measure, not a stop-loss premium; no loads, expenses, trend, taxes or reinsurance are added",
        },
        "aggregate": {
            "fractions": list(spec.AGGREGATE_ATTACHMENT_FRACTIONS),
            "definition": "G(B) = max(S - B, 0) at B = f E[S]",
            "order_of_operations": "aggregate attachments apply to the total S before any individual excess removal; a combined structure (aggregate protection on the retained R) is not evaluated",
        },
        "tail": "the 250,000 attachment is exploratory because tail extrapolation beyond the 99th percentile of the development data is unvalidated",
    }


def _tail_model_section() -> dict[str, Any]:
    return {
        "native_tails": "preserved: the Gamma and log-normal positive parts are used as fitted; no cap, floor or transformation of expenditures",
        "comparison": "D2, D1 and B1 under identical populations, dependence and replications; the range across models is a model-risk range, not a confidence interval",
        "selection": "no distribution is selected or discarded by the size of the risk it produces",
        "mean_changing_transformations": "disclosed wherever they occur (tail stress, anchoring)",
        "phase5_finding": "the Phase 5 reconciliation shows that D1 and D2 overstate expected excess above fixed dollar attachments in out-of-fold evaluation (D2 most); Phase 6 reports this as model risk next to every excess result and does not adjust the primary distribution",
    }


def _mc_section() -> dict[str, Any]:
    return {
        "min_reps": spec.MIN_REPS,
        "extension_reps": spec.EXTENSION_REPS,
        "max_reps_by_size": {str(k): v for k, v in spec.MAX_REPS_BY_SIZE.items()},
        "block_reps": spec.BLOCK_REPS,
        "convergence_rule": spec.CONVERGENCE,
        "rule_text": "at least 20,000 replications; after each multiple of 20,000 the base scenario's ES99 and VaR99 relative bootstrap standard errors are evaluated; replications are added in blocks until both bounds hold or the size-specific cap is reached; a reached cap is reported and the bound is not claimed",
        "streams": "block b of unit u uses SeedSequence([unit_seed(u), b]) with three spawned child streams (marginal draws, household factors, common factor); results are independent of chunking and of how blocks are grouped",
        "unit_seed": "first 8 bytes of sha256('SIM_SEED|unit_id') as an integer",
        "seeds": {
            "population": spec.POPULATION_SEED,
            "simulation": spec.SIM_SEED,
            "dependence": spec.DEPENDENCE_SEED,
            "parameter_refit": spec.PARAMETER_SEED,
            "composition": spec.COMPOSITION_SEED,
            "risk_bootstrap": spec.RISK_BOOTSTRAP_SEED,
            "anchor_bootstrap": spec.ANCHOR_BOOTSTRAP_SEED,
        },
        "variance_reduction": "none beyond common draws shared by the derived scenarios of one unit; no antithetic variates, control variates or importance sampling",
        "standard_errors": f"bootstrap over replications ({spec.RISK_BOOTSTRAP_DRAWS} draws) for VaR and ES; analytic binomial and sample standard errors for means and probabilities",
        "tail_effective_sample_size": "(1 - a) x replications for ES at level a; reported with every unit",
        "mc_error_vs_predictive_uncertainty": "Monte Carlo standard errors describe simulation noise only; they are never reported as predictive uncertainty and never added to it",
        "chunk_elements": spec.CHUNK_ELEMENTS,
        "ties_and_atoms": "VaR and ES use the lower quantile and the integrated-quantile ES, exact with ties and the point mass at zero",
        "analytic_checks": "Monte Carlo means are compared with analytic means within 5 standard errors where analytic values exist",
    }


def _unit_section() -> dict[str, Any]:
    return {
        "scenarios": "prioritized core matrix (no full Cartesian product), fixed before any result",
        "core_units": spec.core_units(),
        "optional_units": [u for u in spec.unit_matrix() if u["tier"] == "optional"],
        "optional_rule": "optional units are run only if the wall-clock budget remains after every core unit, in the listed order; unrun optional units are reported as deferred, never silently dropped",
        "derived_scenarios": {
            "shock_and_factor_units": "units with shocks=true also carry the level, factor scenarios",
            "tail_units": "units with tail=true also carry the tail-stress scenarios",
        },
        "unit_schema": spec.UNIT_SCHEMA,
    }


def _execution_section() -> dict[str, Any]:
    return {
        "workers": spec.MAX_WORKERS,
        "threads": spec.MAX_THREADS,
        "planning_target_minutes": list(spec.PLANNING_TARGET_MINUTES),
        "wall_budget_minutes": spec.WALL_BUDGET_MINUTES,
        "memory": spec.MEMORY_NOTE,
        "checkpointing": "each unit writes unit.json and series.npz, then a receipt (checksums + context digest) atomically and last; a unit is reusable only if its receipt verifies; resumption never overwrites",
        "manifest": "append-only hash-chained started/finished records, exclusive-create",
        "stopping": "the deadline is checked between units; completed units remain valid; replications and scenarios are never reduced silently",
        "failure_policy": "a failed unit is recorded with its reason, never retried silently under different settings and never replaced; the report states every failure and deferral",
        "order": "analyses (dependence, anchoring) first, then the core matrix in the listed order, then composition and parameter sensitivities, then optional units",
        "dependencies": "the existing lock is used; no dependency is added unless documented",
    }


def build_protocol(root: Path) -> dict[str, Any]:
    approved = _read(root, aa.APPROVED_PATH)
    amend2 = _read(root, a2.APPROVED_PATH)
    p4 = _read(root, protocol4.PROTOCOL_PATH)
    p5 = _read(root, protocol5.PROTOCOL_PATH)
    digest, hashes = procedure_code_digest(root)
    doc: dict[str, Any] = {
        "document": "financial_risk_protocol",
        "protocol_id": spec.PROTOCOL_ID,
        "schema_version": 1,
        "status": "PROPOSED",
        "phase": "6A/6B",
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
            "predictive_uncertainty_protocol_digest_sha256": p5["integrity"][
                "protocol_digest_sha256"
            ],
            "predictive_uncertainty_protocol_tag": "predictive-uncertainty-protocol-v1",
            "phase5_checkpoint": "9c12bd4",
            "phase5_results_sha256": _sha256_file(root / PHASE5_REPORT),
            "phase5_reconciliation_sha256": _sha256_file(root / RECONCILIATION_REPORT),
            "phase5_run_id": spec.PHASE5_RUN_ID,
        },
        "lock_files": {n: _sha256_file(root / n) for n in protocol4.LOCK_FILES},
        "libraries": {lib: metadata.version(lib) for lib in protocol4.LIBRARIES},
        "freeze_placement": "The Phase 6 prompt places the freeze in 6A and the synthetic validation in 6B. The procedure modules were drafted before the freeze and the freeze digest binds their final bytes, so the freeze follows the synthetic validation of those exact modules. No empirical aggregate simulation, anchoring evaluation, dependence estimation or refit on development data had been run at the freeze; the Phase 5 reconciliation (a reading of accepted Phase 5 results) preceded it and is bound by hash.",
        "authorized_scope": {
            "phase_6": "development-only (HC-244, HC-252) aggregate financial risk simulation after this protocol is frozen and a separate authorization file naming its digest (configs/phase6_authorization.json)",
            "holdout": "HC-257 stays sealed; no holdout feature pipeline exists; access is default-deny",
        },
        "prohibited": list(PROHIBITIONS),
        "interpretation": {
            "currency": "constant 2024 dollars",
            "expenditure": "MEPS total expenditure is not employer-paid or insurer-paid claims",
            "population": "development persons are not an employer group; survey-weighted national estimates are not hypothetical employer portfolios",
            "simulation": "simulation is not observed out-of-sample performance; it describes the fitted models under stated assumptions",
        },
        "estimands": ESTIMANDS,
        "models": _models_section(),
        "populations": _populations_section(),
        "independent_reference": {
            "check": "E[S] equals the sum of the individual means and Var(S) the sum of the individual variances under independence; verified analytically and by Monte Carlo (within 5 standard errors, 8% on the variance) in every independent unit",
            "statistics": _measures_section()["statistics"],
        },
        "mean_distribution_reconciliation": {
            "construction_a": "native D1/D2: the aggregate mean is exactly the sum of the conditional means of the distribution",
            "construction_b": "mean-anchored sensitivity",
            "rules": spec.ANCHOR_RULES,
            "criteria": spec.ANCHOR_CRITERIA,
            "thresholds": list(spec.ANCHOR_THRESHOLDS),
            "interval_levels": list(spec.ANCHOR_INTERVAL_LEVELS),
            "bootstrap": "household-cluster bootstrap of the relative CRPS change, 200 draws, seed ANCHOR_BOOTSTRAP_SEED",
            "promotion": "no construction is promoted automatically; passing all criteria only marks it eligible for human promotion review",
        },
        "dependence": {
            "estimation": spec.DEPENDENCE_ESTIMATION,
            "scenarios": {k: spec.DEPENDENCE_ROLES[k] for k in spec.DEPENDENCES},
            "hypothetical_latent_correlation": spec.HYPOTHETICAL_RHO,
            "fallback_latent_correlation": spec.UNSUPPORTED_FALLBACK_RHO,
            "model": "latent Gaussian copula with one shared factor per household: z_i = sqrt(rho) f_h + sqrt(1 - rho) e_i, u_i = Phi(z_i), Y_i = Q_i(u_i); every marginal is preserved exactly and the correlation matrix is block equicorrelation (positive definite for 0 <= rho < 1)",
            "no_extrapolation": "household dependence says nothing about employer-plan correlation; PSUs are not employer groups",
            "validation": "recovery, attenuation by zero atoms, closed-form variance and the latent-versus-Pearson distinction are validated synthetically",
        },
        "shocks": _shocks_section(),
        "measures": _measures_section(),
        "budgets": _budget_section(),
        "attachments": _attachment_section(),
        "tail_and_model_risk": _tail_model_section(),
        "parameter_uncertainty": spec.PARAMETER_UNCERTAINTY,
        "composition_uncertainty": spec.COMPOSITION_UNCERTAINTY,
        "monte_carlo": _mc_section(),
        "units": _unit_section(),
        "execution": _execution_section(),
        "artifacts": {
            "location": spec.RUNS_DIR + "/<run_id>/units/<unit>/ (git-ignored)",
            "files": [
                "unit.json (aggregate record)",
                "series.npz (aggregate series of the base scenario; no person data)",
                "receipt.json (checksums + context digest, written last, atomic)",
            ],
            "committed": "aggregate reports, figures and the notebook only; no person-level records, identifiers, populations, memberships, predictions, arrays or models",
        },
        "reproducibility": {
            "workers": spec.MAX_WORKERS,
            "threads": spec.MAX_THREADS,
            "same_machine_relative_tolerance": 1e-12,
            "cross_platform_relative_tolerance": 1e-6,
            "independent_rerun": "a bounded from-scratch rerun of a predeclared unit subset, distinct from regeneration of reports from stored artifacts",
        },
        "disclosure": {
            "min_cell": scoring.MIN_CELL,
            "rules": "cells below 11 suppressed; no maxima of person-level data; no person-level quantile above the 99th percentile; aggregate-level simulated quantiles are reported as aggregates of hypothetical populations",
        },
        "phase7_boundary": "Phase 7 (final holdout evaluation) is not begun; a proposed checklist is prepared for review but not finalized or executed",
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
    return json.dumps(v, sort_keys=True) if isinstance(v, dict | list) else str(v)


def render_doc(doc: dict[str, Any]) -> str:
    lines = [
        "# Financial Risk Protocol (Phase 6)",
        "",
        f"Protocol `{doc['protocol_id']}` — status **{doc['status']}**; "
        f"digest `{doc['integrity']['protocol_digest_sha256']}`.",
        "",
        "This document is rendered from `configs/financial_risk_protocol_v1.json`; the "
        "JSON is authoritative. Development data (HC-244, HC-252) only; HC-257 stays sealed.",
        "",
        "## 1. Scope and prohibitions",
        "",
    ]
    lines += [f"- {k}: {_fmt(v)}" for k, v in doc["authorized_scope"].items()]
    lines += ["", "Prohibited:", ""] + [f"- {x}" for x in doc["prohibited"]]
    lines += ["", "## 2. Interpretation", ""]
    lines += [f"- **{k}**: {v}" for k, v in doc["interpretation"].items()]
    lines += ["", f"Freeze placement: {doc['freeze_placement']}", ""]
    lines += ["## 3. Estimands", ""]
    for e in doc["estimands"]:
        lines.append(f"- **{e['id']} — {e['name']}**: {e['object']}. {e['phase6']}.")
    lines += ["", "## 4. Model roles", ""]
    for k, v in doc["models"].items():
        lines.append(f"- **{k}**: {_fmt(v)}")
    lines += ["", "## 5. Populations", ""]
    lines += [f"- **{k}**: {_fmt(v)}" for k, v in doc["populations"].items()]
    lines += ["", "## 6. Independent reference", ""]
    lines += [f"- **{k}**: {_fmt(v)}" for k, v in doc["independent_reference"].items()]
    lines += ["", "## 7. Mean-distribution reconciliation (anchoring)", ""]
    for k, v in doc["mean_distribution_reconciliation"].items():
        lines.append(f"- **{k}**: {_fmt(v)}")
    lines += ["", "## 8. Household dependence", ""]
    for k, v in doc["dependence"].items():
        lines.append(f"- **{k}**: {_fmt(v)}")
    lines += ["", "## 9. Systematic shocks", ""]
    lines += [f"- **{k}**: {_fmt(v)}" for k, v in doc["shocks"].items()]
    lines += ["", "## 10. Aggregate measures and diversification", ""]
    lines += [f"- **{k}**: {_fmt(v)}" for k, v in doc["measures"].items()]
    lines += ["", "## 11. Budgets", ""]
    lines += [f"- **{k}**: {_fmt(v)}" for k, v in doc["budgets"].items()]
    lines += ["", "## 12. Individual and aggregate attachments", ""]
    lines += [f"- **{k}**: {_fmt(v)}" for k, v in doc["attachments"].items()]
    lines += ["", "## 13. Tail and model risk", ""]
    lines += [f"- **{k}**: {_fmt(v)}" for k, v in doc["tail_and_model_risk"].items()]
    lines += ["", "## 14. Parameter and composition uncertainty", ""]
    lines += [f"- **parameter**: {_fmt(doc['parameter_uncertainty'])}"]
    lines += [f"- **composition**: {_fmt(doc['composition_uncertainty'])}"]
    lines += ["", "## 15. Monte Carlo precision", ""]
    lines += [f"- **{k}**: {_fmt(v)}" for k, v in doc["monte_carlo"].items()]
    lines += ["", "## 16. Scenario matrix", ""]
    u = doc["units"]
    lines += [f"- **core units ({len(u['core_units'])})**:"]
    lines += [
        f"  - `{x['id']}` shocks={x['shocks']} tail={x['tail']}"
        for x in u["core_units"]
    ]
    lines += [f"- **optional units ({len(u['optional_units'])})**:"]
    lines += [f"  - `{x['id']}`" for x in u["optional_units"]]
    lines += [
        f"- **optional rule**: {u['optional_rule']}",
        f"- **derived scenarios**: {_fmt(u['derived_scenarios'])}",
        "",
    ]
    lines += ["## 17. Execution budget", ""]
    lines += [f"- **{k}**: {_fmt(v)}" for k, v in doc["execution"].items()]
    lines += ["", "## 18. Artifacts, reproducibility, disclosure", ""]
    lines += [f"- **artifacts**: {_fmt(doc['artifacts'])}"]
    lines += [f"- **reproducibility**: {_fmt(doc['reproducibility'])}"]
    lines += [f"- **disclosure**: {_fmt(doc['disclosure'])}"]
    lines += [f"- **phase 7 boundary**: {doc['phase7_boundary']}", ""]
    sv = doc["synthetic_validation"]
    lines += [
        "## 19. Synthetic validation and code reference",
        "",
        f"- synthetic validation passed: **{sv.get('passed')}** ({sv.get('n_checks', 0)} checks); {sv.get('statement', '')}",
        f"- procedure code digest: `{doc['code_reference']['procedure_code_digest_sha256']}`",
    ]
    lines += [f"  - `{k}`: `{v}`" for k, v in doc["code_reference"]["files"].items()]
    lines += ["", f"Parent governance: {_fmt(doc['parent'])}", ""]
    if doc.get("freeze"):
        lines += ["## 20. Freeze record", "", _fmt(doc["freeze"]), ""]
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
    if protocol5.verify_protocol(root):
        problems.append("predictive-uncertainty protocol does not verify")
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
            code, kind = _git(root, "cat-file", "-t", f"refs/tags/{spec.TAG}")
            if code != 0 or kind.strip() != b"tag":
                problems.append("annotated tag missing")
            else:
                for rel, p in ((PROTOCOL_PATH, path), (DOC_PATH, doc_path)):
                    code, content = _git(root, "show", f"{spec.TAG}:{rel}")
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

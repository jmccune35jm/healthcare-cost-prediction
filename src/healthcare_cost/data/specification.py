"""Builder for ``configs/research_specification_proposed.json`` (Phase 2B).

The document is a **proposal for human approval**.  It is *partially specified*:
items that require a human decision or a later-phase computation on development
data are listed explicitly under ``decisions_required`` and
``to_finalize_before_freeze``.  It is not a frozen protocol and nothing in it is
in force until a human approves a freeze and a tag is created (not done here).

Every number that the builder reads from other artifacts (archive hashes,
structural counts, registry counts, price-index values) is copied from the
committed files, never typed in, so the proposal cannot drift from them; tests
re-derive the digest and cross-check the sources.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

from healthcare_cost.data import price_index as pix
from healthcare_cost.data.acquisition import write_json_atomic
from healthcare_cost.data.eligibility import RULES

SPEC_VERSION = "v1-proposed"
PHASE_2A_CHECKPOINT = "7a2e0c37b39240cb1ac4a61f981fcfca67d2c616"
ATTACHMENTS_CONSTANT_2024 = (25_000, 50_000, 100_000)
FOLD_SEED = 2026120201
BOOTSTRAP_SEED = 2026120202
SIMULATION_SEED = 2026120203
MODEL_SEED = 2026120204


def canonical_digest(spec: Mapping[str, Any]) -> str:
    """SHA-256 of the canonical JSON of ``spec`` without its ``integrity`` block."""
    body = {k: v for k, v in spec.items() if k != "integrity"}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _prior_spend_block(registry: Mapping[str, Any]) -> list[str]:
    return sorted(
        v["harmonized_name"]
        for v in registry["variables"]
        if v["admission"] == "admit"
        and v["reference_period"] == "Y1"
        and (v["units"].startswith("nominal US dollars") or v["units"] == "count")
    )


def _policy_members(registry: Mapping[str, Any], policy: str) -> list[str]:
    return sorted(
        v["harmonized_name"]
        for v in registry["variables"]
        if policy in v["policy_membership"]
    )


def _nominal_attachments(index: Mapping[int, Decimal]) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for amount in ATTACHMENTS_CONSTANT_2024:
        row: dict[str, str] = {}
        for year in sorted(y for y in index if y in pix.REQUIRED_YEARS):
            nominal = pix.convert_threshold_to_nominal(
                Decimal(amount), reference_year=year, index=index
            )
            row[str(year)] = str(nominal.quantize(Decimal("0.01"), ROUND_HALF_UP))
        out[str(amount)] = row
    return out


def build_specification(root: Path) -> dict[str, Any]:
    """Assemble the proposed specification from committed artifacts under ``root``."""
    cfg = root / "configs"
    sources = json.loads((cfg / "data_sources.json").read_text(encoding="utf-8"))
    registry = json.loads((cfg / "variable_registry.json").read_text(encoding="utf-8"))
    price = json.loads((cfg / "price_index.json").read_text(encoding="utf-8"))
    report_path = root / "reports" / "structural_verification.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    index = pix.load_index(price)

    by_id = {s["source_id"]: s for s in sources["sources"]}
    datasets: dict[str, Any] = {}
    for sid in ("HC-244", "HC-252", "HC-257"):
        src = by_id[sid]
        data = next(a for a in src["artifacts"] if a["role"] == "data")
        datasets[sid] = {
            "panel": src["panel"],
            "calendar_years": src["reference_years"],
            "role": src["role"],
            "archive": data["filename"],
            "archive_sha256": data["expected_sha256"],
            "archive_size_bytes": data["expected_size_bytes"],
            "person_level_access": src["person_level_access"],
        }
    panels = report["panels"]
    counts = {
        sid: {
            "records": p["records"]["physical_records"],
            "rule_counts": p["eligibility_rule_counts"],
            "cohort_reconciliation_matches_documentation": all(
                v["documented"] == v["observed"]
                for v in p["cohort_reconciliation"].values()
            ),
        }
        for sid, p in panels.items()
    }
    prior_block = _prior_spend_block(registry)
    timing = {
        status: sum(
            1 for v in registry["variables"] if v["forecast_origin_status"] == status
        )
        for status in sorted(
            {v["forecast_origin_status"] for v in registry["variables"]}
        )
    }
    cross = report["cross_panel"]
    pooled = cross["pooled_primary_candidate_design_structure"]

    spec: dict[str, Any] = {
        "document": "research_specification_proposed",
        "schema_version": 1,
        "version": SPEC_VERSION,
        "status": "PROPOSED",
        "frozen": False,
        "freeze_tag": None,
        "fully_specified": False,
        "statement": (
            "Partially specified research design proposed for human approval. It is "
            "not a frozen evaluation protocol; unresolved decisions and quantities "
            "that can only be computed later on development data are listed below."
        ),
        "base_checkpoint_phase_2a": PHASE_2A_CHECKPOINT,
        "provenance": {
            "structural_report_sha256": _file_sha256(report_path),
            "price_index_config_sha256": _file_sha256(cfg / "price_index.json"),
            "variable_registry_sha256": _file_sha256(cfg / "variable_registry.json"),
            "data_sources_sha256": _file_sha256(cfg / "data_sources.json"),
        },
        # ------------------------------------------------------------ design
        "design": {
            "id": "B_prime",
            "approved_by_human_at_phase_2a_review": True,
            "description": (
                "HC-244 (Panel 26) and HC-252 (Panel 27) are pooled as development "
                "data; HC-257 (Panel 28) is a sealed holdout."
            ),
            "datasets": datasets,
            "not_downloaded_and_not_authorized": ["HC-225", "HC-234", "HC-036"],
            "holdout_label": (
                "later-cohort retrospective holdout with chronologically later "
                "outcomes and shared calendar-year exposure"
            ),
            "claims_not_made": [
                "strictly prospective evaluation",
                "fully out-of-time evaluation",
                "out-of-calendar-period evaluation",
                "external validation by the P26-to-P27 comparison",
            ],
            "calendar_structure": {
                "P26": [2021, 2022],
                "P27": [2022, 2023],
                "P28": [2023, 2024],
                "shared_calendar_years": {
                    "2022": "P26 outcome year = P27 predictor year",
                    "2023": "P27 outcome year = holdout predictor year",
                },
                "outcome_years_strictly_ordered": "2022 < 2023 < 2024",
            },
            "p26_to_p27_comparison": {
                "purpose": "development-only sensitivity on temporal degradation",
                "procedure": "fit on HC-244 only; score HC-252",
                "is_external_validation": False,
                "reason": (
                    "HC-252 is also part of the pooled development data, shares "
                    "calendar year 2022 with HC-244 and shares PSUs/strata with it"
                ),
            },
            "limitations": [
                "Only two development outcome years (2022, 2023) and one holdout year "
                "(2024): year-level (common-shock) variation is not estimable and "
                "performance differences cannot be separated from year effects.",
                "Whether a real household can appear in two panels is not testable "
                "with public identifiers; household-clustered folds protect only "
                "within-panel dependence.",
                "Development panels are pandemic-affected or transitional; the "
                "holdout is later (HC-256 doc Sec. 3.1.2).",
                "All outcome files were released before this study started; the "
                "holdout evaluation is retrospective.",
            ],
        },
        # ------------------------------------------------------- eligibility
        "eligibility": {
            "observed_structural_counts": counts,
            "rule_definitions": {
                rid: {
                    "description": spec_.description,
                    "future_dependencies": list(spec_.future_dependencies),
                    "source": spec_.source,
                }
                for rid, spec_ in RULES.items()
            },
            "findings": [
                "LONGWT is positive for every record on HC-244 and HC-252 (all "
                "YEARIND groups), so R1 equals R0 and R3 equals R2 on these files.",
                "TOTEXPY1 is applicable (not reserved) exactly when YEARIND is 1 or "
                "2 and TOTEXPY2 exactly when YEARIND is 1 or 3: YEARIND=1 is the "
                "necessary and sufficient condition for both annual totals to be "
                "applicable.",
                "The documented weighted-population example (LONGWT applied to the "
                "ALL5RDS=1 persons) is reproduced by the observed sums of LONGWT "
                "(HC-244 311.5 M, HC-252 316.7 M), confirming correct weight parsing.",
                "Every candidate rule conditions on second-year information "
                "(YEARIND, ALL5RDS, DIED); none can be applied at a forecast origin.",
            ],
            "recommendation": {
                "estimand_A_primary": {
                    "rule": "R3_both_years_positive_weight",
                    "why": (
                        "Least restrictive rule under which both the predictor year "
                        "and the outcome year are defined."
                    ),
                },
                "estimands_B_and_C_primary": {
                    "rule": "R7_documented_all5_or_died_in_both_years",
                    "why": (
                        "The documentation's own analytic rule 'ALL5RDS=1 or "
                        "(DIED=1 and YEARIND=1)'; the weighted-population "
                        "statement in the documentation is stated for persons with "
                        "ALL5RDS=1."
                    ),
                },
                "sensitivities": {
                    "S1_estimand_A_on_R7": "report estimand A on the R7 cohort",
                    "S2_all_five_rounds_only": "R4_all_five_rounds (excludes decedents)",
                },
                "limitation": (
                    "All rules select on second-year survival/presence; estimates "
                    "describe persons observed in both years, not everyone alive at "
                    "a forecast origin."
                ),
                "decision_required": True,
            },
        },
        # ---------------------------------------------------------- outcomes
        "outcomes": {
            "primary": {
                "variable": "TOTEXPY2",
                "meaning": "total payments from all sources for care in the second "
                "calendar year (not charges, not insurer claims, not employer liability)",
                "unit": "constant 2024 dollars (PCE-Health)",
                "reserved_codes_recoded_to_missing": [-15, -9, -8, -7, -1],
            },
            "secondary": {
                "variable": "TOTPRVY2",
                "meaning": "amount paid by private insurance in the second year; not "
                "insurer liability or claims cost",
                "proposed_population": "primary cohort restricted to PRVEVY1 == 1 "
                "(any private insurance in the first year); never conditioned on "
                "second-year coverage",
                "observed_structure_note": (
                    "Among YEARIND=1 persons the structural report shows "
                    "first-year-private persons who have no private coverage in the "
                    "second year; those persons remain in the population and "
                    "contribute their realized second-year private payments."
                ),
                "decision_required": True,
            },
            "never_outcomes": ["TOTTCHY1", "TOTTCHY2"],
            "zero_semantics": (
                "A zero is a recorded sum of zero payments; it cannot be separated "
                "from no use. The proportion of zeros was not examined."
            ),
            "accounting_identity_checks": {
                "TOTEXP_equals_sum_of_ten_sources": "documented construction; "
                "structural check reports counts of discrepant records and the "
                "maximum absolute discrepancy only",
                "reported_in": "reports/structural_verification.json",
                "outcome_values_never_summarized": True,
            },
        },
        # -------------------------------------------------------- predictors
        "predictors": {
            "registry": "configs/variable_registry.json",
            "default_admission": "exclude",
            "policies": {
                p: _policy_members(registry, p)
                for p in (
                    "primary",
                    "demographic_sensitivity",
                    "condition_flag_sensitivity",
                    "fairness_audit",
                )
            },
            "forecast_origin_status_counts": timing,
            "timing_findings": [
                "No interview-date variable exists in the layouts: the Round 3 "
                "window cannot be resolved from the public files.",
                "First-year annual aggregates are complete only after Round 3 and "
                "follow-back; they are retrospective first-year measurements, not "
                "demonstrably available at a historical forecast origin.",
                "The 14 annual first-year condition flags may incorporate Round 3 "
                "reports (partly in the second year): excluded from the primary "
                "policy, admitted only to condition_flag_sensitivity.",
            ],
            "prior_spend_and_utilization_block_for_H1": prior_block,
            "audit_variables_never_inputs": _policy_members(registry, "fairness_audit"),
        },
        # ----------------------------------------------------------- survey
        "survey": {
            "design_variables": {
                "weight": "LONGWT",
                "stratum": "VARSTR",
                "psu": "VARPSU",
                "household_key": "Pnn:DUID as text",
            },
            "observed_design_structure": {
                "HC-244": panels["HC-244"]["design_structure"][
                    "primary_candidate_yearind1_positive_longwt"
                ],
                "HC-252": panels["HC-252"]["design_structure"][
                    "primary_candidate_yearind1_positive_longwt"
                ],
                "pooled_HC-244_and_HC-252": pooled,
                "strata_shared_by_both_panels": cross["strata_shared_by_both_panels"],
                "stratum_psu_pairs_shared_by_both_panels": cross[
                    "stratum_psu_pairs_shared_by_both_panels"
                ],
            },
            "findings": [
                "Panels pool directly on VARSTR/VARPSU (documented); the pooled "
                "structure has fewer PSUs than the sum of the panels because PSU "
                "codes recur, so a pooled variance estimate must treat a shared "
                "PSU as one cluster.",
                "HC-244 alone has one stratum with a single PSU; the pooled "
                "development structure has none.",
                "No household has members in two different (VARSTR, VARPSU) cells.",
            ],
            "pooled_weights": {
                "documented_rule": None,
                "documentation_gap": (
                    "The longitudinal documentation gives pooling guidance for "
                    "variance only; no rule for combining LONGWT across panels."
                ),
                "proposal": (
                    "For pooled weighted estimands B and C use composite weights "
                    "w_i = 0.5 * LONGWT_i for every person of either panel (equal "
                    "compositing factors that sum to one; an analogy, since no "
                    "LONGWT pooling rule is documented), interpreted as an average "
                    "over the two two-year periods, never as a single national "
                    "population."
                ),
                "sensitivity": "factors proportional to panel person counts",
                "decision_required": True,
            },
            "variance": {
                "A": "paired household (DUID) cluster bootstrap; sample-conditional; "
                "an ordinary household bootstrap is not a complete complex-survey "
                "variance estimator because it ignores stratification, PSU "
                "clustering and weighting",
                "A_robustness": "PSU-within-stratum (Rao-Wu rescaled) bootstrap of "
                "the same statistic as a required robustness check",
                "B_and_C": "design-based Taylor linearization with VARSTR/VARPSU/"
                "weights for smooth statistics; Rao-Wu rescaled bootstrap for "
                "ranking- or threshold-based statistics",
                "D": "simulation intervals; no standard error is reported",
                "lonely_psu_rule": "single-PSU strata are centered at the overall "
                "weighted mean (conservative adjustment) and every such stratum is "
                "reported; proposed, decision required",
            },
        },
        # ------------------------------------------------------ price index
        "monetary_units": {
            "primary_unit": "constant 2024 US dollars",
            "index": "BEA NIPA Table 2.5.4 line 37 'Health', series DHLTRG "
            "(2017=100); the series AHRQ calls PCE-Health",
            "config": "configs/price_index.json",
            "observations": {str(y): str(v) for y, v in sorted(index.items())},
            "formula": "amount_2024 = nominal * I_2024 / I_t, t = the variable's own "
            "calendar year",
            "applies_to": "dollar-denominated variables only (never counts, "
            "probabilities, categories, scores or weights)",
            "future_inflation_as_feature": False,
            "interpretation": "retrospective common-dollar evaluation, not a "
            "real-time forecast of nominal dollars",
            "attachments_constant_2024": list(ATTACHMENTS_CONSTANT_2024),
            "attachments_nominal_equivalents": _nominal_attachments(index),
            "sensitivities": ["nominal dollars", "CMS PHC", "GDP price index"],
            "vintage_note": price["retrieval"]["vintage_note"],
        },
        # -------------------------------------------------- model development
        "model_development": {
            "household_key": "Pnn:DUID as text; panel-prefixed",
            "fold_assignment": {
                "rule": "SHA-256 of 'seed|n_folds|key' modulo n_folds; independent of "
                "every outcome and predictor value",
                "outer_folds": 5,
                "inner_folds_for_tuning": 3,
                "seed": FOLD_SEED,
                "stratification": "none (deterministic hashing); fold balance by "
                "panel and size is reported, not enforced",
                "all_members_of_a_household_in_one_fold": True,
            },
            "model_seed": MODEL_SEED,
            "families": {
                "M0_history_ranking": "rank by TOTEXPY1 (H4 comparator only)",
                "M1_ols": "ordinary least squares on the primary policy, untransformed "
                "outcome, identity link (the 'conventional linear regression')",
                "M2_tweedie_glm": "log-link Tweedie GLM, power chosen on development",
                "M3_two_part": "logit for any spending x Gamma log-link severity",
                "M4_machine_learning": "gradient-boosted trees (dependency decision "
                "required; none is added in Phase 2B)",
            },
            "selection": {
                "traditional_winner": "lowest development nested-CV RMSE among M1, "
                "M2, M3 (ties: simpler model)",
                "overall_winner": "lowest development nested-CV RMSE among the "
                "traditional winner and M4",
                "tweedie_power": "grid {1.1, 1.3, 1.5, 1.7, 1.9} by development CV "
                "deviance; one common power reused for all comparisons",
                "tuning_budget": "disclosed; at most 2 worker processes/threads",
            },
            "preprocessing": "fitted inside each training fold only; reserved "
            "codes recoded to missing plus a missing-indicator; no information from "
            "validation or holdout rows",
            "nothing_fitted_in_phase_2b": True,
        },
        # ------------------------------------------------------- hypotheses
        "hypotheses": {
            "confirmatory_family": ["H1", "H2", "H3", "H4"],
            "evaluation_sample": "HC-257 (sealed holdout), scored once after freeze",
            "estimand": "A (unweighted, household-clustered)",
            "population": "the estimand-A primary cohort (R3)",
            "outcome": "TOTEXPY2 in constant 2024 dollars",
            "primary_metric_H1_H3": "RMSE",
            "common_loss": "squared error on constant-dollar outcomes",
            "direction": "one-sided: the candidate has smaller RMSE (larger captured "
            "share for H4) than its comparator",
            "multiplicity": {
                "method": "Holm",
                "family_wise_alpha": 0.05,
                "m": 4,
                "rule": "order p(1)<=...<=p(4); reject H(j) iff p(i)<=alpha/(m-i+1) "
                "for all i<=j",
            },
            "H1": {
                "candidate": "traditional winner with the full primary policy",
                "comparator": "the same model class with the prior-spend and "
                "utilization block removed",
                "contrast": "RMSE(comparator) - RMSE(candidate) > 0",
            },
            "H2": {
                "candidate": "best of M2 and M3 chosen on development",
                "comparator": "M1 (OLS)",
                "contrast": "RMSE(M1) - RMSE(candidate) > 0",
            },
            "H3": {
                "candidate": "M4 (machine learning)",
                "comparator": "traditional winner",
                "contrast": "RMSE(traditional winner) - RMSE(M4) > 0",
            },
            "H4": {
                "candidate": "ranking by predicted conditional mean of the overall winner",
                "comparator": "ranking by TOTEXPY1",
                "metric": "share of realized TOTEXPY2 captured by the top 5% of persons",
                "capacity": "k = ceil(0.05 n) computed exactly (top_fraction_count, "
                "rule 'ceil'); n = persons with applicable outcome and predictors",
                "ties": "ascending original index (Phase 1 stable rule)",
                "denominator": "sum of realized TOTEXPY2 over all n evaluated persons",
                "descriptive_only": ["top 1%", "top 10%"],
                "contrast": "share(candidate) - share(comparator) > 0",
            },
            "H5": "descriptive only (aggregate relative error)",
            "decision_rule_inputs_fixed_before_scoring": [
                "models and tuning outputs",
                "all thresholds, k and the Tweedie power",
                "code version",
            ],
            "inference_for_paired_comparisons": {
                "proposed_primary": {
                    "name": "paired household-cluster bootstrap, centered one-sided "
                    "p-value",
                    "resamples": 10_000,
                    "seed": BOOTSTRAP_SEED,
                    "unit": "household (Pnn:DUID) in the holdout cohort",
                    "statistic": "metric difference computed from frozen predictions "
                    "(no refitting inside the bootstrap)",
                    "p_value": "(1 + #{b: D*_b - D_hat >= D_hat}) / (B + 1)",
                    "interval": "BCa 95% interval reported descriptively",
                },
                "what_it_covers": "sampling variation of the holdout households "
                "conditional on frozen models; it does not cover model-fitting "
                "variance, PSU/stratum structure or year-level shocks",
                "sensitivities": [
                    "household-level sign-flip randomization on the mean paired "
                    "squared-error difference",
                    "PSU-within-stratum Rao-Wu bootstrap",
                ],
                "decision_required": True,
            },
            "development_estimates": "reported on out-of-fold predictions as "
            "descriptive and selection-biased; never as confirmatory",
        },
        # ----------------------------------------------------- financial risk
        "financial_risk_simulation": {
            "status": "design only; nothing estimated in Phase 2B",
            "estimand": "D (hypothetical portfolio)",
            "boundaries": [
                "MEPS total expenditure is not insurer-paid claims or employer liability",
                "no pricing, underwriting or reserving claim",
                "survey weights do not define a hypothetical portfolio",
                "no standard error is attached to D",
            ],
            "individual_model": "two-part: Bernoulli(p_i) x Gamma(mean mu_i, shape "
            "phi), parameters from development out-of-fold fits; a Gamma-only fit "
            "describes severity, never total expenditure",
            "dependence": {
                "within_household": "shared household frailty multiplying mu_i "
                "(Gamma, mean 1) and a shared uniform in a Gaussian copula for the "
                "occurrence indicators; parameters estimated from development "
                "residuals only",
                "common_shock": "year-level multiplier S ~ LogNormal(-s^2/2, s^2) with "
                "s in {0, 0.02, 0.05, 0.10} as explicit scenarios (not estimable "
                "from three panels)",
                "independence_assumed": False,
            },
            "trend_scenarios_per_year": [0.0, 0.03, 0.06, 0.09],
            "portfolio_sizes": [100, 1000, 10000, 100000],
            "portfolio_construction": "resample whole households with replacement "
            "from the development cohort to the target number of persons",
            "simulation": {
                "replications": 20_000,
                "seed": SIMULATION_SEED,
                "monte_carlo_error": "batch means with 20 batches",
            },
            "risk_measures": {
                "levels": [0.90, 0.95, 0.99],
                "individual": "VaR and ES of the individual distribution (kept "
                "separate)",
                "aggregate": "VaR and ES of the simulated portfolio total S_n",
                "never_sum_individual_quantiles": True,
                "coefficient_of_variation_by_n": "reported to show the common-shock "
                "floor",
            },
            "excess_of_loss": {
                "per_person_attachments_constant_2024": list(ATTACHMENTS_CONSTANT_2024),
                "per_person_quantity": "E[(Y - a)+] per person and ceded share",
                "aggregate_stop_loss_attachments": "multiples 1.05, 1.10, 1.25 of "
                "the expected aggregate; quantity E[(S_n - A)+]",
            },
            "model_uncertainty": "household-bootstrap refits (200) and at least two "
            "model families",
        },
        # ---------------------------------------------------------- governance
        "governance": {
            "holdout": {
                "source": "HC-257",
                "state": "sealed",
                "extraction_authorized": False,
                "parsing_authorized": False,
                "mechanism": "default-deny AccessPolicy; a holdout source can never "
                "receive a grant under the current policy code",
                "required_to_open": [
                    "human approval of the frozen specification",
                    "a freeze tag",
                    "a reviewed change to the access policy",
                ],
            },
            "no_freeze_tag_created": True,
            "no_remote_push_or_hosted_ci": True,
        },
        # ------------------------------------------------------ open items
        "decisions_required": [
            "D1 primary cohort rule per estimand (R3 for A, R7 for B/C) or one rule",
            "D2 pooled composite weights (0.5/0.5 versus proportional to panel size)",
            "D3 secondary-outcome population (PRVEVY1 == 1 versus alternatives)",
            "D4 inference procedure for paired comparisons and the robustness "
            "requirement",
            "D5 machine-learning dependency (library) and compute budget",
            "D6 lonely-PSU rule",
            "D7 confirmation that annual condition flags stay out of the primary policy",
            "D8 approval of age, sex and region in the primary policy (Phase 2A "
            "item still open)",
            "D9 form of the development-defined high-cost threshold",
        ],
        "to_finalize_before_freeze": [
            "development-only quantities: Tweedie power, tuning grids, high-cost "
            "threshold in constant dollars",
            "inner/outer fold diagnostics (balance by panel and household size)",
            "code and environment hash",
            "approval and tag by a human",
        ],
        "unresolved": [
            "Round 3 interview window (no date variables)",
            "timing of annual condition flags relative to a forecast origin",
            "household recurrence across panels",
            "expenditure top-coding or perturbation (none documented)",
            "treatment of partial-year exposure for decedents and entrants",
            "dependence between development and holdout via shared PSUs",
        ],
    }
    spec["integrity"] = {
        "algorithm": "sha256 of canonical JSON (sorted keys, compact separators) of "
        "all other top-level fields",
        "spec_digest_sha256": canonical_digest(spec),
        "is_freeze_digest": False,
    }
    return spec


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--out", type=Path, default=Path("configs/research_specification_proposed.json")
    )
    args = parser.parse_args(argv)
    spec = build_specification(args.root)
    write_json_atomic(args.out, spec)
    print(
        f"wrote {args.out} (digest {spec['integrity']['spec_digest_sha256'][:16]}...)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

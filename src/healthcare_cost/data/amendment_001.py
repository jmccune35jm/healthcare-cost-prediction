"""Builder for the PROPOSED research-specification v1 amendment 001.

The amendment is a separate document.  It does not edit
``configs/research_specification_v1.json`` and is neither frozen nor approved:
``status`` is ``PROPOSED``, the approver fields are null and no freeze tag is
recorded.  Every number in it is read from an aggregate or synthetic report; no
expenditure statistic and no holdout value is involved.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import mean
from typing import Any, Final

from healthcare_cost.data import cohorts_amendment as eligibility
from healthcare_cost.data import psu_folds
from healthcare_cost.data.specification import canonical_digest
from healthcare_cost.data.specification_v1 import FROZEN_CODE_MODULES, PROVENANCE_FILES

OUTPUT_PATH: Final = "configs/amendments/research_spec_v1_amendment_001_proposed.json"
PARENT_DIGEST: Final = (
    "114f2a421ac0683a26de3322962b7c5978ca82485ec3d811aaa673cccc380846"
)
PARENT_COMMIT: Final = "7c0f3eb3188be33224992a7d5b60c6b1728d52ee"
PROPOSED_ON: Final = "2026-12-02"

DESIGN_PATH: Final = "reports/inference_amendment_design.json"
VALIDATION_PATH: Final = "reports/inference_amendment_validation.json"
DIAGNOSTICS_PATH: Final = "reports/inference_amendment_diagnostics.json"
COUNTS_PATH: Final = "reports/cohort_counts_phase2d.json"
PHASE2C_VALIDATION_PATH: Final = "reports/inference_synthetic_validation.json"
PHASE2C_COUNTS_PATH: Final = "reports/cohort_counts_phase2c.json"
SPEC_PATH: Final = "configs/research_specification_v1.json"
MANIFEST_PATH: Final = "configs/specification_manifest.json"
PROPOSED_SPEC_PATH: Final = "configs/research_specification_proposed.json"
PRICE_INDEX_PATH: Final = "configs/price_index.json"

NEW_CODE: Final = (
    "src/healthcare_cost/data/cohorts_amendment.py",
    "src/healthcare_cost/data/cohort_counts_amendment.py",
    "src/healthcare_cost/data/psu_folds.py",
    "src/healthcare_cost/data/amendment_001.py",
    "src/healthcare_cost/inference/amendment_sim.py",
    "src/healthcare_cost/inference/amendment_methods.py",
    "src/healthcare_cost/inference/amendment_validation.py",
    "src/healthcare_cost/inference/amendment_diagnostics.py",
    "src/healthcare_cost/governance/amendment_integrity.py",
)
EVIDENCE: Final = (DESIGN_PATH, VALIDATION_PATH, DIAGNOSTICS_PATH, COUNTS_PATH)
UNCHANGED_EXTRA: Final = (
    SPEC_PATH,
    MANIFEST_PATH,
    PROPOSED_SPEC_PATH,
    PHASE2C_VALIDATION_PATH,
    PHASE2C_COUNTS_PATH,
    PRICE_INDEX_PATH,
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(root: Path, rel: str) -> Any:
    return json.loads((root / rel).read_text(encoding="utf-8"))


# --------------------------------------------------------------------- evidence digests
def _cells(
    scenarios: Mapping[str, Any], truth: str, method: str, hyps: Sequence[str]
) -> list[Mapping[str, Any]]:
    return [scenarios[s][truth][method]["raw"][h] for s in scenarios for h in hyps]


def _stat(cells: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    rates = [c["rate"] for c in cells]
    return {
        "min": round(min(rates), 4),
        "mean": round(mean(rates), 4),
        "max": round(max(rates), 4),
        "max_wilson_upper": round(max(c["wilson_high"] for c in cells), 4),
        "max_mc_se": round(max(c["mc_se"] for c in cells), 4),
        "n_cells": len(cells),
        "simulations_per_cell": cells[0]["n"],
    }


def _familywise(
    scenarios: Mapping[str, Any], truth: str, method: str
) -> dict[str, Any]:
    cells = [scenarios[s][truth][method]["fwer"] for s in scenarios]
    return _stat(cells)


def inference_evidence(validation: Mapping[str, Any]) -> dict[str, Any]:
    """Type-I, power, joint-rejection and familywise summaries of the final run."""
    final = validation["final"]["scenarios"]
    methods = ("lin_t", "wild", "wild_t", "rw_obs", "rw_mean", "hh_full", "rw_full")
    out: dict[str, Any] = {"type_I_error": {}, "power": {}, "familywise_error": {}}
    for m in methods:
        out["type_I_error"][m] = {
            "H1_H3_T0": _stat(_cells(final, "T0_global_null", m, ("H1", "H2", "H3"))),
            "H4_T0": _stat(_cells(final, "T0_global_null", m, ("H4",))),
            "partial_null_T2_H2_H4": _stat(
                _cells(final, "T2_partial_null", m, ("H2", "H4"))
            ),
        }
        out["power"][m] = {
            h: _stat(_cells(final, "T1_all_alternative", m, (h,)))
            for h in ("H1", "H2", "H3", "H4")
        }
        out["familywise_error"][m] = {
            "T0_global_null": _familywise(final, "T0_global_null", m),
            "T2_partial_null": _familywise(final, "T2_partial_null", m),
        }
    robust = {
        "familywise_T0": _stat(
            [final[s]["T0_global_null"]["robust_both"]["fwer"] for s in final]
        ),
        "familywise_T2": _stat(
            [final[s]["T2_partial_null"]["robust_both"]["fwer"] for s in final]
        ),
        "holm_power_T1": {
            h: _stat(
                [
                    final[s]["T1_all_alternative"]["robust_both"]["holm"][h]
                    for s in final
                ]
            )
            for h in ("H1", "H2", "H3", "H4")
        },
    }
    out["joint_rejection_household_and_rao_wu"] = robust
    family = validation["final"]["selected_family"]
    cells = family["cells"]
    out["selected_family"] = {
        "chosen": family["chosen"],
        "T0": _stat([cells[s]["T0_global_null"]["fwer"] for s in cells]),
        "T2": _stat([cells[s]["T2_partial_null"]["fwer"] for s in cells]),
        "fwer_cells": family["fwer_cells"],
        "fwer_cells_passing": family["fwer_cells_passing"],
        "fwer_hard_fail_cells": family["fwer_hard_fail_cells"],
        "familywise_calibrated": family["familywise_calibrated"],
    }
    out["verdict"] = validation["final"]["verdict"]
    return out


def diagnostics_evidence(diagnostics: Mapping[str, Any]) -> dict[str, Any]:
    deff = diagnostics["design_effect"]
    medians = [v["H1"]["median"] for v in deff.values()]
    stress = {}
    for name, entry in diagnostics["stress"]["scenarios"].items():
        res = entry["null_results"]
        stress[name] = {
            "median_design_effect_H1": deff[name]["H1"]["median"],
            "max_type_I_by_method": {
                m: max(res[m]["raw"][h]["rate"] for h in res[m]["raw"])
                for m in ("lin_t", "hh_full", "rw_full")
            },
            "T0_familywise_by_method": {
                m: res[m]["fwer"]["rate"] for m in ("lin_t", "hh_full", "rw_full")
            },
            "robust_both_familywise": res["robust_both"]["fwer"]["rate"],
            "simulations": diagnostics["stress"]["simulations"],
        }
    return {
        "status": diagnostics["status"],
        "median_design_effect_H1_range_final_scenarios": [
            min(medians[: len(medians) - len(stress)]),
            max(medians[: len(medians) - len(stress)]),
        ],
        "stress": stress,
    }


# ------------------------------------------------------------------------- the document
def _eligibility_block(counts: Mapping[str, Any]) -> dict[str, Any]:
    pooled = counts["pooled_development"]
    return {
        "unweighted_estimand_A": {
            "cohort": eligibility.COHORT_A,
            "definition": eligibility.COHORT_DEFINITIONS_V2[eligibility.COHORT_A][
                "boolean"
            ],
            "change": "none",
        },
        "weighted_estimands_B_and_C": {
            "original": "A_R3 and R7 (ALL5RDS == 1 or (DIED == 1 and YEARIND == 1))",
            "revised_primary": eligibility.COHORT_DEFINITIONS_V2[
                eligibility.COHORT_BC_PRIMARY
            ],
            "retained_sensitivity": eligibility.COHORT_DEFINITIONS_V2[
                eligibility.COHORT_BC_R7_SENSITIVITY
            ],
            "reason": "AHRQ documents a weighted population only for ALL5RDS == 1; second-year decedents are outside the documented weighted population, so the original definition could not be claimed to represent it",
        },
        "secondary_payer": {
            "rule": "base cohort and PRVEVY1 == 1 and TOTPRVY2 applicable",
            "primary_base": eligibility.COHORT_BC_PRIMARY,
            "sensitivity_base": eligibility.COHORT_BC_R7_SENSITIVITY,
            "unweighted_base": eligibility.COHORT_A,
        },
        "guard_check": counts["all5rds_guard_check"],
        "guard_conclusion": "adding the estimand-A restrictions to ALL5RDS == 1 removes no person in either development panel: the ALL5RDS1-and-A case counts and LONGWT totals equal the AHRQ-documented ones, so no undocumented restriction is introduced and the primary weighted cohort represents the documented ALL5RDS == 1 population (restricted only by what the documentation itself defines)",
        "structural_counts_pooled_development": pooled,
        "structural_counts_per_panel": {
            source: {
                "persons": panel["cohort_persons"],
                "households": panel["cohort_households"],
                "longwt_total_millions": panel["cohort_longwt_total_millions"],
            }
            for source, panel in counts["panels"].items()
        },
        "unweighted_primary_cohort_preserved": True,
        "common_population_comparison": {
            "rule": "weighted versus unweighted results are compared on the same persons: A and not primary-BC is reported as its own stratum, so a difference between estimands A and B/C is decomposed rather than attributed to the cohort change",
            "stratum": eligibility.COHORT_A_NOT_BC_PRIMARY,
        },
    }


def _inference_policy(evidence: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "replaces": "the confirmatory use of the household bootstrap as the test (with Rao-Wu and a conjunctive 'robust' label)",
        "H1_H2_H3": {
            "decision": "formal confirmatory inference retained",
            "method": "PSU-clustered, stratified linearized one-sided t test of the paired squared-error difference (lin_t)",
            "statistic": "theta = sum_c N_c / sum_c D_c over PSU totals; N_c is the PSU total of (squared error of the comparator minus squared error of the candidate), D_c the PSU count; estimand A is unweighted",
            "variance": "V = L_s * sum_h n_h/(n_h-1) sum_j (z_hj - zbar_h)^2 with z the linearized PSU scores (N_c - theta D_c)/D and L_s the 'average' lonely-PSU factor of D6",
            "reference_distribution": "Student t with design df = (number of PSUs) - (number of strata)",
            "clustering_unit": "the PSU cell (VARSTR, VARPSU); households are nested in it and need no separate level",
            "null": "theta = 0 (the paired squared-error difference has mean zero); one-sided against theta > 0",
            "effect_size": "the reported effect remains the dollar RMSE improvement RMSE(comparator) - RMSE(candidate); the test is on the MSE difference, which is equivalent in direction",
            "confidence_interval": "one-sided and two-sided Student-t limits for theta; the dollar RMSE interval is the monotone transform sqrt(M_c) - sqrt(M_c - theta) at the observed comparator MSE M_c, which ignores the sampling variability of M_c, is descriptive and is not separately validated",
            "multiplicity": "Holm step-down at 0.05 over the four prespecified comparisons H1 to H4 using the same procedure's p-values; no simultaneous interval is claimed",
            "conditional_interpretation": "inference is conditional on the fitted models and on the development-time choices (features, hyperparameters, winner selection); it does not reflect refitting variability",
            "known_failure_conditions": [
                "very few PSUs or many single-PSU strata (design df far below the validated range)",
                "weights that are strongly unequal; the validated estimand is unweighted",
                "a few observations dominating the squared-error difference (influence); heavy tails were validated only up to the stated scenarios",
                "dependence beyond the PSU, for example across strata or across time",
                "extreme model disagreement concentrated in a handful of PSUs",
            ],
            "validated_range": "design df about 105 to 143, 5.4 thousand to 7.5 thousand persons, up to 8 single-PSU strata, lognormal shape up to 2.2, ties, sparse catastrophic outcomes",
        },
        "H4": {
            "decision": "formal confirmatory inference retained, conditional on the validated approximation",
            "method": "the same PSU-clustered linearized t procedure applied to the per-person difference in captured realized spending, with the top-k sets treated as fixed once ranked",
            "statistic": "theta = [sum_i y_i (1{i in top-k of model ranking} - 1{i in top-k of comparator ranking})] / sum_i y_i; k = ceil(0.05 n); ties by ascending original index",
            "justification": "the ranking uses only predictions fixed before the outcomes are seen, and k is a deterministic function of n; the capture share is then a ratio of PSU totals, so the same linearization applies.  The plug-in treats the rank cut-off as fixed and ignores the (second-order) variability of the cut-off, which the synthetic validation supports in the tested scenarios but does not prove",
            "why_not_a_squared_error_linearization": "H4 is a ranking functional; the linearization is applied to the capture-share ratio, not to squared errors, and was validated for that functional separately (ties, sparse high-cost outcomes, a few extreme outcomes)",
            "resampling_alternative": "a person-level Rao-Wu with full recomputation of ranks, ties, k and the denominator in every replicate (rw_full) is retained as a reported sensitivity, not as the test: its null rejection rates rise to about 7 to 8 percent under PSU dependence",
            "known_failure_conditions": [
                "a very small k, or capture dominated by a handful of persons",
                "ranking scores that depend on the outcomes of the evaluation sample",
                "heavy ties at the boundary of the top-k set",
            ],
        },
        "household_bootstrap_and_conjunctive_rule": {
            "household_bootstrap": "retained only as a sample-conditional descriptive sensitivity; it must never be described as a complete complex-survey variance estimator",
            "conjunctive_robust_label": "no longer the confirmatory criterion: requiring both the household bootstrap and Rao-Wu to reject is conservative (joint familywise rate at most "
            + f"{evidence['joint_rejection_household_and_rao_wu']['familywise_T0']['max']:.3f}"
            + " under the global null) and costs most of the power; the agreement of the household bootstrap with the PSU test is reported as a descriptive flag only",
        },
        "secondary_survey_weighted_inference": {
            "estimands": "B and C (weighted performance and population means) and the secondary payer analyses",
            "status": "descriptive, with design-based variance; no confirmatory claim",
            "variance": "Taylor linearization over (VARSTR, VARPSU) cells with the lonely-PSU 'average' rule and the 'centered' sensitivity (D6, unchanged); Rao-Wu rescaled bootstrap for ranking- or threshold-based statistics",
            "not_validated": "the synthetic validation is unweighted; performance with unequal LONGWT weights, pooled panels and domains is not established",
            "pooling": "unchanged (D2 equal panel weighting)",
        },
        "if_a_confirmatory_assumption_fails": "if the design df of the confirmation panel is below the lower end of the validated range the affected comparisons are reported as prespecified descriptive analyses with effect sizes and intervals and without a significance claim; the rule uses design structure only (counts of PSUs and strata), never outcomes",
        "minimum_design_df_for_formal_inference": 100,
        "minimum_design_df_basis": "the lower end of the validated range (about 105), rounded down; behaviour below it was not validated",
        "synthetic_validation_caveat": "synthetic validation shows calibration in the scenarios simulated; it does not prove validity for the actual MEPS population",
        "evidence_summary": evidence,
    }


def build_amendment(root: Path) -> dict[str, Any]:
    spec_path = root / SPEC_PATH
    validation = _json(root, VALIDATION_PATH)
    diagnostics = _json(root, DIAGNOSTICS_PATH)
    counts = _json(root, COUNTS_PATH)
    price_index = _json(root, PRICE_INDEX_PATH)
    evidence = inference_evidence(validation)

    unchanged = {
        rel: _sha(root / rel) for rel in (*FROZEN_CODE_MODULES, *UNCHANGED_EXTRA)
    }
    unchanged.update({rel: _sha(root / rel) for rel in PROVENANCE_FILES.values()})
    doc: dict[str, Any] = {
        "document": "research_spec_amendment",
        "schema_version": 1,
        "amends_version": "v1",
        "amendment_id": "v1-amendment-001",
        "sequence": 1,
        "status": "PROPOSED",
        "proposed_on": PROPOSED_ON,
        "freeze_tag": None,
        "clause": "survey eligibility (D1), inference under PSU dependence (D5 and hypotheses), cross-validation sensitivity (D4) and price-index status wording",
        "change": "weighted estimands B and C use ALL5RDS == 1 within the estimand-A cohort; the confirmatory test for H1 to H4 becomes a PSU-clustered stratified linearized t procedure with a prespecified fallback to descriptive reporting; a PSU-grouped development sensitivity is added; the effective frozen status of the price-index file is clarified",
        "reason": "the AHRQ documentation defines a weighted population only for ALL5RDS == 1; Phase 2C synthetic validation showed the household bootstrap and the Rao-Wu procedures were anti-conservative under PSU dependence, so nominal 5 percent control could not be claimed; household-grouped folds can leave one PSU in both training and evaluation data",
        "approved_by": None,
        "approved_at": None,
        "opens_holdout": False,
        "parent": {
            "digest_sha256": PARENT_DIGEST,
            "file_sha256": _sha(spec_path),
            "freeze_tag": "research-spec-v1",
            "approved_commit": PARENT_COMMIT,
            "treatment": "preserved byte-for-byte; this amendment is a separate document and does not edit it",
        },
        "affected_decisions": [
            {
                "id": "D1",
                "area": "cohorts for estimands B and C",
                "original": "A_R3 and R7_documented_all5_or_died_in_both_years as primary, with an ALL5RDS-only sensitivity (BC_all5rds_sensitivity)",
                "revised": "A_R3 and ALL5RDS == 1 as primary; the original R7 definition becomes the sensitivity; the roles are exchanged and no new cohort is introduced",
            },
            {
                "id": "D4",
                "area": "confirmatory inference for H1 to H4",
                "original": "paired household-cluster bootstrap (B = 20000, seed 2026120202, centered one-sided p-values, Holm) with mandatory Rao-Wu PSU robustness; the label 'robust' required both to reject",
                "revised": "PSU-clustered stratified linearized t test with design df, Holm over the four comparisons; the household bootstrap and the person-level Rao-Wu are reported sensitivities",
            },
            {
                "id": "D5",
                "area": "cross-validation grouping",
                "original": "5 outer / 3 inner household-grouped folds",
                "revised": "unchanged and primary; a PSU-grouped development sensitivity is added (model families and the 12-configuration limit are untouched)",
            },
            {
                "id": "D6",
                "area": "lonely PSU",
                "original": "average rule with centered sensitivity for the secondary linearization variance",
                "revised": "unchanged in rule; the same average factor also enters the confirmatory linearized variance",
            },
        ],
        "eligibility": _eligibility_block(counts),
        "inference_policy": _inference_policy(evidence),
        "synthetic_validation": {
            "design_digest_sha256": validation["design_digest_sha256"],
            "design_file": DESIGN_PATH,
            "report_file": VALIDATION_PATH,
            "development_selection": validation["selection"],
            "supplementary_post_hoc": diagnostics_evidence(diagnostics),
            "original_phase_2c_report_preserved": PHASE2C_VALIDATION_PATH,
            "deviation": "the prespecified final scenarios carry only mild-to-moderate PSU clustering (median design effect about 1.0 to 1.3), so they do not reproduce the Phase 2C failure; two stronger scenarios were added post hoc as a supplementary check that cannot change the selection",
        },
        "cv_sensitivity": {
            "primary_unchanged": "5 outer / 3 inner household-grouped folds (seeds 2026120201 and the inner-fold derivation)",
            "added": "PSU-grouped development sensitivity keyed on the shared (VARSTR, VARPSU) cell across panels",
            "seed": psu_folds.PSU_FOLD_SEED,
            "outer_folds": psu_folds.N_OUTER_FOLDS,
            "inner_folds": psu_folds.N_INNER_FOLDS,
            "inner_seed_rule": "inner_seed(k) = PSU_FOLD_SEED * 10 + k for outer fold k",
            "assignment": "SHA-256 of '<seed>|<n_folds>|<cell key>' reduced modulo n_folds; deterministic, outcome-independent and independent of the household folds",
            "household_nesting": "checked, not assumed: no household spans two cells in either development panel",
            "balance": counts["psu_fold_balance"],
            "hyperparameters": "a frozen-hyperparameter sensitivity is acceptable; scores of any run whose hyperparameters were selected on the full development sample are post-selection descriptive diagnostics, never confirmatory",
            "no_models_fitted_in_phase_2d": True,
        },
        "price_index_status": {
            "file": PRICE_INDEX_PATH,
            "label_in_file": price_index.get("status"),
            "effective_status": "frozen through the file hash pinned in research-spec-v1; any change invalidates the pin and the freeze",
            "file_modified": False,
            "note": "the label 'verified_retrieved_not_frozen' describes the file's status at retrieval time and is superseded in effect by the hash pin; relabelling the file would change its hash and is not done",
        },
        "limitations": [
            "synthetic validation does not prove validity for the actual MEPS population",
            "the simulator's PSU dependence is a modelling choice; Phase 2C failure rates (about 10 to 20 percent for the household bootstrap) were produced under stronger dependence than most prespecified scenarios",
            "validation is unweighted (estimand A); weighted estimands B and C and domains are not validated",
            "H4 uses a fixed-set linearization; variability of the rank cut-off is ignored",
            "the holdout design structure (PSUs, strata, single-PSU strata) is unknown and cannot be inspected; the design-df rule is the only guard",
            "inference is conditional on the fitted models",
            "Monte Carlo error of each rate is reported; individual cells are not exact",
            "the lonely-PSU rule is a documented project choice, not an AHRQ procedure",
        ],
        "governance": {
            "holdout_state": "sealed",
            "holdout_access_changed": False,
            "extraction_authorized": False,
            "freeze_tag_created": False,
            "remote": None,
            "next_step": "human review; approval would be recorded in a separate signed commit and a new tag",
        },
        "file_hashes": {
            "unchanged_artifacts": dict(sorted(unchanged.items())),
            "new_code": {rel: _sha(root / rel) for rel in NEW_CODE},
            "evidence": {rel: _sha(root / rel) for rel in EVIDENCE},
        },
    }
    doc["integrity"] = {
        "amends_spec_digest_sha256": PARENT_DIGEST,
        "amendment_digest_sha256": canonical_digest(doc),
        "is_freeze_digest": False,
        "digest_convention": "sha256 of canonical JSON (sorted keys, compact separators, ascii) of every top-level field except 'integrity'",
    }
    return doc


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    target = args.root / OUTPUT_PATH
    if target.exists():
        raise SystemExit(f"refusing to overwrite {target}")
    doc = build_amendment(args.root)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote {target} digest {doc['integrity']['amendment_digest_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# Documentation index and evidence-class map

Status: **Phase 8A supplemental** (2026-12-07). Start here. Historical documents and
frozen protocols are preserved exactly as written; later clarifications live in
clearly named supplemental documents. Statements in older documents that HC-257 is
"sealed" or that "nothing is frozen" were true when written and are superseded only
as described in `phase8a_supplemental_clarifications.md`.

## Four classes of evidence

| Class | Meaning | Where it appears |
|---|---|---|
| **Development** | Panels 26 and 27 (HC-244, HC-252); nested cross-validation, out-of-fold results; used to build and select models | Phases 3–6 reports; figures 01–13; notebooks 01–04 |
| **Holdout** | Panel 28 (HC-257); one completed descriptive evaluation of frozen models; predictors were accessed in earlier attempts | `reports/final_holdout_results.*`; figures 15; notebook 05 |
| **Synthetic validation** | Code checked on simulated data with known answers; says nothing about MEPS | `reports/*_synthetic_validation.json` |
| **Hypothetical** | Simulated aggregate scenarios built from fitted development models on development persons; not forecasts or observed outcomes | `reports/financial_risk.*`; figures 14; notebook 04 |

Dollar amounts are **constant 2024 dollars** throughout, and the outcome is a
person's total health-care expenditure from all payment sources, not an insurer's
liability.

## Which document answers which question

| Question | Document |
|---|---|
| What was the research design and its frozen specification? | `research_protocol.md`, `specification_freeze_v1.md`, `research_spec_amendment_*` |
| Where did the data come from, and what are the terms of use? | `data_provenance.md`, `data_use_and_citation.md` |
| How was the cohort defined and the panels used? | `cohort_design.md`, `survey_methodology.md`, `variable_dictionary.md` |
| What is the mathematics behind the metrics and estimators? | `mathematical_foundations.md`, `evaluation_design.md` |
| How were the models developed and selected? | `model_development_protocol.md`, `reports/model_development.md`, `reports/ols_stability_diagnostics.md` |
| How were predictive distributions built and scored? | `predictive_uncertainty_protocol.md`, `reports/predictive_uncertainty.md` |
| How was aggregate risk simulated? | `financial_risk_protocol.md`, `reports/financial_risk.md` |
| What was frozen for the final holdout and what happened? | `final_holdout_protocol.md`, `final_holdout_execution_checklist.md`, `reports/final_holdout_results.md` |
| How was the holdout executed, interrupted and recovered? | `execution_governance_and_recovery.md`, `phase7b_r1_recovery_protocol.md`, `phase7b_r3_recovery_protocol.md` |
| Where are the errata and clarified wording? | `phase8a_supplemental_clarifications.md` |
| What are the limitations? | `limitations_and_threats_to_validity.md` |
| How do I reproduce or verify? | `reproducibility.md` |
| What was the plan and what is next? | `roadmap.md` |
| What is prepared for publication? | `release_preparation.md` |

## Document status

| Document | Status |
|---|---|
| Frozen protocols and amendments (`research_spec*`, `model_development_protocol`, `predictive_uncertainty_protocol`, `financial_risk_protocol`, `final_holdout_protocol`, R1 and R3 recovery protocols) | **Frozen**; digests in `reports/final_scientific_acceptance_manifest.json`; never edited |
| Phase proposals and checklists (`phase3_*`, `phase4a_*`, `phase7_proposed_holdout_checklist`) | Historical; superseded by the frozen documents |
| `research_protocol.md`, `roadmap.md`, `data_provenance.md`, `reproducibility.md` | Historical text preserved, with Phase 8A status notes or sections added |
| Generated reports under `reports/` | Generated from committed aggregate JSON; regenerable and checked by tests |
| Phase 8A supplemental documents (this index, `execution_governance_and_recovery`, `phase8a_supplemental_clarifications`, `limitations_and_threats_to_validity`, `data_use_and_citation`, `release_preparation`) | Supplemental, not frozen |

## Verification of the scientific record

`python -m healthcare_cost.publication.acceptance verify` rebuilds
`reports/final_scientific_acceptance_manifest.json` from the repository and compares
every section: result, protocols, recovery protocols, model manifests, receipt-chain
head, executor identities, tags and authorization digests. See `reproducibility.md`
for the full command list.

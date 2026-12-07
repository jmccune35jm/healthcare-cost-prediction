# Research Protocol

> **Phase 8A status note (2026-12-07).** This document is preserved as written
> through Phase 2C and is historical. The frozen specification and its later
> amendments are in `specification_freeze_v1.md` and `research_spec_amendment_*`;
> the final holdout protocol is `final_holdout_protocol.md`. The statements below that
> "nothing is frozen" describe the state when they were written; the specification was
> frozen in Phase 2C and the single final holdout evaluation was completed in Phase 7B.
> Start from `index.md`.

## 0. Document control

This protocol distinguishes three tiers. Every statement below carries one of the
first two tags; the third is a log.

| Tier | Meaning | Change rule |
|---|---|---|
| **PROVISIONAL** | A plan or working assumption. May be revised freely before the freeze, with the revision noted in the commit message. | none |
| **FROZEN** | A specification fixed *before* the data it governs are used, recorded with a commit hash and tag. | only by a dated, justified **Amendment** (section 12) |
| **AMENDMENT** | A logged change to a frozen specification. | append-only |

Phase 2A adds descriptive tags used in the Phase 2A documents:
**[VERIFIED-DOC]** stated in official documentation read on 2026-12-02;
**[PROPOSED]** a recommendation awaiting human approval; **[UNRESOLVED]** not
settled by documentation; **[DEFERRED-2B]** a structural check for Phase 2B;
**[FROZEN]** none exists.

**Current state (end of Phase 2B): nothing is frozen.** (Phase 2B added structural verification and `configs/research_specification_proposed.json`, a partially specified proposal awaiting approval; no freeze tag exists.)

Phase 2A text follows. **Phase 2A state: nothing is frozen.** All plans, hypotheses, the
dataset partition and every empirical comparison are PROVISIONAL. Phase 2A
verified documentation, acquired the approved archives and produced *proposals*
(`cohort_design.md`, `survey_methodology.md`, `variable_dictionary.md`,
`evaluation_design.md`, `configs/research_design_proposal.json`,
`configs/variable_registry.json`). The planned freeze point is the end of Phase
2B (see `roadmap.md`) after the structural checks and human approval of the
proposals, and *before* any model is fit. A freeze requires explicit human
approval. **No partition is implemented in code.** No person-level record has
been opened.

Standing safeguards in sections 4-10 are PROVISIONAL in wording but are intended
to be frozen verbatim (or tightened). Between freeze points they may be tightened
but not loosened without an amendment.

## 1. Purpose and non-goals

PROVISIONAL. A research study of prospective individual-level healthcare
expenditure prediction and aggregate financial forecasting using publicly
available longitudinal survey data, combining actuarial statistics, econometrics,
machine learning and financial risk modeling.

Non-goals (these also bound what may be claimed):

* Not a production insurance pricing, underwriting or reserving system.
* No causal claims (no treatment effects, no statements about *why* spending
  differs).
* No regulatory-compliance claims (e.g. fairness or rate-filing requirements).
* No production-readiness claims.
* No employer data, proprietary data or protected health information (PHI).
* Total expenditure is not insurer-paid claims or an employer's liability.

## 2. Hypotheses (wording PROVISIONAL; refined design PROPOSED)

PROVISIONAL. These are research *questions*; none has been tested and no result
is presumed. Phase 2A proposes (does not freeze) the population, outcome,
estimand, comparator, primary metric and uncertainty method for each in
`evaluation_design.md` Sec. 3; the thresholds, k values and model families remain
to be fixed from **development data only**. H1-H4 form the proposed confirmatory
family (Holm, family-wise 0.05); H5 is descriptive.

| ID | Hypothesis | Proposed primary metric [PROPOSED] | Still undecided |
|---|---|---|---|
| H1 | Prior-year expenditures improve subsequent-year expenditure prediction. | RMSE difference with vs. without first-year expenditure | reference model without prior spend; metric(s); what counts as "improve" |
| H2 | Appropriate Tweedie or two-part expenditure models improve predictive performance relative to conventional linear regression. | RMSE difference, Tweedie/two-part minus linear regression | which Tweedie power/link and two-part specifications; metric(s) |
| H3 | Nonlinear machine learning improves on the selected traditional statistical benchmark. | RMSE difference, ML minus selected traditional model | the benchmark itself (selected on development/validation only); model families |
| H4 | Prospective high-cost prediction improves on historical-cost ranking. | share of realized Year-2 spending captured by top-k% ranking, model vs. first-year-expenditure ranking | high-cost definition (top-k, fraction, rounding rule); ranking metrics |
| H5 | Individual conditional-mean predictions support accurate aggregate expenditure forecasts. | relative aggregate error (descriptive; `aggregate_ratio_status` reported) | aggregation estimand (weighted/unweighted); error tolerance; calibration of totals |

"Prospective" in H4 means *predicting a later year from earlier-year information*;
it does not claim a strictly prospective evaluation (section 3, language constraint).

## 3. Data plan (PROVISIONAL; design PROPOSED, not frozen)

Verified facts about the files are in `data_provenance.md` [VERIFIED-DOC]: HC-244
(Panel 26, 2021-2022), HC-252 (Panel 27, 2022-2023) and HC-257 (Panel 28,
2023-2024) exist, are released, and were downloaded as archives only.

**Proposed partition (Design B'; requires human approval):**

* Development: Panels 26 and 27 pooled (HC-244 + HC-252). Model building uses
  household-clustered cross-validation (dependence unit `DUID`) plus a one-way
  temporal check (train Panel 26, score Panel 27).
* Final holdout: Panel 28 (HC-257), untouched until specifications are frozen,
  then scored once (section 5).
* Sensitivities: Design A (P26 development / P27 validation / P28 holdout; no new
  files) and Design C (Panels 24 / 26 / 28; needs HC-225, **not approved or
  downloaded**).
* Primary population [PROPOSED]: `YEARIND = 1` and `LONGWT > 0`. This
  conditions on Year-2 presence, a stated limitation; sensitivities are
  `ALL5RDS = 1`, excluding `DIED = 1`, and relaxed `YEARIND`.

**Language constraint [PROPOSED].** The holdout is a *later-cohort retrospective
holdout*: its outcome year (2024) is later than every development outcome year,
but calendar 2023 appears on both sides (Panel 27 outcome year; Panel 28
predictor year). It is **not** out-of-calendar-period (only Design C is) and **not**
strictly prospective (all outcome data were published before the study began).
Reports use "later-cohort temporal holdout".

**Cohort independence.** Persons differ across panels. Whether a household can
recur across panels is not stated in the documentation and cannot be tested with
public `DUID` values (they embed the panel number) [UNRESOLVED]. PSUs/strata are
shared across panels, so panels are not independent for variance estimation
(`survey_methodology.md`).

Issues remaining for Phase 2B [DEFERRED-2B] (structural checks only; development
panels; Panel 28 outcomes unread): `LONGWT > 0` by group, Round 3 interview
window, reconciliation of documented vs. observed counts, single-PSU stratum
rule, price-index retrieval. No other dataset may be substituted without explicit
approval.

## 4. Predictor and outcome timing

PROVISIONAL (intended to freeze).

* The outcome for a person is expenditure in the **outcome year** `t`.
* Predictors are measured **at or before the end of the prior year `t-1`**, or are
  fixed attributes demonstrably determined at or before that time.
* **No future-year predictors:** nothing observed after the end of year `t-1` for
  the person may enter any feature, including later-year status, utilization,
  insurance, health or demographic updates, and later-year survey weights unless
  the weight definition is verified to be a design quantity rather than an outcome
  of year `t`.
* [PROPOSED] Because Year-1 annual aggregates are complete only after the Round 3
  interview (which falls in Year 2), the prediction date is *after Round 3* and the
  target is "total Year-2 spending predicted from complete Year-1 history", not
  spending in the remaining part of Year 2. Only `time_invariant`, Y1, Round 1
  and Round 2 variables are admissible; Round 3-5 and all second-year annual
  variables are excluded (`variable_dictionary.md`, rules R1-R5). The Round 3
  interview-date window and the timing of Priority Condition updates are
  [DEFERRED-2B]. Treatment of people who enter or leave during `t-1` follows
  the primary-population rule in section 3.

## 5. Prospective leakage prevention

PROVISIONAL (intended to freeze).

* **No future-year predictors** (section 4).
* **No indiscriminate use of all available MEPS variables.** Each predictor must be
  individually admitted through the variable policy with a stated timing
  justification. Default for a variable is *excluded*. [PROPOSED] The
  machine-readable registry (`configs/variable_registry.json`; 142 variables,
  `proposed_not_frozen`) enforces this; admission requires a justification and a
  leakage statement, and a validator (`healthcare_cost.data.registry`) rejects
  any admitted name that matches an exclusion rule.
* **No identifiers as predictors** (person, household/dwelling-unit, family, panel,
  sampling-unit and similar IDs), directly or via derived counts that proxy them.
* **No preprocessing fitted on validation or holdout data.** Imputation values,
  scaling, encodings, binning, feature selection and any learned transformation are
  estimated on development data only, then applied unchanged.
* **No holdout-informed model selection.** The holdout is not used to choose
  models, features, hyperparameters, thresholds, metrics or stopping rules, and
  it is scored once, after specifications are frozen. Any peek is recorded.
* Outcome-derived quantities (including the prior-year expenditure feature) must
  be computed only from year `t-1` and earlier.
* Leakage tests on synthetic data will accompany any feature pipeline.
* [PROPOSED] Features admitted for the *primary* policy: first-year expenditures
  and utilization, chronic-condition and health-status variables measured in
  Round 1/2 or Year 1, insurance summaries, and age, sex and census region
  (approval requested). Socioeconomic and SAQ variables enter only the
  *demographic-sensitivity* policy; race, ethnicity, nativity and language are
  *fairness-audit only* (stratification, never inputs). The Phase 1 credit-risk
  demographic exclusion policy was **not** imported mechanically.

## 6. Dependence, survey design and estimands

PROVISIONAL.

* **Household-level dependence.** Persons in the same household or family are
  likely dependent. Any resampling, cross-validation or uncertainty procedure must
  keep household members together; train/validation splits must not split a
  household. [VERIFIED-DOC] `DUID` (panel number + encrypted dwelling-unit ID)
  identifies the dwelling unit within a panel; [PROPOSED] it is the splitting
  and bootstrap cluster. Families within a dwelling unit share the cluster.
* **Survey design.** MEPS is a complex-survey sample with weights, strata and
  primary sampling units. Variance estimates that ignore this design are not valid
  for population inference. [VERIFIED-DOC] Design variables are `LONGWT`
  (and `LSAQWT` for SAQ variables), `VARSTR` and `VARPSU`; the recommended
  variance methods are Taylor linearization or BRR (HC-256 Sec. 3.11). Panels 24 and
  later pool using `VARSTR`/`VARPSU` directly; mixing with earlier panels needs
  HC-036. See `survey_methodology.md`.
* **Survey-weighted versus unweighted estimands.** Predictive fit on the *sample*
  (unweighted) and population-level aggregates (survey-weighted totals) are
  different estimands. Each reported metric states which it is. The mathematical
  utilities support optional weights. [PROPOSED] Estimands: **A** unweighted
  within-cohort predictive performance (confirmatory); **B** survey-weighted
  predictive performance for the represented population (supporting); **C**
  population mean/aggregate expenditure (descriptive); **D** hypothetical
  portfolio risk (simulation, not survey inference). Uncertainty: `DUID` cluster
  bootstrap for A, linearization or rescaled bootstrap for B/C, simulation scenarios
  for D. Not frozen.
* Uncertainty is not reported as design-valid unless the design is incorporated.

## 7. Expenditure measurement

PROVISIONAL.

* **Inflation and nominal expenditure.** [VERIFIED-DOC] Expenditures are nominal
  dollars of the calendar year. [PROPOSED] Primary unit: constant 2024 dollars
  using PCE-Health (BEA) applied by each variable's own calendar year, per AHRQ
  guidance for pooling total expenditures; sensitivities: nominal, CMS PHC, GDP
  price index. Realized future index values are external deflators for
  retrospective evaluation, never predictors; prospective nominal forecasting is
  not claimed. The index series has **not** been retrieved [DEFERRED-2B].
* **Expenditure definitions.** [VERIFIED-DOC] (HC-256 Sec. 2.5.12) Expenditures are
  payments (not charges) summed over ten payment sources, for the period of
  eligibility. [PROPOSED] Primary outcome `TOTEXPY2`; secondary `TOTPRVY2`
  conditional on a population/coverage definition still to be chosen; charges
  (`TOTTCHY2`) are never outcomes. Total expenditure is not insurer-paid claims or
  an employer's financial liability; `TOTPRVY2` is the amount private insurance
  paid as captured by MEPS, not claims cost.
* Heavy right tails and a point mass at zero are anticipated features of the
  outcome; this is an expectation to check, not a finding.

## 8. Missingness, sentinel codes, selection and attrition

PROVISIONAL.

* **Sentinel codes.** MEPS-style public-use files use reserved negative values to
  denote non-substantive responses (missing, inapplicable and similar). The exact
  codes and meanings are verified against the codebooks (documented codes for
  expenditure fields: -15, -9, -8, -7, -1; `-1` INAPPLICABLE marks a person out
  of scope in that year and is not zero spending). They must never
  enter arithmetic as numbers and are recoded before any statistic, including
  expenditure aggregates, is computed. Missingness handling (indicators, imputation
  fitted on development data only) is a Phase 2B/3 decision.
* **Selection and attrition.** Analytic cohorts conditioned on survival, continued
  participation or observed history may differ from the population of interest, and
  differential attrition can bias prediction and aggregates. Eligibility rules and
  their consequences are documented, and conclusions are limited to the analytic
  cohort unless a correction is justified.

## 9. Fairness and calibration

PROVISIONAL.

* Demographic subgroup assessments of **calibration** (e.g. group-level aggregate
  and relative aggregate error, bias with the sign convention in
  `mathematical_foundations.md`) and **error parity** are planned for
  protected-style attributes (proposed: race, ethnicity, nativity and language,
  stratification only; plus sex, age group and region).
* These are descriptive diagnostics, not compliance or legality tests, and they do
  not establish that a model is fair, unbiased or acceptable for any use. Small
  subgroups need uncertainty statements.
* Using demographic attributes as predictors versus only for auditing is
  [PROPOSED] in `variable_dictionary.md` Sec. 5: age, sex and region in the
  primary policy (approval requested), socioeconomic variables only in a
  sensitivity policy, race/ethnicity/nativity/language audit-only.

## 10. Reporting limits

Every report states: the PROVISIONAL/FROZEN status of the specification it relied
on; which estimand each metric targets; that results concern the analytic cohort of
a public survey; and the non-goals in section 1. Negative and null results are
reported.

## 11. Deferred to Phase 2B and later

*Phase 2B status:* done except the items listed in `decisions_required` and `to_finalize_before_freeze` in `configs/research_specification_proposed.json`. The price index was retrieved, structural checks were run on the development panels and the holdout stayed sealed.

Phase 2B (structural checks, no modeling): items listed in section 3; price-index
retrieval; reserved-code usage in expenditure fields; single-PSU stratum rule;
weight handling when pooling; the human decisions on HC-225, HC-234 and HC-036.
Later: model families, Tweedie power, high-cost k and thresholds (development
data only), the first FROZEN specification.

## 11a. Financial-risk methodology [PROPOSED; design only]

Individual spending distribution, individual conditional predictive distribution,
aggregate predictive distribution and excess-of-loss layers are four distinct
objects (`evaluation_design.md` Sec. 5; `mathematical_foundations.md` Sec. G).
Individual quantiles are never summed to get an aggregate quantile; independence
is not assumed in aggregate simulation; systematic trend risk enters only as
explicit scenarios. Nothing has been simulated or estimated.

## 12. Amendment log

Append-only. No amendments yet (nothing is frozen). Phase 2A changes to PROVISIONAL
text are recorded in the Phase 2A commit message, not here.

| # | Date | Section | Change | Justification | Approved by | Commit |
|---|---|---|---|---|---|---|
| - | - | - | - | - | - | - |

Phase 2B changes to PROVISIONAL text (condition flags moved out of the primary policy; price index retrieved; design B-prime recorded as approved) are recorded in the Phase 2B commit message; nothing was frozen.

## 13. Phase 2C: specification freeze

The initial research-design freeze is recorded in `docs/specification_freeze_v1.md`
and `configs/research_specification_v1.json`. Hypotheses H1-H4 (Holm, alpha 0.05),
H5 (descriptive), the cohorts, feature policies, inference, thresholds and
governance are frozen; hyperparameter grids, uncertainty modeling and the final
holdout protocol are deferred to later versioned protocols. Amendments must be
separate, versioned and approved.

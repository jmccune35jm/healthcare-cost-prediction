# Research Protocol

## 0. Document control

This protocol distinguishes three tiers. Every statement below carries one of the
first two tags; the third is a log.

| Tier | Meaning | Change rule |
|---|---|---|
| **PROVISIONAL** | A plan or working assumption. May be revised freely before the freeze, with the revision noted in the commit message. | none |
| **FROZEN** | A specification fixed *before* the data it governs are used, recorded with a commit hash and tag. | only by a dated, justified **Amendment** (section 12) |
| **AMENDMENT** | A logged change to a frozen specification. | append-only |

**Current state (Phase 1): nothing is frozen.** All plans, hypotheses, the dataset
partition and every empirical comparison are PROVISIONAL. The planned freeze point
is the end of Phase 2 (see `roadmap.md`), after data eligibility and variable-level
policy are verified and *before* any model is fit. A freeze requires explicit human
approval.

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

## 2. Provisional hypotheses

PROVISIONAL. These are research *questions*; none has been tested and no result
is presumed. The metrics, benchmarks and thresholds used to adjudicate them are
not yet chosen.

| ID | Hypothesis | Still undecided |
|---|---|---|
| H1 | Prior-year expenditures improve subsequent-year expenditure prediction. | reference model without prior spend; metric(s); what counts as "improve" |
| H2 | Appropriate Tweedie or two-part expenditure models improve predictive performance relative to conventional linear regression. | which Tweedie power/link and two-part specifications; metric(s) |
| H3 | Nonlinear machine learning improves on the selected traditional statistical benchmark. | the benchmark itself (selected on development/validation only); model families |
| H4 | Prospective high-cost prediction improves on historical-cost ranking. | high-cost definition (top-k, fraction, rounding rule); ranking metrics |
| H5 | Individual conditional-mean predictions support accurate aggregate expenditure forecasts. | aggregation estimand (weighted/unweighted); error tolerance; calibration of totals |

## 3. Provisional data plan

PROVISIONAL. Proposed partition (see `data_provenance.md`; unverified):

* Development: MEPS Panel 26 (HC-244).
* Validation: MEPS Panel 27 (HC-252).
* Final temporal holdout: MEPS Panel 28 (HC-257).

Model fitting and preprocessing use development data; model selection and tuning
use validation data; the holdout is touched exactly once (section 8). Phase 2
verifies that this partition is valid or proposes a documented alternative for
approval. No other dataset may be substituted without explicit approval.

Issues Phase 2 must resolve before any freeze (raised now, not yet answered):

* **Calendar-year overlap.** As proposed, adjacent panels share a calendar year
  (2022 for Panels 26/27; 2023 for Panels 27/28). Persons are separate cohorts, but
  common-year shocks (prices, policy, pandemic-era utilization) mean the partition
  is a *panel* split with an imperfect *temporal* separation. Determine whether
  "temporal holdout" is an accurate description and how to word it.
* **Cohort independence** across panels, including household and sampling-unit
  reuse, if any.
* **Existence, release status and structure of each file**, particularly HC-257.
* **Prediction horizon.** A two-year panel may supply one observed prior year per
  person; confirm what history is available and what this implies for H1.
* **Weights, strata and PSUs** applicable to the two-year (longitudinal) population
  and how they differ across panels.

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
* The precise reference date, round structure and treatment of people who enter or
  leave during `t-1` are decided in Phase 2.

## 5. Prospective leakage prevention

PROVISIONAL (intended to freeze).

* **No future-year predictors** (section 4).
* **No indiscriminate use of all available MEPS variables.** Each predictor must be
  individually admitted through the Phase 2 variable policy with a stated timing
  justification. Default for a variable is *excluded*.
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

## 6. Dependence, survey design and estimands

PROVISIONAL.

* **Household-level dependence.** Persons in the same household or family are
  likely dependent. Any resampling, cross-validation or uncertainty procedure must
  keep household members together; train/validation splits must not split a
  household. The dependence unit is verified in Phase 2.
* **Survey design.** MEPS is a complex-survey sample with weights, strata and
  primary sampling units. Variance estimates that ignore this design are not valid
  for population inference. Variable names and recommended variance methods are
  taken from the documentation in Phase 2, not assumed here.
* **Survey-weighted versus unweighted estimands.** Predictive fit on the *sample*
  (unweighted) and population-level aggregates (survey-weighted totals) are
  different estimands. Each reported metric states which it is. The mathematical
  utilities support optional weights; the choice per research question is made in
  Phase 2 and frozen.
* Uncertainty is not reported as design-valid unless the design is incorporated.

## 7. Expenditure measurement

PROVISIONAL.

* **Inflation and nominal expenditure.** Expenditures are nominal in each year.
  Comparing across years or panels requires a stated price adjustment (or an
  explicit decision not to adjust, with its consequence). Choice of any index is
  deferred; the index, base year and the fact that a price index is not itself
  health-specific are documented when chosen.
* **Expenditure definitions.** Which spending measure is the outcome, what it
  includes, and how it relates to payer source are taken from the documentation in
  Phase 2. Total expenditure is not asserted to be insurer-paid claims or an
  employer's financial liability.
* Heavy right tails and a point mass at zero are anticipated features of the
  outcome; this is an expectation to check, not a finding.

## 8. Missingness, sentinel codes, selection and attrition

PROVISIONAL.

* **Sentinel codes.** MEPS-style public-use files use reserved negative values to
  denote non-substantive responses (missing, inapplicable and similar). The exact
  codes and meanings are verified against the codebooks in Phase 2. They must never
  enter arithmetic as numbers and are recoded before any statistic, including
  expenditure aggregates, is computed. Missingness handling (indicators, imputation
  fitted on development data only) is a Phase 2/3 decision.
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
  protected-style attributes selected in Phase 2.
* These are descriptive diagnostics, not compliance or legality tests, and they do
  not establish that a model is fair, unbiased or acceptable for any use. Small
  subgroups need uncertainty statements.
* Using demographic attributes as predictors versus only for auditing is a
  Phase 2 decision with its rationale documented.

## 10. Reporting limits

Every report states: the PROVISIONAL/FROZEN status of the specification it relied
on; which estimand each metric targets; that results concern the analytic cohort of
a public survey; and the non-goals in section 1. Negative and null results are
reported.

## 11. Deferred to Phase 2

Detailed variable-level policies and data-eligibility rules; verification of the
partition; household and design variables; sentinel codes; expenditure
definitions; price adjustment; metrics and benchmark selection protocol; the first
freeze.

## 12. Amendment log

Append-only. No amendments yet (nothing is frozen).

| # | Date | Section | Change | Justification | Approved by | Commit |
|---|---|---|---|---|---|---|
| - | - | - | - | - | - | - |

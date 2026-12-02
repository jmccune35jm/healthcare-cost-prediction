# Outcomes, Hypotheses, Metrics and Financial-Risk Methodology (Phase 2A proposal; Phase 2B update in Sec. 7)

**Status: PROPOSED; nothing is frozen.** No model has been fitted, no person-level
record opened and no risk quantity estimated. Tags: **[VERIFIED-DOC]**,
**[PROPOSED]**, **[UNRESOLVED]**, **[DEFERRED-2B]**, **[FROZEN]** (none).
Documentation retrieval date: 2026-12-02. Related files:
`cohort_design.md`, `survey_methodology.md`, `variable_dictionary.md`,
`mathematical_foundations.md`, `configs/research_design_proposal.json`.

## 1. Outcome definitions

### 1.1 What an expenditure is [VERIFIED-DOC]

*HC-256 doc Sec. 2.5.12 ("Expenditures Definition")*, which governs the Full-Year
Consolidated variables that the longitudinal files carry:

* Expenditures "refer to payments for health care services": "the sum of direct
  payments for care provided during the year, including out-of-pocket payments
  and payments by private insurance, Medicaid, Medicare, and other sources".
* Over-the-counter drugs are not collected; indirect payments not tied to specific
  events (e.g. Medicaid Disproportionate Share, Medicare Direct Medical Education)
  are excluded; charges for uncollected liability, bad debt and charity care are
  not counted because there are no associated payments.
* Charges are provided separately and "do not typically represent actual dollars
  exchanged for services or the resource costs of those services".
* Expenditure data from the Medical Provider Component were used to improve the
  overall quality of the expenditure data; expenditures are therefore partly
  survey-reported and partly provider/pharmacy-derived and edited.
* "For persons who were not in scope for the entire year, these variables reflect
  only the period of eligibility."
* Each service category has 11 expenditure variables: an aggregate and 10 sources of
  payment: out of pocket (`SLF`), Medicare (`MCR`), Medicaid (`MCD`), private
  insurance (`PRV`), VA/CHAMPVA excluding TRICARE (`VA`), TRICARE (`TRI`), other
  federal (`OFD`), other state/local (`STL`), workers' compensation (`WCP`), other
  unclassified (`OSR`). Collapsed groups: `PTR` = `PRV` + `TRI`; `OTH` = `OFD` +
  `STL` + `OSR`.

**Accounting identity:** `EXP = SLF + MCR + MCD + PRV + VA + TRI + OFD + STL + WCP
+ OSR`. [VERIFIED-DOC] for the construction; [DEFERRED-2B] the identity is
*asserted as a documentation fact only*; checking that it holds exactly in the
files would read person-level values and is not done in Phase 2A.

MEPS total expenditure is therefore **not** billed charges, allowed amounts on an
insurer's claims, employer-paid claims or insurer liability. It is the sum of
payments from all sources for care in a calendar year for the civilian
non-institutionalized population.

### 1.2 Units, years, missingness

* Units: nominal US dollars of the calendar year (Year 1 or Year 2), stored as
  whole dollars (`decimals = 0` in the layouts; field widths 6-7).
* Years: panel-specific (Panel 26: 2021, 2022; Panel 27: 2022, 2023; Panel 28:
  2023, 2024).
* Documented reserved codes for `TOTEXP*`: -15, -9, -8, -7, -1 (*su* `VALUE
  TOTEXPYA`). -1 INAPPLICABLE is how a person who is not in scope in that year is
  represented; it must not be read as zero spending.

### 1.3 What zero means [UNRESOLVED / PROPOSED]

A zero total in an in-scope year means no reported payments for care provided in
that year. It does not mean no health risk, no coverage or no use of care that
had no payment (e.g. unpaid care counted only through charges is excluded by
definition). Consequences:

* A point mass at zero is expected; the two-part model (probability of any
  expenditure x conditional mean) is the proposed structure. [PROPOSED]
* Zero cannot be distinguished, from the public variables alone, between "no
  utilization" and "utilization with no recorded payment". [UNRESOLVED]
* Partial-year eligibility depresses totals mechanically; eligibility is known
  only retrospectively (Year-2 `INSCY2`, `INSCPYR2`, `YEARIND`, `DIED`). A model
  that predicts "full-year" spending for everyone in the primary population mixes
  full-year persons with partial-year persons (incl. decedents). The primary
  population (`YEARIND = 1`, `LONGWT > 0`) uses Year-2 information to define
  eligibility; predictions apply to people who will stay in scope, which cannot
  be known at prediction time. This is a stated, material limitation, not a
  solved problem. [UNRESOLVED]

### 1.4 Outcomes

| | Definition | Status |
|---|---|---|
| Primary | `TOTEXPY2`: total health care expenditures in the second year | **provisional primary** [PROPOSED] |
| Secondary | `TOTPRVY2`: amount paid by private insurance in the second year, **conditional on a defensible population and coverage definition** | **provisional secondary** [PROPOSED]; population and coverage definition unresolved |
| Descriptive | Medicare, Medicaid, out-of-pocket, other-payer components of Year-2 spending | descriptive decomposition only |

For the secondary outcome, conditioning on Year-2 coverage (`INSCOVY2`,
`INSURCY2`, `PRVEVY2`) uses information unknown at prediction time. Two
candidate definitions are proposed for review, neither frozen: (a) *Year-1
private coverage at 12/31* (`INSY1X`, `PRVEVY1`) as the population, predicting
Year-2 private payments for those people regardless of later coverage (including
zero when coverage lapses); (b) *Year-2 full-year private coverage* as the
population, acknowledging retrospective conditioning. `TOTPRVY2` is not
insurer liability or claims cost: it is the amount private insurance paid, as
captured by MEPS.

## 2. Inflation and trend

### 2.1 What AHRQ's guidance says [VERIFIED-DOC]

*AHRQ, "Using Appropriate Price Indices for Analyses of Health Care Expenditures
or Income Across Multiple Years" (retrieved 2026-12-02)*:

* Sec. 1.1 total expenditures: Guideline 1 compare in nominal dollars (document
  it); Guideline 2 (recommended) use the GDP price index (or the narrower PCE) to
  express in constant dollars.
* Sec. 2 pooling total expenditures across years: Guideline 1 use PCE-Health (BEA)
  or the CMS Personal Health Care index; Guideline 4: when comparing pooled
  periods, adjust within each pooled period to its last year with PCE-Health/PHC,
  then adjust between periods with the GDP price index.
* Sec. 3 projecting total expenditures forward: Guideline 1 PCE-Health or the CMS
  PHC index.
* Out-of-pocket only: CPI-M for pooling/projecting; income: CPI all-items.
* **Documentation inconsistency**: Sec. 3 Guideline 1 attributes PCE-Health to the
  "Bureau of Labor Statistics", while Sec. 2 and Table 1 attribute it to the
  Bureau of Economic Analysis. PCE price indexes are published by BEA; the Sec. 3
  attribution looks like a typographical error. We follow BEA and record the
  discrepancy.

### 2.2 Options

| Option | Pros | Cons |
|---|---|---|
| Nominal | no external input; AHRQ Guideline 1 | pooled/holdout comparisons mix years with different price levels; trend contaminates cross-panel evaluation |
| GDP / PCE price index (general) | AHRQ-recommended for comparing totals | not health-specific; understates health-specific price change |
| PCE-Health (BEA) or CMS PHC | AHRQ-recommended for pooling and projecting totals; health-specific | published with revisions; PHC is a spending-side index (CMS) |
| CPI-M | recommended for out-of-pocket only | consumer out-of-pocket scope, not total payments |
| CPI all-items | income adjustment | not for expenditure totals |

### 2.3 Recommendation [PROPOSED]

* **Primary monetary unit:** constant dollars of a single fixed reference year
  (proposed: **2024**, the last data year of the holdout), using **PCE-Health
  (BEA)** applied to *both* predictors and the outcome by each variable's own
  calendar year, consistent with AHRQ pooling Guideline 1. The index series is an
  external input that has **not** been retrieved in Phase 2A (the official tables
  are not machine-extractable from the saved page); retrieval from BEA with date,
  vintage and URL is a Phase 2B task. [DEFERRED-2B]
* **Sensitivities:** nominal dollars; CMS PHC instead of PCE-Health; GDP price
  index (the AHRQ general-purpose recommendation) for between-period
  comparisons.
* **Transformation rules:** deflation uses only the calendar year attached to each
  variable. The index never uses information about the person's outcome.
* **Future inflation information.** Realized index values after a model's
  nominal training year are *external deflators for retrospective
  evaluation*; they are not predictors and no model receives the year or index
  value of its test period as a feature. Retrospective constant-dollar
  evaluation answers "how well does the model rank/predict real spending", **not**
  "how well would it have forecast nominal dollars in 2024".
* **Prospective nominal forecasting** (not claimed): would multiply a
  constant-dollar prediction by a *forecast* of the target-year index. For
  aggregate-risk work (Sec. 5) trend enters only as explicit scenarios (e.g.
  health-specific trend of 0 %, +3 %, +6 %, +9 % per year), never as realized
  values.
* Reporting always states: index, reference year, vintage, and that the index is
  or is not health-specific.

## 3. Refined hypotheses

Global rules [PROPOSED]: each hypothesis has one pre-specified *confirmatory*
contrast on the final holdout (Panel 28) with its metric below; everything else
is exploratory and labelled so. The confirmatory family has four members (H1-H4)
with Holm-adjusted decisions at family-wise level 0.05; **H5 is descriptive**.
Decisions on the thresholds, tolerances and model families are made only from
development data. No quantity is derived from holdout outcomes.

Metric notes for conditional-mean prediction [PROPOSED]:

* **RMSE / MSE** is strictly consistent for the conditional mean and has no
  tuning parameter; **primary** for H1-H3. It is dominated by the largest values,
  which is the point for aggregate cost but makes it high-variance.
* **Tweedie deviance** (power p in (1, 2)) is also strictly consistent for the
  mean when the model is evaluated at the same p; **secondary**, with p chosen on
  development data only. Reported alongside MSE.
* **MAE** is minimized by the conditional **median**, not the mean. With a point
  mass at zero the median is often zero, so MAE rewards under-prediction of the
  mean. It is reported as a descriptive robustness metric for the *typical*
  person, never as the primary mean-prediction metric.
* **Aggregate bias** (sum of predictions minus sum of actuals; sign convention in
  `mathematical_foundations.md`) and **relative aggregate error** measure
  calibration-in-the-large. Relative aggregate error is undefined when the
  actual aggregate is zero; reports must label that case (see
  `aggregate_ratio_status`).

| H | Population | Outcome | Estimand | Comparator | Primary metric | Secondary metrics | Model selection | Evaluation sample | Uncertainty | Principal limitations |
|---|---|---|---|---|---|---|---|---|---|---|
| H1 | Primary population (YEARIND=1, LONGWT>0) | `TOTEXPY2` (constant 2024 $) | A (confirmatory) and B (supporting) | Same model class without first-year expenditure and utilization features | RMSE difference (with minus without prior spend) | Tweedie deviance, MAE, aggregate bias | Household-clustered CV in development pool | Panel 28 holdout, scored once | A: cluster bootstrap by `DUID`; B: linearization/rescaled bootstrap | Prior spend is also a proxy for health status; improvement does not imply causal value; retrospective construct |
| H2 | same | same | A, B | Linear regression (OLS) on primary features, selected on development | RMSE difference (Tweedie/two-part minus linear) | Tweedie deviance, bias by decile | CV in development; family and power chosen in development | Panel 28 | as H1 | "Conventional linear regression" must be fixed in advance (log-OLS would be a different comparator); retransformation bias for log models |
| H3 | same | same | A, B | The best traditional model chosen in development (H2 winner) | RMSE difference (ML minus traditional) | Tweedie deviance, calibration slope, bias | Nested/grouped CV in development; compute caps (2 workers) | Panel 28 | as H1 | ML may overfit rare high-cost persons; improvement magnitude may not be practically meaningful; tuning budget disclosed |
| H4 | same | Indicator that `TOTEXPY2` exceeds a fixed constant-dollar threshold set from development (and capacity-based top-share) | A (primary), B (supporting) | Ranking by first-year expenditure (`TOTEXPY1`) | Captured share of Year-2 spending in the top-k% flagged by each ranking, k fixed in advance (e.g. 1 % and 5 % of persons) | Precision/recall at k, Brier score and calibration for probability estimates, rank correlation | CV in development | Panel 28 | A: cluster bootstrap paired difference; B: replicate/linearized | Few high-cost persons; threshold from a pandemic-era development set may not transport; ties handled by the Phase 1 stable rule |
| H5 | Primary population and subgroups | `TOTEXPY2` aggregate | C (descriptive) | Observed weighted aggregate | Relative aggregate error | Aggregate bias; subgroup relative error; dispersion across household-clustered subsamples of fixed size and across the P26->P27 and P27->P28 transitions | n/a (no tuning on aggregate error) | Panel 28 plus the development transitions | Linearization for the single holdout; description of spread for repeated subsamples | One observed aggregate per panel cannot establish reliability; **H5 stays descriptive** |

High-cost definitions considered [PROPOSED]:

| Definition | Description | Use |
|---|---|---|
| Fixed dollar | A constant-dollar amount set from development outcomes (e.g. a development-defined percentile expressed in constant 2024 $) | probability-estimation task (H4 secondary); transports across cohorts |
| Development-defined quantile | The development-sample p-th percentile of Year-2 spending, converted to a threshold in constant dollars and applied unchanged to the holdout | classification metrics; shows distribution shift |
| Capacity-based | The top k persons (or top fraction, with the project's documented rounding rule) by *predicted* risk, k set by an operational capacity, not by holdout outcomes; evaluated by the share of realized spending captured | primary H4 metric |
| Probability estimation | Predicted probability of exceeding the fixed threshold, assessed with Brier score, calibration and discrimination | secondary H4 |

**No threshold, k, cut-point or tolerance is derived from holdout outcomes.**
Capacity-based evaluation uses realized outcomes only to *score* the
selection, never to *define* it.

## 4. Summary of the confirmatory/exploratory split [PROPOSED]

* **Confirmatory (4):** H1, H2, H3, H4 primary contrasts on Panel 28 under
  estimand A with the primary feature policy, primary outcome and constant 2024
  dollars.
* **Exploratory (labelled):** every estimand-B analysis, all sensitivities
  (nominal dollars, `ALL5RDS = 1`, demographic-sensitivity features, secondary
  outcome, PSU-grouped CV, alternative index), subgroup/fairness analyses and H5.

## 5. Financial-risk methodology (design only; nothing fitted or estimated)

Four risk objects must be kept distinct:

1. **Individual expenditure distribution** (Phase 1 `value_at_risk`,
   `expected_shortfall` on a weighted cross-section): the distribution of
   spending *across people* in a (weighted) population. It describes how
   unequal single-person spending is. It says nothing about the variability of
   a portfolio total.
2. **Individual conditional predictive distribution** `F_i(y | x_i)`: the
   uncertainty about one person's spending given their features.
3. **Aggregate predictive distribution** of `S_n = sum_i Y_i` over a specified
   portfolio of `n` persons. This is the object that VaR/ES of an aggregate
   refers to.
4. **Excess-of-loss layers:** per-person (specific) attachment `a`, with expected
   ceded loss `E[(Y_i - a)+]` per person, and aggregate (stop-loss) attachment on
   `S_n`.

Rules [PROPOSED]:

* **Never sum individual conditional quantiles to obtain an aggregate quantile.**
  A sum of per-person VaRs is a comonotonic bound, not the aggregate VaR.
  `tests/test_conventions.py` encodes the example: with equally likely outcomes
  {0, 100}, the individual lower 0.7-quantile is 100, the sum of the two
  individual quantiles is 200, but the lower 0.7-quantile of the sum of two
  independent draws (values 0, 100, 100, 200 with equal probability) is 100.
* **Do not assume independence in aggregate simulation.** Household members are
  dependent; every person in the population shares year-level shocks.
* Aggregate distributions are obtained by simulating `S_n` from the joint
  predictive model, not by closed-form summation of marginals.

### 5.1 Uncertainty components to keep separate

| Component | Source | Reflected by |
|---|---|---|
| Individual variability | `Y_i` random given `x_i` | conditional predictive distribution (severity + frequency) |
| Conditional-mean estimation uncertainty | finite training data | refits on household-clustered bootstrap replicates or Bayesian posterior |
| Aggregate predictive uncertainty | sum over `n` persons with dependence | simulation of `S_n` under the dependence model |
| Survey sampling uncertainty | the evaluation cohort is a probability sample | design-based variance (`survey_methodology.md`); applies to *evaluating* the model on MEPS, not to a hypothetical portfolio |
| Model misspecification | wrong family, link, tail | alternative model families and tail sensitivity |
| Systematic (common) risk | price/utilization shocks shared by all persons in a year | explicit scenario multipliers; **cannot be estimated from three panels** |

### 5.2 Design elements

* **Concentration.** Report top-k share, Lorenz curve and Gini with
  `concentration_is_defined` status; separately for observed and predicted
  spending. (Unweighted unless a weighted definition is approved.)
* **Individual conditional distributions.** Fitted distributional two-part
  models (probability of any spending; positive part with gamma/lognormal or
  Tweedie family) as in Phase 3; the choice is made on development data only.
* **Aggregate predictive distribution for portfolios of size n.** Simulate
  household blocks: draw a household (cluster) and its members' outcomes jointly
  by household-level resampling of standardized residuals or a household random
  effect; multiply by a year-level shock factor drawn from a stated scenario
  distribution.
* **Population-size sensitivity.** Report relative dispersion of `S_n / n` for
  `n` in a grid (e.g. 10^2 to 10^5). Under independence the coefficient of
  variation shrinks like `1/sqrt(n)`; a common shock gives a floor that does not
  shrink with `n`. Showing the floor is the purpose of the grid.
* **VaR/ES of the aggregate** are computed from simulated `S_n` with the Phase 1
  lower-quantile and integrated-quantile conventions applied to the simulated
  sample (equal weights); Monte Carlo error is reported.
* **Excess-of-loss attachment points** are set from *development* data in constant
  dollars (e.g. development percentiles of individual spending); expected ceded
  loss per person and the aggregate attachment layer are evaluated separately.
* **Parameter and model uncertainty** enter via refit replicates and by running the
  whole simulation under at least two model families.
* **Inflation/trend.** Trend enters as explicit scenarios on top of
  constant-dollar predictions (Sec. 2.3). Realized future inflation is never used
  as a model input.
* **Weights.** Survey weights define a population estimand for *evaluation*;
  hypothetical portfolios are specified by the analyst (age/sex mix etc.), not by
  survey weights, unless explicitly stated.

No simulation fitting or empirical risk estimation occurs in Phase 2A.

## 6. Items deferred to Phase 2B [DEFERRED-2B]

1. Retrieve and record the price-index series (vintage, URL, date).
2. Structural reconciliation of documented vs observed counts for the primary
   population (development panels only).
3. Choice of the Tweedie power range and two-part families **on development data**
   during Phase 3, not before the freeze.
4. A decision on the single-PSU stratum rule for design-based variance.

## 7. Phase 2B update

* **Price index retrieved.** BEA NIPA Table 2.5.4 line 37 "Health" (series
  `DHLTRG`, 2017 = 100) is the series AHRQ calls PCE-Health; its mapping was
  verified from BEA's series register. Values for 2021-2024 and the retrieval
  provenance are in `configs/price_index.json`; conversion uses each variable's own
  calendar year, `amount_2024 = nominal x I_2024 / I_t`, and only dollar variables
  are converted. Thresholds and attachments are defined in constant 2024 dollars
  with nominal equivalents `amount x I_t / I_2024`.
* **Accounting identities.** `TOTPTR = PRV + TRI` and `TOTOTH = OFD + STL + OSR`
  hold exactly in both development files. `TOTEXP = sum of the ten sources` holds
  for most persons; a minority of records differ by at most 4 dollars
  (cause unresolved; see the Phase 2C correction at the end of this document). Only counts and the maximum absolute discrepancy are
  reported.
* **Outcome applicability.** `TOTEXPY2` carries the reserved code -1 exactly for
  persons with YEARIND = 2 and is applicable for YEARIND = 1 and 3. No
  distribution of any expenditure variable has been examined.
* **Exact hypotheses, inference and the financial-risk simulation design** are in
  `configs/research_specification_proposed.json` (status PROPOSED; not frozen):
  one-sided directional contrasts, Holm at 0.05 over H1-H4, paired
  household-cluster bootstrap with a centered one-sided p-value on frozen
  predictions, H4 as the share of realized spending in the top 5% of persons with
  `k = ceil(0.05 n)` and the Phase 1 stable tie rule (1% and 10% descriptive).
  Attachments of 25,000, 50,000 and 100,000 constant 2024 dollars; aggregate
  stop-loss attachments as multiples of expected aggregate loss; common-shock
  scenarios because year-level risk is not estimable from three panels.
* The items deferred in Sec. 6 are resolved except the single-PSU rule, which is a
  documented proposal awaiting a decision, and the model-family and Tweedie-power
  choices, which remain Phase 3-4 work on development data only.

## Phase 2C corrections and freeze [FROZEN in research_specification_v1]

* **Accounting discrepancy (corrects an earlier statement).** The earlier remark that the
  TOTEXP versus sum-of-sources differences are "consistent with rounding" is
  withdrawn. The retrieved documentation was searched and does not explain the
  differences of at most four dollars; the cause is **unresolved**. The official
  `TOTEXPY2` is retained as the outcome.
* Inference, thresholds, capacities, H1-H5 and the model-selection chain are fixed
  in `docs/specification_freeze_v1.md` and the specification. The proposal's
  10,000 replicates, BCa interval and sign-flip sensitivity are superseded by
  20,000 replicates, percentile intervals (unadjusted) and the required Rao-Wu
  PSU robustness analysis; the sign-flip sensitivity is not part of the freeze.
* The development 95th percentile is **not** computed in Phase 2C.

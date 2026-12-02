# Survey Design, Weights and Estimands (Phase 2A proposal; Phase 2B update in Sec. 5)

**Status: PROPOSED; nothing is frozen.** Tags: **[VERIFIED-DOC]** in official
documentation retrieved 2026-12-02; **[PROPOSED]**; **[UNRESOLVED]**;
**[DEFERRED-2B]**; **[FROZEN]** (none). No person-level record was opened to
write this document.

## 1. Documented design variables [VERIFIED-DOC]

| Role | Variable | Source |
|---|---|---|
| Longitudinal person weight | `LONGWT` (13.6 numeric field) | *HC-257 doc Sec. C.2.1.3* "should be applied when producing national estimates for longitudinal analyses"; "to compensate for this attrition, adjustments were made in the construction of the panel weight variable" |
| Longitudinal SAQ weight | `LSAQWT` | *HC-257 doc Sec. C.2.1.3* (self-administered-questionnaire analyses only; not used here) |
| Variance stratum | `VARSTR` | same section |
| Variance PSU | `VARPSU` | same section |
| Person identifier | `DUPERSID` = `DUID` + `PID`; `DUID` = panel number + encrypted dwelling-unit ID | *HC-257 doc Sec. C.2.0* |
| Household/family identifiers | `FAMIDYR1`/`FAMIDYR2` (annual family), `CPSFAMY1`/`CPSFAMY2` (CPS-like family), `HIEUIDY1`/`HIEUIDY2` (health-insurance eligibility unit) | *HC-257 doc Sec. C.2.1.1 Table 1* |
| Panel indicator for pooling | `PANEL` | *HC-257 doc Sec. C.2.1.1, fn. 1* |

All of the above exist, with the same names, in the layouts of HC-244, HC-252 and
HC-257 (verified against each *su* file; `configs/variable_registry.json`).
Column positions and field widths differ by panel (e.g. `TOTEXPY1` has width 7 in
HC-244 and 6 in HC-252/HC-257), so the registry stores per-panel layouts.

Documented use of the weight [VERIFIED-DOC]: the HC-257 documentation states the
weight applied to the 8,389 persons with `ALL5RDS = 1` gives a weighted
population estimate of 321.4 million, and the catalog states the weight lets
users make national estimates of two-year changes "when applied to the persons
who participated in both" years. [UNRESOLVED] The documentation reviewed does not
state which analytic groups have a positive `LONGWT`; the 8,872 records are all
persons with a positive *annual* person weight. [DEFERRED-2B] Verify from the
codebook which `YEARIND`/`ALL5RDS` groups have `LONGWT > 0` before defining any
weighted population.

### Variance estimation guidance [VERIFIED-DOC]

* Taylor-series linearization with `VARSTR`, `VARPSU`, `LONGWT` is the standard
  method (*HC-256 doc Sec. 3.11.1*); balanced repeated replication is the
  documented alternative for complex estimators (*Sec. 3.11.2*).
* NCHS modified the NHIS sample design since 2016 and this "has affected the
  MEPS variance structure" (*HC-256 doc Sec. 3.1.3*).
* **Pooling rule** (*HC-257 doc Sec. C.2.1.3, "Pooled Estimations"*):
  pooling *within Panels 7-23* or *within Panels 24 and beyond* uses the supplied
  `VARSTR`, `VARPSU`; pooling that involves Panels 1-6, or any earlier panel with
  Panels 24+, requires the variance structure of the pooled linkage file
  **HC-036**. All candidate panels here (24-28) are >= 24, so HC-036 is **not**
  needed for them; it is listed in `configs/data_sources.json` as *not
  authorized*.
* The strata/PSU variables being directly poolable across panels implies PSUs and
  strata are **shared across panels**. Panels are therefore *not independent in
  the variance-estimation sense*, even though persons differ. [UNRESOLVED] The
  documentation does not quantify the induced dependence between a development
  panel and the holdout panel; a variance computed as if the holdout panel were an
  independent sample can be too small. This is a stated limitation, not an
  assumed non-issue.

## 2. Estimands - these are not interchangeable [PROPOSED]

| | Target | Weights | What the number means |
|---|---|---|---|
| **A** | Unweighted predictive performance within a cohort | none | Accuracy on the *sample* persons of a cohort; oversampled groups count proportionally to their sample size |
| **B** | Survey-weighted predictive performance | `LONGWT` | Population-level loss (e.g. population RMSE) for persons represented by the weighted two-year cohort |
| **C** | Population mean or aggregate expenditure | `LONGWT` | A national-style total/mean for the weighted cohort and error of a forecast of it; **not** comparable to published single-year FYC totals (different weight, population and file) |
| **D** | Hypothetical portfolio risk | model-based | Distribution of the aggregate cost of a *specified hypothetical* portfolio under stated assumptions (see Sec. 4 of `evaluation_design.md`); a simulation estimand not identified by the survey alone |

Rules: every reported metric states A, B, C or D; an unweighted metric is never
described as a national estimate; weights are never predictors; D is never
reported as an estimated quantity with a "standard error".

## 3. Resampling and uncertainty, by estimand [PROPOSED]

### Dependence unit for splitting

* **Household-clustered folds.** All members of a dwelling unit (`DUID`, which is
  panel-specific) are kept in the same fold. `DUID` is the coarsest documented
  household-like unit; it contains the annual families (`FAMIDYR1`) and
  eligibility units. Splitting any family or dwelling unit across train and test
  is prohibited.
* **Geographic/PSU dependence.** Neighbouring households share a PSU. A
  PSU-grouped CV (`VARSTR` x `VARPSU`) is proposed as a *sensitivity* to check
  whether household-level grouping leaves optimistic bias. Because PSUs recur
  across panels (Sec. 1), no panel-level split removes PSU dependence.
* **Stratification** of folds by panel (in the pooled development set) and by
  deciles of first-year expenditure, so that rare high-cost persons appear in
  every fold. The stratification variable is a *development-only* quantity.

### Uncertainty

| Estimand | Proposed method | Notes |
|---|---|---|
| A | Cluster bootstrap resampling dwelling units (`DUID`) with replacement, `B` replicates (cap thread/worker use at 2) | Conditional on the observed cohort; *not* design-valid for the population. Reported as "household-clustered, sample-conditional" |
| B | (i) Delta-method linearization for smooth metrics (weighted MSE, weighted bias, weighted ratio of totals) using `VARSTR`/`VARPSU`; (ii) stratified-PSU rescaled bootstrap (Rao-Wu) for non-smooth metrics (ranking/quantile/threshold-based) | Requires >= 2 PSUs per stratum in the evaluated subset; single-PSU strata are merged by a rule fixed in advance (decision deferred). The estimate is conditional on the trained model: it does not include retraining variance |
| C | Linearization of the weighted total of (prediction - actual) or its ratio to the weighted actual total | A single observed aggregate gives one realization; it does not establish reliability across repeated populations |
| D | Predictive intervals from the stated simulation model with scenario analysis (Sec. 4 of `evaluation_design.md`) | Model-based; sensitivity to assumptions replaces a "standard error" |

An **independent-person bootstrap is not used** for B or C: it ignores
clustering, stratification and weighting and is not a valid national variance
estimator. It is not used for A either, where household clustering is required.

Panel-level repeated-measures uncertainty (variation across *panels* rather than
persons) is limited to the two development panels and one holdout panel;
panel-to-panel variability is described, not tested with an inferential claim.

## 4. Open questions for Phase 2B (structural only) [DEFERRED-2B]

1. Which `YEARIND`/`ALL5RDS` groups have `LONGWT > 0`; is `LONGWT` defined for
   persons in only one year?
2. Do strata/PSUs after merging single-PSU strata remain >= 2 per stratum within
   the primary population?
3. Cross-panel PSU/stratum codes: are `VARSTR`/`VARPSU` values reused across the
   three files in a way consistent with the pooling guidance?
4. Whether weights for the pooled development set must be rescaled when pooling
   two panels (the documentation gives pooling guidance for variance only; the
   treatment of weights for averaging across panels is not stated in the pages
   reviewed). [UNRESOLVED]

## 5. Phase 2B update (structural verification, development panels)

Answers to the Sec. 4 questions from `reports/structural_verification.json`:

1. **LONGWT > 0.** Every record on HC-244 and HC-252 has a positive `LONGWT`, in
   every YEARIND group. The documented population statement concerns the
   ALL5RDS = 1 persons; the observed sums reproduce it (311.5 M, 316.7 M).
2. **Single-PSU strata.** HC-244 has 105 strata and 363 PSUs with **one** stratum
   containing a single PSU; HC-252 has 105 strata and 257 PSUs with none.
3. **Cross-panel codes.** All 105 strata occur in both panels and 256
   (stratum, PSU) pairs are shared. Pooling on `VARSTR`/`VARPSU` (as documented)
   gives 105 strata and **364** PSUs (30 strata with two PSUs, 75 with three or
   more, none with one), fewer than the 620 obtained by summing the panels, so a
   pooled variance estimator must treat a shared PSU as one cluster, and panel
   estimates are not independent.
4. **Pooled weights.** The documentation gives no rule for combining `LONGWT`
   across panels. Proposal: composite weights 0.5 x `LONGWT` for both panels
   (factors that sum to one; an analogy only), interpreted as an average over the
   two two-year periods; sensitivity: factors proportional to panel size. Decision
   required.
5. **Lonely PSUs.** The documentation gives no rule. Proposal: center a single-PSU
   stratum at the overall weighted mean (conservative) and report each such
   stratum. The sealed holdout's design structure has not been examined; the rule
   is therefore fixed before it is seen. Decision required.

A paired **household bootstrap is not a complete complex-survey variance
estimator**: it respects within-household dependence but ignores stratification,
PSU clustering and weighting. For estimand A it is reported as sample-conditional
inference, with a PSU-within-stratum (Rao-Wu rescaled) bootstrap as a required
robustness check; estimands B and C use design-based linearization or the
Rao-Wu bootstrap.

## 6. Phase 2C: pooling, lonely PSUs and bootstrap inference [FROZEN]

* **Pooling (D2).** Estimator A (composite totals, w = 0.5 LONGWT) is used for
  aggregates; estimator B (equal-weighted mean of within-panel-normalized means)
  for means and mean losses; pooled RMSE = sqrt(mean of panel MSEs). There is no
  AHRQ rule for pooling LONGWT and none is claimed; a pooled total is not a
  single calendar-year national estimate. `(VARSTR, VARPSU)` cells shared by the
  two panels are one cluster.
* **Lonely PSU (D6).** Secondary linearization variance uses the "average" rule
  (each lonely stratum gets the mean contribution of the non-lonely strata) with a
  "centered" sensitivity. A lone PSU is never treated as a certainty unit and
  never silently given zero variance; the estimator raises an error if every
  stratum is lonely. AHRQ guidance on single-PSU strata was not found in the
  retrieved documentation.
* **Bootstrap (D4).** The household bootstrap is not a complete survey variance
  estimator. Synthetic validation (reports/inference_synthetic_validation.json)
  shows it is anti-conservative under positive PSU-level dependence; the
  stratum-aware Rao-Wu PSU analysis is required and a rejection is labeled
  "robust" only if both reject.

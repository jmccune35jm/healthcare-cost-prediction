# Phase 4A: reconciliation of two Phase 3 descriptive findings

Status: clarification only. `reports/exploratory_analysis.json`, its Markdown and the
Phase 3 figures are **not modified**. The numbers below come from
`reports/phase4a_reconciliation.json`, produced by
`python -m healthcare_cost.modeling.run reconcile --write`. That command reads the two
development panels (HC-244, HC-252) for cohort A only and stores aggregate counts and
shares; cells with 1 to 10 persons are suppressed. HC-257 is not involved.

## 1. Ten-source versus eight-source accounting identity

Phase 3 reported a ten-source identity (payment sources `TOTSLF`, `TOTMCR`, `TOTMCD`,
`TOTPRV`, `TOTVA`, `TOTTRI`, `TOTOFD`, `TOTSTL`, `TOTWCP`, `TOTOSR`) and an
eight-source identity (the same list with `TOTOFD`, `TOTSTL` and `TOTOSR` replaced by
the grouped `TOTOTH`). They looked like two different findings. They are one finding.

* **Exact algebra.** In every cohort-A person-year of both panels,
  `TOTOTH = TOTOFD + TOTSTL + TOTOSR` exactly (share exact = 1.0000, panel and year
  alike). The ten-source and eight-source residuals `TOTEXP - sum(sources)` are
  therefore *identical for every person* (0 persons differ, in all four panel-years).
  Reporting both only counted the same residual twice.
* **The residual is rounding, not an accounting violation.** MEPS publishes every
  amount rounded to whole dollars, separately for the total and for each source. The
  residual of the payment-source identity is the accumulated rounding of up to ten
  rounded terms.

  | Panel / year | persons | residual exactly 0 | within 1 dollar | beyond 1 dollar | at least 4 dollars |
  |---|---|---|---|---|---|---|
  | HC-244 year 1 | 6,579 | 79.9% | 98.4% | 1.6% | 0.02% |
  | HC-244 year 2 | 6,579 | 78.7% | 97.9% | 2.1% | 0.02% |
  | HC-252 year 1 | 8,109 | 80.1% | 98.0% | 2.0% | 0.01% |
  | HC-252 year 2 | 8,109 | 80.8% | 97.9% | 2.1% | 0.00% |

  Signed bands (counts of persons) concentrate at -1, 0, +1 with a thin tail to +-3;
  no residual of 5 or more dollars (in absolute value) occurs.
* **Correction to Phase 3 wording.** `docs/phase3_proposed_decisions.md` (P3-06) says
  that total expenditure equals the sum of eight payment sources "within $1". That is
  not supported: about 2% of person-years are outside +-1 dollar (nearly all within
  +-3). Phase 3's own band tables use a $4 tolerance, which is consistent with these
  results. The correct statement is: *exact for the ten service types
  (`TOTEXPY1` identity), and within rounding (never 5 dollars or more here) for the
  payment sources; the ten- and eight-source forms are the same identity.*
* **Consequence for modeling.** Two different dependencies exist among the primary
  year-1 predictors. (i) `TOTEXPY1` equals the sum of the ten year-1 service-type
  expenditures *exactly*; this is a true linear dependence, which the linear and
  log-link pipelines remove deterministically (Gram-Schmidt in a fixed priority order
  that drops the total last). (ii) The year-1 payment-source totals also sum to
  `TOTEXPY1` only up to rounding (the residual above); this is near-collinearity, not
  exact dependence, so it is not pruned: OLS uses the minimum-norm least-squares
  solution (rank recorded), ridge shrinks it, and tree models are unaffected. Tree
  models keep the total, because exact dependence does not harm them.

## 2. Weighted versus unweighted decomposition on matched cohorts

Phase 3 compared a survey-weighted equal-panel mean with an unweighted person-pooled
mean. Those two numbers differ in three ways at once. On the *same* year-2 primary
B/C cohort the ladder is:

| Step | Quantity | Year-2 mean (2024 dollars) |
|---|---|---|
| L0 | person-pooled unweighted (persons of both panels pooled) | 8,584.36 |
| L1 | equal-panel unweighted (mean of the two panel means) | 8,592.19 |
| L2 | equal-panel survey-weighted (estimator B) | 7,299.62 |

* **Panel aggregation** (L1 - L0): **+7.83**. Weighting the two panels equally rather
  than by size is immaterial because the two panel means are nearly equal.
* **Survey weighting** (L2 - L1): **-1,292.58**, i.e. 100.6% of the total change
  L2 - L0 = -1,284.74.
* **Cohort composition** (cohort A to primary B/C, unweighted, per panel): -105.86
  (HC-244) and -153.97 (HC-252); -129.91 on the equal-panel mean. It enters the
  *level* of the cohort, not the L0-L2 ladder, which is on B/C throughout.
* Within panels the weighting effect on B/C is -1,377.97 (HC-244) and -1,207.18
  (HC-252).

Conclusion: the Phase 3 finding that weighting, not composition, drives the
difference stands, but the earlier wording mixed the (negligible) aggregation effect
into "weighting". For Phase 4 this means: training stays unweighted (as frozen);
weighted evaluation is a separate, descriptive reporting step on the same B/C rows,
and weighted and unweighted values must be compared only on matched populations. No
variance is estimated here and no population claim beyond the weighted descriptive
mean is made. Total expenditure is not insurer-paid claims or employer liability.

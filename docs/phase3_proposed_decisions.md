# Phase 3 proposed EDA-informed decisions (for human review)

**Status: PROPOSED. Nothing in this document is approved, adopted or frozen.**
The exploratory analysis is retrospective and descriptive. It does not change a
frozen hypothesis, threshold, feature policy or the original specification
(`research-spec-v1`, digest `114f2a42…0846`) or approved amendment 001 (digest
`d47fe154…d8f`). Each item below records the evidence in
`reports/exploratory_analysis.json` (section numbers refer to
`reports/exploratory_analysis.md`), a proposal for Phase 4A, and whether adopting it
would touch a frozen item (in which case a separate, human-approved amendment is
required first).

| ID | Evidence (development panels only) | Proposal | Touches a frozen item? |
|---|---|---|---|
| P3-01 | Year-1 ranking captures about 27% of year-2 expenditure in its top 5% (random 5%, perfect hindsight about 47%); high-cost persistence is 44% / 37% / 25% at $25k / $50k / $100k (sections 9-11) | Use "rank by prior-year expenditure" and the persistence rates as mandatory comparators in Phase 4A; report every model against them | No (adds a reporting comparator) |
| P3-02 | 61% to 74% of year-2 high-cost persons were not high-cost in year 1 (section 10) | Report performance separately for persistent and emerging high-cost persons in Phase 4A diagnostics | No |
| P3-03 | Zero expenditure is 11% to 15% of persons and depends strongly on prior spending; the upper tail of the positive part carries most dollars (sections 7-8) | Include zero-inflation-aware and tail-aware formulations as candidates beside direct approaches; choose by training-fold evidence only | Depends on the frozen model-family list; not changed here |
| P3-04 | Moment statistics and Pearson correlation are unstable across panels; Spearman is stable (sections 7, 10) | Report rank-based and scale-free metrics next to squared-error metrics; do not use Pearson correlation as a headline | No (additional metrics only) |
| P3-05 | Dollar predictors are extremely right-skewed; structural missingness is large; complete cases are a few percent; two predictors have values seen in one panel only (section 13) | Put all preprocessing (transformation, scaling, missing indicators, rare-level and unseen-level handling) inside each training fold's pipeline; keep structural and item-missing states distinct; no imputation outside folds | No |
| P3-06 | Total expenditure equals the sum of ten service types exactly and the sum of eight payment sources within $1; the numeric primary predictors are rank deficient (section 13) | For models needing full-rank inputs, adopt a documented model-specific treatment (regularization or a documented parameterization). Any change to the variable list of a frozen feature policy needs a separate amendment | Only if the variable list changes (not proposed here) |
| P3-07 | Persons share households (about two persons per household in cohort A) | Group all resampling by household (as planned); keep weighted results descriptive | No |
| P3-08 | About 60 to 80 high-cost persons per panel-year at $100,000 (section 9) | Keep the three fixed thresholds; flag the $100,000 evaluation as low-count and report counts with every metric | No |
| P3-09 | Weighting changes level by about 15% and is almost entirely a weighting rather than a composition effect (section 14) | Report weighted and unweighted descriptive results side by side; no new inferential claims | No |
| P3-10 | Audit variables show large descriptive differences in zero prevalence and mean expenditure (section 18) | Keep fairness variables audit-only with the minimum cell size; do not interpret expenditure differences as differences in need | No |

## Explicitly not proposed

* No hyperparameter grid is proposed or frozen.
* No model is recommended, ranked or compared.
* No change to the frozen hypotheses, the $25k / $50k / $100k thresholds, the
  95th-percentile final-threshold rule, the primary feature policy or the
  exclusion rules.
* No claim that H1-H4 are confirmed or that any model outperforms another.

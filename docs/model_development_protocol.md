# Model-development protocol v1 (Phase 4B, FROZEN)

**Status: FROZEN** by the annotated local tag `model-development-protocol-v1` (see the
freeze record inside the JSON; the tag is unsigned and local, no cryptographic signing
is claimed). The Phase 4A proposal (digest `97ce6be5…e6a1`, status PROPOSED) was revised
for the human-review decision recorded in
[`research_spec_amendment_002_approved.md`](research_spec_amendment_002_approved.md)
(U1 to U4 approved with revisions R1 to R6). The authoritative machine-readable form is `configs/model_development_protocol_v1.json`; this document
explains it. Every grid, rule and constant below is generated from the code
(`src/healthcare_cost/modeling/spec.py` and `protocol.py`), and the verifier rebuilds
the JSON from the code and compares it section by section, so the two cannot drift.

Integrity: the protocol digest is the SHA-256 of the canonical JSON (sorted keys,
compact separators, ASCII) of every top-level field except `integrity` (the same
convention as the frozen specification). The digest is a tamper-evidence check, **not
a cryptographic signature**; no signing key is configured. Verify with

```bash
python -m healthcare_cost.modeling.protocol verify [--check-git]
```

Decisions U1 to U4 of
[`research_spec_amendment_002_proposal.md`](research_spec_amendment_002_proposal.md)
are resolved by amendment 002. Real-data fitting is blocked by
`healthcare_cost.modeling.guard` unless the protocol is FROZEN and verifies and
`configs/phase4b_authorization.json` names its digest. The frozen *procedure* is the
set of modules listed under `execution_layer.frozen_procedure_modules`; the executor
layer (loader, guard, runner CLI, evaluation and report code) is outside the code
digest. Grids are never changed after performance is observed, and HC-257 stays
sealed.

## 1. Target and estimands

* Outcome: `TOTEXPY2` in constant 2024 dollars; population: frozen cohort A (HC-244
  n = 6,579; HC-252 n = 8,109) for fitting and primary evaluation; weighted evaluation
  on the amended primary B/C rows (n = 6,295 and 7,812).
* Primary feature policy: the 54-variable `primary` policy. Other policies are kept as
  frozen: `no_prior_year_expenditure` (35; removes all 19 expenditure-derived
  variables, keeps utilization counts), `demographic_ablation` (51),
  `demographic_sensitivity` (65), `condition_flag_sensitivity` (68). Audit-only
  variables never enter any feature set.
* Training is **unweighted** (estimand A). Survey-weighted evaluation is secondary and
  descriptive (sensitivity F). Total expenditure is not insurer-paid claims or employer
  liability.

## 2. Model families (labels M0 to M7)

| Label | Family | Implementation | Grid |
|---|---|---|---|
| M0 | historical mean | training-fold mean | none |
| M1 | persistence | prediction `TOTEXPY1` (constant 2024 dollars) | none |
| M2 | OLS | `numpy.linalg.lstsq` on `[1, X]`; minimum-norm solution, rank recorded; final prediction `max(raw, 0)` | 1 |
| M3 | ridge (descriptive) | `sklearn.linear_model.Ridge(cholesky)` | alpha in {1000, 100, 10, 1, 0.1} (5) |
| M4 | two-part | logistic (L2, lbfgs) x Gamma (log link, positives only) | C in {0.1, 1, 10} x alpha in {0, 0.01, 0.1, 1} (12) |
| M5 | Tweedie | `TweedieRegressor(link='log', lbfgs)` | power in {1.1, 1.5, 1.9} x alpha in {0, 0.01, 0.1, 1} (12) |
| M6 | random forest | `RandomForestRegressor(n_estimators=200, bootstrap, n_jobs=2)` | max_depth in {8, 16, None} x min_samples_leaf in {10, 30} x max_features in {0.5, 1.0} (12) |
| M7 | gradient boosting | `HistGradientBoostingRegressor`, no early stopping, `min_samples_leaf=50`, `l2=1.0`, `max_bins=255` | loss in {squared_error, poisson} x max_leaf_nodes in {8, 16, 32} x (learning_rate, max_iter) in {(0.1, 100), (0.03, 300)} (12) |

Labels M1, M2, M4, M5 and M7 correspond to frozen-specification labels M0, M1, M3, M2
and M4 respectively. At most 12 configurations per family. Gamma loss is not used for
boosting (it needs positive outcomes); Poisson loss is a log-link, zero-compatible
alternative. No other family exists; XGBoost, LightGBM, PyTorch and TensorFlow are
prohibited.

## 3. Preprocessing (fold-local, model-specific)

Fitted on training rows only: inside each inner training fold and, separately, on the
full outer-training set. Nothing from validation, evaluation or holdout rows reaches a
fitted quantity.

* Reserved codes: `-1`/`-2` structural; `-7`/`-8`/`-9`/`-15` ordinary missing; `-99`
  parse failure (ordinary missing, counted). A *legitimate* negative value (family
  income) has code 0 and is a value, not missing.
* Missingness: structural and ordinary states are kept distinct (separate levels for
  categorical variables; indicators, only when at least 10 training rows are in the
  state, for numeric ones); numeric imputation uses the training median.
* Categories: nominal variables are one-hot coded (reference = most frequent training
  level); binary and ordinal variables are one-hot coded for linear and log-link models
  (codes are never used as continuous predictors there) and kept as ordered numeric
  codes for trees. Levels with fewer than 10 training rows are pooled; unseen levels go
  to the pooled column (or the reference level) and are counted.
* Dollars: `linear` kind uses the raw value plus a `log1p` copy; `glm` kind (two-part
  and Tweedie) uses `log1p` only (raw heavy-tailed columns make `exp(linear predictor)`
  unstable); trees use raw values. No outcome transformation of any kind.
* Redundancy: `TOTEXPY1` equals the sum of its ten service types exactly. Linear and
  log-link pipelines prune exactly redundant columns by sequential Gram-Schmidt in a
  fixed priority order with `TOTEXPY1` last (tolerance 1e-10) and record every dropped
  column; trees keep it. Payment-source totals are near-collinear with `TOTEXPY1`
  (small unexplained residual; rounding is only a possible, unestablished explanation)
  and are not pruned. Constant training columns are dropped and listed.
* No global complete-case analysis, imputation, scaling or encoding before CV.

## 4. Safeguards and failure policy

No winsorizing, trimming or capping of any outcome, predictor or prediction. Final
prediction = `max(raw, 0)`; raw predictions and the negative-prediction prevalence are
kept. A fit **fails** (recorded, never repaired) on a convergence or numerical warning,
non-finite coefficient or prediction, a raw prediction above 10 times the largest
training outcome (an instability flag, not a cap), a degenerate logistic class (fewer
than 10 zeros or positives) or fewer than 30 positives for the Gamma part. lbfgs
`max_iter = 2000`, `tol = 1e-6`. Policy, identical for every fold:

* a configuration that fails in any inner fold is excluded within that outer-training
  partition only;
* if the selected configuration fails to refit, the next one in the same deterministic
  ranking (selected on that partition only) is used and the fallback is recorded; if
  none succeeds the family-fold has FAILED;
* a multi-family procedure selects among the families valid **in that fold**; a failure
  in one fold never changes the roster in another fold; the per-fold roster and the
  failed families are recorded;
* a standalone family lacking valid predictions for every eligible observation is
  labelled INCOMPLETE and receives no comparable primary score on a subset; a procedure
  with no valid family in some fold is incomplete; if an entire required
  hypothesis-comparison procedure fails the comparison is reported as incomplete;
* a failed prediction is never replaced by the historical mean.

## 5. Nested cross-validation and selection

* Outer: 5 household-grouped folds, SHA-256 of `seed|n_folds|Pnn:DUID` mod 5, seed
  2026120201, no stratification, identical for every procedure. Inner: 3 folds by the
  same rule on the outer-training households with seed `20261202010 + outer fold`.
* Per outer fold: restrict to outer-training households; build inner folds; fit
  preprocessing per inner training fold; score every configuration; select; refit
  preprocessing and the model on all outer-training rows; predict the outer evaluation
  fold once. Each eligible observation therefore receives exactly one honest outer
  prediction per procedure; outer performance never selects anything.
* Score (amendment 002, R1): **person-pooled inner-validation MSE** (sum of all squared
  inner-validation errors over the total number of inner-validation observations, both
  panels; never a mean of fold or panel RMSEs). The equal-panel MSE and the panel MSEs
  are secondary diagnostics. With best score `s*`, a candidate is tied when
  `score <= s* (1 + 1e-6)` (a best score of exactly 0 admits only exact ties); the tie
  goes to the simplest configuration (grid order, simplest first) or family
  (`ols < tweedie < two_part < hgb < rf`).
* Hyperparameter selection (within a family) and family selection (across families,
  from each family's own selected-configuration inner score in the same outer fold) are
  separate calls. Rosters: traditional = {OLS, Tweedie, two-part}; actuarial =
  {Tweedie, two-part}; nonlinear = {HGB, RF}; overall = all five. Ridge belongs to no
  roster.

## 6. Hypotheses (development, descriptive)

Positive contrasts favour the candidate; no p-values, no naive t tests, no confirmatory
language; an incomplete prediction set is never contrasted.

* **H1** (U4): the same predefined traditional procedure (OLS, Tweedie, two-part;
  hyperparameters and family selected inside each training partition) under the 54- and
  35-variable policies, on identical evaluation rows and household folds
  (`MSE(reduced) - MSE(primary)`). It estimates the incremental predictive value of
  access to expenditure information, not a causal effect. The same-model-class
  comparison (family forced to the primary choice of the fold, hyperparameters
  re-selected) is a descriptive sensitivity.
* **H2**: nested actuarial procedure (Tweedie, two-part) against OLS (the predefined
  comparator; ridge never substitutes for it). Two-part and Tweedie standalone and
  ridge are reported descriptively.
* **H3** (U1): nested nonlinear procedure (HGB, RF) against nested actuarial procedure;
  the original frozen comparison (HGB against the traditional winner) is a descriptive
  sensitivity. No confirmatory claim.
* **H4**: ranking by the nested overall conditional mean against ranking by `TOTEXPY1`;
  share captured at `k = ceil(f n)` for f = 5% (primary), 1%, 10%, with captured dollars,
  absolute and relative improvement, random expectation, perfect hindsight and the
  fraction of hindsight achieved; pooled and by panel; descriptive; no savings
  interpretation.
* **H5**: descriptive aggregate relative error.

## 7. Metrics and high-cost summaries

Primary (R1): **person-pooled RMSE** `sqrt(sum e^2 / N)` in constant 2024 dollars,
always shown next to panel-specific values. Secondary: person-pooled MSE, MAE, mean
signed error, equal-panel MSE and RMSE (the mean of panel RMSEs is never reported as a
pooled RMSE), aggregate relative error, observed/expected ratio, Tweedie deviance
(power 1.5, predictions floored at $1 in the deviance only), Spearman correlation,
capture shares. Two-part diagnostics: positive prevalence, Brier score, probability
calibration summaries, positive-severity RMSE/MAE, unconditional RMSE/bias and the
`E = p x severity` identity. High cost: fixed $25,000 / $50,000 / $100,000 (`>=`) plus
the lower empirical 95th percentile of the outer-**training** partition; event counts,
ROC-AUC, average precision and precision/recall at 1/5/10% capacity accompany every
summary; fixed-threshold pooled metrics are distinguished from fold-specific event
definitions; no dedicated classifier. Calibration, fairness (audit-only variables;
aggregate and small-cell safeguarded) and interpretability diagnostics are described in
the `evaluation_plan` section of the JSON.

## 8. Inference

Amendment 001 and the frozen inference modules are unchanged (PSU-clustered stratified
linearized t on paired squared-error differences, Holm m = 4 with the H4 placeholder).
Development CV is exploratory and selection-biased; folds do not respect shared PSUs
(sensitivity A shows the effect). Final H1 to H3 inference is reserved for HC-257 after
a final freeze. An ordinary household bootstrap is not a complete complex-survey
variance estimator.

## 9. Sensitivities, run order and budget

Run in this order (priority; later items are deferrable). Sensitivities C, A, D, E and G
exclude random forest for cost only (restricted roster, labelled as such, compared with
the primary result restricted alike, which is assembled from the stored primary units);
sensitivity B (Panel 26 to Panel 27) keeps the complete primary roster including random
forest, with every preprocessing, tuning and selection decision made on Panel 26 only.

| # | Scenario | Folds | Families | Required | Est. estimator fits |
|---|---|---|---|---|---|
| 1 | primary | 5 household | OLS, ridge, two-part, Tweedie, RF, HGB | yes | 770 |
| 2 | H1: no-prior-year policy | 5 household | OLS, Tweedie, two-part | yes | 320 |
| 3 | F: weighted B/C evaluation | stored predictions | none | yes | 0 |
| 4 | C: demographic ablation (restricted) | 5 household | OLS, two-part, Tweedie, HGB | yes | 505 |
| 5 | A: PSU-grouped CV (restricted) | 5 PSU-grouped | same | yes | 505 |
| 6 | B: Panel 26 to Panel 27 (full roster) | 1 temporal | OLS, ridge, two-part, Tweedie, RF, HGB | yes | 154 |
| 7 | D: socioeconomic (restricted) | 5 household | OLS, two-part, Tweedie, HGB | yes | 505 |
| 8 | E: condition flags (restricted) | 5 household | same | yes | 505 |
| 9 | G: nominal dollars (restricted) | 5 household | same | optional | 505 |
| 10 | full-development selection | all rows | full roster | yes | 154 |
| 11 | full-development H1-reduced selection | all rows | traditional roster | yes | 64 |

Total 3,987 estimator fits and 432 preprocessor fits, two workers, native threads at
2. Synthetic timing at the size of cohort A (one outer fold per family):
`reports/model_pipeline_benchmark.json`; with a 1.5 safety factor the planned total is
about the planning budget of two hours (see the `budget` section). Real convergence and
tree depth may be slower than synthetic, so this is a planning estimate, not a
measurement on MEPS. If the deadline is reached, the runner stops **between units**,
keeps every completed unit and resumes with the same command; the optional run G is the
first to be deferred, and every deferral is recorded. Grids, folds, rosters and the
objective are never changed on resume.

## 10. Artifacts

Under git-ignored `artifacts/` only (verified by `git check-ignore` before writing):
`unit.json` (aggregate summary), `arrays.npz` (row indices and predictions) and
`receipt.json`, written last and atomically with SHA-256 checksums and a context digest
over the protocol, specification, amendment, dataset, feature policy, fold assignment,
modeling code, lock, seeds, grids and roster. A receipt that fails verification or
whose context differs raises `StaleArtifactError`; nothing stale is silently reused.
Person-level data, identifiers, fold assignments, serialized models and raw arrays are
never committed; tracked reports hold disclosure-reviewed aggregates only.

## 11. Synthetic validation

`reports/model_pipeline_synthetic_validation.json` records end-to-end checks on seeded
synthetic data (folds, honest predictions, checkpoint resume, timeout, stale and tamper
refusal, reproducibility, reduced-policy H1, hypothesis descriptives, the per-fold
failure policy with injected failures, the Panel 26 to Panel 27 full roster and its
independence from Panel 27 outcomes, restricted-roster labelling, the full-development
scheme and the real-data guard), and `tests/test_phase4*.py` adds adversarial leakage
tests and independent-implementation checks. **Synthetic success shows that the
pipeline behaves as specified; it does not show validity for the real MEPS
population.**

## 12. Limitations

Folds do not respect shared PSUs (sensitivity A quantifies this on development data
only); inner scores of selected configurations are selection-biased and favour
families with larger grids; the 12-configuration grids are coarse; synthetic timings
may understate real convergence cost; no cross-platform numerical equality is
asserted; the frozen digests are not cryptographic signatures.

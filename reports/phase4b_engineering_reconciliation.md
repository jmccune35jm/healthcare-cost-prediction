# Phase 4B engineering reconciliation (supplementary)

> Execution accounting only. No accepted Phase 4B empirical result is altered, recomputed or replaced. Unavailable values are stated as unavailable, not estimated.

## 1. Sources and what was overwritten

- Unit records: artifacts/model_runs/<run>/<scenario>/outer*/<family>/unit.json (checksummed receipts).
- Invocation logs: primary.log, sens.log, nominal.log.
- Overwritten: artifacts/model_runs/<run>/run_manifest.json held only the last invocation (fixed file name, atomic replace).

## 2. Reconstructed accounting by scenario

| scenario | units | estimator fits | preprocessor fits | compute seconds (unit records) | invocation wall seconds (logs) |
| --- | --- | --- | --- | --- | --- |
| condition_flag_sensitivity | 20 | 512 | 60 | 407.4 | sens.log: 407.4 |
| demographic_ablation | 20 | 505 | 60 | 261.8 | sens.log: 261.9 |
| demographic_sensitivity | 20 | 505 | 60 | 380.8 | sens.log: 380.9 |
| full_development_h1_reduced | 3 | 64 | 8 | 13.0 | sens.log: 13.0 |
| full_development_selection | 6 | 154 | 12 | 201.0 | sens.log: 201.0 |
| h1_no_prior_year | 15 | 320 | 40 | 54.1 | sens.log: 54.2 |
| nominal_dollars | 20 | 505 | 60 | 266.7 | nominal.log: 266.8 |
| panel26_to_panel27 | 6 | 154 | 12 | 92.7 | sens.log: 92.7 |
| primary | 30 | 770 | 60 | 832.8 | primary.log: 818.8 |
| psu_grouped | 20 | 505 | 60 | 288.2 | sens.log: 288.2 |

Total estimator fits (all scenarios, from unit records): 3994; total compute seconds: 2798.5; wall seconds of the logged invocations: 2785.7.

Full-development scenarios (previously blank in the Phase 4B table):

| scenario | units | estimator fits | preprocessor fits | compute seconds |
| --- | --- | --- | --- | --- |
| full_development_selection | 6 | 154 | 12 | 201.0 |
| full_development_h1_reduced | 3 | 64 | 8 | 13.0 |

## 3. Logged invocations

- primary.log: budget 2.0 h, wall 818.9 s (after loading), timed out: False; scenarios: primary (completed 26, resumed 4)
- sens.log: budget 1.6 h, wall 1699.9 s (after loading), timed out: False; scenarios: condition_flag_sensitivity (completed 20, resumed 0), demographic_ablation (completed 20, resumed 0), demographic_sensitivity (completed 20, resumed 0), full_development_h1_reduced (completed 3, resumed 0), full_development_selection (completed 6, resumed 0), h1_no_prior_year (completed 15, resumed 0), panel26_to_panel27 (completed 6, resumed 0), psu_grouped (completed 20, resumed 0)
- nominal.log: budget 0.5 h, wall 266.9 s (after loading), timed out: False; scenarios: nominal_dollars (completed 20, resumed 0)

## 4. Unavailable values (not invented)

- **wall time of the first, interrupted primary invocation**: unavailable. the process ended with its shell call before writing any summary; only the units it completed (the 4 resumed by the next invocation) survive, with their compute seconds.
- **wall time of data loading, preflight and checksum verification**: unavailable. wall_seconds was measured after loading.
- **invocation start/end timestamps and process identifiers**: unavailable. never recorded; file modification times are filesystem metadata, not an execution record, and are not used.
- **the exact command line and environment of each invocation**: unavailable. not recorded in any surviving artifact.

## 5. Panel 26 -> Panel 27 reference denominator

- Later panel: HC-252 (8109 persons); temporal evaluation rows equal the primary rows of that panel: True.
- Denominator (primary household-grouped CV, same persons, overall procedure) RMSE $19,678; numerator (temporal) $20,237; relative degradation 2.84%.
- Reported 2.8% confirmed: True. Using the all-cohort primary RMSE ($18,917) would give 7.0% and is not the reported figure.
- The 2.8% compares the Panel 26 -> Panel 27 refit with the primary household-grouped CV predictions of the same Panel 27 persons. The two predictions of a Panel 27 person come from models with different training sets (primary: 80% of both panels; temporal: Panel 26 only), so the difference mixes a smaller, one-panel training set with a possible panel shift; it is not a strictly non-overlapping calendar-period test.

## 6. Which development comparisons are selection-affected

| comparison | status | reason |
| --- | --- | --- |
| each prespecified procedure's pooled out-of-fold RMSE (traditional, actuarial, nonlinear, overall) and each standalone family | honest nested out-of-fold evaluation | family and hyperparameters were chosen inside every outer-training partition from inner folds only; the outer fold never selected anything |
| H1, H2 and H3 contrasts between prespecified procedures | honest nested out-of-fold evaluation of each side; the contrast itself is descriptive | both procedures are nested and defined before any result; no p-values; fold agreement is not an independent replication |
| statements such as 'ridge had the lowest pooled RMSE among single families' or 'OLS was the best procedure' | affected by model selection | ranking models by outer-fold performance and then reporting the best one's score is a selection from the same outer results; the best score is optimistically biased and is not an honest estimate of the chosen model's future error |
| the decision to approve ridge as an additional candidate and to retain the actuarial and nonlinear procedures for Phase 5 | informed by outer-fold results (human review) | any later evaluation of those candidates on the same development folds is no longer an untouched test; only a sealed holdout can provide that, and it is not opened here |
| grid-edge selections, sensitivity-analysis deltas and fairness diagnostics | descriptive diagnostics on stored out-of-fold predictions | no decision was based on them in Phase 4B; selection effects arise only if they are later used to choose among models |
| full-development selection and its refit predictions | in-sample (not an out-of-sample performance estimate) | selection and refit use every development row; RMSE of those predictions measures fit, not prediction |

Nested out-of-fold evaluation of a prespecified procedure is honest because every choice made for an outer fold used only that fold's training partition. It is not automatically equivalent to evaluating a model that was *chosen* by looking at the same outer-fold results.

## 7. Remedy for Phase 5

append-only, hash-chained, uniquely identified execution manifests (healthcare_cost.uncertainty.manifest); an interrupted invocation leaves a 'started' record without a 'finished' partner.

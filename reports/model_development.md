# Model development (Phase 4B)

> Descriptive development cross-validation on HC-244 and HC-252 only. Estimates are selection-biased, the folds do not respect shared PSUs and no survey-design variance is estimated. H1-H3 are **not** confirmed and H4 is **not** confirmatory. Nothing here is evidence of intervention effectiveness or savings. MEPS total expenditure is not employer- or insurer-paid claims. The sealed holdout (HC-257) was not accessed.

## 1. Provenance

| item | value |
| --- | --- |
| amendment_001_digest_sha256 | `d47fe154ec96d8183c930a66d6a163d1751785b063f170ac47fb6b8fd1d8d74f` |
| amendment_002_digest_sha256 | `c5edc7fb6bcf71009a84f496eee7c27691b1cb66894399a188a3753f90365f2a` |
| authorization_digest_sha256 | `3838a1731c50c4d27a431b05d958776a27eb6ae909ef529cc2cca92b5bab9e51` |
| code_digest_frozen_modules | `8d8081927b83397538c2b3e0c2d761ef4c3a3f9cbe6b415b880dfbbaeee54f56` |
| evaluation_and_reporting_code | `committed together with this report in the Phase 4B commit; fitting used only the executor commit` |
| executor_commit | `454e694` |
| holdout_HC_257_accessed | `no` |
| protocol_commit | `57c47c379ce61c24c71350928ba4786a2c4d6ef1` |
| protocol_digest_sha256 | `fe5f63cdd1f806501cd3edbffc92066608a0eed0bbc015f003cef6028db30f2e` |
| protocol_tag | `model-development-protocol-v1` |
| python | `3.12.6` |
| run_id | `phase4b_run1` |
| sources_used | `HC-244, HC-252 (development panels only)` |

Software: matplotlib 3.11.2, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, scipy 1.18.1.

## 2. Development data verification

Cohort A has 14,688 persons (HC-244: 6,579, HC-252: 8,109); the amended primary B/C populations are HC-244: 6,295, HC-252: 7,812. Households: 7,335 (3,854 with more than one person). The feature matrix contains only approved predictors; 8 audit-only variables are held separately and never enter fitting or selection; monetary values equal nominal values times one documented index factor per panel and reference year; reserved-code cells are missing and valid cells carry values.

## 3. Executed scenarios and computation

Primary scenario (five household-grouped outer folds, three inner folds):

| family | estimator fits | preprocessor fits (attributed) | seconds | failed units |
| --- | --- | --- | --- | --- |
| hgb | 185 | 0 | 223.4 | 0 |
| ols | 20 | 20 | 7.9 | 0 |
| rf | 185 | 20 | 523.6 | 0 |
| ridge | 80 | 0 | 0.6 | 0 |
| tweedie | 185 | 0 | 58.6 | 0 |
| two_part | 115 | 20 | 18.6 | 0 |

Total: 770 estimator fits, 60 attributed preprocessor fits, 833 s. Failed units: 0; outer-refit fallbacks to a lower-ranked configuration: 0; inner configuration failures by reason: none.

| scenario | estimator fits | seconds | status |
| --- | --- | --- | --- |
| primary | 770 | 833 | complete |
| condition_flag_sensitivity | 512 | 407 | complete |
| demographic_ablation | 505 | 262 | complete |
| demographic_sensitivity | 505 | 381 | complete |
| nominal_dollars | 505 | 267 | complete |
| panel26_to_panel27 | 154 | 93 | complete |
| psu_grouped | 505 | 288 | complete |
| h1_no_prior_year | 320 | 54 | complete |
| full_development_h1_reduced |  |  | complete |
| full_development_selection |  |  | complete |

## 4. Pooled out-of-fold metrics (primary scenario, constant 2024 dollars)

Primary metric: person-pooled RMSE, `sqrt(sum e^2 / N)` over all evaluated persons; the mean of panel RMSEs is never used as the pooled RMSE. *Ridge is a descriptive benchmark outside every roster.

| model | RMSE | MSE | MAE | mean signed error | aggregate rel. error | O/E | Tweedie dev. (p=1.5) | Spearman | top-5% capture | equal-panel RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0 mean | 25,282 | 6.392e+08 | 10,533 | -2 | 0.0% | 1.000 | 240 | -0.022 | 3.7% | 25,520 |
| M1 persistence | 25,418 | 6.461e+08 | 8,078 | -141 | -1.6% | 1.016 | 726 | 0.666 | 26.6% | 25,398 |
| M2 OLS | 18,917 | 3.579e+08 | 7,380 | 136 | 1.6% | 0.985 | 446 | 0.676 | 29.0% | 18,826 |
| M3 ridge* | 18,745 | 3.514e+08 | 7,361 | 119 | 1.4% | 0.987 | 385 | 0.688 | 29.0% | 18,642 |
| M4 two-part | 23,090 | 5.331e+08 | 7,648 | -570 | -6.5% | 1.070 | 145 | 0.713 | 25.8% | 23,342 |
| M5 Tweedie | 22,079 | 4.875e+08 | 7,582 | -61 | -0.7% | 1.007 | 141 | 0.709 | 28.6% | 22,325 |
| M6 RF | 21,157 | 4.476e+08 | 7,372 | 33 | 0.4% | 0.996 | 137 | 0.707 | 28.6% | 21,395 |
| M7 HGB | 21,674 | 4.698e+08 | 7,426 | -76 | -0.9% | 1.009 | 137 | 0.702 | 28.6% | 21,920 |
| traditional proc. | 18,917 | 3.579e+08 | 7,380 | 136 | 1.6% | 0.985 | 446 | 0.676 | 29.0% | 18,826 |
| actuarial proc. | 22,079 | 4.875e+08 | 7,582 | -61 | -0.7% | 1.007 | 141 | 0.709 | 28.6% | 22,325 |
| nonlinear proc. | 21,157 | 4.476e+08 | 7,372 | 33 | 0.4% | 0.996 | 137 | 0.707 | 28.6% | 21,395 |
| overall proc. | 18,917 | 3.579e+08 | 7,380 | 136 | 1.6% | 0.985 | 446 | 0.676 | 29.0% | 18,826 |

Top-1% and top-10% capture and the per-panel metrics are in the JSON report.

### 4.1 Panel-specific performance

| model | HC-244 RMSE | HC-244 MAE | HC-244 O/E | HC-252 RMSE | HC-252 MAE | HC-252 O/E |
| --- | --- | --- | --- | --- | --- | --- |
| M0 mean | 27,697 | 10,435 | 1.006 | 23,139 | 10,612 | 0.995 |
| M1 persistence | 25,212 | 8,169 | 0.962 | 25,583 | 8,004 | 1.066 |
| M2 OLS | 17,935 | 7,363 | 0.951 | 19,678 | 7,394 | 1.014 |
| M3 ridge* | 17,621 | 7,332 | 0.952 | 19,610 | 7,384 | 1.017 |
| M4 two-part | 25,636 | 7,754 | 1.039 | 20,795 | 7,562 | 1.097 |
| M5 Tweedie | 24,566 | 7,681 | 0.985 | 19,833 | 7,502 | 1.026 |
| M6 RF | 23,556 | 7,468 | 0.980 | 18,989 | 7,295 | 1.010 |
| M7 HGB | 24,157 | 7,531 | 0.982 | 19,428 | 7,341 | 1.032 |
| traditional proc. | 17,935 | 7,363 | 0.951 | 19,678 | 7,394 | 1.014 |
| actuarial proc. | 24,566 | 7,681 | 0.985 | 19,833 | 7,502 | 1.026 |
| nonlinear proc. | 23,556 | 7,468 | 0.980 | 18,989 | 7,295 | 1.010 |
| overall proc. | 17,935 | 7,363 | 0.951 | 19,678 | 7,394 | 1.014 |

### 4.2 Outer-fold performance (pooled RMSE per fold)

| model | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 |
| --- | --- | --- | --- | --- | --- |
| M0 mean | 21,082 | 24,631 | 33,062 | 26,355 | 18,921 |
| M1 persistence | 20,022 | 25,950 | 29,389 | 27,152 | 23,600 |
| M2 OLS | 17,194 | 20,667 | 20,015 | 19,590 | 16,674 |
| M3 ridge* | 17,187 | 20,618 | 18,977 | 19,811 | 16,701 |
| M4 two-part | 18,576 | 22,903 | 30,548 | 24,037 | 16,895 |
| M5 Tweedie | 17,970 | 21,853 | 29,491 | 22,231 | 16,566 |
| M6 RF | 17,428 | 20,299 | 28,363 | 21,212 | 16,462 |
| M7 HGB | 17,770 | 20,507 | 29,091 | 22,149 | 16,703 |
| traditional proc. | 17,194 | 20,667 | 20,015 | 19,590 | 16,674 |
| actuarial proc. | 17,970 | 21,853 | 29,491 | 22,231 | 16,566 |
| nonlinear proc. | 17,428 | 20,299 | 28,363 | 21,212 | 16,462 |
| overall proc. | 17,194 | 20,667 | 20,015 | 19,590 | 16,674 |

Folds share training data and are not independent replicates; no fold-based significance test is made.

### 4.3 Prediction distributions and the nonnegative rule

| model | mean | SD | share zero | median | p95 | p99 | negative raw prevalence | RMSE change from clipping |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0 mean | 8,715 | 109 | 0.0% | 8,693 | 8,925 | 8,925 | 0.00% | 0 |
| M1 persistence | 8,576 | 31,271 | 11.2% | 2,002 | 35,774 | 98,650 | 0.00% | 0 |
| M2 OLS | 8,853 | 21,236 | 7.7% | 4,907 | 29,019 | 58,912 | 7.71% | -9 |
| M3 ridge* | 8,836 | 20,260 | 7.6% | 5,104 | 28,692 | 56,065 | 7.62% | -5 |
| M4 two-part | 8,147 | 10,165 | 0.0% | 5,289 | 24,302 | 48,618 | 0.00% | 0 |
| M5 Tweedie | 8,656 | 12,054 | 0.0% | 4,850 | 28,656 | 59,474 | 0.00% | 0 |
| M6 RF | 8,750 | 13,107 | 0.0% | 5,017 | 29,284 | 59,613 | 0.00% | 0 |
| M7 HGB | 8,641 | 12,845 | 0.0% | 4,719 | 28,292 | 64,232 | 0.00% | 0 |
| traditional proc. | 8,853 | 21,236 | 7.7% | 4,907 | 29,019 | 58,912 | 7.71% | -9 |
| actuarial proc. | 8,656 | 12,054 | 0.0% | 4,850 | 28,656 | 59,474 | 0.00% | 0 |
| nonlinear proc. | 8,750 | 13,107 | 0.0% | 5,017 | 29,284 | 59,613 | 0.00% | 0 |
| overall proc. | 8,853 | 21,236 | 7.7% | 4,907 | 29,019 | 58,912 | 7.71% | -9 |

### 4.4 Aggregate observed and predicted expenditure (constant 2024 dollars)

| model | panel | observed total | predicted total | O/E |
| --- | --- | --- | --- | --- |
| overall proc. | HC-244 | 5.77e+07 | 6.069e+07 | 0.951 |
| overall proc. | HC-252 | 7.033e+07 | 6.934e+07 | 1.014 |
| overall proc. | pooled | 1.28e+08 | 1.3e+08 | 0.985 |
| M2 OLS | HC-244 | 5.77e+07 | 6.069e+07 | 0.951 |
| M2 OLS | HC-252 | 7.033e+07 | 6.934e+07 | 1.014 |
| M2 OLS | pooled | 1.28e+08 | 1.3e+08 | 0.985 |
| M5 Tweedie | HC-244 | 5.77e+07 | 5.855e+07 | 0.985 |
| M5 Tweedie | HC-252 | 7.033e+07 | 6.858e+07 | 1.026 |
| M5 Tweedie | pooled | 1.28e+08 | 1.271e+08 | 1.007 |
| M7 HGB | HC-244 | 5.77e+07 | 5.875e+07 | 0.982 |
| M7 HGB | HC-252 | 7.033e+07 | 6.816e+07 | 1.032 |
| M7 HGB | pooled | 1.28e+08 | 1.269e+08 | 1.009 |
| M1 persistence | HC-244 | 5.77e+07 | 5.996e+07 | 0.962 |
| M1 persistence | HC-252 | 7.033e+07 | 6.6e+07 | 1.066 |
| M1 persistence | pooled | 1.28e+08 | 1.26e+08 | 1.016 |

## 5. Selected hyperparameters and families

| family | configuration selected in outer folds (x = number of folds) |
| --- | --- |
| M7 HGB | hgb|loss=poisson,max_leaf_nodes=8,learning_rate=0.03,max_iter=300 x2; hgb|loss=poisson,max_leaf_nodes=8,learning_rate=0.1,max_iter=100 x1; hgb|loss=squared_error,max_leaf_nodes=8,learning_rate=0.03,max_iter=300 x2 |
| M2 OLS | ols| x5 |
| M6 RF | rf|max_depth=16,min_samples_leaf=10,max_features=1.0 x1; rf|max_depth=8,min_samples_leaf=10,max_features=0.5 x2; rf|max_depth=8,min_samples_leaf=10,max_features=1.0 x1; rf|max_depth=None,min_samples_leaf=10,max_features=0.5 x1 |
| M3 ridge* | ridge|alpha=1000.0 x5 |
| M5 Tweedie | tweedie|alpha=0.1,power=1.1 x2; tweedie|alpha=1.0,power=1.1 x2; tweedie|alpha=1.0,power=1.5 x1 |
| M4 two-part | two_part|C=0.1,alpha=0.1 x1; two_part|C=0.1,alpha=1.0 x4 |

Grid-boundary selections (never used to expand a grid):

| family | hyperparameter | grid values | folds at lowest value | folds at highest value |
| --- | --- | --- | --- | --- |
| M7 HGB | learning_rate | [0.03, 0.1] | 4 of 5 | 1 of 5 |
| M7 HGB | loss | categorical | {"poisson": 3, "squared_error": 2} |  |
| M7 HGB | max_iter | [100, 300] | 1 of 5 | 4 of 5 |
| M7 HGB | max_leaf_nodes | [8, 16, 32] | 5 of 5 | 0 of 5 |
| M6 RF | max_depth | [8, 16, None] | 3 of 5 | 1 of 5 |
| M6 RF | max_features | [0.5, 1.0] | 3 of 5 | 2 of 5 |
| M6 RF | min_samples_leaf | [10, 30] | 5 of 5 | 0 of 5 |
| M3 ridge* | alpha | [0.1, 1.0, 10.0, 100.0, 1000.0] | 0 of 5 | 5 of 5 |
| M5 Tweedie | alpha | [0.0, 0.01, 0.1, 1.0] | 0 of 5 | 3 of 5 |
| M5 Tweedie | power | [1.1, 1.5, 1.9] | 4 of 5 | 0 of 5 |
| M4 two-part | C | [0.1, 1.0, 10.0] | 5 of 5 | 0 of 5 |
| M4 two-part | alpha | [0.0, 0.01, 0.1, 1.0] | 0 of 5 | 4 of 5 |

Family selected by each procedure in each outer fold:

| procedure | selected family by outer fold |
| --- | --- |
| traditional proc. | 0: ols, 1: ols, 2: ols, 3: ols, 4: ols |
| actuarial proc. | 0: tweedie, 1: tweedie, 2: tweedie, 3: tweedie, 4: tweedie |
| nonlinear proc. | 0: rf, 1: rf, 2: rf, 3: rf, 4: rf |
| overall proc. | 0: ols, 1: ols, 2: ols, 3: ols, 4: ols |

Inner-validation scores of the selected configuration (sqrt of person-pooled inner MSE):

| family | outer fold | selected | inner RMSE-equivalent | valid configurations | failed configurations | fallback |
| --- | --- | --- | --- | --- | --- | --- |
| M7 HGB | 0 | hgb|loss=poisson,max_leaf_nodes=8,learning_rate=0.03,max_iter=300 | 22,561 | 12 | 0 | False |
| M7 HGB | 1 | hgb|loss=squared_error,max_leaf_nodes=8,learning_rate=0.03,max_iter=300 | 22,262 | 12 | 0 | False |
| M7 HGB | 2 | hgb|loss=poisson,max_leaf_nodes=8,learning_rate=0.1,max_iter=100 | 19,427 | 12 | 0 | False |
| M7 HGB | 3 | hgb|loss=squared_error,max_leaf_nodes=8,learning_rate=0.03,max_iter=300 | 21,644 | 12 | 0 | False |
| M7 HGB | 4 | hgb|loss=poisson,max_leaf_nodes=8,learning_rate=0.03,max_iter=300 | 22,562 | 12 | 0 | False |
| M2 OLS | 0 | ols| | 20,685 | 1 | 0 | False |
| M2 OLS | 1 | ols| | 21,618 | 1 | 0 | False |
| M2 OLS | 2 | ols| | 19,075 | 1 | 0 | False |
| M2 OLS | 3 | ols| | 20,855 | 1 | 0 | False |
| M2 OLS | 4 | ols| | 19,259 | 1 | 0 | False |
| M6 RF | 0 | rf|max_depth=8,min_samples_leaf=10,max_features=0.5 | 22,264 | 12 | 0 | False |
| M6 RF | 1 | rf|max_depth=None,min_samples_leaf=10,max_features=0.5 | 21,939 | 12 | 0 | False |
| M6 RF | 2 | rf|max_depth=8,min_samples_leaf=10,max_features=0.5 | 19,289 | 12 | 0 | False |
| M6 RF | 3 | rf|max_depth=8,min_samples_leaf=10,max_features=1.0 | 21,323 | 12 | 0 | False |
| M6 RF | 4 | rf|max_depth=16,min_samples_leaf=10,max_features=1.0 | 22,268 | 12 | 0 | False |
| M3 ridge* | 0 | ridge|alpha=1000.0 | 19,852 | 5 | 0 | False |
| M3 ridge* | 1 | ridge|alpha=1000.0 | 19,849 | 5 | 0 | False |
| M3 ridge* | 2 | ridge|alpha=1000.0 | 18,815 | 5 | 0 | False |
| M3 ridge* | 3 | ridge|alpha=1000.0 | 19,234 | 5 | 0 | False |
| M3 ridge* | 4 | ridge|alpha=1000.0 | 18,991 | 5 | 0 | False |
| M5 Tweedie | 0 | tweedie|alpha=0.1,power=1.1 | 22,752 | 12 | 0 | False |
| M5 Tweedie | 1 | tweedie|alpha=1.0,power=1.1 | 22,373 | 12 | 0 | False |
| M5 Tweedie | 2 | tweedie|alpha=1.0,power=1.5 | 20,406 | 12 | 0 | False |
| M5 Tweedie | 3 | tweedie|alpha=0.1,power=1.1 | 21,628 | 12 | 0 | False |
| M5 Tweedie | 4 | tweedie|alpha=1.0,power=1.1 | 23,146 | 12 | 0 | False |
| M4 two-part | 0 | two_part|C=0.1,alpha=1.0 | 24,174 | 12 | 0 | False |
| M4 two-part | 1 | two_part|C=0.1,alpha=1.0 | 23,325 | 12 | 0 | False |
| M4 two-part | 2 | two_part|C=0.1,alpha=0.1 | 20,818 | 12 | 0 | False |
| M4 two-part | 3 | two_part|C=0.1,alpha=1.0 | 22,959 | 12 | 0 | False |
| M4 two-part | 4 | two_part|C=0.1,alpha=1.0 | 24,494 | 12 | 0 | False |

## 6. Hypothesis comparisons (descriptive)

Positive differences favour the candidate. All contrasts are descriptive; no p-values or significance tests are computed on cross-validation folds.

| contrast (comparator -> candidate) | comparator RMSE | candidate RMSE | RMSE difference (comparator minus candidate) | relative RMSE improvement | MAE difference | absolute-bias difference | Spearman difference (candidate minus comparator) | folds favouring candidate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H1: 35-variable -> 54-variable traditional procedure | 23,203 | 18,917 | 4,286 | 18.5% | 792 | -18 | 0.026 | 5 of 5 |
| H1 same-class sensitivity | 23,203 | 18,917 | 4,286 | 18.5% | 792 | -18 | 0.026 | 5 of 5 |
| H2: OLS -> nested actuarial procedure | 18,917 | 22,079 | -3,162 | -16.7% | -202 | 74 | 0.033 | 1 of 5 |
| H2 standalone: OLS -> tweedie | 18,917 | 22,079 | -3,162 | -16.7% | -202 | 74 | 0.033 | 1 of 5 |
| H2 standalone: OLS -> two_part | 18,917 | 23,090 | -4,173 | -22.1% | -268 | -434 | 0.037 | 0 of 5 |
| descriptive: OLS -> ridge (not a comparator) | 18,917 | 18,745 | 172 | 0.9% | 19 | 17 | 0.012 | 3 of 5 |
| H3: nested actuarial -> nested nonlinear procedure | 22,079 | 21,157 | 922 | 4.2% | 210 | 28 | -0.002 | 5 of 5 |
| H3 original frozen variant: traditional winner -> HGB | 18,917 | 21,674 | -2,757 | -14.6% | -46 | 60 | 0.026 | 1 of 5 |

H1 policy verification: primary 54 variables, reduced 35; removed (19): DVTEXPY1, ERTEXPY1, HHAEXPY1, HHNEXPY1, IPTEXPY1, OBVEXPY1, OPTEXPY1, OTHEXPY1, RXEXPY1, TOTEXPY1, TOTMCDY1, TOTMCRY1, TOTOTHY1, TOTPRVY1, TOTSLFY1, TOTTRIY1, TOTVAY1, TOTWCPY1, VISEXPY1; expenditure-derived predictors absent from the reduced policy: True; utilization counts retained: True. The H1 comparison is the incremental predictive value of access to expenditure information, not a causal feature effect.

Family selected by the traditional procedure: primary policy {'ols': 5}; reduced policy {'ols': 5}.


H2 actuarial family selection: {'tweedie': 5}. H3 selection frequencies: {'actuarial': {'tweedie': 5}, 'nonlinear': {'rf': 5}}.


### H1-H3 panel-specific RMSE differences (comparator minus candidate)

| contrast | HC-244 | HC-252 |
| --- | --- | --- |
| H1 | 7,601 | 1,445 |
| H2 | -6,631 | -156 |
| H3 | 1,009 | 844 |

### H4: top-fraction capture (descriptive)

| scope | capacity | k | overall procedure share | prior-year ranking share | perfect hindsight | random expectation | improvement (pp) | relative improvement | fraction of hindsight (model) | fraction of hindsight (prior-year) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pooled | top_1pct | 147 | 11.6% | 9.7% | 20.2% | 1.0% | 1.90 | 19.7% | 0.574 | 0.479 |
| pooled | top_5pct | 735 | 29.0% | 26.6% | 46.7% | 5.0% | 2.34 | 8.8% | 0.620 | 0.570 |
| pooled | top_10pct | 1469 | 42.4% | 39.6% | 63.2% | 10.0% | 2.83 | 7.2% | 0.671 | 0.626 |
| HC-244 | top_1pct | 66 | 12.5% | 10.3% | 20.4% | 1.0% | 2.21 | 21.4% | 0.613 | 0.505 |
| HC-244 | top_5pct | 329 | 29.7% | 27.2% | 45.9% | 5.0% | 2.48 | 9.1% | 0.646 | 0.592 |
| HC-244 | top_10pct | 658 | 41.4% | 39.2% | 62.2% | 10.0% | 2.23 | 5.7% | 0.666 | 0.630 |
| HC-252 | top_1pct | 82 | 10.7% | 8.5% | 20.1% | 1.0% | 2.15 | 25.2% | 0.532 | 0.425 |
| HC-252 | top_5pct | 406 | 28.2% | 26.1% | 47.3% | 5.0% | 2.09 | 8.0% | 0.596 | 0.552 |
| HC-252 | top_10pct | 811 | 43.2% | 39.9% | 64.1% | 10.0% | 3.28 | 8.2% | 0.674 | 0.623 |

Ranking ties are broken by ascending original index (the frozen convention). Capacity is not optimized and nothing is selected on capture; no savings interpretation.


## 7. High-cost ranking discrimination

scores are conditional means, not exceedance probabilities; fixed-threshold results are pooled over folds, the training-fold 95th percentile event definition is fold specific

| score | event definition | events | prevalence | ROC-AUC | average precision | precision at top 5% | recall at top 5% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| overall proc. | $100,000 | 137 | 0.93% | 0.878 | 0.218 | 9.7% | 51.8% |
| overall proc. | $50,000 | 496 | 3.38% | 0.854 | 0.309 | 29.9% | 44.4% |
| overall proc. | $25,000 | 1264 | 8.61% | 0.856 | 0.471 | 59.5% | 34.6% |
| overall proc. | training-fold p95 (fold specific) | 729 | 4.96% | 0.860 | 0.394 | 41.9% | 42.2% |
| M2 OLS | $100,000 | 137 | 0.93% | 0.878 | 0.218 | 9.7% | 51.8% |
| M2 OLS | $50,000 | 496 | 3.38% | 0.854 | 0.309 | 29.9% | 44.4% |
| M2 OLS | $25,000 | 1264 | 8.61% | 0.856 | 0.471 | 59.5% | 34.6% |
| M2 OLS | training-fold p95 (fold specific) | 729 | 4.96% | 0.860 | 0.394 | 41.9% | 42.2% |
| M5 Tweedie | $100,000 | 137 | 0.93% | 0.873 | 0.155 | 10.2% | 54.7% |
| M5 Tweedie | $50,000 | 496 | 3.38% | 0.849 | 0.270 | 30.1% | 44.6% |
| M5 Tweedie | $25,000 | 1264 | 8.61% | 0.854 | 0.449 | 56.5% | 32.8% |
| M5 Tweedie | training-fold p95 (fold specific) | 729 | 4.96% | 0.856 | 0.363 | 41.5% | 41.8% |
| M7 HGB | $100,000 | 137 | 0.93% | 0.873 | 0.197 | 10.1% | 54.0% |
| M7 HGB | $50,000 | 496 | 3.38% | 0.855 | 0.295 | 29.8% | 44.2% |
| M7 HGB | $25,000 | 1264 | 8.61% | 0.856 | 0.459 | 56.5% | 32.8% |
| M7 HGB | training-fold p95 (fold specific) | 729 | 4.96% | 0.861 | 0.379 | 40.5% | 40.9% |
| M1 persistence | $100,000 | 137 | 0.93% | 0.853 | 0.174 | 9.8% | 52.6% |
| M1 persistence | $50,000 | 496 | 3.38% | 0.836 | 0.257 | 29.8% | 44.2% |
| M1 persistence | $25,000 | 1264 | 8.61% | 0.832 | 0.383 | 49.8% | 29.0% |
| M1 persistence | training-fold p95 (fold specific) | 729 | 4.96% | 0.838 | 0.313 | 38.4% | 38.7% |

Precision and recall at the top 1% and 10% capacities, and all other sets, are in the JSON report. Scores are conditional means, not probabilities; no dedicated classifier was fitted.


## 8. Two-part diagnostics

Observed positive-expenditure prevalence 86.08%; mean predicted probability 86.07%; Brier score 0.0799 against a constant-prevalence baseline 0.1198. Positive-severity RMSE $24,848, MAE $8,742, bias -$663 (predicted/observed mean 0.935). Unconditional RMSE $23,090, bias -$570. Identity E = p x severity holds to relative 1e-9: True. The Gamma part is fitted to positive outcomes only. No calibrator and no severity distribution was fitted.

| probability bin | persons | mean predicted | observed rate |
| --- | --- | --- | --- |
| 1 | 1469 | 0.3562 | 0.3683 |
| 2 | 1469 | 0.6371 | 0.6501 |
| 3 | 1469 | 0.8132 | 0.7985 |
| 4 | 1469 | 0.9000 | 0.9040 |
| 5 | 1469 | 0.9478 | 0.9496 |
| 6 | 1469 | 0.9739 | 0.9707 |
| 7 | 1469 | 0.9875 | 0.9782 |
| 8 | 1469 | 0.9943 | 0.9939 |
| 9 | 1468 | 0.9977 | 0.9959 |
| 10 | 1468 | 0.9994 | 0.9986 |

## 9. Calibration diagnostics


**overall proc.**: calibration by predicted-expenditure group (ascending; top groups last)

| group | persons | mean predicted | mean observed | O/E | mean signed error |
| --- | --- | --- | --- | --- | --- |
| 1 | 1469 | 33 | 1,013 | 31.003 | -981 |
| 2 | 1469 | 826 | 1,683 | 2.037 | -857 |
| 3 | 1469 | 1,853 | 2,227 | 1.202 | -374 |
| 4 | 1469 | 2,928 | 2,942 | 1.005 | -14 |
| 5 | 1469 | 4,201 | 4,343 | 1.034 | -141 |
| 6 | 1469 | 5,755 | 5,460 | 0.949 | 296 |
| 7 | 1469 | 7,818 | 7,879 | 1.008 | -61 |
| 8 | 1469 | 10,723 | 9,825 | 0.916 | 898 |
| 9 | 1468 | 15,894 | 14,832 | 0.933 | 1,061 |
| 10 | 1468 | 38,520 | 36,988 | 0.960 | 1,531 |
| top_1pct | 147 | 109,086 | 100,727 | 0.923 | 8,359 |
| top_5pct | 735 | 53,179 | 50,462 | 0.949 | 2,717 |

**M2 OLS**: calibration by predicted-expenditure group (ascending; top groups last)

| group | persons | mean predicted | mean observed | O/E | mean signed error |
| --- | --- | --- | --- | --- | --- |
| 1 | 1469 | 33 | 1,013 | 31.003 | -981 |
| 2 | 1469 | 826 | 1,683 | 2.037 | -857 |
| 3 | 1469 | 1,853 | 2,227 | 1.202 | -374 |
| 4 | 1469 | 2,928 | 2,942 | 1.005 | -14 |
| 5 | 1469 | 4,201 | 4,343 | 1.034 | -141 |
| 6 | 1469 | 5,755 | 5,460 | 0.949 | 296 |
| 7 | 1469 | 7,818 | 7,879 | 1.008 | -61 |
| 8 | 1469 | 10,723 | 9,825 | 0.916 | 898 |
| 9 | 1468 | 15,894 | 14,832 | 0.933 | 1,061 |
| 10 | 1468 | 38,520 | 36,988 | 0.960 | 1,531 |
| top_1pct | 147 | 109,086 | 100,727 | 0.923 | 8,359 |
| top_5pct | 735 | 53,179 | 50,462 | 0.949 | 2,717 |

**M7 HGB**: calibration by predicted-expenditure group (ascending; top groups last)

| group | persons | mean predicted | mean observed | O/E | mean signed error |
| --- | --- | --- | --- | --- | --- |
| 1 | 1469 | 1,079 | 730 | 0.677 | 349 |
| 2 | 1469 | 1,560 | 1,811 | 1.161 | -252 |
| 3 | 1469 | 2,080 | 2,113 | 1.016 | -33 |
| 4 | 1469 | 2,860 | 2,743 | 0.959 | 117 |
| 5 | 1469 | 4,009 | 3,756 | 0.937 | 253 |
| 6 | 1469 | 5,504 | 6,588 | 1.197 | -1,084 |
| 7 | 1469 | 7,335 | 7,218 | 0.984 | 118 |
| 8 | 1469 | 9,830 | 9,312 | 0.947 | 518 |
| 9 | 1468 | 14,960 | 15,737 | 1.052 | -777 |
| 10 | 1468 | 37,216 | 37,186 | 0.999 | 30 |
| top_1pct | 147 | 95,917 | 93,300 | 0.973 | 2,617 |
| top_5pct | 735 | 51,218 | 49,810 | 0.973 | 1,408 |

**Overall procedure**: error by observed expenditure range (distinct from calibration by predicted groups)

| range (USD) | persons | mean observed | mean predicted | mean signed error | MAE | RMSE |
| --- | --- | --- | --- | --- | --- | --- |
| zero | 2045 | 0 | 2,052 | 2,052 | 2,052 | 3,953 |
| (0, 1000] | 3758 | 422 | 3,449 | 3,027 | 3,137 | 5,199 |
| (1000, 5000] | 4126 | 2,558 | 6,764 | 4,207 | 4,768 | 7,836 |
| (5000, 25000] | 3495 | 11,349 | 13,368 | 2,020 | 7,365 | 10,922 |
| (25000, 100000] | 1127 | 45,612 | 25,705 | -19,907 | 26,369 | 35,020 |
| > 100000 | 137 | 181,218 | 67,658 | -113,560 | 126,124 | 149,700 |

**Overall procedure**: error by prior-year expenditure range (distinct from calibration by predicted groups)

| range (USD) | persons | mean observed | mean predicted | mean signed error | MAE | RMSE |
| --- | --- | --- | --- | --- | --- | --- |
| zero | 1645 | 1,119 | 1,361 | 242 | 2,059 | 7,259 |
| (0, 1000] | 3895 | 2,529 | 2,451 | -78 | 3,186 | 9,092 |
| (1000, 5000] | 4536 | 5,807 | 5,972 | 165 | 5,870 | 13,800 |
| (5000, 25000] | 3491 | 13,469 | 13,746 | 277 | 10,352 | 18,663 |
| (25000, 100000] | 982 | 31,556 | 30,691 | -866 | 21,220 | 36,012 |
| > 100000 | 139 | 86,303 | 93,714 | 7,412 | 64,716 | 103,678 |

No correction was fitted and predictions were not altered; formal calibration is reserved for Phase 5.


## 10. Survey-weighted B/C evaluation

Same amended B/C rows (positive LONGWT) for weighted and unweighted statistics; weighted values are equal-panel (headline) and composite across panels; models were fitted unweighted; no variance is estimated.

| model | unweighted equal-panel RMSE | weighted equal-panel RMSE | weighted composite RMSE | unweighted MAE | weighted equal-panel MAE | unweighted bias | weighted equal-panel bias |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M0 mean | 25,229 | 24,200 | 24,169 | 10,353 | 9,857 | 131 | 1,416 |
| M1 persistence | 24,789 | 22,608 | 22,602 | 7,877 | 6,900 | -150 | -46 |
| M2 OLS | 18,250 | 16,539 | 16,545 | 7,217 | 6,321 | 221 | 245 |
| M3 ridge* | 18,100 | 16,282 | 16,290 | 7,203 | 6,307 | 206 | 243 |
| M4 two-part | 23,066 | 22,291 | 22,260 | 7,492 | 6,604 | -501 | -411 |
| M5 Tweedie | 21,947 | 21,255 | 21,226 | 7,413 | 6,497 | 15 | -17 |
| M6 RF | 20,966 | 20,353 | 20,326 | 7,212 | 6,349 | 107 | 123 |
| M7 HGB | 21,558 | 20,921 | 20,892 | 7,265 | 6,384 | 8 | 12 |
| traditional proc. | 18,250 | 16,539 | 16,545 | 7,217 | 6,321 | 221 | 245 |
| actuarial proc. | 21,947 | 21,255 | 21,226 | 7,413 | 6,497 | 15 | -17 |
| nonlinear proc. | 20,966 | 20,353 | 20,326 | 7,212 | 6,349 | 107 | 123 |
| overall proc. | 18,250 | 16,539 | 16,545 | 7,217 | 6,321 | 221 | 245 |

## 11. Sensitivity analyses

| sensitivity | procedure | matched primary RMSE | scenario RMSE | RMSE change | relative change | roster |
| --- | --- | --- | --- | --- | --- | --- |
| condition_flag_sensitivity | actuarial | 22,079 | 22,905 | 826 | 3.7% | restricted |
| condition_flag_sensitivity | nonlinear | 21,674 | 21,725 | 51 | 0.2% | restricted |
| condition_flag_sensitivity | overall | 18,917 | 18,919 | 2 | 0.0% | restricted |
| condition_flag_sensitivity | traditional | 18,917 | 18,919 | 2 | 0.0% | restricted |
| demographic_ablation | actuarial | 22,079 | 22,130 | 51 | 0.2% | restricted |
| demographic_ablation | nonlinear | 21,674 | 21,725 | 51 | 0.2% | restricted |
| demographic_ablation | overall | 18,917 | 18,931 | 14 | 0.1% | restricted |
| demographic_ablation | traditional | 18,917 | 18,931 | 14 | 0.1% | restricted |
| demographic_sensitivity | actuarial | 22,079 | 21,878 | -201 | -0.9% | restricted |
| demographic_sensitivity | nonlinear | 21,674 | 21,876 | 202 | 0.9% | restricted |
| demographic_sensitivity | overall | 18,917 | 18,917 | 0 | 0.0% | restricted |
| demographic_sensitivity | traditional | 18,917 | 18,917 | 0 | 0.0% | restricted |
| nominal_dollars | actuarial | 2.527 | 2.525 | normalized |  | restricted |
| nominal_dollars | nonlinear | 2.480 | 2.478 | normalized |  | restricted |
| nominal_dollars | overall | 2.200 | 2.175 | normalized |  | restricted |
| nominal_dollars | traditional | 2.200 | 2.175 | normalized |  | restricted |
| panel26_to_panel27 | actuarial | 19,833 | 20,421 | 588 | 3.0% | full primary roster |
| panel26_to_panel27 | nonlinear | 18,989 | 20,291 | 1,302 | 6.9% | full primary roster |
| panel26_to_panel27 | overall | 19,678 | 20,237 | 559 | 2.8% | full primary roster |
| panel26_to_panel27 | traditional | 19,678 | 20,237 | 559 | 2.8% | full primary roster |
| psu_grouped | actuarial | 22,079 | 22,173 | 94 | 0.4% | restricted |
| psu_grouped | nonlinear | 21,674 | 22,043 | 369 | 1.7% | restricted |
| psu_grouped | overall | 18,917 | 21,165 | 2,248 | 11.9% | restricted |
| psu_grouped | traditional | 18,917 | 21,147 | 2,230 | 11.8% | restricted |

- **condition_flag_sensitivity**: condition-flag policy; restricted roster (no RF); annual condition-flag information timing unresolved. Comparator: primary household-grouped CV (no RF in procedures).

- **demographic_ablation**: demographic ablation (51 variables); restricted roster (no RF). Comparator: primary household-grouped CV (no RF in procedures).

- **demographic_sensitivity**: socioeconomic policy; restricted roster (no RF). Comparator: primary household-grouped CV (no RF in procedures).

- **nominal_dollars**: nominal dollars; restricted roster (no RF); not comparable in level. Comparator: primary household-grouped CV (no RF in procedures).

- **panel26_to_panel27**: Panel 26 -> Panel 27; full roster; all decisions on Panel 26. Comparator: primary household-grouped CV restricted to the same Panel 27 persons (different training sets; not a strictly non-overlapping calendar-period evaluation).

- **psu_grouped**: PSU-grouped outer and inner folds; restricted roster (no RF). Comparator: primary household-grouped CV (no RF in procedures).


Family selected per outer fold under each sensitivity:

| sensitivity | procedure | selected family by outer fold |
| --- | --- | --- |
| condition_flag_sensitivity | actuarial | 0: two_part, 1: two_part, 2: tweedie, 3: two_part, 4: two_part |
| condition_flag_sensitivity | nonlinear | 0: hgb, 1: hgb, 2: hgb, 3: hgb, 4: hgb |
| condition_flag_sensitivity | overall | 0: ols, 1: ols, 2: ols, 3: ols, 4: ols |
| condition_flag_sensitivity | traditional | 0: ols, 1: ols, 2: ols, 3: ols, 4: ols |
| demographic_ablation | actuarial | 0: tweedie, 1: tweedie, 2: tweedie, 3: tweedie, 4: tweedie |
| demographic_ablation | nonlinear | 0: hgb, 1: hgb, 2: hgb, 3: hgb, 4: hgb |
| demographic_ablation | overall | 0: ols, 1: ols, 2: ols, 3: ols, 4: ols |
| demographic_ablation | traditional | 0: ols, 1: ols, 2: ols, 3: ols, 4: ols |
| demographic_sensitivity | actuarial | 0: tweedie, 1: tweedie, 2: tweedie, 3: tweedie, 4: tweedie |
| demographic_sensitivity | nonlinear | 0: hgb, 1: hgb, 2: hgb, 3: hgb, 4: hgb |
| demographic_sensitivity | overall | 0: ols, 1: ols, 2: ols, 3: ols, 4: ols |
| demographic_sensitivity | traditional | 0: ols, 1: ols, 2: ols, 3: ols, 4: ols |
| nominal_dollars | actuarial | 0: tweedie, 1: tweedie, 2: tweedie, 3: tweedie, 4: tweedie |
| nominal_dollars | nonlinear | 0: hgb, 1: hgb, 2: hgb, 3: hgb, 4: hgb |
| nominal_dollars | overall | 0: ols, 1: ols, 2: ols, 3: ols, 4: ols |
| nominal_dollars | traditional | 0: ols, 1: ols, 2: ols, 3: ols, 4: ols |
| panel26_to_panel27 | actuarial | 0: tweedie |
| panel26_to_panel27 | nonlinear | 0: hgb |
| panel26_to_panel27 | overall | 0: ols |
| panel26_to_panel27 | traditional | 0: ols |
| psu_grouped | actuarial | 0: tweedie, 1: tweedie, 2: tweedie, 3: tweedie, 4: tweedie |
| psu_grouped | nonlinear | 0: hgb, 1: hgb, 2: hgb, 3: hgb, 4: hgb |
| psu_grouped | overall | 0: ols, 1: hgb, 2: ols, 3: ols, 4: ols |
| psu_grouped | traditional | 0: ols, 1: tweedie, 2: ols, 3: ols, 4: ols |

Matched restricted-roster primary (no random forest): matched primary restricted to the roster without random forest; never a full-roster result

| procedure (no RF) | pooled RMSE |
| --- | --- |
| actuarial proc. | 22,079 |
| nonlinear proc. | 21,674 |
| overall proc. | 18,917 |
| traditional proc. | 18,917 |

The Panel 26 -> Panel 27 sensitivity uses the full primary roster including random forest, makes every preprocessing, tuning and selection decision on Panel 26 only and is reported separately; it is not a strictly non-overlapping calendar-period evaluation. The nominal-dollar sensitivity is compared on scale-free metrics only; the survey-weighted evaluation is Section 10.


## 12. Fairness diagnostics (audit-only variables)

audit-only variables; aggregate evaluation of stored out-of-fold predictions; groups below 100 persons are suppressed; no claim of discrimination, causality or regulatory compliance


**BORNUSA** (overall procedure)

| group | persons | RMSE | MAE | mean signed error | O/E | in predicted top 5% |
| --- | --- | --- | --- | --- | --- | --- |
| reserved_code_-7 | suppressed |  |  |  |  |  |
| reserved_code_-8 | suppressed |  |  |  |  |  |
| value_1 | 12278 | 19,388 | 7,654 | 30 | 0.997 | 5.4% |
| value_2 | 2395 | 16,347 | 5,986 | 685 | 0.898 | 2.9% |

**HISPANX** (overall procedure)

| group | persons | RMSE | MAE | mean signed error | O/E | in predicted top 5% |
| --- | --- | --- | --- | --- | --- | --- |
| value_1 | 3036 | 14,675 | 4,698 | 736 | 0.872 | 3.0% |
| value_2 | 11652 | 19,874 | 8,079 | -21 | 1.002 | 5.5% |

**HWELLSPK** (overall procedure)

| group | persons | RMSE | MAE | mean signed error | O/E | in predicted top 5% |
| --- | --- | --- | --- | --- | --- | --- |
| reserved_code_-1 | 10605 | 19,956 | 8,310 | -42 | 1.004 | 5.9% |
| value_1 | 1962 | 17,669 | 5,274 | 41 | 0.993 | 2.6% |
| value_2 | 534 | 12,317 | 5,536 | 881 | 0.861 | 2.4% |
| value_3 | 487 | 11,835 | 5,035 | 1,352 | 0.779 | 2.7% |
| value_4 | 333 | 25,831 | 7,421 | 3,172 | 0.684 | 9.3% |
| value_5 | 767 | 7,981 | 2,663 | 221 | 0.919 | 0.7% |

**INTVLANG** (overall procedure)

| group | persons | RMSE | MAE | mean signed error | O/E | in predicted top 5% |
| --- | --- | --- | --- | --- | --- | --- |
| value_1 | 12940 | 19,174 | 7,750 | 52 | 0.994 | 5.3% |
| value_2 | 1116 | 17,366 | 3,930 | 1,573 | 0.745 | 2.8% |
| value_3 | 523 | 17,196 | 6,210 | -1,157 | 1.209 | 2.9% |
| value_91 | 109 | 8,231 | 4,436 | 1,568 | 0.761 | 3.7% |

**OTHLGSPK** (overall procedure)

| group | persons | RMSE | MAE | mean signed error | O/E | in predicted top 5% |
| --- | --- | --- | --- | --- | --- | --- |
| reserved_code_-7 | suppressed |  |  |  |  |  |
| reserved_code_-8 | suppressed |  |  |  |  |  |
| value_1 | 3316 | 17,226 | 5,496 | 683 | 0.895 | 3.3% |
| value_2 | 10592 | 19,963 | 8,310 | -37 | 1.004 | 5.9% |
| value_5 | 767 | 7,981 | 2,663 | 221 | 0.919 | 0.7% |

**RACETHX** (overall procedure)

| group | persons | RMSE | MAE | mean signed error | O/E | in predicted top 5% |
| --- | --- | --- | --- | --- | --- | --- |
| value_1 | 3036 | 14,675 | 4,698 | 736 | 0.872 | 3.0% |
| value_2 | 8198 | 20,074 | 8,593 | -167 | 1.016 | 6.2% |
| value_3 | 2083 | 21,448 | 7,504 | 664 | 0.924 | 4.8% |
| value_4 | 820 | 16,704 | 5,851 | -427 | 1.081 | 1.3% |
| value_5 | 551 | 14,240 | 5,915 | 176 | 0.976 | 4.5% |

**RACEV1X** (overall procedure)

| group | persons | RMSE | MAE | mean signed error | O/E | in predicted top 5% |
| --- | --- | --- | --- | --- | --- | --- |
| value_1 | 10948 | 18,895 | 7,588 | 59 | 0.994 | 5.4% |
| value_2 | 2162 | 21,145 | 7,431 | 738 | 0.915 | 4.8% |
| value_3 | 120 | 14,385 | 7,051 | 826 | 0.904 | 8.3% |
| value_4 | 880 | 16,459 | 5,841 | -390 | 1.071 | 1.5% |
| value_6 | 578 | 14,257 | 5,669 | 0 | 1.000 | 3.8% |

**YRSINUS** (overall procedure)

| group | persons | RMSE | MAE | mean signed error | O/E | in predicted top 5% |
| --- | --- | --- | --- | --- | --- | --- |
| reserved_code_-1 | 12293 | 19,378 | 7,652 | 29 | 0.997 | 5.4% |
| reserved_code_-7 | suppressed |  |  |  |  |  |
| reserved_code_-8 | suppressed |  |  |  |  |  |
| value_2 | 132 | 12,480 | 4,080 | -945 | 1.340 | 0.0% |
| value_3 | 327 | 25,221 | 4,518 | 1,847 | 0.605 | 1.2% |
| value_4 | 242 | 17,916 | 5,972 | -1,483 | 1.272 | 1.7% |
| value_5 | 1638 | 14,046 | 6,439 | 977 | 0.873 | 3.7% |

Group differences are descriptive of predictive performance only; they are not evidence of discrimination, causal effects or regulatory compliance, and the audit variables were never used in fitting or selection. OLS and persistence results by group are in the JSON.


## 13. Interpretability diagnostics

descriptive model diagnostics; never used for feature selection; no causal interpretation; coefficients are on standardized inputs

- **M2 OLS**: top standardized-coefficient magnitudes (by original variable): RXEXPY1 (5.02e+06), TOTMCDY1 (4.52e+06), TOTPRVY1 (3.49e+06), TOTMCRY1 (2.71e+06), OBVEXPY1 (2.56e+06). Mean pairwise rank correlation across folds 0.944; share of the top 10 present in every fold 0.900; share of common columns with constant sign 0.707.
- **M3 ridge***: top standardized-coefficient magnitudes (by original variable): RXEXPY1 (1.02e+04), TOTPRVY1 (4.21e+03), TOTMCDY1 (3.74e+03), TOTMCRY1 (3.37e+03), HHAEXPY1 (1.94e+03). Mean pairwise rank correlation across folds 0.863; share of the top 10 present in every fold 0.700; share of common columns with constant sign 0.672.
- **M5 Tweedie**: top standardized-coefficient magnitudes (by original variable): INSURCY1 (0.948), TOTEXPY1 (0.647), INSCOVY1 (0.513), RXEXPY1 (0.497), RTHLTH1 (0.244). Mean pairwise rank correlation across folds 0.848; share of the top 10 present in every fold 0.600; share of common columns with constant sign 0.684.
- **OLS design**: rank-deficient folds 0; rank by fold [118, 118, 117, 118, 118]; condition numbers [279000.0, 267000.0, 190000.0, 255000.0, 269000.0].
- **Ridge regularization**: coefficient-norm ratio ridge/OLS by fold [0.002, 0.001, 0.003, 0.002, 0.001]; selected alpha {'0': 'ridge|alpha=1000.0', '1': 'ridge|alpha=1000.0', '2': 'ridge|alpha=1000.0', '3': 'ridge|alpha=1000.0', '4': 'ridge|alpha=1000.0'}.
- **Tweedie convergence**: solver iterations by fold [1000, 575, 147, 879, 723]; selected {'0': 'tweedie|alpha=0.1,power=1.1', '1': 'tweedie|alpha=1.0,power=1.1', '2': 'tweedie|alpha=1.0,power=1.5', '3': 'tweedie|alpha=0.1,power=1.1', '4': 'tweedie|alpha=1.0,power=1.1'}.
- **Two-part logistic part**: top magnitudes RXTOTY1 (0.973), OBTOTVY1 (0.632), OPTOTVY1 (0.475), DVTOTY1 (0.468), INSURCY1 (0.444); rank correlation across folds 0.850.
- **Two-part gamma part**: top magnitudes RXEXPY1 (0.171), RTHLTH1 (0.156), MNHLTH2 (0.125), TOTEXPY1 (0.101), OBTOTVY1 (0.0934); rank correlation across folds 0.854.
- **Random forest impurity importance**: top TOTEXPY1 (0.344), RXEXPY1 (0.324), RXTOTY1 (0.059), TOTMCRY1 (0.033), TOTPRVY1 (0.024); rank correlation across folds 0.936. impurity-based importance of the selected refit, aggregated over the columns of each original variable; biased toward continuous and high-cardinality inputs; not a measure of predictive contribution.
- **Permutation importance**: deferred (optional and bounded by the planning budget; impurity importances and coefficient diagnostics are reported instead; no importance is used for feature selection).

Importances and coefficients were not used for feature selection and are not causal.

## 14. Full-development selection

**full_development_h1_reduced**: selection on all development rows with training-only internal folds; the refit predictions are in-sample for these rows and are never reported as out-of-sample performance; no final-holdout protocol is frozen here

| family | configuration selected on all development rows |
| --- | --- |
| ols | ols| |
| tweedie | tweedie|alpha=1.0,power=1.1 |
| two_part | two_part|C=1.0,alpha=1.0 |

| procedure | selected family | selected configuration | in-sample refit RMSE (NOT out-of-sample) | roster |
| --- | --- | --- | --- | --- |
| actuarial | two_part | two_part|C=1.0,alpha=1.0 | 23,476 | tweedie, two_part |
| overall | ols | ols| | 22,850 | ols, tweedie, two_part |
| traditional | ols | ols| | 22,850 | ols, tweedie, two_part |

**full_development_selection**: selection on all development rows with training-only internal folds; the refit predictions are in-sample for these rows and are never reported as out-of-sample performance; no final-holdout protocol is frozen here

| family | configuration selected on all development rows |
| --- | --- |
| hgb | hgb|loss=poisson,max_leaf_nodes=8,learning_rate=0.03,max_iter=300 |
| ols | ols| |
| rf | rf|max_depth=16,min_samples_leaf=10,max_features=0.5 |
| ridge | ridge|alpha=1000.0 |
| tweedie | tweedie|alpha=1.0,power=1.1 |
| two_part | two_part|C=0.1,alpha=1.0 |

| procedure | selected family | selected configuration | in-sample refit RMSE (NOT out-of-sample) | roster |
| --- | --- | --- | --- | --- |
| actuarial | tweedie | tweedie|alpha=1.0,power=1.1 | 20,118 | tweedie, two_part |
| nonlinear | hgb | hgb|loss=poisson,max_leaf_nodes=8,learning_rate=0.03,max_iter=300 | 15,592 | hgb, rf |
| overall | ols | ols| | 17,647 | ols, tweedie, two_part, hgb, rf |
| traditional | ols | ols| | 17,647 | ols, tweedie, two_part |

Models and person-level refit predictions are stored only in git-ignored locations and were not committed. No final-holdout protocol is frozen here.

## 15. Interpretation

### Best procedures

Among the single families, M3 ridge* had the lowest pooled out-of-fold RMSE ($18,745); among the nested procedures, traditional proc. had the lowest ($18,917). The benchmarks were $25,282 (historical mean) and $25,418 (prior-year persistence).

The overall procedure's family selection is made on inner-validation person-pooled MSE in each outer-training partition, so a procedure that always selects one family reproduces that family's predictions. Pooled RMSE is dominated by a small number of very large expenditures, so RMSE differences of a few percent between families are within what heavy-tail sampling variation can produce and are not claims of superiority.

Families selected by the procedures in the five outer folds: traditional proc.: 0=ols, 1=ols, 2=ols, 3=ols, 4=ols; actuarial proc.: 0=tweedie, 1=tweedie, 2=tweedie, 3=tweedie, 4=tweedie; nonlinear proc.: 0=rf, 1=rf, 2=rf, 3=rf, 4=rf; overall proc.: 0=ols, 1=ols, 2=ols, 3=ols, 4=ols. A procedure that selects a single family in every fold coincides with that family's predictions.

Pooled RMSE: OLS $18,917, actuarial procedure $22,079, nonlinear procedure $21,157. Neither the actuarial nor the nonlinear procedure had a lower pooled RMSE than OLS in this development evaluation.

### Incremental value of prior year expenditure

Replacing the 35-variable policy (no prior-year expenditure information) with the 54-variable policy changed the pooled RMSE of the same predefined traditional procedure from $23,203 to $18,917 (18.5% relative improvement), with 5 of 5 outer folds favouring the 54-variable policy. This estimates the predictive value of access to expenditure information, not a causal effect of any feature.

### Actuarial vs linear

The nested actuarial procedure had pooled RMSE $22,079 against $18,917 for OLS (-16.7% relative improvement; negative means worse than OLS); MAE difference (OLS minus actuarial) -$202. The Tweedie and two-part families are reported standalone in the tables; ridge is a descriptive benchmark and was never substituted for OLS.

### Nonlinear vs actuarial

The nested nonlinear procedure had pooled RMSE $21,157 against $22,079 for the nested actuarial procedure (4.2% relative improvement; 5 of 5 folds favouring the nonlinear procedure). The original frozen comparison (gradient boosting against the traditional winner) is a separate descriptive sensitivity.

### Historical vs predictive ranking

At the top 5% capacity (k = 735), the nested overall conditional-mean ranking captured 29.0% of realized expenditure against 26.6% for ranking on prior-year expenditure and 46.7% for perfect hindsight (2.34 percentage points absolute improvement). This is a descriptive capture comparison; no capacity was optimized and nothing is interpreted as savings.

### Aggregate bias and calibration

Pooled observed over expected was 0.985 for the overall procedure. In the top 5% of predictions the mean prediction was $53,179 against a mean observed $50,462 (observed over expected 0.949); error by observed range reflects regression to the mean and is distinct from calibration by predicted group. No correction was fitted.

### Stability across panels

Panel-specific pooled RMSE of the overall procedure: HC-244 $17,935; HC-252 $19,678. The outer-fold results share training data and are not independent replicates.

### Heavy tail sensitivity

Negative raw predictions occurred for 7.7% of evaluated persons; clipping at zero changed the RMSE by -$9. The pooled RMSE, a squared-error metric on a heavy-tailed outcome, is highly sensitive to the largest expenditures; MAE, ranking and capture metrics are reported alongside for that reason.

### Feature policy sensitivity

Feature-policy sensitivities that completed: condition_flag_sensitivity, demographic_ablation, demographic_sensitivity, nominal_dollars, panel26_to_panel27, psu_grouped. Restricted-roster sensitivities (no random forest) are compared only with the primary result restricted alike; they are not full-roster comparisons.

The condition-flag policy carries an unresolved annual condition-flag information-timing question and is not promoted into the primary policy.

### Weighted performance

On the amended B/C population the equal-panel weighted RMSE of the overall procedure was $16,539 against $18,250 unweighted on the same rows. Models were fitted unweighted; weights are used only in evaluation and no variance is estimated.

### Grid boundary selections

Hyperparameters selected at a grid edge in every outer fold: hgb.max_leaf_nodes at the lowest grid value in every fold; rf.min_samples_leaf at the lowest grid value in every fold; ridge.alpha at the highest grid value in every fold; two_part.C at the lowest grid value in every fold. Grids were prespecified and are not expanded in response; an edge selection means the optimum may lie outside the prespecified range.

### Interpretability caveats

Individual OLS coefficients are not interpretable here: the prior-year expenditure columns are related by accounting identities (totals are sums of service and source components), so the design is nearly collinear (condition number about 2.5e+05 on standardized inputs; largest mean coefficient magnitude 5e+06 for RXEXPY1) and coefficients offset one another. Ridge shrank the coefficient norm to 0.19% of the OLS norm. Tree importances are impurity-based, favour continuous inputs and are not causal; no importance was used for feature selection.

### Computational tradeoffs

The primary run used 770 estimator fits in 833 s of compute; by family: hgb 223 s, ols 8 s, rf 524 s, ridge 1 s, tweedie 59 s, two_part 19 s.

### Phase 5 implications

A Phase 5 procedure should keep the household-grouped, person-pooled-MSE selection used here and treat it as a development result only: a further protocol step (human review) must decide what, if anything, is frozen for the sealed holdout, including whether the confirmatory family is expanded.

Predictive distributions, calibration development and portfolio simulation were not performed and remain reserved for Phase 5 after review. Probability of exceeding thresholds should come from dedicated distributional models; the conditional means here are not probabilities.

MEPS total expenditure is not employer- or insurer-paid claims; any employer interpretation requires an explicit mapping assumption in Phase 5.

## 16. Limitations and deferred work

- All results are development cross-validation on two panels (HC-244, HC-252); the household-grouped folds do not respect shared PSUs, so out-of-fold estimates are optimistic about between-fold independence and carry selection bias. No survey-design variance is estimated; an ordinary household bootstrap would not be a complete complex-survey variance estimator.
- H1-H3 are not confirmed and H4 is not confirmatory. The confirmatory family was not expanded; the nested nonlinear/actuarial and same-class H1 definitions follow amendment 002.
- Pooled RMSE is dominated by a small number of very large expenditures; differences of a few percent are within heavy-tail noise.
- The eight- versus ten-source expenditure reconciliation remains unresolved; rounding is only a possible explanation and official values are unchanged.
- The annual condition-flag information timing is unresolved; the condition-flag policy is a sensitivity only.
- Restricted-roster sensitivities exclude random forest by prespecified, cost-based rule and are comparable only with the matched restricted primary.
- Synthetic validation does not prove validity for the MEPS population; MEPS total expenditure is not insurer-paid claims or employer liability.
- Permutation importance was deferred (optional and bounded by the budget).
- No license is assigned to MEPS data; no data, person-level prediction or model is committed.


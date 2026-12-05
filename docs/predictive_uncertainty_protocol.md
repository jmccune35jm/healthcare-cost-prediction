# Predictive Uncertainty Protocol (Phase 5B)

Protocol `predictive-uncertainty-protocol-v1` — status **FROZEN**; digest `30f86187d6189d785392cb93e3de6f91162095e0a124f3b1793fb275ae15686e`.

This document is rendered from `configs/predictive_uncertainty_protocol_v1.json`; the JSON is authoritative. Development data (HC-244, HC-252) only; HC-257 stays sealed.

## 1. Objectives

| id | quantity | phase |
| --- | --- | --- |
| A | conditional mean E[Y|X] | 5 (Phase 4 procedures; unchanged) |
| B | calibration of the conditional mean | 5 |
| C | positive-expenditure probability P(Y>0|X) | 5 |
| D | positive-expenditure severity E[Y|Y>0,X] | 5 |
| E | high-cost exceedance probability P(Y>=t|X) | 5 |
| F | individual predictive intervals | 5 |
| G | full conditional predictive distributions | 5 |
| H | aggregate predictive distributions | 6 (prohibited here) |

A conditional mean is not a probability and an individual predictive interval is not a confidence interval for the mean.

## 2. Prohibitions

- opening, extracting, parsing, inspecting or summarizing HC-257 (sealed holdout)
- final holdout evaluation or any holdout feature pipeline
- aggregate portfolio simulation, dependence models or stop-loss pricing (Phase 6)
- modifying the 11 frozen Phase 4 procedure modules, the Phase 3 code-locked files, research-spec-v1, amendments 001/002, the frozen model-development protocol
- overwriting any Phase 4 artifact or prediction
- committing person-level records, identifiers, predictions, fold membership or serialized models
- any remote, push, paid API, cloud service, employer data or protected health information
- claims that a predictive interval is a confidence interval for the mean, that a conditional mean is a probability, or that an individual quantile or expected shortfall sums to an aggregate risk measure

## 3. Mean candidates (objective A)

- **families**: ["ols", "ridge", "two_part", "tweedie", "rf", "hgb"]
- **grids**: no Phase 4 grid is expanded; grid-edge selections remain documented limitations
- **primary**: original frozen conditional-mean procedure (full-development selection: OLS) remains primary; H1-H3 preserved; H4 descriptive
- **reuse**: Phase 4 selected configuration (chosen inside each outer-training partition) and Phase 4 outer-refit predictions are reused; Phase 4 artifacts are read, never written
- **ridge**: approved additional stabilized candidate; does not replace OLS or the H2 comparator

## 4. Mean calibration (objective B)

- **candidates**: identity, multiplicative, affine, isotonic
- **affine**: g(p) = max(a + b p, 0), b >= 0 (monotone); constant mean when the least-squares slope is negative
- **identity**: g(p) = max(p, 0); mandatory comparator
- **isotonic**: pool-adjacent-violators monotone regression clipped at 0
- **multiplicative**: g(p) = c p, c = sum(y)/sum(p); identity (flagged) when sum(p) <= 0; a zero aggregate calibrated prediction is therefore impossible unless every base prediction is zero
- **selection objective**: person-pooled mean squared error of the 3-fold (inner fold ids, household groups) cross-validated calibrated cross-fitted training predictions
- **identity tolerance**: 0.01
- **tie rule**: relative 1e-6, simpler candidate wins (identity < multiplicative < affine < isotonic)

Leakage-safe architecture:

1. per outer fold: re-fit the Phase 4 selected configuration on the three inner-training folds of the outer-training rows (same seeds and preprocessing as Phase 4) to obtain cross-fitted training predictions
2. integrity check: the pooled MSE of the cross-fitted predictions must reproduce the stored Phase 4 inner selection score
3. fit every calibrator on (cross-fitted prediction, outcome) of training rows only; select by 3-fold cross-validated MSE with the identity tolerance
4. apply to the stored Phase 4 outer-refit prediction of the untouched evaluation fold
5. uncalibrated predictions are preserved; calibrated candidates are separate from H1-H3

Documented difference: cross-fitted predictions come from models trained on two thirds of the outer-training rows, evaluation predictions from the full refit; the distributional difference is recorded per unit.
Stacking caveat: calibrator fits on cross-fitted predictions are not fully independent across rows because each row's model trained on the other inner folds.

## 5. Distributional candidates (objectives C, D, E, F, G)

### D1_two_part_gamma
- **dispersion**: Pearson sum((y - mu)^2 / mu^2) / (n_positive - p) on training positives
- **hyperparameters**: Phase 4 two-part configuration (C, alpha) selected in the same outer-training partition is carried forward
- **law**: P(Y>0|x) logistic; Y|Y>0,x ~ Gamma(shape 1/phi, scale mu(x) phi)
- **mean**: E[Y|x] = P(Y>0|x) mu(x)

### D2_two_part_lognormal
- **dispersion**: residual variance of log y on training positives with ridge effective df
- **hyperparameters**: {"ridge_alpha_grid": [100.0, 10.0, 1.0]}
- **law**: P(Y>0|x) logistic (carried C); log Y|Y>0,x ~ Normal(m(x), sigma^2), m ridge regression on log y
- **mean**: E[Y|Y>0,x] = exp(m + sigma^2/2) (explicit retransformation; exp(m) is the median, not the mean)
- **selection_objective**: inner 3-fold mean CRPS of the two-part log-normal predictive distribution

### D3_tweedie_cpg
- **dispersion**: Pearson sum((y - mu)^2 / mu^power) / (n - p) on training rows
- **hyperparameters**: Phase 4 Tweedie configuration (power, alpha) selected in the same outer-training partition is carried forward
- **law**: compound Poisson-Gamma: N~Poisson(lambda), Y=sum of N Gamma(alpha, gamma); lambda=mu^(2-p)/(phi(2-p)), alpha=(2-p)/(p-1), gamma=phi(p-1)mu^(p-1); 1<p<2
- **numerics**: count distribution truncated where the Poisson tail is below 1e-13; at most 400 terms, otherwise the unit fails (no fallback)
- **properties**: P(Y=0)=exp(-lambda), E[Y]=mu, Var[Y]=phi mu^p

### D4_hgb_quantile
- **crossing_rule**: each row of predicted quantiles is sorted (monotone rearrangement) and clipped at zero; the share of rows needing repair is recorded
- **fixed**: {"early_stopping": false, "l2_regularization": 1.0, "learning_rate": 0.05, "loss": "quantile", "max_bins": 255, "min_samples_leaf": 50, "preprocessing_kind": "tree"}
- **grid**: [{"id": "q_leaves4_iter100", "max_iter": 100, "max_leaf_nodes": 4}, {"id": "q_leaves8_iter200", "max_iter": 200, "max_leaf_nodes": 8}]
- **interpolation**: linear in the level between predicted levels; no tail model: levels outside [0.05, 0.99] are undefined
- **intervals**: central intervals available only at [0.5, 0.8, 0.9] (95% needs the 0.025 and 0.975 levels, which the specified level set does not contain)
- **law**: gradient-boosting quantile regression, one model per level; an INCOMPLETE distribution (no CDF, mean, CRPS or exceedance probability)
- **levels**: [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
- **selection_objective**: inner 3-fold mean pinball loss averaged over the eight quantile levels

### Baselines

- **B0_training_marginal**: empirical distribution of the training outcomes (unconditional)
- **B1_prior_year_group_empirical**: empirical distribution of training outcomes within prior-year expenditure groups with edges [0.0, 500.0, 2000.0, 10000.0] (0 | (0,500] | (500,2000] | (2000,10000] | >10000); no fitted parameters

### Coherence checks

- nonnegative support and mass at zero in [0,1]
- valid probabilities and monotone CDF / quantile function
- finite means and variances
- closed-form quantities agree with independent numerical integration and simulation
- E[Y|X] = P(Y>0|X) E[Y|Y>0,X] for two-part models
- carried-forward models reproduce the Phase 4 mean prediction

Failure policy: a failed fit, non-finite or invalid parameter, or an over-long compound Poisson sum fails the unit with a recorded reason; no historical-mean or other fallback; failures are reported.
Numerical safeguards: {"max_poisson_terms": 400, "poisson_tail": 1e-13, "probability_floor_in_logs": 1e-12, "quantile_bisection_steps": 80, "quantile_level_domain": "[0, 1)"}.

## 6. Scoring and intervals

- **primary proper rule**: CRPS of the mixed predictive distribution (computed in closed form; checked against quadrature)
- **secondary proper rule**: log score on the mixed reference measure (counting mass at zero + Lebesgue), probabilities floored at 1e-12
- **point/calibration**: RMSE, MAE, bias, aggregate ratio, calibration slope and intercept, decile calibration (cells < 11 suppressed)
- **intervals**: {"conformal": "not performed: household/PSU dependence and the survey design make exchangeability assumptions unsafe; deferred and disclosed", "coverage_groups": ["predicted-mean quintiles (pooled out-of-fold)", "prior-year expenditure groups (edges [0.0, 500.0, 2000.0, 10000.0])", "panel", "supported audit-only demographic groups (groups below 100 persons suppressed)"], "definition": "central interval [Q(alpha/2), Q(1-alpha/2)] with lower-quantile convention Q(u)=inf{y: F(y)>=u}; with an atom at zero the lower bound is 0 when alpha/2 <= P(Y=0); coverage counts y in [lower, upper] inclusive", "interpretation": "predictive intervals for an individual outcome, not confidence intervals for a mean", "levels": [0.5, 0.8, 0.9, 0.95], "scores": ["marginal coverage", "mean and median width", "lower and upper miss rates", "Gneiting-Raftery interval score", "share of zero-width intervals"]}
- **pinball**: mean pinball loss at every level at levels [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]

## 7. High-cost probabilities (objective E)

- **baselines**: ["constant training prevalence", "prior-year expenditure ranking (discrimination only)", "conditional-mean prediction ranking (discrimination only)"]
- **event**: Y >= t; for a distribution with no atom at t > 0 the strict and inclusive definitions give the same model probability; realised ties at exactly t are counted and disclosed
- **no_dedicated_classifiers**: True
- **scores**: ["prevalence", "mean predicted probability", "observed over expected", "Brier", "log loss", "ROC-AUC", "average precision", "reliability groups", "precision/recall/lift at flagged fractions [0.01, 0.05, 0.1]"]
- **sparse_event_safeguards**: events < 11 suppressed; reliability bins merged until each has >= 11 events and >= 11 non-events; pooled out-of-fold evaluation reported alongside per-panel
- **thresholds_constant_2024_dollars**: [25000.0, 50000.0, 100000.0]
- **training_percentile_threshold**: 0.95

## 8. Individual tail-risk diagnostics

- **evaluation**: exceedance rate; upper pinball; exceedance-identity backtest E[(Y-q)+|x] = (1-a)(ES-q), averaged over persons; no conditioning on realised outcomes
- **expected_shortfall_definition**: individual conditional ES_a = (1/(1-a)) int_a^1 Q(u) du (integrated-quantile definition, valid with an atom at zero)
- **expected_shortfall_levels**: [0.95, 0.99]
- **levels**: [0.9, 0.95, 0.99]
- **not_done**: no extreme-value-theory model; individual quantiles and ES are never summed to an aggregate risk measure

## 9. Scenarios and sensitivities

- **primary**: primary development evaluation (household 5-fold nested)
- **psu_grouped**: sensitivity: PSU-grouped folds (restricted roster)
- **panel26_to_panel27**: sensitivity: every decision on Panel 26 only, evaluated on Panel 27
- **full_development**: post-evaluation full-development candidates (in-sample, not evidence)
- **weighted_descriptive_evaluation**: survey-weighted descriptive summaries of stored primary out-of-fold results on the amended B/C population with equal-panel weighting; no refit

Folds: Phase 4 folds reused unchanged: household outer folds (seed 2026120201), inner folds (seed 20261202010 + outer), PSU-grouped and Panel 26 -> 27 schemes, full-development scheme (inner seed base + 5).

## 10. Budget and execution

- planning target: [60, 90] minutes; estimated total **1098 model fits, 17.1 minutes** (from Phase 4B recorded cost per fit)
  - full_development: 10 units, ~94 fits, ~1.5 min
  - panel26_to_panel27: 10 units, ~94 fits, ~1.5 min
  - primary: 50 units, ~470 fits, ~7.4 min
  - psu_grouped: 40 units, ~440 fits, ~6.7 min
- run order: primary, full_development, psu_grouped, panel26_to_panel27
- if a wall-clock budget is reached the executor stops between units and the same command resumes; a sensitivity scenario may be deferred and is then reported as deferred
- no grid, level, tolerance or candidate is changed because of time

## 11. Artifacts, reproducibility, disclosure

- **committed**: aggregate reports and figures only; no person-level predictions, identifiers, fold membership, individual distributions or serialized models
- **context**: protocol, specification, amendments, Phase 4 protocol and context digest, dataset hash, feature-policy digest, fold digest, procedure code digest, lock hash, seeds
- **files**: ["unit.json (aggregate)", "arrays.npz (evaluation rows and parameters)", "receipt.json (checksums + context digest, written last, atomic)"]
- **location**: artifacts/uncertainty_runs/<run_id>/<scenario>/outer<k>/<unit>/ (git-ignored)
- **manifest**: append-only hash-chained started/finished records; reconstruction never overwrites
- **reproducibility**: {"cross_platform_relative_tolerance": 1e-06, "same_machine_relative_tolerance": 1e-08, "seeds": {"bootstrap": 2026120506, "model": 2026120505}, "threads": 2, "workers": 2}
- **disclosure**: {"min_cell": 11, "rules": "cells below 11 suppressed; no maxima; no quantile above the 99th percentile; no individual-level distributions"}
- **uncertainty quantification**: {"bootstrap": "paired household resampling of score differences, 500 draws, seed 2026120506; descriptive only (ordinary household bootstrap is not a complete complex-survey variance estimator)", "weights": "survey weights used only for descriptive evaluation, never for fitting"}

## 12. Phase 6 interface and requirements

- **complete_distributions**: ["D1_two_part_gamma", "D2_two_part_lognormal", "D3_tweedie_cpg"]
- **methods**: ["mean", "variance", "p_zero", "cdf", "quantile", "exceed_prob", "expected_excess", "sample"]
- **quantile_model**: provides quantiles at its levels only (incomplete)
- **requirements_for_phase6**: ["a dependence model across persons (households, plans, common shocks) is required; independent sampling of individual distributions understates aggregate variance", "claims-versus-total-expenditure bridge for any insurer or employer layer", "tail extrapolation beyond the 99th percentile for stop-loss attachment points", "separate holdout protocol before any final evaluation"]

## 13. Interpretation limits

- development-only, nested out-of-fold evidence; no confirmatory claim
- no claim of savings, employer claims, guarantee or pricing
- dispersion is constant (Gamma, Tweedie) or homoscedastic on the log scale (log-normal): conditional heteroscedasticity beyond the mean model is not modelled
- comparisons among calibration candidates and distributions on the same outer folds are selection-affected once any is chosen; Phase 4 selections of configurations remain selection-affected relative to them only through carried-forward hyperparameters chosen inside each training partition

## 14. Synthetic validation and code reference

- synthetic validation passed: **True** (40 checks); synthetic validation checks mechanics, nesting and coherence; it does not prove validity for the MEPS population
- procedure code digest: `1516f9e45e7ad6333def160623dd588620a255c2526f58b62eb0b19da2b069d2`
  - `calibration.py`: `5245bae117bd72165e9f1f016e96906cd6c6b278ddc2e3b01637ed1c986f13f4`
  - `dists.py`: `575d9bade89cc65d520afdd0fa0eff5facfb5f5aefd7bb95fb80fb5d24beb6a2`
  - `fitters.py`: `b3e6d0b83562df9cd502f57cf250c3a8022a43436965c1f2853cb97d966742c5`
  - `nested.py`: `4aaa3632383c218921446353770e5a6e7795af75aa8d1a3c799e721a3e3f4123`
  - `scoring.py`: `d4e4a852626324bd9095cf988e2329e830ea368548cd886ee2b790eed76c8769`
  - `spec.py`: `bb90a9e7d9478b5f858cbd9da5e9d446e234adee1d542963d6aface53a7bcec3`

Parent governance: {"amendment_001_digest_sha256": "d47fe154ec96d8183c930a66d6a163d1751785b063f170ac47fb6b8fd1d8d74f", "amendment_002_digest_sha256": "c5edc7fb6bcf71009a84f496eee7c27691b1cb66894399a188a3753f90365f2a", "model_development_protocol_digest_sha256": "fe5f63cdd1f806501cd3edbffc92066608a0eed0bbc015f003cef6028db30f2e", "model_development_protocol_tag": "model-development-protocol-v1", "ols_stability_protocol_digest_sha256": "ddb84e67a35aa8f2110ada43326904939be721914554d5dd8f93d85d6e9a0947", "ols_stability_results_sha256": "ce83ef285632f3c7912bbc5737236a564127e0ee5ed3a6d73abc457ef65a85a6", "phase4b_checkpoint": "7180800", "research_specification_digest_sha256": "114f2a421ac0683a26de3322962b7c5978ca82485ec3d811aaa673cccc380846", "research_specification_tag": "research-spec-v1"}

## 15. Freeze record

{"frozen_on": "2026-12-05", "proposed_protocol_digest_sha256": "7adfc6926c61ae6cd79f7b563496e10644fadb8364917a2d594af09caacb2267", "signature": "none (no signing key configured; the tag is an ordinary annotated tag)", "tag": "predictive-uncertainty-protocol-v1"}


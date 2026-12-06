# Financial Risk Protocol (Phase 6)

Protocol `financial-risk-protocol-v1` — status **FROZEN**; digest `724a3996dad739b1d5645158b33e643f66f2b709d5b9221eb8abe9632a8ac37e`.

This document is rendered from `configs/financial_risk_protocol_v1.json`; the JSON is authoritative. Development data (HC-244, HC-252) only; HC-257 stays sealed.

## 1. Scope and prohibitions

- holdout: HC-257 stays sealed; no holdout feature pipeline exists; access is default-deny
- phase_6: development-only (HC-244, HC-252) aggregate financial risk simulation after this protocol is frozen and a separate authorization file naming its digest (configs/phase6_authorization.json)

Prohibited:

- opening, extracting, parsing, inspecting or summarizing HC-257 (sealed holdout)
- final holdout evaluation, a holdout feature pipeline, or beginning Phase 7
- modifying the frozen Phase 4 procedure modules, the Phase 3 code-locked files, research-spec-v1, amendments 001/002, the frozen model-development protocol, the frozen predictive-uncertainty protocol or its six procedure modules
- overwriting any Phase 4 or Phase 5 artifact or prediction; moving or deleting an existing tag
- committing person-level records, identifiers, populations, memberships, predictions, models or arrays; reports hold aggregates only
- any remote, push, paid API, cloud service, employer data or protected health information
- estimating aggregate VaR or ES by summing individual VaR or ES values
- selecting a distribution, scenario, perturbation or model after seeing which is favourable, capping or flooring expenditures, or reducing replication counts or scenarios silently
- claims of commercial pricing validity, employer savings, recommended funding amounts, stop-loss premiums, or that hypothetical stress scenarios are probabilities or forecasts
- claims that total expenditure is insurer-paid claims or employer liability, that survey-weighted national estimates are employer portfolios, that the household bootstrap is a complete complex-survey variance estimator, or that a Monte Carlo range is a confidence interval

## 2. Interpretation

- **currency**: constant 2024 dollars
- **expenditure**: MEPS total expenditure is not employer-paid or insurer-paid claims
- **population**: development persons are not an employer group; survey-weighted national estimates are not hypothetical employer portfolios
- **simulation**: simulation is not observed out-of-sample performance; it describes the fitted models under stated assumptions

Freeze placement: The Phase 6 prompt places the freeze in 6A and the synthetic validation in 6B. The procedure modules were drafted before the freeze and the freeze digest binds their final bytes, so the freeze follows the synthetic validation of those exact modules. No empirical aggregate simulation, anchoring evaluation, dependence estimation or refit on development data had been run at the freeze; the Phase 5 reconciliation (a reading of accepted Phase 5 results) preceded it and is bound by hash.

## 3. Estimands

- **A — expected expenditure of a fixed hypothetical population**: E[S] = sum of the individual model means (analytic) for a fixed, common population of development persons. reported for every population size, model and anchor.
- **B — conditional aggregate predictive uncertainty**: distribution of S = sum Y_i given the fitted conditional distributions and the stated dependence, for the fixed population (Monte Carlo). primary simulated object.
- **C — population-composition uncertainty**: variation of aggregate functionals over household-preserving random compositions of the same size. composition resampling sensitivity (analytic independence functionals).
- **D — parameter and model uncertainty**: variation of aggregate functionals over household-bootstrap refits of the D2 model, and across model families. bounded refit sensitivity; model-family comparison; conditional on hyperparameters.
- **E — systematic shocks**: common level and common-factor changes applied to every person. hypothetical stress scenarios (not forecasts); not estimated from data.
- **F — survey sampling uncertainty**: design-based variability of national MEPS estimates. NOT estimated: development persons are not an employer group and MEPS weights are not used in simulation.
- **G — hypothetical excess exposure**: L_i = max(Y_i - A, 0) per person above fixed dollar attachments, and aggregate attachments on S. mathematical exposure measure, not a stop-loss premium; no loads.

## 4. Model roles

- **b1_interface_verified**: B1 provides a complete sampling interface (resampling from group pools, lower-quantile inverse, analytic moments and excess) validated against scoring.GroupedEmpirical in the synthetic validation
- **d4**: quantile-only comparator: no complete distribution is constructed from its finite quantile set
- **distribution_source**: full-development refits of Phase 5 (phase5_run1), evaluated on every development row; B1/B0 are the empirical prior-year-group and unconditional distributions of all development outcomes
- **excluded_from_aggregation**: {"D3_tweedie_cpg": "severe zero-mass misspecification (the implied P(Y=0) is far above the observed zero share; see reports/phase5_reconciliation.md); an empirical misspecification, not an implementation defect; historical results retained; power grid not widened; not refitted", "D4_hgb_quantile": "quantile-only comparator: no complete distribution is constructed from its finite quantile set"}
- **hypotheses**: H1-H3 (Phase 4 primary hypotheses) are preserved unchanged and untouched by Phase 6; H4 remains descriptive
- **mean_anchored_sensitivities**: {"D1_ols": "mean-anchored sensitivity: D1 rescaled to original OLS predictions", "D1_ridge": "mean-anchored sensitivity: D1 rescaled to original ridge predictions", "D2_ols": "mean-anchored sensitivity: D2 rescaled to original OLS predictions", "D2_ridge": "mean-anchored sensitivity: D2 rescaled to original ridge predictions"}
- **mean_models**: {"note": "OLS and ridge are never merged or substituted for one another; neither is calibrated here", "original_ols": "primary mean predictor (Phase 4); the anchor for the OLS anchored sensitivities", "ridge": "separately identified stabilized mean candidate; the anchor for the ridge anchored sensitivities"}
- **native**: {"B0": "additional baseline: unconditional empirical distribution", "B1": "mandatory baseline: prior-year grouped empirical distribution", "D1": "alternative distributional candidate (two-part Gamma, native)", "D2": "primary complete distributional candidate (two-part log-normal, native)"}

## 5. Populations

- **common_composition**: one fixed population per size (seed words POPULATION_SEED, N) shared by every core unit of that size, so models, dependence structures and shocks are compared on identical persons
- **dollars**: constant 2024 dollars; total expenditure is not insurer-paid claims or employer liability
- **household_preserving**: households are never split; a household that would overshoot the target is skipped; the realized size is recorded (it may fall short of the target by less than the largest household)
- **membership_records**: kept in memory only; never written to a committed file
- **rule**: household_preserving_greedy_fill_without_replacement
- **seeds**: {"population": 2026120601}
- **sizes**: [100, 500, 1000, 5000, 10000]
- **source**: development persons of HC-244 and HC-252 (cohort A) with their covariates; a sampled MEPS person set is not an employer group

## 6. Independent reference

- **check**: E[S] equals the sum of the individual means and Var(S) the sum of the individual variances under independence; verified analytically and by Monte Carlo (within 5 standard errors, 8% on the variance) in every independent unit
- **statistics**: ["mean", "standard deviation", "coefficient of variation", "median", "selected quantiles", "VaR at 95% and 99%", "ES at 95% and 99%", "per-person average and its uncertainty"]

## 7. Mean-distribution reconciliation (anchoring)

- **bootstrap**: household-cluster bootstrap of the relative CRPS change, 200 draws, seed ANCHOR_BOOTSTRAP_SEED
- **construction_a**: native D1/D2: the aggregate mean is exactly the sum of the conditional means of the distribution
- **construction_b**: mean-anchored sensitivity
- **criteria**: {"AC1_crps": "pooled CRPS may exceed the native construction of the same family by at most 2.0% (relative)", "AC1_max_relative_increase": 0.02, "AC2_coverage": "|coverage of the 90% central interval - 0.90| may exceed the native value by at most 0.02 (absolute)", "AC2_max_absolute_increase": 0.02, "AC3_mean_accuracy": "pooled RMSE of the implied mean must not exceed that of the native construction", "AC4_max_absolute_difference": 0.01, "AC4_zero_mass": "|mean predicted P(Y>0) - observed share positive| must be at most 0.01", "AC5_excess": "at 50,000 and 100,000 the |log(observed/expected excess)| may exceed the native value by at most log(1.25)", "AC5_max_log_increase": 0.22314355131420976, "evaluation": "primary household-grouped nested out-of-fold evaluation (phase5_run1 primary), pooled", "event_calibration_definition": "O/E = observed event count divided by the sum of predicted probabilities; <1 means the model OVERpredicts the events", "excess_calibration_definition": "sum over persons of (y - A)+ divided by the sum over persons of E[(Y - A)+ | x]; >1 means the model understates excess", "outcome": "all five pass -> 'eligible for human promotion review (not promoted)'; otherwise 'retained as a model-risk sensitivity only'", "primary_distribution_unchanged": "D2 native remains the primary distribution regardless of the outcome"}
- **interval_levels**: [0.5, 0.8, 0.9, 0.95]
- **promotion**: no construction is promoted automatically; passing all criteria only marks it eligible for human promotion review
- **rules**: {"coherence_check": "E[Y] equals target' for every anchored person to relative 1e-9, P(Y>=0)=1", "construction": "Y = B a Z with B ~ Bernoulli(p), a = target / (p E[Z]); for the lognormal severity m' = m + log a (sigma unchanged), for the Gamma severity scale' = a scale (shape unchanged)", "denominator_floor": 1e-09, "denominator_rule": "if p E[Z] <= 1e-9 or any quantity is non-finite while target' > 0, the person keeps the native distribution (flagged, counted, never silently repaired); a share of such persons above 0.5% marks the construction as 'anchoring not reliable'", "extreme_scale_factors": "reported (quantiles of a, shares a > 10 and a < 0.1), never capped", "negative_or_zero_target": "target' = max(target, 0); a target' of exactly 0 gives a point mass at zero (P(Y=0)=1) and the positive-expenditure probability is NOT preserved for those persons; the share of such persons is reported", "no_arbitrary_floor": "no positive floor is imposed on targets or scale factors", "reported_changes": ["predictive variance", "P(Y>t) tail probabilities", "expected excess", "aggregate mean"], "target_predictions": "original (uncalibrated) OLS and ridge predictions of the full-development refit; Phase 5 calibrated predictions are not used"}
- **thresholds**: [25000.0, 50000.0, 100000.0, 250000.0]

## 8. Household dependence

- **estimation**: {"bootstrap": "household-cluster bootstrap, 500 draws; 95% percentile interval of the replicate-averaged estimator", "bootstrap_draws": 500, "data": "primary household-grouped nested out-of-fold predictive distributions D2 (primary) and D1 (sensitivity) of phase5_run1; every household lies in one outer fold", "estimator": "one-way analysis-of-variance intraclass correlation of z with households as clusters (unbalanced design), averaged over randomization replicates", "latent_vs_pearson": "the latent correlation is not the Pearson correlation of expenditures; the Pearson correlation of simulated within-household pairs is reported separately", "max_interval_width": 0.1, "min_multi_member_households": 500, "psd": "equicorrelation within household blocks: eigenvalues 1 + (m-1) rho and 1 - rho, positive definite for 0 <= rho < 1 (verified numerically)", "randomization_replicates": 10, "residual": "randomized probability integral transform V = F(y-) + W (F(y) - F(y-)), W ~ Uniform(0,1) independent of everything; at y = 0 this is uniform on (0, P0); V clipped to [1e-12, 1-1e-12]; latent z = Phi^-1(V)", "scope": "household dependence only; employer-plan correlation is not inferred from households or survey PSUs", "support_rule": "supported if at least 500 households have two or more evaluated members and the bootstrap 95% interval is no wider than 0.10; otherwise the labelled fallback latent correlation is used", "used_value": "max(estimate, 0) of the primary D2 estimate, applied identically to D1, B1 (identical dependence across models)", "zero_atoms": "randomization inside the atom loses pair information, so the estimate is attenuated for persons with zero expenditure; the attenuation at the observed zero share is measured in synthetic validation and disclosed (no correction is applied)"}
- **fallback_latent_correlation**: 0.1
- **hypothetical_latent_correlation**: 0.3
- **model**: latent Gaussian copula with one shared factor per household: z_i = sqrt(rho) f_h + sqrt(1 - rho) e_i, u_i = Phi(z_i), Y_i = Q_i(u_i); every marginal is preserved exactly and the correlation matrix is block equicorrelation (positive definite for 0 <= rho < 1)
- **no_extrapolation**: household dependence says nothing about employer-plan correlation; PSUs are not employer groups
- **scenarios**: {"hh_hat": "household latent-Gaussian-copula, latent correlation estimated from development out-of-fold residuals (or the labelled fallback)", "hh_hyp": "household latent-Gaussian-copula with hypothetical latent correlation 0.3", "indep": "independent expenditures (reference assumption, not an empirical description)"}
- **validation**: recovery, attenuation by zero atoms, closed-form variance and the latent-versus-Pearson distinction are validated synthetically

## 9. Systematic shocks

- **common_factor**: {"definition": "Y -> M Y with M = exp(tau G - tau^2 / 2), G ~ N(0,1) common to the population within a replication", "mean_preserving": true, "tau_source": "hypothetical stress values; a common-shock distribution is not estimated from two years of data", "taus": [0.05, 0.1], "variance": "Var(MS) = exp(tau^2)(Var(S) + E[S]^2) - E[S]^2 for independent S"}
- **computation**: derived scenarios reuse the draws of their unit; analytic expected excess is reported for level and tail scenarios, none exists for the factor scenario
- **double_counting**: a derived scenario is a transformation of the same draws, never a sum of independent shocks; level shocks and the factor are not combined; shocks are not added to a dependence structure that already represents them
- **level**: {"definition": "Y -> (1 + s) Y applied identically to every person and replication; stress scenarios, not forecasts; the mean scales by 1 + s, the coefficient of variation is unchanged", "values": [0.0, 0.05, 0.1, 0.2]}
- **tail_stress**: {"definition": "Y -> min(Y, t0) + kappa (Y - t0)+ : a hypothetical upper-tail severity transformation that CHANGES the mean (disclosed in every table); not a forecast; applied only to the independent D1 and D2 units", "kappas": [1.25, 1.5], "threshold": 50000.0}

## 10. Aggregate measures and diversification

- **diversification**: CV(S) and per-person risk by population size under independent, household-dependent and shocked scenarios; CV proportional to 1/sqrt(N) is verified for independent homogeneous cases only; heterogeneity (dominant persons) and systematic dependence keep relative risk from vanishing, and the share of the aggregate carried by the largest single expenditure is reported
- **es_convention**: integrated-quantile ES_a = (1/(1-a)) int_a^1 Q(u) du, exact with ties and atoms; matches financial_risk.measures
- **levels**: {"es": [0.95, 0.99], "var": [0.95, 0.99]}
- **max_quantile_level**: 0.99
- **never**: aggregate VaR/ES are computed from the simulated aggregate, never by summing individual VaR or ES
- **quantiles**: [0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
- **statistics**: ["mean", "standard deviation", "coefficient of variation", "median", "selected quantiles", "VaR at 95% and 99%", "ES at 95% and 99%", "per-person average and its uncertainty"]
- **var_convention**: VaR_a(S) = inf{x : F(x) >= a} (lower quantile) of the simulated aggregate

## 11. Budgets

- **external**: a common externally specified budget: (1 + m) times the observed total expenditure of the same persons (model-free reference), so models are compared against one number
- **model_implied**: {"definition": "B = (1 + m) E[S] with E[S] the model-implied expected aggregate of the same population and model", "margins": [0.0, 0.05, 0.1, 0.15, 0.2], "statistics": ["P(S > B)", "E[(S - B)+]", "E[(S - B)+ | S > B]"]}
- **not**: these are budget-exceedance diagnostics for hypothetical populations; they are not recommended funding amounts

## 12. Individual and aggregate attachments

- **aggregate**: {"definition": "G(B) = max(S - B, 0) at B = f E[S]", "fractions": [1.1, 1.2, 1.25, 1.5], "order_of_operations": "aggregate attachments apply to the total S before any individual excess removal; a combined structure (aggregate protection on the retained R) is not evaluated"}
- **individual**: {"attachments": [25000.0, 50000.0, 100000.0, 250000.0], "definition": "L_i = max(Y_i - A, 0); R = sum min(Y_i, A); identity S = R + L verified in every replication to relative 1e-9", "exploratory": 250000.0, "not": "expected excess is a mathematical exposure measure, not a stop-loss premium; no loads, expenses, trend, taxes or reinsurance are added", "statistics": ["expected number of persons exceeding A", "P(at least one exceedance)", "E[L], SD(L), VaR and ES of L", "expected retained R and excess share of the total", "excess per person and per exceedance", "analytic versus Monte Carlo expected excess"]}
- **tail**: the 250,000 attachment is exploratory because tail extrapolation beyond the 99th percentile of the development data is unvalidated

## 13. Tail and model risk

- **comparison**: D2, D1 and B1 under identical populations, dependence and replications; the range across models is a model-risk range, not a confidence interval
- **mean_changing_transformations**: disclosed wherever they occur (tail stress, anchoring)
- **native_tails**: preserved: the Gamma and log-normal positive parts are used as fitted; no cap, floor or transformation of expenditures
- **phase5_finding**: the Phase 5 reconciliation shows that D1 and D2 overstate expected excess above fixed dollar attachments in out-of-fold evaluation (D2 most); Phase 6 reports this as model risk next to every excess result and does not adjust the primary distribution
- **selection**: no distribution is selected or discarded by the size of the risk it produces

## 14. Parameter and composition uncertainty

- **parameter**: {"deferral_rule": "if the wall-clock budget is reached the refit sensitivity is reported as deferred (primary intervals then stay conditional on fitted parameters)", "functionals": "analytic (independence) expected aggregate expenditure, aggregate standard deviation and aggregate expected excess at 50,000 and 100,000 for the common populations N=1000 and N=5000, evaluated per refit", "method": "household-cluster nonparametric bootstrap refit of the D2 two-part model (logistic and ridge on log y) on full-development rows; hyperparameters (logistic C, ridge alpha) held at their Phase 5 full-development selections; each refit predicts every development row", "not_included": "uncertainty of hyperparameter selection and of the Phase 4 mean model; the bootstrap of fixed predictions is not parameter uncertainty and is not used", "refits": 40, "resampling_unit": "household"}
- **composition**: {"compositions": 300, "functionals": "expected aggregate expenditure per person, aggregate standard deviation per person, aggregate expected excess per person at 50,000 and 100,000", "method": "household-preserving resampling of populations: independent seeded random household orders, greedy fill without replacement, analytic independence functionals of the native D2 full-development distributions", "not_combined": "composition spread is a separate object from within-population predictive uncertainty and is never added to a simulation interval", "pool_limit": "the development pool has about 14.7 thousand persons: populations of 5,000 draw about a third of it and of 10,000 about two thirds, so composition replicates overlap heavily and composition spread understates what an independent population source would show; N = 10,000 is therefore not evaluated; composition spread is a lower bound for heterogeneity of populations of that size", "psu_aware": "not evaluated (no valid design-based method is available here)", "sizes": [500, 1000, 5000], "survey_sampling_uncertainty": "not estimated (estimand F)"}

## 15. Monte Carlo precision

- **analytic_checks**: Monte Carlo means are compared with analytic means within 5 standard errors where analytic values exist
- **block_reps**: 500
- **chunk_elements**: 5000000
- **convergence_rule**: {"es99_relative_se": 0.02, "evaluated_on": "aggregate expenditure S of the base scenario", "var99_relative_se": 0.015}
- **extension_reps**: 20000
- **max_reps_by_size**: {"100": 200000, "1000": 200000, "10000": 40000, "500": 200000, "5000": 60000}
- **mc_error_vs_predictive_uncertainty**: Monte Carlo standard errors describe simulation noise only; they are never reported as predictive uncertainty and never added to it
- **min_reps**: 20000
- **rule_text**: at least 20,000 replications; after each multiple of 20,000 the base scenario's ES99 and VaR99 relative bootstrap standard errors are evaluated; replications are added in blocks until both bounds hold or the size-specific cap is reached; a reached cap is reported and the bound is not claimed
- **seeds**: {"anchor_bootstrap": 2026120607, "composition": 2026120605, "dependence": 2026120603, "parameter_refit": 2026120604, "population": 2026120601, "risk_bootstrap": 2026120606, "simulation": 2026120602}
- **standard_errors**: bootstrap over replications (200 draws) for VaR and ES; analytic binomial and sample standard errors for means and probabilities
- **streams**: block b of unit u uses SeedSequence([unit_seed(u), b]) with three spawned child streams (marginal draws, household factors, common factor); results are independent of chunking and of how blocks are grouped
- **tail_effective_sample_size**: (1 - a) x replications for ES at level a; reported with every unit
- **ties_and_atoms**: VaR and ES use the lower quantile and the integrated-quantile ES, exact with ties and the point mass at zero
- **unit_seed**: first 8 bytes of sha256('SIM_SEED|unit_id') as an integer
- **variance_reduction**: none beyond common draws shared by the derived scenarios of one unit; no antithetic variates, control variates or importance sampling

## 16. Scenario matrix

- **core units (30)**:
  - `D2|indep|N100` shocks=True tail=True
  - `D2|indep|N500` shocks=True tail=True
  - `D2|indep|N1000` shocks=True tail=True
  - `D2|indep|N5000` shocks=True tail=True
  - `D2|indep|N10000` shocks=True tail=True
  - `D1|indep|N1000` shocks=False tail=True
  - `B1|indep|N1000` shocks=False tail=False
  - `B0|indep|N1000` shocks=False tail=False
  - `D1|indep|N5000` shocks=False tail=True
  - `B1|indep|N5000` shocks=False tail=False
  - `B0|indep|N5000` shocks=False tail=False
  - `D2|hh_hat|N100` shocks=True tail=False
  - `D2|hh_hat|N500` shocks=True tail=False
  - `D2|hh_hat|N1000` shocks=True tail=False
  - `D2|hh_hat|N5000` shocks=True tail=False
  - `D2|hh_hat|N10000` shocks=True tail=False
  - `D1|hh_hat|N1000` shocks=False tail=False
  - `B1|hh_hat|N1000` shocks=False tail=False
  - `D1|hh_hat|N5000` shocks=False tail=False
  - `B1|hh_hat|N5000` shocks=False tail=False
  - `D2|hh_hyp|N1000` shocks=False tail=False
  - `D2|hh_hyp|N5000` shocks=False tail=False
  - `D2_ols|indep|N1000` shocks=False tail=False
  - `D2_ridge|indep|N1000` shocks=False tail=False
  - `D1_ols|indep|N1000` shocks=False tail=False
  - `D1_ridge|indep|N1000` shocks=False tail=False
  - `D2_ols|indep|N5000` shocks=False tail=False
  - `D2_ridge|indep|N5000` shocks=False tail=False
  - `D1_ols|indep|N5000` shocks=False tail=False
  - `D1_ridge|indep|N5000` shocks=False tail=False
- **optional units (7)**:
  - `D2_ols|hh_hat|N1000`
  - `D2_ridge|hh_hat|N1000`
  - `D1_ols|hh_hat|N1000`
  - `D1_ridge|hh_hat|N1000`
  - `D1|indep|N500`
  - `B1|indep|N500`
  - `B0|indep|N500`
- **optional rule**: optional units are run only if the wall-clock budget remains after every core unit, in the listed order; unrun optional units are reported as deferred, never silently dropped
- **derived scenarios**: {"shock_and_factor_units": "units with shocks=true also carry the level, factor scenarios", "tail_units": "units with tail=true also carry the tail-stress scenarios"}

## 17. Execution budget

- **checkpointing**: each unit writes unit.json and series.npz, then a receipt (checksums + context digest) atomically and last; a unit is reusable only if its receipt verifies; resumption never overwrites
- **dependencies**: the existing lock is used; no dependency is added unless documented
- **failure_policy**: a failed unit is recorded with its reason, never retried silently under different settings and never replaced; the report states every failure and deferral
- **manifest**: append-only hash-chained started/finished records, exclusive-create
- **memory**: at most CHUNK_ELEMENTS person-replications per array (about 40 MB per float64 array); a handful of arrays are alive at once
- **order**: analyses (dependence, anchoring) first, then the core matrix in the listed order, then composition and parameter sensitivities, then optional units
- **planning_target_minutes**: [60, 90]
- **stopping**: the deadline is checked between units; completed units remain valid; replications and scenarios are never reduced silently
- **threads**: 2
- **wall_budget_minutes**: 90
- **workers**: 2

## 18. Artifacts, reproducibility, disclosure

- **artifacts**: {"committed": "aggregate reports, figures and the notebook only; no person-level records, identifiers, populations, memberships, predictions, arrays or models", "files": ["unit.json (aggregate record)", "series.npz (aggregate series of the base scenario; no person data)", "receipt.json (checksums + context digest, written last, atomic)"], "location": "artifacts/financial_risk_runs/<run_id>/units/<unit>/ (git-ignored)"}
- **reproducibility**: {"cross_platform_relative_tolerance": 1e-06, "independent_rerun": "a bounded from-scratch rerun of a predeclared unit subset, distinct from regeneration of reports from stored artifacts", "same_machine_relative_tolerance": 1e-12, "threads": 2, "workers": 2}
- **disclosure**: {"min_cell": 11, "rules": "cells below 11 suppressed; no maxima of person-level data; no person-level quantile above the 99th percentile; aggregate-level simulated quantiles are reported as aggregates of hypothetical populations"}
- **phase 7 boundary**: Phase 7 (final holdout evaluation) is not begun; a proposed checklist is prepared for review but not finalized or executed

## 19. Synthetic validation and code reference

- synthetic validation passed: **True** (50 checks); synthetic validation checks mechanics against known answers; it does not prove validity for the MEPS population
- procedure code digest: `89131ad47bea51cad3e6ced9a2969d38ec35bc00dc000ac1f6d36533d2725ce0`
  - `anchor_validation.py`: `fc0bc25ca90694111bcc2b83a0da94cd44dc6874da4351575907f63ea6972da3`
  - `anchoring.py`: `0956ce5721844627da5ee3c7946a1559dd589ccdd569ec43e8851c4b4f77f80e`
  - `dependence.py`: `faf91fbb1f3e7f9ae04e63fb832f63456f501011b8907e8703503d02d0df8e36`
  - `inputs.py`: `b49b8537d920f63d49c4eb8fa43f52b33e6faa019fee54d2ddf2a4c973ba58ed`
  - `marginals.py`: `5d403a694909cd2f37c70fd80816fe0bd9a8a7dad10756397eb2e880f8765168`
  - `population.py`: `5941fdbecaa19206ea52b639e75ee53a7f24f16940df854bf6003d4665164fd3`
  - `refit.py`: `54e013f1c0d4ff32b43aecab008b45295d1107299525001defc44208c7149739`
  - `simulate.py`: `f1bf6e78cf4208a6e9ef0044d39adb3a950260e7d0c1e5e340d4b84e391af299`
  - `spec.py`: `db398e8fe5dd0516ff2b40cb4917b69642a324666a6cf3c90122ddc763ef6e1e`

Parent governance: {"amendment_001_digest_sha256": "d47fe154ec96d8183c930a66d6a163d1751785b063f170ac47fb6b8fd1d8d74f", "amendment_002_digest_sha256": "c5edc7fb6bcf71009a84f496eee7c27691b1cb66894399a188a3753f90365f2a", "model_development_protocol_digest_sha256": "fe5f63cdd1f806501cd3edbffc92066608a0eed0bbc015f003cef6028db30f2e", "model_development_protocol_tag": "model-development-protocol-v1", "phase5_checkpoint": "9c12bd4", "phase5_reconciliation_sha256": "1e2fd701ba8b0865012fe25b132b0cc717c4c75d0c2e2b4a289c873fe8181fcb", "phase5_results_sha256": "3c9590d6b9a5222aab797af3b0415e72e67df7fe4dc893eda5e5cf8165c0da3b", "phase5_run_id": "phase5_run1", "predictive_uncertainty_protocol_digest_sha256": "30f86187d6189d785392cb93e3de6f91162095e0a124f3b1793fb275ae15686e", "predictive_uncertainty_protocol_tag": "predictive-uncertainty-protocol-v1", "research_specification_digest_sha256": "114f2a421ac0683a26de3322962b7c5978ca82485ec3d811aaa673cccc380846", "research_specification_tag": "research-spec-v1"}

## 20. Freeze record

{"frozen_on": "2026-12-06", "proposed_protocol_digest_sha256": "88a4fa349eb540ef08b142cecfe00b9b89df63fcff9f35fa8d06cd4ed8b6b58d", "signature": "none (no signing key configured; the tag is an ordinary annotated local tag)", "tag": "financial-risk-protocol-v1"}


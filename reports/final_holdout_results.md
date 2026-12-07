# Phase 7B final holdout evaluation (HC-257)

> Single confirmation panel (HC-257). The holdout predictors were accessed before the final evaluation, in earlier attempts (an original attempt that failed mechanically and a later one that was interrupted; whether the interrupted attempt re-read predictors was not recorded). The evaluation reported here is the one completed scientific evaluation, not a second independent one. Dollar amounts are constant 2024 dollars. Total expenditure is not insurer-paid claims or employer liability. No pricing, underwriting, savings or causal claim is made.

## Execution and recovery provenance

- Receipt chain verifies: **True**; final state `REPORTED`; 14 receipts; the original six receipts are unchanged.
- Durable execution identity `7391bf6249c7bfdacb742a3e798946f0239350500e504b25e13370593143f07f`.
- Authorization consumed 1 time(s); 1 process invocation(s); 0 interruption(s); 0 bound resume(s).
- Predictions sealed at receipt 10, outcomes read at receipt 11 (sealed before outcomes: True).
- Structural assertion mode `proposed_clarification_raw_population_and_analytic_cohort`; R3 authorization `932afb0789a09b0fd6a7dd72c3753ab15bcae35af81cf0d636acddc93d86a2e2`.
- Result file SHA-256 `41aae6cedfa51cd1ad43276b3b4a0463acc4e946b73d1039346d3da127565bf9`.

## Structural verification and cohort reconciliation

Assertion mode: `proposed_clarification_raw_population_and_analytic_cohort` (an explicitly approved clarification of the structural assertion; it does not change the scientific estimand or any eligibility rule).

| check | documented | observed | ok |
|---|---|---|---|
| analytic_cohort_not_larger_than_documented_all5rds_population | 8,389 | 8,389 | yes |
| raw_documented_all5rds_0 | 483 | 483 | yes |
| raw_documented_all5rds_1 | 8,389 | 8,389 | yes |
| raw_documented_all5rds_population_millions | 321.4 | 321.4 | yes |
| raw_documented_total_in_file | 8,872 | 8,872 | yes |

Raw file: 8,872 records, 8,389 with ALL5RDS=1, 483 with ALL5RDS=0; ALL5RDS=1 weighted population 321,415,177.4 (documented 321,415,177; the frozen millions tolerance gated).

Analytical B/C cohort (estimand A intersected with ALL5RDS=1, unchanged eligibility): 8,389 persons, weighted population 321.4 million. Equals the documented ALL5RDS=1 population: True; shortfall 0.

| sequential shortfall step | persons |
|---|---|
| all5rds_1_candidates_outcome_not_applicable | 0 |
| all5rds_1_first_year_expenditure_not_applicable | 0 |
| all5rds_1_longwt_not_positive | 0 |
| all5rds_1_not_in_both_years | 0 |
| all5rds_1_other_predictor_stage_rules | 0 |

## Cohort

8,709 eligible persons (estimand A), 8,389 in the primary B/C cohort, 8,452 in sensitivity R7. Eligibility independent of outcome: True.

## H1-H3 confirmatory family and multiplicity

The frozen rule makes a formal confirmatory claim only where every validity condition C1-C9 holds. C7 (maximum leave-one-PSU-out shift) and C8 (maximum PSU variance share) failed for H1, H2 and H3, so by the frozen rule these are reported **descriptively only**; the Holm slots are descriptive placeholders (p = 1, not tested). This is the pre-specified outcome of the frozen decision rule, not an execution failure. Unadjusted marginal values below are descriptive and must not be read as confirmatory. RMSE difference is the baseline RMSE minus the candidate RMSE (positive favours the candidate): H2's negative difference means the actuarial candidate had the higher RMSE than primary OLS. The marginal one-sided p-values are descriptive, unadjusted and are not the Holm placeholder p-values used for multiplicity.

| hypothesis | comparison | RMSE baseline | RMSE candidate | RMSE difference | marginal one-sided p | failed conditions | mode |
|---|---|---|---|---|---|---|---|
| H1 | primary_ols vs traditional_reduced | $27,115 | $25,834 | $1,281 | 0.0079 | C7_max_leave_one_psu_out_shift_within_range, C8_max_psu_variance_share_within_range | descriptive_only |
| H2 | actuarial vs primary_ols | $25,834 | $26,600 | -$766 | 0.9825 | C7_max_leave_one_psu_out_shift_within_range, C8_max_psu_variance_share_within_range | descriptive_only |
| H3 | nonlinear vs actuarial | $26,600 | $25,603 | $997 | 0.0120 | C7_max_leave_one_psu_out_shift_within_range, C8_max_psu_variance_share_within_range | descriptive_only |

Four-slot Holm family:

| slot | mode | status | multiplicity input | Holm adjusted | reject |
|---|---|---|---|---|---|
| H1 | descriptive | descriptive placeholder p = 1, not tested | 1.0 | n/a | False |
| H2 | descriptive | descriptive placeholder p = 1, not tested | 1.0 | n/a | False |
| H3 | descriptive | descriptive placeholder p = 1, not tested | 1.0 | n/a | False |
| H4 | descriptive | descriptive placeholder p = 1, not tested | 1.0 | n/a | False |

Survey structure: 105 strata, 259 PSUs, design df 154.

Household-bootstrap diagnostic (descriptive, marginal, unadjusted; 20000 replicates):

| hypothesis | RMSE difference | 95% percentile interval | centered p |
|---|---|---|---|
| H1 | $1,281 | $479 to $2,077 | 0.0178 |
| H2 | -$766 | -$1,344 to -$163 | 0.9657 |
| H3 | $997 | $359 to $1,633 | 0.0256 |

## H4 capture and H5 aggregate (descriptive)

descriptive (no formal claim; ranking cutoff uncertainty is not modeled); capture of realized expenditure is not a savings estimate.

| capacity | k | model share | prior-year share | hindsight share | random share | improvement (pp) | relative improvement |
|---|---|---|---|---|---|---|---|
| top_10pct | 871 | 43.1% | 42.2% | 63.9% | 10.0% | 0.92 | 2.2% |
| top_1pct | 88 | 10.4% | 9.8% | 21.3% | 1.0% | 0.61 | 6.2% |
| top_5pct | 436 | 29.5% | 27.3% | 47.9% | 5.0% | 2.19 | 8.0% |

H5 aggregate (primary_ols): predicted $78,730,843, observed $84,363,189, observed/expected 1.0715, aggregate relative error -6.68%. descriptive; O/E below 1 means the model overpredicts the aggregate.

## Conditional-mean accuracy

| model | RMSE | MAE | bias | observed/expected | Spearman |
|---|---|---|---|---|---|
| historical_mean | $29,238 | $11,230 | -$970 | 1.1113 | n/a |
| prior_year_persistence | $27,553 | $8,716 | -$802 | 1.0903 | 0.672 |
| traditional_reduced | $27,115 | $8,744 | -$531 | 1.0580 | 0.676 |
| primary_ols | $25,834 | $8,079 | -$647 | 1.0715 | 0.700 |
| ridge | $25,754 | $8,060 | -$635 | 1.0702 | 0.709 |
| calibrated_ols | $26,234 | $8,437 | -$839 | 1.0948 | 0.700 |
| actuarial | $26,600 | $8,332 | -$434 | 1.0469 | 0.722 |
| nonlinear | $25,603 | $8,000 | -$517 | 1.0564 | 0.726 |

no model, calibrator or baseline is selected after holdout access

## Calibration by predicted-mean decile (observed / predicted)

| decile | primary_ols O/P | actuarial O/P | nonlinear O/P |
|---|---|---|---|
| 1 | 28.08 | 2.02 | 0.89 |
| 2 | 1.66 | 0.99 | 0.85 |
| 3 | 1.00 | 1.12 | 0.90 |
| 4 | 1.01 | 0.98 | 1.00 |
| 5 | 1.06 | 1.11 | 1.01 |
| 6 | 0.96 | 0.92 | 1.06 |
| 7 | 0.89 | 0.93 | 1.02 |
| 8 | 1.09 | 1.05 | 1.08 |
| 9 | 1.06 | 1.08 | 1.10 |
| 10 | 1.10 | 1.06 | 1.07 |

## High-cost discrimination

| threshold | dollars | prevalence | model | AUC | average precision |
|---|---|---|---|---|---|
| development_p95 | $38,335 | 5.52% | actuarial | 0.872 | 0.356 |
| development_p95 | $38,335 | 5.52% | nonlinear | 0.878 | 0.407 |
| development_p95 | $38,335 | 5.52% | primary_ols | 0.872 | 0.397 |
| development_p95 | $38,335 | 5.52% | prior_year_persistence | 0.858 | 0.338 |
| fixed_100000 | $100,000 | 1.22% | actuarial | 0.888 | 0.126 |
| fixed_100000 | $100,000 | 1.22% | nonlinear | 0.897 | 0.185 |
| fixed_100000 | $100,000 | 1.22% | primary_ols | 0.886 | 0.161 |
| fixed_100000 | $100,000 | 1.22% | prior_year_persistence | 0.880 | 0.172 |
| fixed_25000 | $25,000 | 9.32% | actuarial | 0.859 | 0.467 |
| fixed_25000 | $25,000 | 9.32% | nonlinear | 0.868 | 0.506 |
| fixed_25000 | $25,000 | 9.32% | primary_ols | 0.863 | 0.486 |
| fixed_25000 | $25,000 | 9.32% | prior_year_persistence | 0.842 | 0.415 |
| fixed_50000 | $50,000 | 3.95% | actuarial | 0.872 | 0.287 |
| fixed_50000 | $50,000 | 3.95% | nonlinear | 0.877 | 0.342 |
| fixed_50000 | $50,000 | 3.95% | primary_ols | 0.874 | 0.340 |
| fixed_50000 | $50,000 | 3.95% | prior_year_persistence | 0.859 | 0.285 |

## Predictive distributions

Anchoring: excluded: frozen AC4 criterion failed in Phase 6; no anchored distribution is evaluated; OLS means are never combined with D2 variances or quantiles.

| model | role | pooled CRPS | aggregate predicted/observed |
|---|---|---|---|
| D1_two_part_gamma | candidate | 6,589.4 | 0.865 |
| D2_two_part_lognormal | candidate | 5,962.8 | 1.261 |
| D3_tweedie_cpg | candidate | 6,717.0 | 0.955 |
| B0_training_marginal | baseline | 7,510.3 | 0.900 |
| B1_prior_year_group_empirical | baseline | 6,293.4 | 0.932 |

Log scores are stored in the accepted result file but are not shown or ranked here: they are not on a common basis across constructions (the Tweedie mixed discrete-continuous log score differs in kind, and the empirical baselines have none). CRPS is descriptive; no distributional model is selected or ranked as a result of the holdout. Predicted/observed above 1 means the aggregate is overpredicted; the mean-accuracy table's observed/expected is the reciprocal.

## Financial-risk quantities

descriptive; observed/expected below 1 means the model overpredicts; one aggregate realization does not validate a portfolio 95/99 percent quantile; overlapping hypothetical portfolios are not independent validation; no household dependence or shock parameter is refit on the holdout.

| model | expected aggregate | observed aggregate | O/E |
|---|---|---|---|
| B1_prior_year_group_empirical | $78,588,407 | $84,363,189 | 1.0735 |
| D1_two_part_gamma | $72,982,156 | $84,363,189 | 1.1559 |
| D2_two_part_lognormal | $106,341,319 | $84,363,189 | 0.7933 |
| ols_expected_expenditure | $78,730,843 | $84,363,189 | 1.0715 |

| model | attachment | status | exploratory | expected excess | observed excess | O/E excess |
|---|---|---|---|---|---|---|
| B1_prior_year_group_empirical | $25,000 | defined | no | $27,737,390 | $32,191,889 | 1.161 |
| B1_prior_year_group_empirical | $50,000 | defined | no | $15,329,424 | $19,058,174 | 1.243 |
| B1_prior_year_group_empirical | $100,000 | defined | no | $6,954,633 | $9,279,629 | 1.334 |
| B1_prior_year_group_empirical | $250,000 | defined | yes | $2,056,907 | $2,814,906 | 1.369 |
| D1_two_part_gamma | $25,000 | defined | no | $35,409,743 | $32,191,889 | 0.909 |
| D1_two_part_gamma | $50,000 | defined | no | $22,996,792 | $19,058,174 | 0.829 |
| D1_two_part_gamma | $100,000 | defined | no | $12,342,050 | $9,279,629 | 0.752 |
| D1_two_part_gamma | $250,000 | defined | yes | $3,800,062 | $2,814,906 | 0.741 |
| D2_two_part_lognormal | $25,000 | defined | no | $56,445,192 | $32,191,889 | 0.570 |
| D2_two_part_lognormal | $50,000 | defined | no | $41,952,614 | $19,058,174 | 0.454 |
| D2_two_part_lognormal | $100,000 | defined | no | $28,499,383 | $9,279,629 | 0.326 |
| D2_two_part_lognormal | $250,000 | defined | yes | $14,604,481 | $2,814,906 | 0.193 |

## Survey-weighted descriptive analyses, sensitivity and secondary measure

single confirmation panel: weights are LONGWT; the two-panel equal-weight pooling factor is NOT applied; descriptive only, no complex-survey variance is estimated.

| model | survey-weighted RMSE | unweighted RMSE (same population) | weighted aggregate relative error |
|---|---|---|---|
| actuarial | $25,592 | $26,737 | -6.19% |
| nonlinear | $24,601 | $25,760 | -7.14% |
| primary_ols | $24,679 | $25,913 | -8.94% |

Sensitivity R7 (8,452 persons): primary OLS RMSE $26,047.

Secondary private-payment description (exploratory descriptive; no model, no hypothesis, no test; 4,870 persons): mean private payment $5,814, mean total expenditure $9,308, private share 62.5%.

## Figures

- `reports/figures/fig15_01_mean_prediction_error.png`: Mean prediction error by model
- `reports/figures/fig15_02_h1_h3_effects.png`: H1-H3 RMSE differences (descriptive only)
- `reports/figures/fig15_03_decile_calibration.png`: Calibration by predicted-mean decile
- `reports/figures/fig15_04_h4_capture.png`: H4 capture of realized expenditure (descriptive)
- `reports/figures/fig15_05_high_cost_discrimination.png`: High-cost discrimination (AUC)
- `reports/figures/fig15_06_distribution_metrics.png`: Distributional CRPS and aggregate predicted/observed
- `reports/figures/fig15_07_excess_over_expected.png`: Observed over expected excess by attachment

## Limitations

- Single confirmation panel; no independent replication, and the holdout predictors were accessed in earlier attempts (an original attempt that failed mechanically and a later one that was interrupted; whether the interrupted attempt re-read predictors was not recorded); the holdout is not untouched.
- H1-H3 failed the frozen validity conditions C7 and C8, so no formal confirmatory claim is made; the survey-design checks flag influential PSUs. Descriptive results do not establish superiority or equivalence.
- Total expenditure is not insurer-paid claims; no pricing, underwriting, savings or causal interpretation is supported. Capture is not savings.
- Heavy right tail (RMSE of about $26k against a mean near $9.7k): RMSE comparisons are dominated by few persons; the decile table shows strong lowest-decile miscalibration for the OLS family (negative predictions are floored in deviance scoring).
- Numerical-warning disclosure: the frozen distribution scoring ran under a warning recorder that captured no warnings (counts_by_category is empty in the accepted artifact); the explanatory note stored in the accepted artifact presupposes warnings that were not recorded and is superseded by this statement. No warning recorder covered the mean-metric, calibration-slope or other sections, so warnings there, if any, are unknown. Negative OLS-family and baseline predictions were floored before Gamma deviance scoring (primary OLS 662, prior-year persistence 972, ridge 637, reduced traditional 797 persons of 8,389); this affects only the deviance metrics.
- Log scores are not ranked or compared across constructions: the Tweedie (mixed discrete-continuous) log score is not on a common basis with the other candidates, and the empirical baselines have none. CRPS and aggregate predicted/observed are descriptive and are not a model selection.
- Receipt-chain tail truncation is not detectable by the chain alone; the receipt store is not tamper-proof; the ownership lock is local and advisory; hist-gradient-boosting has no parameter digest.
- The clarified structural assertion was approved as an execution-governance change; it did not change the estimand or eligibility, and the analytical cohort equaled the documented ALL5RDS=1 population.

## Disclosure

Aggregate results only; cells below 11 are suppressed under the frozen disclosure rules; no person-level value is written. The aggregate result file passed the frozen disclosure audit.

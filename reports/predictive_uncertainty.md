# Predictive Uncertainty and Expenditure Calibration (Phase 5)

**Development-panel (HC-244, HC-252) nested out-of-fold evidence only; HC-257 is sealed and no holdout evaluation was performed. Total expenditure is not insurer-paid claims or employer liability. An individual predictive interval is not a confidence interval for a mean, and a conditional mean is not a probability. No claim of savings, pricing or guarantee is made.**

Generated deterministically from `reports/predictive_uncertainty.json` (python -m healthcare_cost.uncertainty.run_report render). Figures in `reports/figures/fig13_*.png` contain aggregates only.

## 1. Provenance and integrity

| item | value |
|---|---|
| protocol | `predictive-uncertainty-protocol-v1` (frozen), digest `30f86187d6189d785392cb93e3de6f91162095e0a124f3b1793fb275ae15686e` |
| annotated local tag | `predictive-uncertainty-protocol-v1` at commit `94d1d17` (unsigned) |
| authorization digest | `d3d47698dcb8cdd409108a87da24ebc5fb416ba16f3665a0c3b9047fcc5c20ec` |
| procedure code digest | `1516f9e45e7ad6333def160623dd588620a255c2526f58b62eb0b19da2b069d2` |
| development dataset digest | `3bfe243858028f1bf4939e3512aa63d630447d6f260e11b3eecc1bb65356fa9e` |
| run id | `phase5_run1` |
| execution manifest | 3 append-only records; chain verified: True; interrupted invocations: 9b1246e6 |
| workers / threads | 2 / 2 |
| seeds | model 2026120505, bootstrap 2026120506 |

## 2. Phase 5A: engineering acceptance and numerical stability

- Phase 4B full-suite acceptance recorded before Phase 5 work: **995 passed in 358.75s (0:05:58)**.
- Phase 4 artifacts verified: 160 units. The Phase 4B completion report and the Phase 5 prompt cite 190 units; the run directory holds this many units across the ten fitted scenarios (every receipt and checksum verified). The figure of 190 is a miscount carried forward from the Phase 4B completion report; no units are missing. The independent Phase 4B rerun holds 18 further units outside this count.
- All governance verifiers passed: True; holdout probes: authorize_holdout denied: SealedHoldoutError; grant_extract denied: SealedHoldoutError; grant_parse denied: SealedHoldoutError.
- Execution accounting reconstructed from unit records: 3994 estimator fits, 2798 compute seconds. Unavailable (not invented): wall time of the first, interrupted primary invocation; wall time of data loading, preflight and checksum verification; invocation start/end timestamps and process identifiers; the exact command line and environment of each invocation.
- The 2.8% Panel 26 to 27 degradation compares the temporal refit RMSE $20,237 with the primary-CV RMSE of the same Panel 27 persons $19,678 (2.84%; confirmed: True).
- Selection-affected versus honest comparisons: nested out-of-fold comparisons of configurations chosen inside each training partition are honest; comparisons that take the best of several procedures on the same outer folds are selection-affected.
- OLS verdict: original implementation is correct and reproducible but numerically sensitive; retained, stability limitation documented.

| equivalent representation / solver | RMS prediction difference over SD(y) |
|---|---|
| column_order_reversed | 1.3e-11 |
| float32_rounded_design | 4.0e-05 |
| gelss | 7.9e-13 |
| gelsy | 5.4e-11 |
| normal_equations | 2.9e-08 |
| power_of_two_rescaled | 3.3e-10 |
| qr | 4.4e-13 |

| exploratory design variant (not a replacement) | RMSE difference vs frozen OLS |
|---|---|
| A_services_only | 0.96% |
| B_sources_only | 2.28% |
| C_total_only | 3.94% |
| E_no_log1p_copies | -0.55% |
| F_log1p_only_dollars | 21.50% |

| model | mean SD across fold models ($) | median | p90 | p99 |
|---|---|---|---|---|
| ols | 947 | 607 | 1735 | 5541 |
| ridge | 826 | 518 | 1501 | 4961 |

| prespecified input perturbation | OLS RMS change / SD(y) | ridge RMS change / SD(y) |
|---|---|---|
| P1_rounding_scale_absolute | 1.8e-02 | 1.2e-02 |
| P2_independent_relative_0.1pct | 3.2e-01 | 5.9e-04 |
| P3_independent_relative_1pct | 3.6e+00 | 5.3e-03 |
| P4_identity_preserving_1pct | 5.3e-03 | 4.9e-03 |

## 3. Execution accounting (Phase 5C)

| scenario | units | failed | model fits | compute seconds |
|---|---|---|---|---|
| primary | 50 | 0 | 470 | 238 |
| psu_grouped | 40 | 0 | 440 | 199 |
| panel26_to_panel27 | 10 | 0 | 94 | 27 |
| full_development | 10 | 0 | 94 | 57 |

Total 1098 model fits, 521 compute seconds, completed-invocation wall time 522 s (planning estimate in the frozen protocol: 17.1 minutes; target 60-90). 1 invocation(s) started but never finished (the first launch ended with its shell call before any unit completed; recorded in the manifest, no unit artifact resulted from it).

## 4. Mean calibration (objective B), primary evaluation, 14688 persons

Identity is the mandatory comparator; calibrators are fitted on cross-fitted training predictions only; calibrated candidates are separate from the preserved H1-H3 comparisons.

| family | RMSE uncalibrated | RMSE selected | slope uncal. | slope sel. | bias uncal. | bias sel. | selected by fold |
|---|---|---|---|---|---|---|---|
| hgb | $21,674 | $21,670 | 1.013 | 1.012 | $-76 | $-32 | identity 4, isotonic 1 |
| ols | $18,917 | $19,387 | 0.812 | 0.848 | $136 | $41 | identity 2, affine 3 |
| rf | $21,157 | $21,146 | 1.057 | 1.059 | $33 | $6 | identity 4, isotonic 1 |
| ridge | $18,745 | $18,806 | 0.850 | 0.866 | $119 | $83 | identity 4, affine 1 |
| tweedie | $22,079 | $22,079 | 1.022 | 1.022 | $-61 | $-61 | identity 5 |
| two_part | $23,090 | $23,157 | 1.014 | 0.948 | $-570 | $-200 | identity 2, isotonic 3 |

## 5. Predictive distributions (objectives D, G)

| candidate | CRPS pooled | CRPS HC-244 | CRPS HC-252 | log score | mean RMSE | mean MAE | mean P(Y=0) |
|---|---|---|---|---|---|---|---|
| D1 two-part Gamma | $5,870 | $5,895 | $5,851 | 8.960 | $23,090 | $7,648 | 0.139 |
| D2 two-part log-normal | $5,350 | $5,415 | $5,297 | 8.508 | $26,300 | $9,285 | 0.139 |
| D3 Tweedie CPG | $6,025 | $6,098 | $5,965 | 19.613 | $22,079 | $7,582 | 0.790 |
| B0 marginal | $6,724 | $6,706 | $6,739 | n/a | $25,282 | $10,533 | n/a |
| B1 prior-year groups | $5,619 | $5,687 | $5,564 | n/a | $23,760 | $8,455 | n/a |

D4 (HGB quantile regression) is an incomplete distribution: it has no CDF, mean, CRPS or log score and is evaluated only through quantiles, intervals and pinball loss.

| paired CRPS difference (first minus second) | mean | household bootstrap 95% interval |
|---|---|---|
| D1_two_part_gamma minus B0_training_marginal | $-854 | [$-918, $-791] |
| D1_two_part_gamma minus B1_prior_year_group_empirical | $252 | [$201, $307] |
| D1_two_part_gamma minus D2_two_part_lognormal | $520 | [$452, $579] |
| D1_two_part_gamma minus D3_tweedie_cpg | $-154 | [$-228, $-85] |
| D2_two_part_lognormal minus B0_training_marginal | $-1,374 | [$-1,482, $-1,264] |
| D2_two_part_lognormal minus B1_prior_year_group_empirical | $-269 | [$-348, $-183] |
| D2_two_part_lognormal minus D3_tweedie_cpg | $-675 | [$-731, $-624] |
| D3_tweedie_cpg minus B0_training_marginal | $-699 | [$-827, $-575] |
| D3_tweedie_cpg minus B1_prior_year_group_empirical | $406 | [$320, $501] |

negative = first has the lower (better) CRPS; paired household resampling, descriptive only; comparisons among candidates are selection-affected once one is chosen

## 6. Positive-expenditure probability (objective C)

| forecast | observed share positive | mean predicted | O/E | Brier | log loss | ROC-AUC | average precision |
|---|---|---|---|---|---|---|---|
| B0 marginal | 0.8608 | 0.8608 | 1.000 | 0.1199 | 0.4036 | 0.4862 | 0.8565 |
| B1 prior-year groups | 0.8608 | 0.8608 | 1.000 | 0.0872 | 0.2948 | 0.8329 | 0.9587 |
| D1 two-part Gamma | 0.8608 | 0.8607 | 1.000 | 0.0799 | 0.2592 | 0.8954 | 0.9804 |
| D2 two-part log-normal | 0.8608 | 0.8607 | 1.000 | 0.0799 | 0.2592 | 0.8954 | 0.9804 |
| D3 Tweedie CPG | 0.8608 | 0.2104 | 4.092 | 0.5328 | 1.5237 | 0.8346 | 0.9663 |

## 7. Individual predictive intervals (objective F)

| forecast | nominal | coverage | mean width | median width | below lower | above upper | interval score | zero-width share |
|---|---|---|---|---|---|---|---|---|
| D1 two-part Gamma | 0.500 | 65.7% | $6,827 | $4,379 | 4.1% | 30.2% | $24,802 | 1.7% |
| D1 two-part Gamma | 0.800 | 91.8% | $24,531 | $16,007 | 1.5% | 6.7% | $42,539 | 0.0% |
| D1 two-part Gamma | 0.900 | 96.4% | $42,707 | $27,936 | 0.8% | 2.8% | $63,329 | 0.0% |
| D1 two-part Gamma | 0.950 | 98.2% | $63,458 | $41,586 | 0.4% | 1.4% | $90,604 | 0.0% |
| D2 two-part log-normal | 0.500 | 59.1% | $9,576 | $4,051 | 18.1% | 22.9% | $23,455 | 1.7% |
| D2 two-part log-normal | 0.800 | 85.9% | $25,195 | $10,670 | 5.1% | 9.0% | $43,378 | 0.0% |
| D2 two-part log-normal | 0.900 | 93.0% | $42,069 | $17,849 | 2.1% | 4.9% | $65,445 | 0.0% |
| D2 two-part log-normal | 0.950 | 96.3% | $64,933 | $27,575 | 0.9% | 2.7% | $95,099 | 0.0% |
| D3 Tweedie CPG | 0.500 | 39.6% | $9,761 | $0 | 0.4% | 60.0% | $26,405 | 66.9% |
| D3 Tweedie CPG | 0.800 | 76.1% | $26,963 | $24,138 | 0.0% | 23.9% | $44,443 | 30.8% |
| D3 Tweedie CPG | 0.900 | 90.9% | $40,587 | $34,900 | 0.0% | 9.1% | $61,747 | 14.0% |
| D3 Tweedie CPG | 0.950 | 95.5% | $52,692 | $43,652 | 0.0% | 4.5% | $83,534 | 8.2% |
| D4 HGB quantile | 0.500 | 45.5% | $6,668 | $3,514 | 29.4% | 25.1% | $22,014 | 0.0% |
| D4 HGB quantile | 0.800 | 89.0% | $17,241 | $10,368 | 0.0% | 11.0% | $39,246 | 0.0% |
| D4 HGB quantile | 0.900 | 94.3% | $25,490 | $18,176 | 0.0% | 5.7% | $56,679 | 0.0% |
| B0 marginal | 0.500 | 50.0% | $7,279 | $7,323 | 25.0% | 25.0% | $29,663 | 0.0% |
| B0 marginal | 0.800 | 90.0% | $21,502 | $21,415 | 0.0% | 10.0% | $55,134 | 0.0% |
| B0 marginal | 0.900 | 95.0% | $38,407 | $38,236 | 0.0% | 5.0% | $81,410 | 0.0% |
| B0 marginal | 0.950 | 97.5% | $60,127 | $60,076 | 0.0% | 2.5% | $115,398 | 0.0% |
| B1 prior-year groups | 0.500 | 52.9% | $7,873 | $7,042 | 22.2% | 24.9% | $24,846 | 0.0% |
| B1 prior-year groups | 0.800 | 82.8% | $19,165 | $17,706 | 7.2% | 10.0% | $43,551 | 0.0% |
| B1 prior-year groups | 0.900 | 92.5% | $30,825 | $28,162 | 2.5% | 5.0% | $63,306 | 0.0% |
| B1 prior-year groups | 0.950 | 97.0% | $45,927 | $37,621 | 0.5% | 2.5% | $89,883 | 0.0% |

D4 has no 95% interval (the specified level set lacks the 0.025 and 0.975 quantiles). Intervals are for an individual outcome.


**Coverage of the 90% interval by predicted mean quintile**

| candidate | group | n | coverage | mean width |
|---|---|---|---|---|
| D1 two-part Gamma | predicted_quintile_1 | 2938 | 96.8% | $6,034 |
| D1 two-part Gamma | predicted_quintile_2 | 2938 | 96.5% | $15,075 |
| D1 two-part Gamma | predicted_quintile_3 | 2938 | 95.4% | $28,237 |
| D1 two-part Gamma | predicted_quintile_4 | 2937 | 96.4% | $47,688 |
| D1 two-part Gamma | predicted_quintile_5 | 2937 | 96.7% | $116,527 |
| D2 two-part log-normal | predicted_quintile_1 | 2938 | 92.4% | $2,442 |
| D2 two-part log-normal | predicted_quintile_2 | 2938 | 93.3% | $7,832 |
| D2 two-part log-normal | predicted_quintile_3 | 2938 | 91.4% | $18,170 |
| D2 two-part log-normal | predicted_quintile_4 | 2937 | 92.5% | $39,374 |
| D2 two-part log-normal | predicted_quintile_5 | 2937 | 95.6% | $142,562 |
| D3 Tweedie CPG | predicted_quintile_1 | 2938 | 64.0% | $3,058 |
| D3 Tweedie CPG | predicted_quintile_2 | 2938 | 98.4% | $23,408 |
| D3 Tweedie CPG | predicted_quintile_3 | 2938 | 98.0% | $34,718 |
| D3 Tweedie CPG | predicted_quintile_4 | 2937 | 97.8% | $48,824 |
| D3 Tweedie CPG | predicted_quintile_5 | 2937 | 96.4% | $92,949 |
| D4 HGB quantile | predicted_quintile_1 | 2938 | 95.2% | $4,812 |
| D4 HGB quantile | predicted_quintile_2 | 2938 | 94.2% | $9,802 |
| D4 HGB quantile | predicted_quintile_3 | 2938 | 94.8% | $18,680 |
| D4 HGB quantile | predicted_quintile_4 | 2937 | 94.6% | $28,673 |
| D4 HGB quantile | predicted_quintile_5 | 2937 | 92.5% | $65,500 |

**Coverage of the 90% interval by prior year expenditure**

| candidate | group | n | coverage | mean width |
|---|---|---|---|---|
| D1 two-part Gamma | (0,500] | 2394 | 96.9% | $13,771 |
| D1 two-part Gamma | (2000,10000] | 4518 | 96.8% | $45,437 |
| D1 two-part Gamma | (500,2000] | 3300 | 96.5% | $24,634 |
| D1 two-part Gamma | >10000 | 2831 | 95.3% | $105,995 |
| D1 two-part Gamma | zero | 1645 | 96.0% | $4,659 |
| D2 two-part log-normal | (0,500] | 2394 | 93.1% | $6,450 |
| D2 two-part log-normal | (2000,10000] | 4518 | 93.7% | $39,750 |
| D2 two-part log-normal | (500,2000] | 3300 | 92.7% | $15,084 |
| D2 two-part log-normal | >10000 | 2831 | 93.1% | $130,857 |
| D2 two-part log-normal | zero | 1645 | 91.6% | $1,609 |
| D3 Tweedie CPG | (0,500] | 2394 | 79.7% | $15,751 |
| D3 Tweedie CPG | (2000,10000] | 4518 | 98.5% | $46,639 |
| D3 Tweedie CPG | (500,2000] | 3300 | 96.3% | $29,770 |
| D3 Tweedie CPG | >10000 | 2831 | 95.7% | $87,529 |
| D3 Tweedie CPG | zero | 1645 | 67.4% | $1,023 |
| D4 HGB quantile | (0,500] | 2394 | 94.8% | $8,332 |
| D4 HGB quantile | (2000,10000] | 4518 | 94.2% | $24,110 |
| D4 HGB quantile | (500,2000] | 3300 | 94.4% | $14,706 |
| D4 HGB quantile | >10000 | 2831 | 93.1% | $67,122 |
| D4 HGB quantile | zero | 1645 | 95.4% | $4,238 |

**Coverage of the 90% interval by panel**

| candidate | group | n | coverage | mean width |
|---|---|---|---|---|
| D1 two-part Gamma | HC-244 | 6579 | 96.2% | $44,229 |
| D1 two-part Gamma | HC-252 | 8109 | 96.5% | $41,472 |
| D2 two-part log-normal | HC-244 | 6579 | 92.7% | $44,331 |
| D2 two-part log-normal | HC-252 | 8109 | 93.3% | $40,234 |
| D3 Tweedie CPG | HC-244 | 6579 | 91.7% | $41,621 |
| D3 Tweedie CPG | HC-252 | 8109 | 90.3% | $39,748 |
| D4 HGB quantile | HC-244 | 6579 | 94.2% | $26,206 |
| D4 HGB quantile | HC-252 | 8109 | 94.3% | $24,909 |

**Coverage of the D2 90% interval in supported audit-only groups** (audit-only variables are never model inputs; groups below 100 persons are suppressed; no claim of discrimination, causality or compliance)

| audit variable | group | n | coverage |
|---|---|---|---|
| BORNUSA | value_1 | 12278 | 93.1% |
| BORNUSA | value_2 | 2395 | 92.7% |
| HISPANX | value_1 | 3036 | 92.8% |
| HISPANX | value_2 | 11652 | 93.1% |
| HWELLSPK | reserved_code_-1 | 10605 | 93.0% |
| HWELLSPK | value_1 | 1962 | 92.6% |
| HWELLSPK | value_2 | 534 | 92.9% |
| HWELLSPK | value_3 | 487 | 94.0% |
| HWELLSPK | value_4 | 333 | 92.5% |
| HWELLSPK | value_5 | 767 | 94.3% |
| INTVLANG | value_1 | 12940 | 92.9% |
| INTVLANG | value_2 | 1116 | 94.1% |
| INTVLANG | value_3 | 523 | 92.5% |
| INTVLANG | value_91 | 109 | suppressed |
| OTHLGSPK | value_1 | 3316 | 92.8% |
| OTHLGSPK | value_2 | 10592 | 93.0% |
| OTHLGSPK | value_5 | 767 | 94.3% |
| RACETHX | value_1 | 3036 | 92.8% |
| RACETHX | value_2 | 8198 | 93.4% |
| RACETHX | value_3 | 2083 | 92.2% |
| RACETHX | value_4 | 820 | 91.8% |
| RACETHX | value_5 | 551 | 93.5% |
| RACEV1X | value_1 | 10948 | 93.3% |
| RACEV1X | value_2 | 2162 | 92.3% |
| RACEV1X | value_3 | 120 | 90.8% |
| RACEV1X | value_4 | 880 | 91.6% |
| RACEV1X | value_6 | 578 | 93.3% |
| YRSINUS | reserved_code_-1 | 12293 | 93.1% |
| YRSINUS | value_2 | 132 | 89.4% |
| YRSINUS | value_3 | 327 | 94.2% |
| YRSINUS | value_4 | 242 | 90.5% |
| YRSINUS | value_5 | 1638 | 93.0% |

## 8. Quantile prediction (pinball loss)

Mean pinball loss in dollars, pooled out-of-fold.

| forecast | 0.050 | 0.100 | 0.250 | 0.500 | 0.750 | 0.900 | 0.950 | 0.990 |
|---|---|---|---|---|---|---|---|---|
| D1 two-part Gamma | 436 | 872 | 2175 | 4038 | 4026 | 3382 | 2731 | 1290 |
| D2 two-part log-normal | 421 | 820 | 1892 | 3289 | 3972 | 3518 | 2851 | 1453 |
| D3 Tweedie CPG | 438 | 878 | 2162 | 3991 | 4439 | 3567 | 2649 | 1133 |
| D4 HGB quantile | 436 | 871 | 1841 | 3135 | 3663 | 3053 | 2398 | 1164 |
| B0 marginal | 436 | 872 | 2162 | 4102 | 5254 | 4642 | 3635 | 1671 |
| B1 prior-year groups | 434 | 857 | 2025 | 3540 | 4187 | 3498 | 2731 | 1302 |

## 9. High-cost probabilities (objective E)


**fixed_100000** (threshold $100,000 mean over folds; observed prevalence 0.93%; events 137; ties at the threshold 0)

| forecast | mean predicted | O/E | Brier | log loss | ROC-AUC | avg. precision | precision / recall at top 5% |
|---|---|---|---|---|---|---|---|
| B0 marginal | 0.0093 | 1.000 | 0.0092 | 0.0529 | 0.466 | 0.009 | n/a / 0.007 |
| B1 prior-year groups | 0.0093 | 1.001 | 0.0091 | 0.0455 | 0.792 | 0.030 | 0.026 / 0.139 |
| D1 two-part Gamma | 0.0142 | 0.655 | 0.0089 | 0.0452 | 0.862 | 0.095 | 0.086 / 0.460 |
| D2 two-part log-normal | 0.0187 | 0.500 | 0.0097 | 0.0479 | 0.856 | 0.094 | 0.080 / 0.431 |
| D3 Tweedie CPG | 0.0113 | 0.826 | 0.0087 | 0.0439 | 0.870 | 0.152 | 0.095 / 0.511 |
| rank by ols prediction | n/a | n/a | n/a | n/a | 0.878 | 0.218 | 0.097 / 0.518 |
| rank by prior year expenditure | n/a | n/a | n/a | n/a | 0.853 | 0.174 | 0.098 / 0.526 |

**fixed_25000** (threshold $25,000 mean over folds; observed prevalence 8.61%; events 1264; ties at the threshold 0)

| forecast | mean predicted | O/E | Brier | log loss | ROC-AUC | avg. precision | precision / recall at top 5% |
|---|---|---|---|---|---|---|---|
| B0 marginal | 0.0861 | 1.000 | 0.0787 | 0.2934 | 0.487 | 0.084 | 0.067 / 0.039 |
| B1 prior-year groups | 0.0861 | 1.000 | 0.0677 | 0.2364 | 0.802 | 0.245 | 0.263 / 0.153 |
| D1 two-part Gamma | 0.0796 | 1.081 | 0.0663 | 0.2302 | 0.849 | 0.415 | 0.524 / 0.305 |
| D2 two-part log-normal | 0.0900 | 0.956 | 0.0618 | 0.2224 | 0.850 | 0.429 | 0.536 / 0.312 |
| D3 Tweedie CPG | 0.1455 | 0.592 | 0.0668 | 0.2406 | 0.850 | 0.426 | 0.540 / 0.314 |
| rank by ols prediction | n/a | n/a | n/a | n/a | 0.856 | 0.471 | 0.595 / 0.346 |
| rank by prior year expenditure | n/a | n/a | n/a | n/a | 0.832 | 0.383 | 0.498 / 0.290 |

**fixed_50000** (threshold $50,000 mean over folds; observed prevalence 3.38%; events 496; ties at the threshold 0)

| forecast | mean predicted | O/E | Brier | log loss | ROC-AUC | avg. precision | precision / recall at top 5% |
|---|---|---|---|---|---|---|---|
| B0 marginal | 0.0338 | 1.000 | 0.0326 | 0.1477 | 0.466 | 0.031 | n/a / 0.018 |
| B1 prior-year groups | 0.0338 | 1.000 | 0.0305 | 0.1228 | 0.791 | 0.104 | 0.112 / 0.165 |
| D1 two-part Gamma | 0.0380 | 0.889 | 0.0294 | 0.1210 | 0.841 | 0.221 | 0.265 / 0.393 |
| D2 two-part log-normal | 0.0437 | 0.774 | 0.0293 | 0.1223 | 0.839 | 0.243 | 0.268 / 0.397 |
| D3 Tweedie CPG | 0.0512 | 0.660 | 0.0291 | 0.1196 | 0.850 | 0.264 | 0.301 / 0.446 |
| rank by ols prediction | n/a | n/a | n/a | n/a | 0.854 | 0.309 | 0.299 / 0.444 |
| rank by prior year expenditure | n/a | n/a | n/a | n/a | 0.836 | 0.257 | 0.298 / 0.442 |

**training_p95** (threshold $38,370 mean over folds; observed prevalence 4.98%; events 731; ties at the threshold 0)

| forecast | mean predicted | O/E | Brier | log loss | ROC-AUC | avg. precision | precision / recall at top 5% |
|---|---|---|---|---|---|---|---|
| B0 marginal | 0.0500 | 0.995 | 0.0473 | 0.1978 | 0.496 | 0.050 | 0.037 / 0.037 |
| B1 prior-year groups | 0.0500 | 0.995 | 0.0427 | 0.1609 | 0.800 | 0.155 | 0.162 / 0.163 |
| D1 two-part Gamma | 0.0517 | 0.963 | 0.0411 | 0.1573 | 0.849 | 0.317 | 0.373 / 0.375 |
| D2 two-part log-normal | 0.0584 | 0.852 | 0.0395 | 0.1561 | 0.848 | 0.334 | 0.377 / 0.379 |
| D3 Tweedie CPG | 0.0824 | 0.604 | 0.0406 | 0.1587 | 0.857 | 0.351 | 0.414 / 0.416 |
| rank by ols prediction | n/a | n/a | n/a | n/a | 0.860 | 0.394 | 0.419 / 0.421 |
| rank by prior year expenditure | n/a | n/a | n/a | n/a | 0.838 | 0.313 | 0.384 / 0.386 |

## 10. Individual tail-risk diagnostics

| candidate | level | nominal exceedance | observed exceedance | mean expected excess | mean observed excess | observed / expected excess |
|---|---|---|---|---|---|---|
| D1 two-part Gamma | 0.950 | 5.0% | 2.81% | $1,590 | $1,031 | 0.649 |
| D1 two-part Gamma | 0.990 | 1.0% | 0.81% | $357 | $442 | 1.239 |
| D2 two-part log-normal | 0.950 | 5.0% | 4.90% | $2,303 | $1,162 | 0.504 |
| D2 two-part log-normal | 0.990 | 1.0% | 1.47% | $830 | $468 | 0.564 |
| D3 Tweedie CPG | 0.950 | 5.0% | 9.08% | $855 | $1,054 | 1.233 |
| D3 Tweedie CPG | 0.990 | 1.0% | 1.03% | $155 | $534 | 3.451 |

## 11. Sensitivities: PSU-grouped and Panel 26 to Panel 27

| scenario | forecast | CRPS | 90% coverage | mean RMSE |
|---|---|---|---|---|
| primary | D1 two-part Gamma | $5,870 | 96.4% | $23,090 |
| primary | D2 two-part log-normal | $5,350 | 93.0% | $26,300 |
| primary | D3 Tweedie CPG | $6,025 | 90.9% | $22,079 |
| primary | B0 marginal | $6,724 | 95.0% | $25,282 |
| primary | B1 prior-year groups | $5,619 | 92.5% | $23,760 |
| psu_grouped | D1 two-part Gamma | $5,882 | 96.3% | $23,179 |
| psu_grouped | D2 two-part log-normal | $5,361 | 93.0% | $26,745 |
| psu_grouped | D3 Tweedie CPG | $6,057 | 89.4% | $22,173 |
| psu_grouped | B0 marginal | $6,724 | 95.0% | $25,282 |
| psu_grouped | B1 prior-year groups | $5,621 | 92.5% | $23,768 |
| panel26_to_panel27 | D1 two-part Gamma | $5,740 | 96.2% | $20,973 |
| panel26_to_panel27 | D2 two-part log-normal | $5,298 | 93.3% | $23,382 |
| panel26_to_panel27 | D3 Tweedie CPG | $6,005 | 90.5% | $20,421 |
| panel26_to_panel27 | B0 marginal | $6,741 | 94.5% | $23,138 |
| panel26_to_panel27 | B1 prior-year groups | $5,572 | 92.2% | $21,368 |

**Mean calibration by scenario (pooled out-of-fold RMSE)**

| scenario | family | uncalibrated | selected |
|---|---|---|---|
| primary | hgb | $21,674 | $21,670 |
| primary | ols | $18,917 | $19,387 |
| primary | rf | $21,157 | $21,146 |
| primary | ridge | $18,745 | $18,806 |
| primary | tweedie | $22,079 | $22,079 |
| primary | two_part | $23,090 | $23,157 |
| psu_grouped | hgb | $22,043 | $22,043 |
| psu_grouped | ols | $21,093 | $21,155 |
| psu_grouped | tweedie | $22,173 | $22,173 |
| psu_grouped | two_part | $23,179 | $23,200 |
| panel26_to_panel27 | hgb | $20,291 | $20,291 |
| panel26_to_panel27 | ols | $20,237 | $20,237 |
| panel26_to_panel27 | rf | $19,179 | $19,179 |
| panel26_to_panel27 | ridge | $19,877 | $19,877 |
| panel26_to_panel27 | tweedie | $20,421 | $20,421 |
| panel26_to_panel27 | two_part | $20,973 | $20,973 |

## 12. Survey-weighted descriptive evaluation

Population: amended B/C (cohort A with ALL5RDS == 1 and positive longitudinal weight) (14107 persons); weighting: equal-panel; weights normalised within panel; descriptive only. Not a complex-survey variance estimate.

| forecast | weighted CRPS | unweighted CRPS same persons | weighted 90% coverage | weighted Brier (P(Y>0)) |
|---|---|---|---|---|
| B0 marginal | $5,754 | n/a | n/a | n/a |
| B1 prior-year groups | $4,824 | n/a | n/a | n/a |
| D1 two-part Gamma | $4,978 | $5,760 | 96.6% | 0.0904 |
| D2 two-part log-normal | $4,515 | $5,218 | 93.2% | 0.0904 |
| D3 Tweedie CPG | $5,156 | $5,911 | 90.1% | 0.5477 |

## 13. Full-development candidates

full-development refit on every development row; in-sample quantities describe fit, not prediction, and are not evidence of performance

Full-development 95th percentile of the outcome: $38,318 (constant 2024 dollars).

| family | selected calibrator | Phase 4 configuration |
|---|---|---|
| hgb | identity | hgb|loss=poisson,max_leaf_nodes=8,learning_rate=0.03,max_iter=300 |
| ols | affine | ols| |
| rf | identity | rf|max_depth=16,min_samples_leaf=10,max_features=0.5 |
| ridge | affine | ridge|alpha=1000.0 |
| tweedie | identity | tweedie|alpha=1.0,power=1.1 |
| two_part | identity | two_part|C=0.1,alpha=1.0 |

| candidate | configuration | dispersion / shape parameters | in-sample CRPS (not evidence) | mean P(Y=0) |
|---|---|---|---|---|
| D1 two-part Gamma | two_part|C=0.1,alpha=1.0 | phi=5.228 | $5,874 | 0.139 |
| D2 two-part log-normal | alpha=100.0 | sigma2=1.829 | $5,301 | 0.139 |
| D3 Tweedie CPG | tweedie|alpha=1.0,power=1.1 | phi=1.495e+04, power=1.1 | $5,913 | 0.808 |
| D4 HGB quantile | q_leaves8_iter200 |  | n/a | n/a |


## 14. Interpretation

**ols stability adequacy**

The frozen OLS procedure is correct and reproducible (it reproduces the stored Phase 4 predictions in every outer fold and five independent solvers and equivalent representations agree to within 7.3e-11 of the frozen RMSE) but it is numerically sensitive: the design is ill-conditioned (smallest column tolerance 4.6e-10), and the fold-to-fold coefficients are unstable (median coefficient of variation 0.58). No substantive defect was established, so OLS stays the primary conditional-mean procedure.

**ridge stabilization**

Ridge reduces fold-to-fold coefficient dispersion (median coefficient of variation 0.49 versus 0.58) and the spread of fold-model predictions, with a pooled out-of-fold RMSE of $18,745 versus $18,917 for OLS (honest nested comparison, Spearman rank correlation 0.994; 96% overlap of the top-5% sets). It is an approved additional stabilized candidate and does not replace OLS or the H2 comparator.

**calibration value**

Calibrators were chosen inside each training partition, with the identity preferred unless a candidate lowered cross-validated MSE by at least 1%; the identity was selected in 21 of 30 family-fold fits. Pooled out-of-fold RMSE before -> after calibration: hgb: $21,674 -> $21,670; ols: $18,917 -> $19,387; rf: $21,157 -> $21,146; ridge: $18,745 -> $18,806; tweedie: $22,079 -> $22,079; two_part: $23,090 -> $23,157. Selected calibration lowered pooled RMSE for hgb, rf and raised it for ols, ridge, two_part; all changes are small relative to the spread between model families. For OLS the uncalibrated calibration slope is 0.81 (predictions more dispersed than outcomes) and the selected calibrators move it to 0.85 and the pooled bias from $136 to $41, but fold-wise training-only selection did not translate into lower evaluation RMSE (applying the affine candidate in every fold would have given $18,826, a candidate comparison that is selection-affected). Calibration therefore adds little over the uncalibrated conditional means for accuracy; it mainly tidies aggregate bias and slope.

**best proper score**

By CRPS (lower is better) the best entry is D2 two-part log-normal ($5,350 versus $6,724 for the unconditional baseline and $5,619 for the prior-year-group empirical baseline). By the mixed log score the best complete candidate is D2 two-part log-normal. Complete candidates that beat the prior-year-group baseline on CRPS: D2 two-part log-normal. Paired household-bootstrap intervals for the differences are in the table of paired CRPS differences and are descriptive; once a candidate is singled out the comparison among the candidates is selection-affected.

**mean accuracy sacrifice**

The mean implied by each predictive distribution is not the Phase 4 conditional-mean procedure: its pooled RMSE is $23,090 (D1, carries the two-part mean), $26,300 (D2, explicit log-normal retransformation) and $22,079 (D3, carries the Tweedie mean), against $18,917 for the primary OLS mean. A distribution selected for CRPS can therefore carry a worse mean than the dedicated mean model, and the two roles should not be conflated.

**zero probability calibration**

The two-part candidates share the Phase 4 logistic component and have identical positive-probability scores (Brier 0.0799, O/E 1.000), better than the prior-year-group baseline (Brier 0.0872). The Tweedie compound Poisson-Gamma ties P(Y=0) to its mean and dispersion: with the carried configurations its mean predicted P(Y>0) is 0.210 against an observed 0.861 (Brier 0.533). The carried Tweedie power is the smallest in the Phase 4 grid (1.1) in 4 of 5 outer folds and in the full-development fit. A small power implies a large zero probability; this is a structural property of the carried Phase 4 configuration (a documented grid-edge limitation; no Phase 4 grid was expanded), not a numerical defect (the distribution is verified against independent references in the tests).

**interval coverage**

Pooled out-of-fold coverage of the 90% central individual predictive interval: D1 two-part Gamma 96.4% (above nominal (conservative)); D2 two-part log-normal 93.0% (above nominal (conservative)); D3 Tweedie CPG 90.9% (close to nominal); D4 HGB quantile 94.3% (above nominal (conservative)); B0 marginal 95.0% (above nominal (conservative)); B1 prior-year groups 92.5% (above nominal (conservative)). The 50% intervals cover D1 two-part Gamma 65.7% (above nominal (conservative)); D2 two-part log-normal 59.1% (above nominal (conservative)); D3 Tweedie CPG 39.6% (below nominal (overconfident)); D4 HGB quantile 45.5% (below nominal (overconfident)); B0 marginal 50.0% (close to nominal); B1 prior-year groups 52.9% (above nominal (conservative)). Mean widths at 90%: D1 two-part Gamma $42,707; D2 two-part log-normal $42,069; D3 Tweedie CPG $40,587; D4 HGB quantile $25,490; B0 marginal $38,407; B1 prior-year groups $30,825. With an atom at zero the lower bound is zero for many persons (zero-width intervals appear for the Tweedie candidate), and coverage varies by predicted-risk and prior-year group in the group tables. These are intervals for an individual outcome, not confidence intervals for the mean.

**tail reliability**

Exceedance rates of the predicted 99th percentile against the nominal 1%: D1 two-part Gamma 0.81%; D2 two-part log-normal 1.47%; D3 Tweedie CPG 1.03%. Observed / expected tail excess at the 99th percentile: D1 two-part Gamma 1.24; D2 two-part log-normal 0.56; D3 Tweedie CPG 3.45. The exceedance-identity backtest of the individual conditional expected shortfall compares E[(Y-q)+|x] with (1-a)(ES-q): ratios far from 1 show where a candidate misstates the size of tail excess even when its exceedance frequency is acceptable. Individual quantiles and expected shortfalls must not be summed into an aggregate risk measure.

**improvement over baselines**

Against the unconditional baseline ($6,724) the candidates that improve CRPS are D1 two-part Gamma, D2 two-part log-normal, D3 Tweedie CPG; against the prior-year-group baseline ($5,619) the relative CRPS improvement is D1 two-part Gamma -4.5%, D2 two-part log-normal 4.8%, D3 Tweedie CPG -7.2% (negative = worse). The prior-year-group baseline, which has no fitted parameters, is a strong competitor in these data and is beaten by the covariate-based distributions only where the figures above are positive.

**stability across panels and psu**

PSU-grouped folds give CRPS D1 two-part Gamma $5,882, D2 two-part log-normal $5,361, D3 Tweedie CPG $6,057 (household-grouped primary: $5,870, $5,350, $6,025). Fitting on Panel 26 only and evaluating on Panel 27 gives D1 two-part Gamma $5,740, D2 two-part log-normal $5,298, D3 Tweedie CPG $6,005. CRPS ordering of the complete candidates and baselines (best first): primary D2 < B1 < D1 < D3 < B0; PSU-grouped D2 < B1 < D1 < D3 < B0; Panel 26 -> 27 D2 < B1 < D1 < D3 < B0. Per-panel CRPS and 90% coverage in the primary evaluation are in the distribution and panel-coverage tables.

**implications for aggregate risk**

Individual predictive distributions are an input to aggregate risk modelling, not a substitute for it: aggregate variance depends on dependence across persons within households and plans, which independent individual distributions ignore; the tail beyond the 99th percentile is not modelled; and total expenditure is not insurer-paid claims. These are Phase 6 requirements and were not attempted here.

## 15. Limitations, deviations and deferred work

- Development evidence only: no confirmatory claim, no holdout evaluation; HC-257 sealed.
- Total expenditure is not insurer-paid claims or employer liability; MEPS data carry no license assigned by this project; no data, person-level prediction or model is committed.
- Individual predictive intervals are for an individual outcome and are not confidence intervals for a mean; the ordinary household bootstrap is not a complete complex-survey variance estimator.
- Dispersion is constant (Gamma, Tweedie) or homoscedastic on the log scale (log-normal); the Tweedie power was selected at the grid edge in Phase 4 and no Phase 4 grid was expanded.
- D4 provides quantiles at eight levels only (no tail model, no 95% interval, no CRPS or log score); conformal prediction was not performed.
- Comparisons among candidates on the same outer folds are selection-affected once one is chosen; synthetic validation does not prove validity for the MEPS population.
- The first executor launch ended with its shell call before any unit completed (an interrupted invocation recorded in the manifest); the run was restarted and completed in one invocation. The frozen protocol lists the run order primary, full_development, psu_grouped, panel26_to_panel27, while the executor ran primary, psu_grouped, panel26_to_panel27, full_development; the order does not affect any result.
- Calibration fits use cross-fitted training predictions from models trained on two thirds of the training rows while evaluation predictions come from the full refit; the stacking caveat in the protocol applies.

## 16. Reproducibility

- independent_rerun_all_within_tolerance: True
- independent_rerun_max_relative_difference: 0.0
- independent_rerun_units_refit: 12
- note: independent from-scratch refit of a predeclared subset; distinct from regeneration of reports from stored artifacts
- tolerance_cross_platform_relative: 1e-06
- tolerance_same_machine_relative: 1e-08

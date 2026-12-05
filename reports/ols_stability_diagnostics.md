# OLS numerical-stability diagnostics (Phase 5A)

> Development data only (HC-244, HC-252); Phase 4 predictions and artifacts untouched; aggregate results only. Variants are exploratory stability candidates, not model selections.

## 1. Verdict

**original implementation is correct and reproducible but numerically sensitive; retained, stability limitation documented.**

- Refit frozen OLS reproduces the stored Phase 4 predictions in every fold: True.
- Raw total expenditure removed as exactly redundant (sum of ten service components) in every fold: True.
- Exact dependency remaining in the final design (sequential residual share <= 1e-10): False; columns with a near-exact (< 1e-6) residual share by fold: [0, 0, 0, 0, 0]; smallest column tolerance (1/VIF against all other columns) over folds 4.62e-10.
- Condition numbers (standardized, with intercept) by fold: 2.79e+05, 2.67e+05, 1.9e+05, 2.55e+05, 2.69e+05; ill-conditioned: True.
- Independent solvers and equivalent representations agree within tolerance: True (largest solver discrepancy 7.265e-09% of the frozen RMSE).
- Substantive defect established: False.

## 2. Accounting dependencies in the training data

| fold | identity | share |r|<=$0.005 | share |r|<=$0.5 | mean |r| ($) | variance share of total |
| --- | --- | --- | --- | --- | --- |
| 0 | total_minus_service_components | 1.000 | 1.000 | 5.43e-13 | 2.35e-32 |
| 0 | total_minus_source_components | 0.803 | 0.803 | 0.23 | 2.53e-10 |
| 1 | total_minus_service_components | 1.000 | 1.000 | 5.13e-13 | 2.32e-32 |
| 1 | total_minus_source_components | 0.800 | 0.800 | 0.234 | 2.8e-10 |
| 2 | total_minus_service_components | 1.000 | 1.000 | 4.81e-13 | 1.29e-32 |
| 2 | total_minus_source_components | 0.801 | 0.801 | 0.233 | 4.96e-10 |
| 3 | total_minus_service_components | 1.000 | 1.000 | 5.32e-13 | 2.65e-32 |
| 3 | total_minus_source_components | 0.798 | 0.798 | 0.237 | 3.08e-10 |
| 4 | total_minus_service_components | 1.000 | 1.000 | 5.34e-13 | 2.28e-32 |
| 4 | total_minus_source_components | 0.799 | 0.799 | 0.235 | 2.71e-10 |

Columns dropped as exactly redundant by the frozen preprocessing: fold 0: IADLHP1=S, INSURCY1=7, MNHLTH1=S, RTHLTH1=S, RTHLTH2=S, SOCLIM1=S, TOTEXPY1, UNINSY1=1, WLKDIF1=M, WLKLIM1=S (identical sets in other folds are listed in the JSON).

## 3. Singular spectrum, rank and conditioning

| fold | columns | cond. standardized | cond. raw scale | cond. column-equilibrated | rank (frozen 1e-10) | rank (1e-6) | rank (1e-4) | effective rank | cond. dollar block |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 118 | 2.79e+05 | 7.18e+06 | 2.79e+05 | 118 | 118 | 117 | 99.9 | 1.96e+05 |
| 1 | 118 | 2.67e+05 | 5.09e+06 | 2.67e+05 | 118 | 118 | 117 | 100.0 | 1.88e+05 |
| 2 | 117 | 1.9e+05 | 3.17e+06 | 1.9e+05 | 117 | 117 | 116 | 99.7 | 1.36e+05 |
| 3 | 118 | 2.55e+05 | 5.07e+06 | 2.55e+05 | 118 | 118 | 117 | 99.9 | 1.82e+05 |
| 4 | 118 | 2.69e+05 | 7.27e+06 | 2.69e+05 | 118 | 118 | 117 | 99.7 | 1.9e+05 |

Columns with the largest variance inflation (fold 0): RXEXPY1 (2.16e+09), TOTMCDY1 (1.8e+09), TOTPRVY1 (1.06e+09), TOTMCRY1 (5.89e+08), OBVEXPY1 (5.43e+08), IPTEXPY1 (3.52e+08), HHAEXPY1 (2.32e+08), TOTSLFY1 (1.74e+08).

Smallest singular directions (fold 0):

- direction 1 (relative singular value 3.59e-06): RXEXPY1 (-0.55), TOTMCDY1 (+0.50), TOTPRVY1 (+0.38), TOTMCRY1 (+0.29), OBVEXPY1 (-0.27)
- direction 2 (relative singular value 0.00389): INSCOVY1=2 (-0.66), INSURCY1=2 (+0.56), INSURCY1=4 (+0.41), INSURCY1=6 (+0.29), PRVEVY1=2 (+0.00)
- direction 3 (relative singular value 0.00499): COGLIM1=S (-0.71), CHBRON1=S (+0.71), AGEY1X (-0.00), INSURCY1=2 (-0.00), INSCOVY1=2 (+0.00)

## 4. Coefficients: instability versus predictive instability

- OLS: mean pairwise fold correlation of coefficients 0.957; constant sign in 71% of the 116 common columns; median coefficient of variation 0.576.
- Ridge: mean pairwise fold correlation 0.953; constant sign 67%; median coefficient of variation 0.488.
- Person-level prediction standard deviation across the five fold models: OLS RMS $2,523 (p50 $607, p99 $5,541); ridge RMS $2,332 (p50 $518, p99 $4,961).

Share of the coefficient norm squared and of the evaluation-prediction scale carried by singular directions (fold 0):

| relative singular value | directions | share of coef. norm^2 | evaluation contribution RMS ($) |
| --- | --- | --- | --- |
| [1e-02, inf) | 115 | 9.95e-06 | 14,717 |
| [1e-03, 1e-02) | 2 | 4.29e-07 | 40 |
| [0e+00, 1e-05) | 1 | 1 | 72 |

## 5. Equivalent representations, solvers and rank tolerances (versus the frozen OLS)

| variant | out-of-fold RMSE | RMS prediction difference ($) | p99 |difference| ($) |
| --- | --- | --- | --- |
| gelsy | 18,916.9 | 1.374e-06 | 5.125e-06 |
| gelss | 18,916.9 | 1.987e-08 | 7.556e-08 |
| qr | 18,916.9 | 1.11e-08 | 4.409e-08 |
| normal_equations | 18,916.9 | 0.0007263 | 0.003068 |
| column_order_reversed | 18,916.9 | 3.412e-07 | 9.967e-07 |
| power_of_two_rescaled | 18,916.9 | 8.233e-06 | 2.983e-05 |
| float32_rounded_design | 18,917.0 | 1.022 | 3.641 |
| rcond frozen_1e-10 | 18,916.9 | 0 | 0 |
| rcond numpy_default | 18,916.9 | 0 | 0 |
| rcond 1e-08 | 18,916.9 | 0 | 0 |
| rcond 1e-06 | 18,916.9 | 0 | 0 |
| rcond 0.0001 | 18,917.5 | 136.1 | 497.2 |
| rcond 0.001 | 18,917.5 | 136.1 | 497.2 |

## 6. Deterministic removal of redundant accounting components (exploratory)

| variant | description | out-of-fold RMSE | change vs frozen OLS | RMS prediction difference ($) | condition number (fold 0) |
| --- | --- | --- | --- | --- | --- |
| frozen OLS | all 54 variables | 18,916.9 | 0 | 0 | 2.79e+05 |
| A_services_only | keep the ten service-type components; drop the total and the eight source totals | 19,097.7 | +0.96% | 2,108 | 238 |
| B_sources_only | keep the eight source totals; drop the total and the ten service-type components | 19,348.1 | +2.28% | 9,310 | 228 |
| C_total_only | keep only the prior-year total; drop all service and source components | 19,661.8 | +3.94% | 11,173 | 220 |
| E_no_log1p_copies | raw dollar scale only (removes the nonlinear duplicate of every dollar variable) | 18,813.2 | -0.55% | 1,836 | 2.41e+05 |
| F_log1p_only_dollars | log1p scale only for dollar variables | 22,984.1 | +21.50% | 18,105 | 249 |

## 7. Hypothetical input perturbations of the dollar inputs

| perturbation | model | RMS prediction change ($) | p99 |change| ($) | RMSE original -> perturbed |
| --- | --- | --- | --- | --- |
| P1_rounding_scale_absolute | ols_frozen | 459.9 | 1,211.8 | 18,917 -> 18,923 |
| P1_rounding_scale_absolute | ridge_phase4_alpha | 308.1 | 731.9 | 18,745 -> 18,748 |
| P1_rounding_scale_absolute | ols_A_services_only | 309.6 | 758.3 | 19,098 -> 19,102 |
| P1_rounding_scale_absolute | ols_C_total_only | 5.0 | 30.1 | 19,662 -> 19,662 |
| P2_independent_relative_0.1pct | ols_frozen | 8,013.7 | 24,114.0 | 18,917 -> 20,033 |
| P2_independent_relative_0.1pct | ridge_phase4_alpha | 14.9 | 24.4 | 18,745 -> 18,743 |
| P2_independent_relative_0.1pct | ols_A_services_only | 19.0 | 21.1 | 19,098 -> 19,094 |
| P2_independent_relative_0.1pct | ols_C_total_only | 16.8 | 39.2 | 19,662 -> 19,659 |
| P3_independent_relative_1pct | ols_frozen | 90,377.0 | 236,183.1 | 18,917 -> 76,423 |
| P3_independent_relative_1pct | ridge_phase4_alpha | 134.8 | 250.2 | 18,745 -> 18,769 |
| P3_independent_relative_1pct | ols_A_services_only | 166.1 | 231.6 | 19,098 -> 19,137 |
| P3_independent_relative_1pct | ols_C_total_only | 135.3 | 397.6 | 19,662 -> 19,647 |
| P4_identity_preserving_1pct | ols_frozen | 132.8 | 269.8 | 18,917 -> 18,889 |
| P4_identity_preserving_1pct | ridge_phase4_alpha | 124.3 | 250.8 | 18,745 -> 18,722 |
| P4_identity_preserving_1pct | ols_A_services_only | 127.7 | 245.3 | 19,098 -> 19,069 |
| P4_identity_preserving_1pct | ols_C_total_only | 137.2 | 395.2 | 19,662 -> 19,653 |

## 8. OLS versus ridge (out-of-fold, Phase 4 configurations)

- RMSE: OLS $18,917, ridge $18,745 (difference -172).
- Person-level prediction difference (ridge minus OLS): RMS $1,541, p50 $324, p99 $4,183; mean $-16.5 per person (aggregate ratio 0.9981).
- Spearman correlation 0.9936; top-5% set overlap 96.5% (Jaccard 0.932); top-5% capture OLS 29.0% versus ridge 29.0%.
- Coefficient norm ratio ridge/OLS by fold: 0.0023, 0.0007, 0.0033, 0.0021, 0.0010.
- ridge is a family Phase 4 approved as an additional stabilized candidate; calling it 'better' after seeing outer-fold results is selection-affected.

## 9. Interpretation and limits

Rounded MEPS expenditure components make the ten service components and the eight source totals nearly, but not exactly, dependent. Exact dependencies are removed by the frozen preprocessing as designed; near-exact (rounding-scale) dependencies are not removed by design and are the source of the large offsetting coefficients. The diagnostics distinguish that coefficient instability from predictive instability using the quantities above. Variants are fixed deterministic representations whose out-of-fold RMSE is an honest evaluation of that representation, but they were motivated by an observed instability, so no ranking of variants is a model selection. The original frozen OLS and its Phase 4 predictions are unchanged.

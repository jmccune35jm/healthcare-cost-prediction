# Phase 5 reporting reconciliation (Phase 6A)

supplementary reading of accepted Phase 5 artifacts; no accepted prediction, unit or report was changed.

## 1. Corrections to the Phase 5 completion report

- The Phase 5 completion report described the $100,000 event O/E ratios 0.655 (D1) and 0.500 (D2) as underprediction. O/E = observed / expected, so a ratio below 1 means the model OVERpredicts the event probability (mean predicted 1.42% and 1.87% against an observed 0.93%). D3 (0.826) also overpredicts at $100,000. The same direction applies to D3 at $25,000 and $50,000 (O/E 0.59 and 0.66); D1 at $25,000 (1.08) mildly underpredicts.
- The excess ratios 1.24, 0.56 and 3.45 are individual tail diagnostics at the person-specific 99% quantile (not fixed-dollar attachments): ratio > 1 (D1 1.24, D3 3.45) means the realised excess above the predicted 99% quantile is larger than the model implies; ratio < 1 (D2 0.56) means the model overstates it.
- The tag count '5 (no new ones)' was self-contradictory (see tag_reconciliation).

## 2. Event O/E ratios

O/E = (number of observed events) / (sum over persons of the predicted event probability); O/E < 1: the model OVERpredicts events; O/E > 1: it UNDERpredicts them

y >= threshold; predicted probability P(Y > threshold | x) (equal to P(Y >= threshold) for the continuous positive part)

**fixed_25000** (1264 observed events, prevalence 0.0861)

| model | mean predicted | sum predicted | O/E | reading |
|---|---|---|---|---|
| D1_two_part_gamma | 0.0796 | 1169.7 | 1.081 | underpredicts events |
| D2_two_part_lognormal | 0.0900 | 1321.8 | 0.956 | overpredicts events |
| D3_tweedie_cpg | 0.1455 | 2136.7 | 0.592 | overpredicts events |
| B0_training_marginal | 0.0861 | 1263.9 | 1.000 | approximately calibrated in aggregate |
| B1_prior_year_group_empirical | 0.0861 | 1264.0 | 1.000 | approximately calibrated in aggregate |

**fixed_50000** (496 observed events, prevalence 0.0338)

| model | mean predicted | sum predicted | O/E | reading |
|---|---|---|---|---|
| D1_two_part_gamma | 0.0380 | 557.7 | 0.889 | overpredicts events |
| D2_two_part_lognormal | 0.0437 | 641.2 | 0.774 | overpredicts events |
| D3_tweedie_cpg | 0.0512 | 751.4 | 0.660 | overpredicts events |
| B0_training_marginal | 0.0338 | 495.8 | 1.000 | approximately calibrated in aggregate |
| B1_prior_year_group_empirical | 0.0338 | 496.1 | 1.000 | approximately calibrated in aggregate |

**fixed_100000** (137 observed events, prevalence 0.0093)

| model | mean predicted | sum predicted | O/E | reading |
|---|---|---|---|---|
| D1_two_part_gamma | 0.0142 | 209.1 | 0.655 | overpredicts events |
| D2_two_part_lognormal | 0.0187 | 274.0 | 0.500 | overpredicts events |
| D3_tweedie_cpg | 0.0113 | 165.8 | 0.826 | overpredicts events |
| B0_training_marginal | 0.0093 | 136.9 | 1.000 | approximately calibrated in aggregate |
| B1_prior_year_group_empirical | 0.0093 | 136.9 | 1.001 | approximately calibrated in aggregate |

**training_p95** (731 observed events, prevalence 0.0498)

| model | mean predicted | sum predicted | O/E | reading |
|---|---|---|---|---|
| D1_two_part_gamma | 0.0517 | 759.4 | 0.963 | overpredicts events |
| D2_two_part_lognormal | 0.0584 | 858.0 | 0.852 | overpredicts events |
| D3_tweedie_cpg | 0.0824 | 1210.2 | 0.604 | overpredicts events |
| B0_training_marginal | 0.0500 | 734.8 | 0.995 | approximately calibrated in aggregate |
| B1_prior_year_group_empirical | 0.0500 | 735.0 | 0.995 | approximately calibrated in aggregate |

## 3. Individual tail excess ratios (person-specific quantiles)

ratio = sum_i (y_i - q_i)+ / sum_i (1 - a)(ES_i - q_i)+, q_i = person i's own predicted a-quantile, ES_i its integrated-quantile expected shortfall; pooled over all evaluated persons; thresholds are person-specific, not fixed dollars; ratio > 1: the model UNDERstates tail excess, < 1 it OVERstates it

| candidate | level | numerator ($) | denominator ($) | ratio | exceedance rate | nominal |
|---|---|---|---|---|---|---|
| D1_two_part_gamma | 0.950 | 15,145,023 | 23,351,647 | 0.649 | 0.0281 | 0.05 |
| D1_two_part_gamma | 0.990 | 6,497,464 | 5,243,825 | 1.239 | 0.0081 | 0.01 |
| D2_two_part_lognormal | 0.950 | 17,065,011 | 33,831,818 | 0.504 | 0.0490 | 0.05 |
| D2_two_part_lognormal | 0.990 | 6,876,573 | 12,195,875 | 0.564 | 0.0147 | 0.01 |
| D3_tweedie_cpg | 0.950 | 15,482,358 | 12,561,123 | 1.233 | 0.0908 | 0.05 |
| D3_tweedie_cpg | 0.990 | 7,840,596 | 2,271,759 | 3.451 | 0.0103 | 0.01 |

## 4. Fixed-dollar attachment excess ratios

ratio = sum_i (y_i - A)+ / sum_i E[(Y - A)+ | x_i] at a FIXED dollar attachment A; >1: the model understates excess above A; <1: overstates it

| attachment | persons exceeding | observed total excess ($) | D1_two_part_gamma | D2_two_part_lognormal | D3_tweedie_cpg | B0_training_marginal | B1_prior_year_group_empirical |
|---|---|---|---|---|---|---|---|
| 25,000 | 1264 | 44,632,042 | 0.779 | 0.519 | 0.750 | 1.000 | 1.001 |
| 50,000 | 496 | 24,596,791 | 0.662 | 0.389 | 0.933 | 1.001 | 1.002 |
| 100,000 | 137 | 11,126,932 | 0.557 | 0.262 | 1.507 | 1.001 | 1.004 |
| 250,000 | 19 | 3,265,432 | 0.522 | 0.152 | 6.385 | 1.000 | 1.003 |

The distributional candidates D1 and D2 overstate expected excess above fixed attachments in out-of-fold evaluation (ratios well below 1), D2 most strongly; the empirical prior-year-group baseline B1 is close to 1. This is a model-risk fact that Phase 6 carries into its comparisons; no model is selected or discarded on this basis alone.

## 5. Tweedie: misspecification versus implementation

The implementation reproduces its own closed forms and independent simulation to Monte Carlo accuracy. The large gap between the implied and the observed zero mass follows from the Tweedie structure P(Y=0)=exp(-mu^(2-p)/(phi(2-p))) at the carried power (grid edge 1.1) and the Pearson dispersion: an empirical misspecification of the carried configuration, not a demonstrated implementation defect.

- closed forms at the stored parameters (power 1.1, phi 1.495e+04, 14688 persons): max relative error of the mean 7.5e-15, of the variance 7.5e-15; zero mass equals exp(-lambda) exactly
- independent simulation, 120 persons x 20000 draws: max |z| of the mean 2.93, of the zero mass 2.07
- implied mean P(Y=0) 0.808 against an observed zero share 0.139

| mean | implied P(Y=0) | dispersion that would give the observed zero share |
|---|---|---|
| mu=500 | 0.980 | 151 |
| mu=2000 | 0.933 | 527 |
| mu=8000 | 0.785 | 1,835 |
| mu=20000 | 0.576 | 4,187 |

## 6. Tags and unit counts

The Phase 5 completion report wrote '5 local tags (no new ones)'. That sentence was wrong: the repository holds 5 tags because the one authorized Phase 5 tag, predictive-uncertainty-protocol-v1, was created in Phase 5 (4 tags existed at its start). No tag other than the authorized one was created.

| tag | commit | object | tagged | commit subject |
|---|---|---|---|---|
| model-development-protocol-v1 | 57c47c3 | tag | 2026-12-04 19:54:42 -0500 | Phase 4B-0: revise and freeze the model-development protocol (amendment 002: person-pooled selection, per-fold failure policy, H1/H3 definitions, full-roster temporal sensitivity) |
| predictive-uncertainty-protocol-v1 | 94d1d17 | tag | 2026-12-05 17:33:07 -0500 | Phase 5B: predictive-uncertainty protocol v1 (frozen), procedure and executor layers, synthetic validation, tests |
| research-spec-v1 | 7c0f3eb | tag | 2026-12-02 16:08:42 -0500 | Phase 2C: research specification finalization and freeze |
| research-spec-v1-amendment-001 | 35b7cad | tag | 2026-12-02 23:08:49 -0500 | Finalize specification amendment 001 as a separate approved record |
| research-spec-v1-amendment-002 | 4568279 | tag | 2026-12-04 10:46:09 -0500 | Phase 4B-0: finalize specification amendment 002 (approved record, verifier, tests) |

The figure 190 is a miscount first made in the Phase 4B completion report; 160 verified units are the correct count and no units are missing. This count is preserved.


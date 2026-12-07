# Healthcare Expenditure Prediction & Financial Risk Modeling

A quantitative research study of how well a person's **next-year health-care
expenditure** can be predicted from information available a year earlier, how
uncertain those predictions are, and what that implies for the spread of **aggregate**
expenditure in hypothetical populations. It uses public Medical Expenditure Panel
Survey (MEPS) longitudinal files, a protocol frozen before the data were analysed, and a
single final holdout evaluation whose outcome is reported even though its main
inferential tests did not meet their own validity conditions.

> **Scope.** This is research code and a research report. Outcomes are individual
> total expenditure in **constant 2024 dollars** from all payment sources, not
> insurer-paid claims or employer liability. Nothing here supports pricing,
> underwriting, savings or causal claims.

## Contents

[Overview](#overview) · [Objectives](#objectives) · [Data and cohort design](#data-and-cohort-design) ·
[Methodology](#methodology) · [Development findings](#primary-development-findings) ·
[High-cost concentration](#high-cost-concentration-and-ranking) ·
[Predictive distributions](#predictive-uncertainty-and-distributions) ·
[Aggregate risk](#aggregate-financial-risk-hypothetical-simulation) ·
[**Final holdout**](#final-holdout-findings-hc-257-panel-28) ·
[Limitations](#statistical-limitations) · [Reproducibility](#reproducibility) ·
[Repository](#repository-organization) · [Data use](#data-use-restrictions-and-citation) · [License](#license)

## Overview

Three different questions are kept separate throughout, because they need different
tools and are judged by different metrics:

| Question | Object predicted | Judged by |
|---|---|---|
| **Conditional-mean prediction** | expected next-year expenditure for each person | RMSE, MAE, calibration by decile |
| **Distributional prediction** | the whole predictive distribution of a person's expenditure (including the point mass at zero) | CRPS, interval coverage, aggregate predicted/observed |
| **Aggregate risk simulation** | the distribution of the *total* for a hypothetical population | simulated quantiles, tail loadings, excess over attachments |

Mean predictions are not distributions, and the aggregate simulation is a
**hypothetical** exercise built on fitted development-panel models; it is not a forecast.

## Objectives

Five pre-specified questions, fixed in a frozen protocol before the holdout was opened.
H1–H3 were designated directional-confirmatory *conditional on* the survey-design validity
conditions described below; H4 and H5 were designated descriptive.

* **H1** – does access to prior-year expenditure information lower prediction error, comparing
  the traditional full-feature model with the same model class without any first-year
  expenditure variables?
* **H2** – does the selected actuarial (Tweedie generalized linear) model beat ordinary least
  squares (OLS)?
* **H3** – does the selected nonlinear model beat the selected actuarial model?
* **H4** (descriptive) – does ranking people by the model's predicted mean capture more of
  next-year expenditure in the top 5% than ranking by prior-year expenditure?
* **H5** (descriptive) – how accurate is the aggregate predicted total (aggregate relative
  error and observed/expected)?

## Data and cohort design

* **Source:** AHRQ MEPS Household Component longitudinal files (public use):
  HC-244 (Panel 26, 2021–2022), HC-252 (Panel 27, 2022–2023), HC-257 (Panel 28,
  2023–2024). A retrospective, observational design: predictors come from year 1 of a
  panel, the outcome is year-2 total expenditure.
* **Constant 2024 dollars** via a documented price index, with one factor per panel and
  reference year.
* **Analytic cohort:** persons in scope and with positive longitudinal weight in both years
  and applicable year-1 and year-2 expenditure: 14,107 in the development panels
  (6,295 + 7,812) and 8,389 in the holdout.
* **Development panels:** HC-244 and HC-252 (Panels 26 and 27). Models were built and selected
  only here.
* **Holdout panel:** HC-257 (Panel 28). Its protocol, model artifacts and metrics were frozen
  before it was opened.
* **Overlap to keep in mind:** calendar year 2022 appears in both development panels, and the
  holdout predictor year (2023) is the Panel 27 outcome year. The panels contain different
  people but not different calendar periods, so the holdout is not a test on a fully unseen period.

## Methodology

* **Nested cross-validation** on the development panels: five household-grouped outer
  folds, three inner folds for tuning, so no household is split across training and test
  and tuning never sees the outer test fold. Results are pooled out-of-fold.
* **Model families:** mean and prior-year benchmarks; OLS (traditional); ridge (descriptive
  stabilized variant); two-part, Tweedie GLM (actuarial); random forest and histogram
  gradient boosting (nonlinear).
* **Predictive distributions:** two-part Gamma (D1) and lognormal (D2) models, a Tweedie
  compound Poisson–gamma (D3, diagnostic), a quantile-only construction (D4, incomplete),
  and empirical baselines.
* **Aggregate simulation:** Monte Carlo totals for hypothetical populations of development
  persons, with household dependence (one latent factor), systematic shock scenarios,
  parameter uncertainty (household-bootstrap refits) and composition uncertainty.
* **Frozen governance:** protocols, hypothesis wording, model artifacts, thresholds and
  disclosure rules were hashed and frozen before the data they govern were used; execution
  receipts form a hash chain ([governance record](docs/execution_governance_and_recovery.md)).

## Primary development findings

Pooled out-of-fold RMSE, constant 2024 dollars, development panels (14,107 persons):

| Model | RMSE | Note |
|---|---|---|
| Mean | 25,282 | benchmark |
| Prior-year persistence | 25,418 | benchmark |
| **OLS (primary)** | **18,917** | traditional; selected in 5/5 outer folds |
| Ridge | 18,745 | descriptive; outside every roster |
| Two-part | 23,090 | |
| Tweedie GLM | 22,079 | actuarial |
| Random forest | 21,157 | nonlinear (selected in all outer folds) |
| Hist. gradient boosting | 21,674 | nonlinear (selected on the full development set) |

![Out-of-fold RMSE and MAE](reports/figures/fig12_01_rmse_mae_comparison.png)

*Development evidence only. Pooled out-of-fold RMSE and MAE in constant 2024 dollars.*

**Why OLS stayed the primary model.** OLS was the pre-specified traditional benchmark and the
selection rule chose it; it was the lowest-error family among those on the pre-specified
roster. It is numerically sensitive (an ill-conditioned design; the median coefficient of
variation of coefficients across folds is 0.58). Ridge gave a modest improvement (18,745 vs
18,917), a lower coefficient variation (0.49) and better numerical stability, and ranks
people almost identically (Spearman 0.994), but it was defined in advance as a descriptive
variant and was **not** substituted for the primary model after the fact.

On the development panels the prior-year information was worth \$4,286 of RMSE (18.5%)
against the traditional model without it (H1), the actuarial model was *worse* than OLS by
\$3,162 (H2), and the nonlinear model improved on the actuarial model by \$922 (H3). These
are descriptive: the folds do not respect shared PSUs and no survey-design variance was
estimated.

## High-cost concentration and ranking

Expenditure is heavily concentrated: in the development panels the top 1%, 5% and 10% of
persons account for 20.2%, 46.7% and 63.2% of year-2 expenditure (Gini 0.771); 13.9% have no
expenditure; mean \$8,717 against median \$1,893.

![Concentration of expenditure](reports/figures/fig05_top_fraction_concentration.png)

*Development panels, unweighted. Share of total expenditure held by the top fractions.*

Ranking people by the model captured 29.0% of year-2 expenditure in the top 5% against 26.6%
for ranking by prior-year expenditure (a perfect-hindsight ranking would capture 46.7%).
Capture is a ranking diagnostic, not a savings estimate.

## Predictive uncertainty and distributions

Pooled CRPS (lower is better, dollars) on the development panels: D1 two-part Gamma 5,870,
D2 two-part lognormal 5,350, D3 Tweedie 6,025, prior-year-group empirical baseline 5,619.

* **Mean and tail miscalibration remain.** The distributions that score best do not reproduce
  both the mean and the tail: aggregate expected totals differ from observed totals by
  substantial margins (see the aggregate section).
* **Anchoring to the mean prediction failed** its pre-specified acceptance criterion
  (zero-target share 7.7%), so no anchored distribution is used.
* **D3** puts a mean probability of zero expenditure of 0.790 against an observed 0.139 and is
  diagnostic only. **D4** has quantiles but no CDF, CRPS, log score or 95% interval and
  cannot be compared on the same metrics.
* Log scores are not comparable across D1–D3 and baselines, so ranking uses CRPS.

## Aggregate financial risk (hypothetical simulation)

Phase 6 simulates the total expenditure of hypothetical populations (100 to 10,000 persons)
composed of development persons. Findings, all hypothetical and development-only:

* For the primary distribution (D2) the coefficient of variation of the aggregate falls from
  0.445 at 100 persons to 0.157 at 1,000 and 0.049 at 10,000: not exactly like 1/√N, because
  a few high-expected-cost persons dominate small populations. Household dependence is the
  only dependence estimated from data (latent correlation 0.069, interval 0.044–0.092).
* For the pooled development cohort, D2's expected total was \$167.4M against \$128.0M
  observed and D1's \$119.7M, so the choice of distribution matters more than the
  Monte Carlo error (37/37 simulation units met the convergence rule).
* Heavy tails drive attachment-point exposure; shock scenarios are stylized stress cases,
  not estimates.

![Hypothetical population diversification](reports/figures/fig14_02_population_diversification.png)

*Hypothetical aggregate simulation under fitted development-panel models; not a forecast,
price or observed outcome.*

## Final holdout findings (HC-257, Panel 28)

The frozen models were evaluated **once** on Panel 28 (8,389 persons; 105 strata, 259 PSUs,
154 design degrees of freedom). Predictions were sealed before outcomes were read. All amounts
are constant 2024 dollars.

**Mean prediction (RMSE).** Primary OLS \$25,834; ridge \$25,754; nonlinear \$25,603;
actuarial \$26,600; reduced traditional \$27,115; prior-year persistence \$27,553;
historical mean \$29,238. (The small advantages of ridge and the nonlinear model on the holdout
are descriptive; they are not a selection and the primary model was not changed.)

| Question | RMSE difference (baseline − candidate) | Marginal 95% interval | Reading |
|---|---|---|---|
| H1 prior-year expenditure information | +\$1,281 | \$479 to \$2,077 | candidate better, descriptive only |
| H2 actuarial vs OLS | −\$766 | −\$1,344 to −\$163 | actuarial worse, descriptive only |
| H3 nonlinear vs actuarial | +\$997 | \$359 to \$1,633 | nonlinear better, descriptive only |

![H1-H3 effects](reports/figures/fig15_02_h1_h3_effects.png)

*Final holdout, descriptive. Intervals are marginal, unadjusted household-bootstrap intervals.*

**Why H1–H3 are descriptive only.** The frozen protocol allowed the formal tests to be
treated as confirmatory only if the sample's survey design was stable enough. It required
that (**C7**) dropping any single sampling cluster (PSU) shifts the estimate by no more than
half a standard error, and (**C8**) no single cluster contributes more than 10% of the
variance. Neither condition held: dropping one PSU moved the estimates by 0.81, 0.84 and 0.89
standard errors, and one PSU contributed 34%, 36% and 40% of the variance for H1, H2 and H3.
Because the precision of the comparisons depends on a few clusters, the protocol reports the
differences as descriptive, the four Holm multiplicity slots are placeholders, the intervals
are unadjusted, and **no confirmatory rejection is claimed.** This is a pre-agreed outcome of
the protocol, reported as such.

**High-cost ranking (H4).** Model ranking captured 29.5% of realized expenditure in the top 5%
against 27.3% for ranking by prior-year expenditure (top 10%: 43.1% vs 42.2%; top 1%: 10.4% vs
9.8%); a hindsight ranking would capture 47.9% (top 5%). The gain is small and descriptive.

![High-cost capture](reports/figures/fig15_04_h4_capture.png)

*Final holdout, descriptive. Share of realized expenditure in the top fractions.*

**Aggregate prediction (H5).** Predicted total \$78.73M against observed \$84.36M:
observed/expected 1.0715, equivalently predicted/observed 0.933, an underprediction of 6.7%.
(Observed/expected and predicted/observed are different ratios and are kept distinct in the
reports.)

**Other holdout findings.**

* The OLS calibration in its lowest predicted-mean decile is poor (observed/predicted 28.08)
  because predicted means there are near zero or negative.
* Distributions: D1 pooled CRPS 6,589 (aggregate predicted/observed 0.865), D2 5,963 (1.261),
  D3 6,717 (0.955), against 7,510 (0.900) for the training-marginal baseline and 6,293 (0.932)
  for the prior-year-group baseline. The mean and tail miscalibration seen in development
  persists. Anchored variants were excluded.
* Holdout RMSEs are higher than development out-of-fold RMSEs because panels, years and
  populations differ; the two are not directly comparable.

**Governance disclosure.** The holdout is **not untouched**. Its predictors were accessed in
earlier attempts: an original attempt stopped on a mechanical integrity-check failure, and a
later attempt was interrupted. Both were corrected or recovered under frozen supplemental
protocols that changed no hypothesis, model, threshold or metric. One scientific evaluation
was completed. Details, receipt chain and limitations:
[`docs/execution_governance_and_recovery.md`](docs/execution_governance_and_recovery.md);
full results: [`reports/final_holdout_results.md`](reports/final_holdout_results.md).

## Statistical limitations

* Retrospective single-survey design with no external replication; one analyst and approver.
* Household and survey-design dependence; PSU-influence problems on the holdout (C7, C8).
* Heavy-tailed outcome; RMSE is dominated by a few persons.
* OLS collinearity and coefficient instability; negative OLS predictions.
* Distributions miscalibrated in mean and tail; failed mean anchoring; incomplete D4.
* Overlapping calendar years across panels.
* Individual expenditure is not insurer liability; hypothetical scenarios are not forecasts.
* Parameter, composition and dependence assumptions are part of the aggregate results'
  uncertainty and are only partly captured.

The full register is in
[`docs/limitations_and_threats_to_validity.md`](docs/limitations_and_threats_to_validity.md).

## Reproducibility

Python 3.12.6. Dependencies are installed from a hash-pinned lock.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --require-hashes -r requirements-phase4.lock
.venv/bin/python -m pip install --no-deps --no-build-isolation -e .
.venv/bin/python -m pytest
```

* **Without data**, in a clean clone, the suite runs on synthetic inputs and committed
  aggregate artifacts. Sixteen historical tests and twelve more guard on
  private, git-ignored local artifacts (development run outputs, the AHRQ archive and the
  execution receipts); all of these are skipped there with an explicit reason; in the full local
  environment only one test is skipped (a test that applies only before a human freezes a
  recovery protocol). Hosted CI cannot verify those local artifacts; see
  [`docs/reproducibility.md`](docs/reproducibility.md).
* **Platforms.** The original scientific environment is macOS arm64 (CPython 3.12.6); frozen
  artifacts, fitted-model digests and the committed figures reproduce there exactly (figures
  byte for byte). GitHub-hosted CI (`ubuntu-24.04`, x86-64) is a data-free *engineering*
  validation on synthetic data and committed aggregates: figures are compared by identical
  decoded pixels rather than bytes, and the synthetic fingerprint and recovery tests use
  manifests generated on the machine under test. **No cross-platform empirical
  reproducibility is claimed**; the empirical models were not refit on Linux. Details,
  including how the first hosted failures were diagnosed, are in
  [`docs/reproducibility.md`](docs/reproducibility.md#cross-platform-status-phase-8b-r1).
* **Scientific record:** `python -m healthcare_cost.publication.acceptance verify`
  rebuilds [`reports/final_scientific_acceptance_manifest.json`](reports/final_scientific_acceptance_manifest.json)
  and compares results, protocols, recovery protocols, model manifests, the receipt-chain
  head and executor identities. Tag-based checks need the project's tags to be present.
* **Re-running the empirical analyses** requires downloading HC-244, HC-252 and HC-257 from
  AHRQ; the final holdout evaluation is a one-time, authorized procedure and cannot be
  repeated as an independent test. See
  [`docs/reproducibility.md`](docs/reproducibility.md).
* **Notebooks** (`notebooks/`) are generated from committed aggregate JSON, carry no outputs
  or person-level data, and use deterministic cell ids.

## Repository organization

| Path | Contents |
|---|---|
| `src/healthcare_cost/` | package: `data`, `features`, `modeling`, `uncertainty`, `financial_risk`, `final_holdout`, `statistics`, `inference`, `governance`, `publication` |
| `configs/` | frozen specifications, protocols, authorizations and manifests |
| `docs/` | protocols, methodology, provenance, governance and limitations ([index](docs/index.md)) |
| `reports/` | generated aggregate reports and figures (no person-level data) |
| `notebooks/` | five presentation notebooks |
| `tests/` | synthetic-data unit tests and verifier tests |
| `data/`, `artifacts/` | local only, git-ignored (raw data, person-level predictions, models) |

Figures 01–13 come from development-phase renderers whose source files are hash-bound by
frozen protocols; their image labels were therefore preserved as produced. Figures 14 and 15
carry footers marking them as hypothetical and as final-holdout results respectively.

## Data use restrictions and citation

The code is MIT-licensed; the **data are not**, and are not included. MEPS public-use files are
governed by the AHRQ data use agreement: statistical reporting and analysis only, no attempt
to identify individuals, no linkage with individually identifiable records other than MEPS
and NHIS, and citation of AHRQ and MEPS. No raw or processed person-level records, predictions
or fitted models are distributed here. See
[`docs/data_use_and_citation.md`](docs/data_use_and_citation.md).

> Agency for Healthcare Research and Quality. Medical Expenditure Panel Survey (MEPS),
> Household Component Longitudinal Data Files HC-244 (Panel 26), HC-252 (Panel 27) and
> HC-257 (Panel 28), public-use files. Rockville, MD. https://meps.ahrq.gov/

This analysis is the author's own and is not endorsed by AHRQ.

## License

Code, configuration and documentation written for this repository: [MIT License](LICENSE),
copyright 2026 Joseph McCune. The MEPS data are separate and carry no open license.

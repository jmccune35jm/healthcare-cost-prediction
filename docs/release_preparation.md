# Publication preparation (local draft, nothing published)

Status: **Phase 8A draft for human review** (2026-12-07). No remote repository exists,
nothing has been pushed, no release has been created and no version tag has been
added. This file only holds proposed wording. Publication is Phase 8B and needs
explicit approval.

## Proposed repository name and description

Name: `healthcare-cost-prediction` (unchanged).

Description (GitHub, under 350 characters):

> Research code for predicting next-year health-care expenditure from public MEPS
> longitudinal data: nested CV, predictive distributions, hypothetical aggregate risk
> simulation, and one governed, descriptive holdout evaluation with its failures reported.

## Proposed topics

`healthcare-economics`, `actuarial-science`, `survey-statistics`, `meps`,
`predictive-modeling`, `risk-modeling`, `reproducible-research`,
`scikit-learn`, `statsmodels`, `python`

## Proposed release

Title: **v1.0.0 – Final holdout evaluation and publication readiness**

Release notes:

> **Healthcare Expenditure Prediction & Financial Risk Modeling 1.0.0**
>
> This is the first complete release of a research study that uses public MEPS
> longitudinal files (HC-244, HC-252 for development; HC-257 for a single final
> holdout) to study next-year individual health-care expenditure in constant 2024
> dollars.
>
> **What is in it**
> * A frozen research protocol, nested household-grouped cross-validation, and
>   comparisons of OLS, ridge, actuarial (Tweedie, two-part) and nonlinear models.
> * Predictive distributions scored by CRPS, and a hypothetical aggregate
>   financial-risk simulation.
> * One completed final holdout evaluation with a hash-chained execution record, a
>   scientific acceptance manifest and a publication audit.
>
> **What the holdout showed**
> * Descriptive RMSE differences for H1/H2/H3 of +\$1,281 / −\$766 / +\$997
>   (baseline − candidate). The frozen survey-design validity conditions C7 and C8
>   failed, so these are descriptive only and no confirmatory rejection is claimed.
> * High-cost ranking captured 29.5% of expenditure in the top 5% against 27.3% for
>   prior-year ranking (descriptive).
> * The aggregate predicted total was \$78.73M against \$84.36M observed
>   (observed/expected 1.0715, an underprediction of 6.7%).
>
> **Read this before using it**
> * The holdout is not untouched: its predictors were accessed in earlier attempts
>   (a mechanical failure and an interruption) before the one completed evaluation.
>   See `docs/execution_governance_and_recovery.md`.
> * Outcomes are individual expenditure, not insurer liability. Aggregate scenarios are
>   hypothetical. See `docs/limitations_and_threats_to_validity.md`.
> * Code is MIT-licensed. MEPS data are not included and are governed by the AHRQ
>   data use agreement; see `docs/data_use_and_citation.md`.
> * Python 3.12.6; install from the hash-pinned `requirements-phase4.lock`.
>   Not published to PyPI.

## Portfolio wording

Short:

> Built an end-to-end, protocol-governed study of health-care expenditure prediction on
> public MEPS data: nested CV across OLS, ridge, actuarial and ML models, predictive
> distributions, a hypothetical aggregate-risk simulation, and a single final
> holdout. The holdout's design-validity checks failed, so I report its results as
> descriptive and document the execution failures, recovery and limits openly.

Longer (for a project page):

> The project asks how well next-year expenditure can be predicted and how uncertain the
> predictions and their aggregates are. A protocol and its metrics were frozen before the
> holdout panel was opened; the evaluation then ran once. Prior-year information improved
> prediction on the holdout, an actuarial model did not beat OLS, and a nonlinear model
> was modestly better than the actuarial one, but a leave-one-PSU-out stability condition
> failed, so none of these is claimed as confirmed. The repository also documents a
> mechanical integrity-check failure and a process interruption that occurred before the
> completed evaluation and how they were handled without changing any model or metric.

## Figures proposed for the README (five, all already present)

| Figure | Evidence class | Purpose |
|---|---|---|
| `fig12_01_rmse_mae_comparison` | development | model comparison |
| `fig05_top_fraction_concentration` | development | concentration |
| `fig14_02_population_diversification` | hypothetical | aggregate dispersion |
| `fig15_02_h1_h3_effects` | holdout | H1–H3 and C7/C8 caveat |
| `fig15_04_h4_capture` | holdout | high-cost capture |

## Wording to avoid

Do not describe the work as production-ready, as validated for insurers or any
business use, or as statistically confirmed; do not describe the holdout as untouched;
do not describe aggregate scenarios as forecasts.

## Phase 8B checklist (repository published; first hosted runs required remediation)

Status update (Phase 8B-R1): the repository, history and tags were published in Phase 8B.
The first hosted runs exposed Linux-only test-infrastructure failures that were diagnosed
and remediated in Phase 8B-R1 (`reproducibility.md`, "Cross-platform status"). The release
is created only after a hosted run on the final commit passes. The list below is the
original plan.


1. Human review of the Phase 8A commit, of this file and of the items in
   `reports/phase8a_publication_audit.json` marked for human review.
2. Create the remote repository, with the description and topics above.
3. Push the history and all seven existing tags (the tag and ancestry tests need them).
4. Observe the first hosted CI run and record the result honestly.
5. Create the release and a `v1.0.0` tag only after steps 1–4 are accepted.

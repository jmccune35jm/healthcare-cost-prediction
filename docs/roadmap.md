# Roadmap

Status: **PROVISIONAL.** Phases, ordering and scope may change by recorded
decision. Each phase ends with a human review; no phase begins without approval.
Hypothesis wording is in `research_protocol.md`; none has been tested.

| Phase | Theme | Gate to leave the phase |
|---|---|---|
| 1 | Repository initialization and mathematical foundations | Phase 1 acceptance criteria met; human review |
| 2 | Data eligibility audit and protocol freeze (no modeling) | Frozen specification v1 approved |
| 3 | Data pipeline and leakage-tested feature construction | Development-panel pipeline reviewed |
| 4 | Traditional benchmarks (history baseline, linear, Tweedie/two-part) | Benchmark selected on development/validation only |
| 5 | Machine-learning models | Candidate set and tuning results reviewed |
| 6 | Evaluation: high-cost ranking, aggregate forecasting, financial risk, calibration and fairness | Validation-based conclusions reviewed |
| 7 | Single final holdout scoring and write-up | Holdout scored once; report reviewed |

## Phase 1 - Foundations (this phase)

* Independent repository, project-local `.venv`, hash-pinned dependency lock.
* Pure mathematical utilities with synthetic-input tests: prediction metrics,
  two-part aggregation, expenditure concentration, VaR/ES/excess of loss,
  predictive-interval metrics.
* Governance documents; provisional protocol; local CI definition (not run
  hosted).
* **Out of scope:** any data download or inspection, empirical estimators,
  simulation, underwriting or pricing.

## Phase 2 - Data eligibility audit and protocol freeze

* Verify the catalog entries, files, terms of use and citation; record provenance.
* Read documentation and codebooks; verify survey design variables, household
  structure, expenditure definitions and sentinel codes.
* Verify the panel partition, cohort independence and calendar-year overlap;
  propose changes for approval if needed.
* Variable-level admission policy (default exclude) and eligibility rules.
* Choose estimands (weighted/unweighted) per research question; pick metrics and
  the benchmark-selection protocol; settle price adjustment.
* Decide the freeze content and cut a tagged FROZEN specification **before** any
  model is fit.

## Phase 3 - Pipeline and features

* Loaders and recoding of sentinel codes; development panel only at first.
* Feature construction with synthetic leakage tests; preprocessing fitted on
  development data only.

## Phase 4 - Traditional benchmarks

* History-only baseline, linear regression, Tweedie GLM and two-part models.
* Selection of the "traditional statistical benchmark" for H3 using development and
  validation data only.

## Phase 5 - Machine learning

* Nonlinear models tuned on development/validation under the frozen protocol.
* New dependencies (e.g. pandas, scikit-learn, statsmodels, SciPy, matplotlib) are
  added in the phase that demonstrably needs them, each with a refreshed lock.

## Phase 6 - Evaluation

* Individual accuracy, prospective high-cost identification versus historical-cost
  ranking, aggregate forecast error, VaR/ES of aggregate exposure, interval
  coverage, calibration and subgroup diagnostics, with design-appropriate
  uncertainty.

## Phase 7 - Holdout and write-up

* One scoring of the final holdout with frozen specifications; deviations and any
  prior exposure disclosed; presentation notebooks and report.
* Release preparation (tag, README results section) only with approval.

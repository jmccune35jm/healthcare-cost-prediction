# Roadmap

Status: **PROVISIONAL.** Phases, ordering and scope may change by recorded
decision. Each phase ends with a human review; no phase begins without approval.
Hypothesis wording is in `research_protocol.md`; none has been tested. Nothing is
FROZEN. Phase 1 was approved at checkpoint `acccb36`; Phase 2A at `7a2e0c3`; **Phase 2B
is complete and awaiting human review.**

| Phase | Theme | Gate to leave the phase |
|---|---|---|
| 1 | Repository initialization and mathematical foundations | Phase 1 acceptance criteria met; human review |
| 2A | Documentation verification, acquisition, proposed research design | Approved at `7a2e0c3` |
| 2B | Structural verification on development files and a proposed research specification (no modeling, no freeze) | Human review of `configs/research_specification_proposed.json` (this commit) |
| 2C (if requested) | Resolve the listed decisions and freeze specification v1 | Frozen specification approved and tagged |
| 3 | Data pipeline and leakage-tested feature construction | Development-panel pipeline reviewed |
| 4 | Traditional benchmarks (history baseline, linear, Tweedie/two-part) | Benchmark selected on development/validation only |
| 5 | Machine-learning models | Candidate set and tuning results reviewed |
| 6 | Evaluation: high-cost ranking, aggregate forecasting, financial risk, calibration and fairness | Validation-based conclusions reviewed |
| 7 | Single final holdout scoring and write-up | Holdout scored once; report reviewed |

## Phase 1 - Foundations (approved)

* Independent repository, project-local `.venv`, hash-pinned dependency lock.
* Pure mathematical utilities with synthetic-input tests: prediction metrics,
  two-part aggregation, expenditure concentration, VaR/ES/excess of loss,
  predictive-interval metrics.
* Governance documents; provisional protocol; local CI definition (not run
  hosted).
* **Out of scope:** any data download or inspection, empirical estimators,
  simulation, underwriting or pricing.

## Phase 2A - Provenance and research design (done; awaiting review)

* Verified IDs, titles, panels, release dates, terms, citation request and
  documented counts for HC-244, HC-252, HC-257 from official AHRQ pages.
* Downloaded the three approved archives and documentation; recorded SHA-256 and
  sizes (`configs/data_manifest.json`); no person-level record opened.
* Acquisition, layout-parsing and registry-validation utilities with synthetic
  tests.
* Proposed (not frozen): Design B' cohort partition, outcomes, default-exclude
  feature registry, survey estimands, inflation unit, refined H1-H5, financial
  risk methodology.
* Clarified Phase 1 conventions (zero totals, undefined ratios, individual versus
  aggregate risk) with tests; additive helpers only.

## Phase 2B - Structural verification and research specification (done; awaiting review)

Delivered: price index, default-deny panel access, development-only extraction and
parsing, aggregate structural report, registry timing update, proposed
specification. Not done by design: any outcome analysis, any holdout access, a
freeze or a tag. The original procedure follows for reference.

1. Record the human decisions: partition (B' / A / C), HC-225/HC-234/HC-036,
   primary feature policy, monetary unit.
2. Retrieve the price index series (BEA PCE-Health; CMS PHC and GDP sensitivities)
   with vintage, URL and date; commit the series (not data).
3. Verify archive integrity again against the pins; extract **development
   panels only** (HC-244, HC-252) into git-ignored storage.
4. Structure-only checks (counts, field widths, reserved-code *presence* by
   variable, `YEARIND`/`ALL5RDS`/`LONGWT>0` consistency, record count versus the
   documented N, accounting identity of payment sources) without outcome
   analysis; log every check. Panel 28 is not extracted; if shape checks are
   needed they are done on file metadata only.
5. Resolve the [UNRESOLVED] items in the Phase 2A documents that these checks can
   settle (Round 3 window, priority-condition timing, single-PSU rule, weight
   handling when pooling); record the rest as limitations.
6. Write the FROZEN specification v1 (partition, population, outcomes, feature
   policy, estimands, metrics, thresholds from development rules, multiplicity)
   with a commit hash and tag, after explicit human approval; only then begin
   Phase 3.

## Phase 3 - Pipeline and features

* Loaders and recoding of sentinel codes; development panels only at first.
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

## Phase 2C - Specification freeze (done; awaiting review)

Delivered: cohort and pooling rules, bootstrap inference with synthetic validation,
lonely-PSU module, high-cost conventions, frozen specification v1, integrity
verification, local annotated tag `research-spec-v1`. Not done by design: EDA,
modeling, any holdout access, remote or push. Recommended Phase 3 (pipeline and
features) starts with the model-development protocol freeze (grids, run order),
development panels only.

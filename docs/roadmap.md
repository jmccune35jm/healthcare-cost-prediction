# Roadmap

Status (Phase 8A, 2026-12-07): **Phases 1–7B are complete; Phase 8A (documentation,
packaging and publication readiness) is complete and awaits human review.** The
roadmap below is the original planning table, preserved with its historical status
text, followed by the record of what was actually done (see
"Delivered phases and current status"). Phase 8B (repository creation, push, CI and
release) has not begun and needs explicit approval.

Historical header (Phase 2B): Status **PROVISIONAL.** Phases, ordering and scope
could change by recorded decision. Each phase ends with a human review; no phase
begins without approval. Phase 1 was approved at checkpoint `acccb36`; Phase 2A at
`7a2e0c3`; Phase 2B was awaiting human review when this table was written.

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
* Governance documents; provisional protocol; CI definition (first run hosted in Phase 8B).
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

## Delivered phases and current status (added in Phase 8A)

| Phase | What was delivered | Evidence class | Key artifact |
|---|---|---|---|
| 1–2C | Foundations, documentation verification, cohort design B′, frozen specification v1 | design | `research_protocol.md`, `specification_freeze_v1.md` |
| 3–4B | Data pipeline, exploratory analysis, nested-CV model development (M0–M7), OLS stability | development | `reports/model_development.md`, `reports/ols_stability_diagnostics.md` |
| 5 | Predictive distributions (D1–D4) and calibration | development | `reports/predictive_uncertainty.md` |
| 6 | Aggregate financial-risk simulation | development, hypothetical | `reports/financial_risk.md` |
| 7A | Final holdout protocol and model-artifact freeze, synthetic validation | design, synthetic | `final_holdout_protocol.md` |
| 7B (R1–R4) | Single final holdout evaluation with governed recovery | holdout | `reports/final_holdout_results.md`, `execution_governance_and_recovery.md` |
| 8A | Final documentation, packaging, publication readiness (no publication) | all | `index.md`, `release_preparation.md` |

The final holdout was evaluated once. H1–H3 are descriptive only because validity
conditions C7 and C8 failed. Superseded plans in the table above (for example the
original Phase 4/5 theme names) are kept for history.

## Not done, and open for a later decision

* **Phase 8B / 8B-R1:** the repository, history and tags were published and the first
  hosted CI runs observed; the Linux-only test failures were remediated in 8B-R1
  (`reproducibility.md`). The `v1.0.0` release follows a passing hosted run of the final
  commit.
* **Possible research extensions (not planned or approved):** an independent
  replication on a later MEPS panel; insurer-claims-based data for liability
  questions; a complete distribution for the quantile-only D4; a design-robust
  procedure for the PSU-influence problem. Each would require a new protocol and a
  new, truly unseen evaluation set; HC-257 cannot serve as one.

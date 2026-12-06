# Phase 7 proposed final-holdout checklist (DRAFT - not finalized, not executed)

**Status.** This is a proposal prepared at the end of Phase 6 for human review. It is not
a protocol, it is not frozen, nothing in it has been executed, and **it authorizes nothing**.
HC-257 remains sealed. No holdout feature pipeline, extraction, parsing, inspection or
summary exists or has been run. Every item below that says "decide" is open and belongs to
the reviewer; the proposal only lists what a final protocol would have to settle before any
access is considered.

Nothing in this checklist was chosen by looking at which models or scenarios were
favorable in the development evidence.

## 1. Gate sequence (all human decisions)

1. Human review of the Phase 6 report (`reports/financial_risk.md`) and of this draft.
2. A *separate* Phase 7 protocol document, frozen with a canonical digest and an annotated
   unsigned local tag (a new tag requires its own explicit authorization; no existing tag may
   move). Signing must not be claimed unless it is actually performed.
3. A separate written authorization that names the protocol digest, as in Phases 4-6, and a
   guard chain Phase 7 -> Phase 6 -> Phase 5 -> Phase 4.
4. Only then may the access policy be changed for a *single, predeclared* holdout read. Until
   then access remains default-deny.

## 2. Estimands and hypotheses to carry forward (from frozen records)

| Item | Source | What a final protocol must state |
|---|---|---|
| H1 expenditure-information contrast | model development protocol (amendment 002 U4) | exact candidate and comparator procedures, evaluation rows, contrast sign, whether confirmatory |
| H2 actuarial vs OLS | model development protocol | exact procedure definition (family and hyperparameters nested), frozen OLS comparator; ridge descriptive only |
| H3 nonlinear vs actuarial | model development protocol (amendment 002 U1) | nested nonlinear and actuarial procedures; development evidence gave no confirmatory claim |
| H4 ranking capture | model development protocol | descriptive only; k = ceil(f n), f = 5% primary, 1% and 10% sensitivities; capacity never optimized; no savings interpretation |
| H5 aggregate calibration | model development protocol | descriptive observed/expected per panel, no test |
| Inference | amendment 001 and frozen inference modules | PSU-clustered stratified linearized t on paired squared-error differences, one-sided, design df (PSU - strata) >= 100 or descriptive fallback, Holm m = 4 with the H4 placeholder p = 1 |

**Decide:** which contrasts are confirmatory, whether the Phase 6 aggregate quantities are
reported on the holdout at all (they are simulations, not holdout estimands, and would need
their own predeclared observed-versus-predicted aggregate comparisons), and the exact
one-sided alternative for each.

## 3. Models and procedures to freeze before access

- Mean predictors: OLS (primary mean, frozen) and ridge (separately identified stabilized
  candidate). **Decide** whether ridge is reported only descriptively.
- Complete distributions: D2 two-part log-normal (primary), D1 two-part Gamma (alternative),
  baselines B1 (mandatory) and B0. D3 (Tweedie) excluded from aggregation; D4 quantile-only.
- Mean-anchored constructions: none was promoted in Phase 6 (the frozen AC4 criterion failed).
  **Decide** whether any anchored construction may appear in Phase 7, and if so under what
  predeclared promotion rule. Promotion must not follow from the holdout result.
- The full-development refit procedure: exact hyperparameters, preprocessing and seeds, fitted
  once on development data, then applied unchanged. No refit or tuning after seeing holdout.

## 4. Thresholds, calibration and aggregation choices to predeclare

- High-cost thresholds and individual attachments (development used 25k, 50k, 100k and an
  exploratory 250k) and aggregate attachment multiples (110%, 120%, 125%, 150%).
- Calibration choices (none was adopted in Phase 6): **decide** whether any recalibration or
  mean anchoring is permitted, and fix it before access.
- Aggregate VaR and ES levels (95%, 99%) and the rule that aggregate VaR is never obtained by
  summing individual VaRs.
- Whether observed-versus-predicted aggregates are compared for whole panels only (large
  populations) or also for sampled sub-populations; replication counts and convergence rule.
- Handling of the known D2 mean overstatement and excess overstatement seen out of fold, stated
  as an expected failure mode rather than discovered afterwards.

## 5. Design-based inference assumptions

- Design degrees of freedom rule (PSU - strata >= 100) and what happens if the holdout design
  fails it (descriptive fallback, no p-values).
- Treatment of weights, strata and PSUs; the household bootstrap used in Phase 6 is not a
  complete survey variance estimator and must not be presented as one.
- Influential-PSU diagnostics and the rule for reporting them.
- Multiplicity: Holm m = 4 with the H4 placeholder (frozen), or a human-approved replacement.

## 6. Failure and stopping conditions to predeclare

- Data-integrity failures (digest, row counts, panel identity) stop the run; nothing is
  repaired or retried silently.
- Missing predictions, non-finite values, or an incomplete prediction set: no contrast is
  computed (frozen rule).
- Any attempt to read HC-257 outside the single authorized read is a stop condition.
- Failure of any pre-access verifier (historical, current-state, protocol, receipts) stops the
  run; failed integrity checks are never disabled or bypassed.

## 7. Required descriptive diagnostics (not selection criteria)

Panel-specific results; per-outer-fold directions; mean calibration (observed over expected,
O/E below 1 means overprediction); expected-excess calibration at each attachment; predictive
distribution scores (CRPS, interval coverage); tail exceedance rates; and disclosure review of
every output (cells below 11 suppressed, no maxima, no person-level quantile above the 99th
percentile).

## 8. Exact digests and records a final protocol must bind

| Record | Value at the end of Phase 6 |
|---|---|
| Phase 6 protocol digest | see `configs/financial_risk_protocol_v1.json` (`integrity.protocol_digest_sha256`) |
| Phase 6 authorization digest | see `configs/phase6_authorization.json` |
| Phase 6 tag | `financial-risk-protocol-v1` (annotated, unsigned, local) |
| Procedure code digest | recorded in `reports/financial_risk.json` (`provenance`) |
| Development dataset digest | recorded in `reports/financial_risk.json` (`provenance`) |
| Earlier protocols and amendments | research specification v1, amendments 001 and 002, model-development protocol, predictive-uncertainty protocol (all immutable) |

A final protocol must recompute and bind the *then-current* digests, never copy these.

## 9. Constraints that continue to apply

No remote and no push; no tag moves; consumer-credit-risk untouched (`8927b85`); no HC-225,
HC-234 or HC-036 download; no license is assigned to MEPS data; no credentials, paid API,
cloud, employer data or PHI; bounded workers and threads; no hosted-CI or signing claims;
total expenditure is not insurer-paid claims; no pricing or savings claims.

## 10. Not done (and not proposed to be done without approval)

Opening, parsing, summarizing or building features from HC-257; any holdout metric; any change
to the access policy; any Phase 7 code that reads holdout data; publishing the repository.

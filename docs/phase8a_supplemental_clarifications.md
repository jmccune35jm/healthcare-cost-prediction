# Phase 8A supplemental clarifications and errata

Status: **supplemental, non-frozen**, written 2026-12-07 in Phase 8A. It does not
change any frozen protocol, manifest, authorization, receipt, accepted result or
historical report. It records places where the wording of an earlier document or
of the generated final report is imprecise, superseded or incomplete, and what the
reader should rely on. The authoritative numerical source is the full-precision
accepted artifact `reports/final_holdout_results.json`.

## 1. Numerical warnings in the frozen scoring

* The accepted artifact records `distributions.numerical_warnings.counts_by_category`
  as an **empty mapping**: the recorder around the frozen distribution scoring
  captured no warnings. Its stored note ("frozen Phase 5 scoring code emitted these
  numpy warnings …") is conditional boilerplate that presupposes warnings; it does
  not describe an observed event and is **superseded by this statement**. The
  accepted artifact is not modified.
* The recorder wrapped only the distribution scoring. No recorder wrapped the
  mean-metric, calibration, high-cost, aggregate or inference sections, so whether
  those sections emitted warnings is **unknown**, not "none".
* What the accepted artifact does record is a deliberate numerical convention rather
  than a warning: negative predictions of the OLS family and of the baselines are
  floored before Gamma-deviance scoring. Counts of floored predictions among 8,389
  persons: primary OLS 662, ridge 637, reduced traditional OLS 797, prior-year
  persistence 972, and zero for the actuarial, nonlinear, historical-mean and
  calibrated-OLS predictions. This affects only the deviance metrics.
* A numerically sensitive quantity exists: the lowest predicted-mean decile of the
  primary OLS has observed/predicted ratio 28.08 because its predicted means are
  close to zero or negative. This is a calibration finding, not a warning, and it
  is why OLS calibration in the lowest decile should not be read as informative
  about size.
* Development-phase warning handling (convergence and conditioning warnings are
  converted to recorded fit failures in the frozen estimator wrappers) is described
  in the Phase 4B and Phase 5 reports and is unchanged.

## 2. "Two interruptions"

Some intermediate wording called the two earlier incomplete attempts "interruptions".
The accurate description is one mechanical failure (recorded exception,
`FAILED_FOR_REVIEW`) plus one process interruption, with a final uninterrupted
evaluation. See `execution_governance_and_recovery.md` section 3. The generated
final-holdout report was updated in Phase 8A to name the failed original attempt and
the interrupted later attempt, and to say that whether the interrupted attempt re-read
predictors was not recorded.

## 3. "Untouched" and "sealed" language

Before the original authorization the holdout was sealed. After receipt 4 it was
**accessed (predictors)**. Statements in Phase 3–7A documents that HC-257 is "sealed"
are correct for the time they were written and are preserved. No statement in this
release says the holdout was untouched.

## 4. Sign conventions and ratio directions

| Quantity | Definition | Direction |
|---|---|---|
| H1–H3 RMSE improvement | RMSE(baseline) − RMSE(candidate) | positive = candidate better |
| Observed/expected (O/E) | observed total ÷ predicted total | above 1 = underprediction |
| Predicted/observed | predicted total ÷ observed total | below 1 = underprediction |
| Aggregate relative error | (predicted − observed) ÷ observed | negative = underprediction |
| Calibration by decile | observed ÷ predicted | above 1 = underprediction |

The H5 aggregate: predicted \$78,730,843 vs observed \$84,363,189; O/E = 1.0715;
predicted/observed = 0.9332; relative error = −6.68%. The two ratios are never mixed
in this repository's reports; the distribution figure (fig15_06) shows predicted/observed.

## 5. Placeholder multiplicity slots

The four Holm slots in the accepted artifact are placeholders produced because the
validity conditions failed; they are not empirical p-values. The marginal one-sided
p-values in the artifact (H1 0.0079, H2 0.9825, H3 0.0120) are unadjusted descriptive
quantities and must not be read as confirmatory. The household-bootstrap intervals
are marginal, unadjusted and descriptive. No confirmatory rejection is supported.

## 6. Log scores are not comparable across distributions

The log scores of D3 (19.6 development, 21.3 holdout) are not comparable with those
of D1 and D2: D3 is a Tweedie compound Poisson-gamma with a point mass, and it has a
severe zero-mass misspecification (mean P(Y=0) 0.790 against an observed 0.139).
The baselines have no log score. Phase 8A therefore removed the log-score column
from the generated holdout distribution table and figure; the accepted JSON retains
them. Distributional comparison uses CRPS and aggregate predicted/observed.

## 7. Historical-verifier assertions that are superseded

Two historical verifiers still report a failure on the current repository. Both are
**expected** and are not execution or scientific defects; the current-state verifiers
(`governance.current_state verify`, `final_holdout.protocol verify --check-git`,
`final_holdout.r3_tools verify` and `publication.acceptance verify`) are authoritative.
`governance.current_state` itself documents the first one (see
`current_state_verification.md`).

1. `python -m healthcare_cost.governance.amendment_integrity --check-git` reports the
   failed check `no_additional_freeze_tag`. It was written when `research-spec-v1` was
   the only freeze tag; the six later tags (the two amendments and the four phase
   protocols) were created under authorizations recorded in
   `configs/authorized_subsequent_tags.json`.
2. `python -m healthcare_cost.final_holdout.r1_tools verify` reports "a recovery
   continuation was already authorized for this execution". That is correct after the
   single-use R1 authorization was consumed and replaced by the R3 authorization.

## 8. Figure provenance and labels

Figures 01–13 are produced by renderers inside directories whose source files are
hash-bound by the frozen protocols. Their image labels therefore cannot be edited
without breaking a frozen identity, and they were not edited. Their evidence class is
**development-only** (and they predate the holdout). Figures 14 carry a footnote that
they are hypothetical aggregate simulations; figures 15 carry a footer that they are
final-holdout descriptive results. Both footers were added by non-identity renderers
in Phase 8A and the figures were regenerated from committed aggregate JSON only.
`fig15_06` was renamed `fig15_06_distribution_metrics.png` because a `.gitignore` rule
(`*_scores.*`) had excluded its earlier name.

## 9. Development versus holdout levels of error

Holdout mean RMSEs (about \$25.6k–\$29.2k) are higher than the development
out-of-fold RMSEs (about \$18.7k–\$25.3k). Panels, years and populations differ, the
holdout outcome year is 2024, and the development figures are out-of-fold in
earlier panels. The two sets of numbers are not comparable like for like and no claim
of deterioration or stability is made from the difference. On the holdout, the
nonlinear model and ridge have slightly lower RMSE than OLS; this is not a selection
and the frozen primary model assignment was not changed.

## 10. Test counts and the reviewer-dependent skip

The suite has one expected skip: `tests/test_phase7b_r3_resume.py` line 334
(`test_an_unfrozen_protocol_cannot_authorize_an_execution`), skipped with the reason
"frozen by a human reviewer". The test asserts that an R3 protocol that is *not*
frozen cannot authorize execution. It is meaningful only while the protocol file has
a status other than `FROZEN`; a human reviewer froze it on 2026-12-07, so the
pre-freeze branch cannot be exercised on the committed state and the skip is the
intended result. The frozen state itself is verified by other tests and by
`r3_tools verify`. This is not a suppressed failure.

## 11. Information that cannot be checked without holdout access or local artifacts

Re-deriving the holdout cohort counts, re-running the evaluation, re-verifying the sealed
predictions byte-for-byte, re-checking receipts against the local archive and re-hashing
the development run outputs that the frozen manifest binds all require the git-ignored
`artifacts/` and `data/` content. Phase 8A made no HC-257 access beyond reading the local
receipt files (metadata) and aggregate reports. In a clean checkout these checks are skipped
by design (16 historical tests, listed in `tests/conftest.py`, and 12 tests that guard on
local receipts or run outputs) and the remaining checks verify the tracked identities and digests. This boundary
was discovered by running the existing suite in a clean clone: before the skip policy
existed, those 16 tests would have failed on a hosted runner (and one scan-pattern test was
tripped by Phase 8A's own new files and fixed).

# Execution governance and recovery of the final holdout evaluation

Status: **Phase 8A supplemental document** (2026-12-07). It adds a consolidated,
evidence-based account of how the single final holdout evaluation (HC-257, Panel 28)
was executed. It amends no frozen protocol, authorization, manifest or receipt.
Where a historical document says something different, the historical document stays
as written and this document explains the difference
(see also `phase8a_supplemental_clarifications.md`).

All times in the receipt table are UTC, as stored in the receipts. Human approval
dates in the governance files are local calendar dates (UTC-5); for example the
original authorization commit at 19:32 local on 2026-12-06 corresponds to the
`AUTHORIZED` receipt at 00:32:13Z on 2026-12-07.

## 1. Bottom line

* **One scientific holdout evaluation was completed.** Predictions were sealed
  before any outcome was read, and the evaluation ran once, in one uninterrupted
  invocation.
* **Predictors of HC-257 were accessed in earlier attempts.** The holdout is
  therefore *not* an untouched or never-viewed data set. It was never described as
  such after the first failure.
* **Two earlier attempts were incomplete.** One ended in a recorded mechanical
  failure; one ended because the process was interrupted. Neither read outcomes
  according to the available evidence (see the limits in section 6).
* **No hypothesis, estimand, model, preprocessing rule, threshold, inference rule or
  disclosure rule was changed** by any recovery step. The recovery steps changed
  how execution identity and consumption of authorization are verified.
* The inference disposition is **descriptive only**: validity conditions C7 and C8
  failed (section 5), so no confirmatory rejection is reported.

## 2. Chronology

| # | Step | Evidence | What it did and did not do |
|---|---|---|---|
| 1 | Freeze of the final holdout protocol and model artifacts (Phase 7A, commit `fb2882f`, tag `final-holdout-protocol-v1`) | protocol `0a9da030…93c0`; model-artifact manifest `e09e8bbc…bd3fe`; synthetic validation only | HC-257 was sealed and no authorization existed. |
| 2 | **Original authorized predictor access** (Phase 7B, commit `59698f9`) | receipts 1–4: `AUTHORIZED`, `ARCHIVE_VERIFIED`, `EXTRACTED`, `PREDICTORS_READ` at 00:32:13Z–00:32:14Z | A human completed a single-use authorization (digest `50323c5e…32d8`). The archive checksum was verified, the one required member was extracted and the predictor stage was read. This is the first access to any HC-257 record. |
| 3 | **Mechanical preprocessing-fingerprint failure** | receipt 5 `FAILED_FOR_REVIEW` at 00:33:05Z | The frozen integrity check compared a refit's preprocessing fingerprint with the manifest and reported a difference for all five model roles. The failure occurred before `PREDICTIONS_SEALED` and before the outcome stage. |
| 4 | **Investigation, synthetic and development reproduction** (Phase 7B-R1, commit `8e0a10d`) | `reports/phase7b_r1_reproduction.json`, `phase7b_r1_invariance.json`, `phase7b_r1_synthetic_validation.json`, `phase7b_r1_original_execution_evidence.json` | Root cause established from the frozen code and from synthetic and development-panel data only, with no further HC-257 access. |
| 5 | **Governed fingerprint correction** (Phase 7B-R1/R2, commits `8263f0f`, `91c1ffd`) | recovery protocol `29241bdb…ba94` frozen by a human on 2026-12-06; replacement authorization `f6d17560…17f1d4` | The check was split into a fitted-state fingerprint and recorded evaluation diagnostics. Nine original executor modules stayed byte-identical; four modules were added. |
| 6 | **Consumed recovery authorization and process interruption** | receipt 6 `NOTE RECOVERY_AUTHORIZED` at 03:33:26Z; no later receipt from that process | The replacement authorization was consumed. The process then ended without writing a receipt. See section 3 for what is and is not known. |
| 7 | **Durable bound-resume preparation** (Phase 7B-R3, commit `58a2428`) | `reports/phase7b_r3_*`; `docs/phase7b_r3_recovery_protocol.md` | Authorization consumption was separated from process invocation, an advisory ownership lock was added and prediction invariance was demonstrated on synthetic and development data. |
| 8 | **Structural assertion clarification** (identified separately) | `reports/phase7b_r3_structural_review.json`; frozen with the R3 protocol, commit `a955d12` | See section 4. It did not cause the original failure. |
| 9 | R3 protocol freeze and replacement authorization (commits `a955d12`, `0a5df24`) | R3 protocol `2e99e763…cdc1fe`; R3 authorization `932afb07…a2e2` | Human approval by Joseph McCune on 2026-12-07. |
| 10 | **Final uninterrupted execution** (Phase 7B-R4, commit `63fd027`) | receipts 7–14, 17:01:37Z–17:03:16Z | One invocation: authorization consumed, checkpoint verified, **predictions sealed (receipt 10) before outcomes were read (receipt 11)**, evaluated, reported, invocation ended `completed`. |
| 11 | **Descriptive-only inference disposition** | `reports/final_holdout_results.json` | Validity conditions C7 and C8 failed; H1–H3 are reported as descriptive differences. |

## 3. Reconciling the interruption count from evidence only

The wording "two interruptions" used in some intermediate discussion is imprecise.
The evidence supports this accounting:

| Attempt | Outcome | Evidence | Counts as |
|---|---|---|---|
| Original authorized execution | Orderly stop with a recorded exception (`FAILED_FOR_REVIEW`) | receipt 5 | one **mechanical failure** |
| Controlled continuation under the R1 recovery protocol | Process ended after the first recovery receipt, with no completion receipt and no failure marker | receipt 6 is the last receipt it wrote; `phase7b_r3_process_termination.json`, `phase7b_r3_execution_history.json` | one **process interruption** |
| Final R3 execution | Completed | receipts 7–14, `R3_INVOCATION_ENDED` with `outcome: completed` | zero failures, zero interruptions, zero bound resumes |

So there were **two incomplete earlier attempts** (one failure, one interruption)
and **one completed evaluation**. The interruption's cause is classified as a probable
shell-lifecycle termination with the exact signal unknown. Two probes were run with a benign
sleep process and no HC-257 access: a detached sub-shell started inside a foreground
call lost its process, while a command started with immediate backgrounding survived.
This is circumstantial and not a proof of cause (no signal record exists). The R3 invocation used the
surviving launch pattern.

Whether the interrupted process re-read the HC-257 predictor stage before it ended
is not recorded: the R1 recovery design called for it to be repeated, and no receipt
exists either way. For the final invocation, the predictor stage was repeated and
its digest matched the receipt-4 digest (`R3_CHECKPOINT`, receipt 9). The disclosure
therefore treats predictor access as having occurred in more than one attempt.

Separately, three **development-side** invocations were interrupted before the
holdout phase and are disclosed in the Phase 4B, 5 and 6 reports (the first Phase 4B
primary invocation, which ended with its shell call; one Phase 5 invocation that
never finished; and Phase 6 invocation `e23593ae`). They involved no HC-257 data and are not part of the count
above.

## 4. The structural assertion clarification

The frozen structural assertion (`executor.py::_structural`, unchanged) runs after
outcomes are read. It requires the number of analytic cases to equal the documented
`ALL5RDS = 1` record count (8,389 of the 8,872 records in the HC-257 file; the other
483 have `ALL5RDS = 0`) and the analytic weighted population to equal the documented
`ALL5RDS = 1` weighted population (321,415,177) to 0.1 million. That conflates two
different sets: the documented raw population, which is a property of the AHRQ file,
and the analytic cohort, which also requires both years' eligibility rules and is
only a subset of it. They coincide only if every `ALL5RDS = 1` record passes every
eligibility rule, which the documentation alone does not establish. A mismatch after
outcomes were read would have stopped the run for human review with no resume
possible.

The review (`reports/phase7b_r3_structural_review.json`) used documentation only and
no HC-257 records. It proposed a clarification (mode
`proposed_clarification_raw_population_and_analytic_cohort`): verify the raw counts
(8,872 / 8,389 / 483 and the weighted population) from predictor-stage fields before
any prediction or outcome access, and report the analytic cohort size with a
decomposition of any shortfall. No frozen condition is removed. A human approved it
as an execution-governance clarification, not a change of estimand, with the R3
freeze. It was **not** the cause of the original failure, which was the fingerprint
check. In the final run the analytic cohort was 8,389 persons and the shortfall was
zero.

## 5. The disposition of inference

The frozen policy requires leave-one-PSU-out stability (C7: maximum shift at most
0.5 standard errors) and limited single-PSU influence on variance (C8: maximum share
at most 0.10) before the design-based tests are treated as confirmatory. Observed
C7 shifts for H1/H2/H3 were 0.814 / 0.842 / 0.888 standard errors and C8 shares were
0.339 / 0.356 / 0.395. Both conditions failed for all three comparisons, so the
frozen policy reports the contrasts as descriptive and no confirmatory rejection is
claimed. The four Holm slots are placeholders. This is an accepted scientific
outcome, not an execution defect.

## 6. Receipt table (final chain, 14 receipts)

| # | State or event | UTC |
|---|---|---|
| 1 | AUTHORIZED | 2026-12-07T00:32:13Z |
| 2 | ARCHIVE_VERIFIED | 00:32:13Z |
| 3 | EXTRACTED | 00:32:13Z |
| 4 | PREDICTORS_READ | 00:32:14Z |
| 5 | FAILED_FOR_REVIEW | 00:33:05Z |
| 6 | NOTE RECOVERY_AUTHORIZED | 03:33:26Z |
| 7 | NOTE R3_AUTHORIZATION_CONSUMED | 17:01:37Z |
| 8 | NOTE R3_INVOCATION_STARTED | 17:01:37Z |
| 9 | NOTE R3_CHECKPOINT | 17:01:38Z |
| 10 | PREDICTIONS_SEALED | 17:02:33Z |
| 11 | OUTCOMES_READ | 17:02:33Z |
| 12 | EVALUATED | 17:03:16Z |
| 13 | REPORTED | 17:03:16Z |
| 14 | NOTE R3_INVOCATION_ENDED | 17:03:16Z |

Receipts 10 and 11 share a one-second timestamp; their order is established by the
hash-chain sequence, and the sealed-prediction digest named in receipt 10 is
recorded before the outcome-read receipt exists. The first six receipts are the
original evidence and are unchanged; the chain was only appended to. The receipts
themselves are git-ignored (they sit under `artifacts/`); the tracked evidence is the
set of digests in `reports/final_scientific_acceptance_manifest.json` and in the
frozen protocols.

## 7. Mechanical recovery versus methodology change

| Mechanical recovery (what happened) | Methodology change (what did not happen) |
|---|---|
| Replace an evaluation-dependent diagnostic counter in an integrity fingerprint by a fitted-state fingerprint plus recorded diagnostics | Change a transformation, unknown-category rule, model, hyperparameter, calibrator, feature policy, distribution, threshold, metric or hypothesis |
| Replace a single-use authorization to allow a controlled continuation | Start a second or independent evaluation, or reset the state to sealed |
| Separate consumption of authorization from the process invocation, with an ownership lock and resume classification | Choose or alter anything after seeing holdout outcomes |
| Clarify a structural assertion about raw population versus analytic cohort | Alter the estimand, the cohort, or the disclosure rules |

The development-data evidence that the correction does not alter predictions is in
`reports/phase7b_r1_invariance.json` and `reports/phase7b_r3_prediction_invariance.json`.
Observed evaluation-only increments of the diagnostic counter in the final run were
one or two rows per model role (receipt 10), which is the quantity that differed
between the manifest build and the authorized run.

## 8. Limitations of the governance mechanism

These limitations were accepted by the human approver and are restated here without
softening.

1. **Receipt chain.** The chain is hash-linked but has no external anchor.
   Deleting the last receipts is not detectable from the chain alone, and the chain
   is not tamper-proof storage. Receipts are local and git-ignored.
2. **Advisory lock.** Execution ownership is a local, advisory operating-system lock.
   It protects against concurrent invocations on one host, not against an operator
   who edits files.
3. **Missing HGB parameter fingerprint.** The manifest holds no parameter digest for
   the hist-gradient-boosting model (`parameter_digest` is null). Its identity rests
   on the configuration and the development-prediction digest.
4. **Selection instability.** The full-development procedure selected
   hist-gradient-boosting for the nonlinear role although random forest was chosen in
   all five outer folds. Both facts were disclosed before the freeze; random forest
   was not substituted.
5. **Recovery mechanism.** The recovery tooling is bespoke, local and was designed
   after the first failure. It is reviewed by one human approver. No cryptographic
   signature or verified identity is configured, and local tags are unsigned.
6. **Non-atomic artifact writes.** The frozen executor writes sealed-prediction and
   result artifacts non-atomically; the R3 design quarantines unnamed artifacts and
   requires exact reproduction (none were orphaned in the final run).
7. **Receipt- and file-based "outcomes unread" evidence.** The absence of a persisted
   outcome artifact does not by itself prove that no outcome value was ever held in
   memory; it is supported by the code path, which reaches the outcome reader only
   after predictions are sealed.
8. **Dead metadata.** `n_design_columns` is recorded from a non-existent key and is
   null everywhere; it was left unchanged.
9. **Numerical-warning record.** The frozen scoring did not record warnings; see
   `phase8a_supplemental_clarifications.md` item 1.
10. **Single approver.** The researcher who built the protocols also approved them.
    There was no independent review.

## 9. Information that could not be recovered

Everything in this document is recovered from tracked reports, frozen protocols,
receipts and commit history. The following could not be established and are not
asserted: the exact signal or cause that ended the interrupted process, whether that
process re-read the predictor stage, and any content of the HC-257 records beyond the
aggregate reports. No new look at HC-257 was taken to write this document.

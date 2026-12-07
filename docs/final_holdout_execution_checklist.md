# Final holdout execution checklist (Phase 7B; not executed, authorizes nothing)

**Status.** Prepared in Phase 7A for the human reviewer. Nothing below has been run.
HC-257 has not been extracted, parsed, inspected, summarized, featurized or evaluated, and
no authorization file exists. The earlier draft
(`docs/phase7_proposed_holdout_checklist.md`) is preserved unchanged; this checklist is the
operational counterpart of the frozen protocol (`docs/final_holdout_protocol.md`).

## A. Human gates before anything runs

1. Review `docs/final_holdout_protocol.md`, `reports/phase7a_reconciliation.md` and
   `reports/final_holdout_synthetic_validation.json`.
2. Confirm the protocol status is `FROZEN`, the annotated unsigned local tag
   `final-holdout-protocol-v1` exists and `python -m healthcare_cost.final_holdout.protocol verify --check-git`
   reports no problem. (No signature is claimed.)
3. Copy `configs/final_holdout_authorization_template.json` to
   `configs/phase7_authorization.json` and complete every `REQUIRED_FROM_HUMAN_REVIEWER`
   field: reviewer identity, date, approval statement, operator identity and the official
   AHRQ documented ALL5RDS case count and weighted population for Panel 28. Set `active`
   to `true`, set `document` to `phase7_authorization`, set `opens_holdout` to `true`,
   and recompute `integrity.authorization_digest_sha256`. The template itself never
   authorizes anything.
4. Confirm the executor identity in the authorization equals the executor modules digest
   printed by the protocol (`code_reference.executor_modules_digest_sha256`).
5. Commit the authorization locally before running (no remote, no push).

## B. Machine pre-checks (performed by the executor, stop on any failure)

- Phase 7 protocol FROZEN and verifying; Phase 6 -> 5 -> 4 guard chain verifying.
- Authorization names the exact protocol digest, executor identity, archive digest, member,
  operations and prohibited operations; single use; human approval fields complete.
- Final model artifact manifest verifies; the refit on development rows reproduces every
  development-part digest (parameters, preprocessing, development predictions) before any
  holdout prediction is released.
- HC-257 archive checksum, size, member name, member size and CRC-32 match (metadata only).
- Development dataset digest equals the manifest.

## C. Single authorized run

```
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m healthcare_cost.final_holdout.run execute
```

Lifecycle: `AUTHORIZED -> ARCHIVE_VERIFIED -> EXTRACTED -> PREDICTORS_READ ->
PREDICTIONS_SEALED -> OUTCOMES_READ -> EVALUATED -> REPORTED`, one immutable hash-chained
receipt per state. The prediction digest is receipted before any outcome is read. A second
`start` is refused.

## D. Stop conditions (stop for human review; never repair silently)

- Any digest, record-count, layout, column or structural-expectation mismatch.
- A nonfinite or exploding prediction (above the frozen ceiling).
- A failed development-part reproduction.
- A failure of the frozen disclosure audit of the report.
- Any receipt, seal or lifecycle verification failure.

## E. After the run

- `python -m healthcare_cost.final_holdout.run status` verifies the receipt chain and seal.
- Aggregate outputs only are written under `artifacts/final_holdout_runs/` (git-ignored);
  review them for disclosure before any aggregate is committed.
- Allowed continuations: `--kind resume` (interrupted, same protocol and authorization),
  `--kind deterministic_verification_rerun` and `--kind report_regeneration` (after
  completion; must reproduce the recorded result digest).
- The holdout is no longer untouched after the first authorized access. No new protocol may
  be created after results are described as independent confirmation. A post-access defect
  stops execution; receipts are preserved, the exposure is documented, mechanical
  corrections are distinguished from methodological changes and no model is retrained
  automatically.

## F. Constraints that continue to apply

No remote and no push; no tag moves; no signing claim; no repository publication; no
other source opened; total expenditure is not insurer-paid claims; no pricing,
underwriting or savings claim; consumer-credit-risk untouched (`8927b85`).

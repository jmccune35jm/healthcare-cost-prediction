# Supplemental execution-governance amendment: durable bound resume of the interrupted Phase 7B continuation

Protocol id: `phase7b-r3-durable-bound-resume`  
Status: **FROZEN**  
Digest: `2e99e763bb59e4bc50e5f261fdef98930aec485f00e41d3d22b98d4437cdc1fe`

> An execution-governance supplement that separates consuming an authorization from invoking a process, so that the same one-time evaluation can be resumed after a process interruption.  The original protocol, the frozen R1 recovery protocol, their manifests and authorizations are unchanged and remain governing.

## date

2026-12-06

## durable_bound_resume

- **atomic_receipts**: receipts are published by write, fsync and exclusive link (never partially visible, never duplicated) with bytes identical to the original ledger; handled signals are deferred while publishing
- **authorization_consumption**: exactly one R3_AUTHORIZATION_CONSUMED receipt (the first invocation) records the authorization digest, the structural assertion mode and every bound identity; it can never occur twice
- **binding**: ["original protocol, R1 recovery protocol, this protocol", "original and supplemental manifests", "original authorization and the consumed R1 replacement authorization", "the R3 authorization (digest recomputed)", "failed-execution identity and the six-receipt chain", "archive and extracted-file identities and the predictor-stage digest", "the R3 executor identity and the durable execution identity", "the last verified execution checkpoint"]
- **durable_execution_identity**: digest of the original protocol and authorization, the first receipt, the failed-execution identity, the R1 replacement authorization, the R1 consumption marker, the six-receipt chain, the archive, the extracted file and the predictor-stage digest
- **exclusive_ownership**: an operating-system advisory lock on a file in the run directory held for the whole invocation; the kernel releases it on any process end, so a free lock proves a previous owner record is stale; process ids are recorded as audit information only
- **idempotent_recovery**: a completed operation is recognized by its receipt and artifact digest and is verified, not repeated; unreceipted artifacts are quarantined (renamed, never deleted) and regenerated results must reproduce them exactly
- **invocation**: every invocation, including the first, appends R3_INVOCATION_STARTED naming the invocation id, host and pid, the previous invocations, the stale-owner evidence, the verified checkpoint and any quarantined artifact; a clean end or a handled signal appends R3_INVOCATION_ENDED
- **principle**: authorization consumption and process invocation are separate durable records bound to one durable execution identity
- **reset_prohibited**: the ledger is only appended to; the consumed R1 marker cannot be superseded, deleted, replaced or reset
- **scientific_path**: the unchanged frozen executor._run with the R1 corrected development-reproduction check; R3 adds verification wrappers only

## evidence

- **invariance_statement**: no model, preprocessing, calibration, prediction, metric, inference or disclosure code is modified; the R3 path seals identical predictions and results to the R1 path on synthetic data
- **report_sha256**: {"reports/phase7b_r3_execution_history.json": "4da4815133e58fa4713197240930b97be1dd5597a4c389b49e6147b32867021f", "reports/phase7b_r3_prediction_invariance.json": "1ad231ead96f6f388953ad6677f207687dcb5444b1877a914e7eb36feb4a0e11", "reports/phase7b_r3_process_termination.json": "fc60039b3d07a9adf4e88fb840ca45d0ea44f58784e7c2ea6a7c05e8edb7739e", "reports/phase7b_r3_structural_review.json": "ae5ffe63ca042db26244775971073c096d260fa1994a6da12cc30f66a7721f18"}
- **synthetic_validation**: reports/phase7b_r3_synthetic_validation.json
- **synthetic_validation_sha256**: 64f9a8ba28f89fa73eacdf98ce3054f6048903835465f8914bf26bbbf71038cf

## freeze

- **approved_by**: Joseph McCune
- **approved_on**: 2026-12-07
- **approved_protocol_digest_sha256**: 2e99e763bb59e4bc50e5f261fdef98930aec485f00e41d3d22b98d4437cdc1fe
- **statement**: I approve the R3 supplemental execution-governance protocol phase7b-r3-durable-bound-resume, canonical digest 2e99e763bb59e4bc50e5f261fdef98930aec485f00e41d3d22b98d4437cdc1fe, for freezing. It separates authorization consumption from process invocation so the same one-time evaluation can be resumed after verified process interruptions. It changes no hypothesis, estimand, model, threshold, inference rule or disclosure rule. It is not a new independent evaluation, and it does not make HC-257 untouched. I also approve the clarified structural assertion as an explicit execution-governance clarification, not a change to the scientific estimand. I accept the documented limitations: receipt-chain tail truncation, the local advisory lock, and a receipt store that is not tamper-proof.

## governance

- **formal_amendment_required**: False
- **freeze**: a human reviewer freezes this protocol by approving its exact digest; no tag is created and no existing tag is moved
- **rationale**: no scientific specification changes; a human reviewer may nevertheless require a formal amendment before freezing
- **signing**: no cryptographic signing is configured or claimed

## holdout_status

- **classification**: ACCESSED; PREDICTORS READ; NO PREDICTIONS SEALED; OUTCOMES NOT RECORDED AS READ
- **lock_file_present**: False
- **never_described_as_sealed_or_untouched**: True
- **outputs_directory_present**: False
- **sealed_directory_present**: False
- **unpublished_temporary_receipts**: []

## interruption

- **authorization_consumed**: True
- **classification**: process interruption, not a material failure
- **investigation**: a process interruption, not a material execution failure; the recommended cause is the shell lifecycle, with the stated uncertainty
- **lifecycle_state**: PREDICTORS_READ
- **report**: reports/phase7b_r3_process_termination.json
- **summary**: the R2 continuation consumed the R1 replacement authorization (receipt 6) and the process then ended without a further receipt

## interruption_semantics

- **after_outcome_access**: continuation uses only the sealed predictions verified against their receipt; retraining, reselection and prediction replacement are impossible and refused
- **checkpoint_table**: [{"classification": "interruption (nothing consumed)", "interruption": "before the R3 authorization is consumed", "permitted": "run the command again: the authorization is consumed normally", "state": "history of six receipts only"}, {"classification": "process interruption", "interruption": "immediately after consumption", "permitted": "resume: no second consumption; the same authorization, durable identity, executor and bindings are required", "state": "R3_AUTHORIZATION_CONSUMED is the last receipt"}, {"classification": "process interruption", "interruption": "during predictor-stage repetition", "permitted": "resume: the predictor stage is repeated and its digest must equal the PREDICTORS_READ receipt", "state": "PREDICTORS_READ (lifecycle), no new lifecycle receipt"}, {"classification": "process interruption", "interruption": "after predictor-stage verification", "permitted": "resume: the stage is repeated and verified again (deterministic)", "state": "R3_CHECKPOINT predictor_stage_verified recorded"}, {"classification": "process interruption (before any outcome access)", "interruption": "during prediction generation or while writing the sealed files", "permitted": "resume: unreceipted sealed files are quarantined, predictions are regenerated by the unchanged frozen procedures and must equal the quarantined complete artifact when one exists", "state": "PREDICTORS_READ; possibly unreceipted sealed files"}, {"classification": "process interruption", "interruption": "after predictions are sealed", "permitted": "resume: the sealed predictions and their metadata are verified against the receipt; nothing is refit or regenerated", "state": "PREDICTIONS_SEALED"}, {"classification": "process interruption", "interruption": "after outcome access", "permitted": "resume using only the verified sealed predictions; the re-read outcome-stage counts must equal the OUTCOMES_READ receipt; no refit, reselection or prediction replacement", "state": "OUTCOMES_READ"}, {"classification": "process interruption", "interruption": "during evaluation", "permitted": "resume: an unreceipted result file is quarantined and the deterministic evaluation must reproduce it exactly", "state": "OUTCOMES_READ; possibly an unreceipted result file"}, {"classification": "process interruption", "interruption": "during report generation", "permitted": "resume: the result file is verified against the EVALUATED receipt and the REPORTED receipt is appended", "state": "EVALUATED"}, {"classification": "complete", "interruption": "after completion", "permitted": "refused: nothing to resume; no second start", "state": "REPORTED"}]
- **definitions**: {"fail_closed": "anything not listed in the checkpoint table is refused before any state change", "material_failure": "an exception raised inside the evaluation or an integrity check failed after consumption (artifact or seal differs from its receipt, predictor stage differs, extracted file differs, structural acceptance fails, disclosure review fails); FAILED_FOR_REVIEW is written and no automatic resume exists", "process_interruption": "the process ended without writing FAILED_FOR_REVIEW (SIGKILL, shell lifecycle, power loss, or a handled SIGTERM/SIGHUP/SIGINT that records R3_INVOCATION_ENDED); resumable under these rules"}

## limitations

- receipt-chain tail truncation: the chain is hash-linked but has no external anchor, so deletion of the last receipts is not detectable by the chain alone; the receipt store is not tamper-proof storage and no such claim is made
- execution ownership is a local advisory operating-system lock: it protects against concurrent invocations on one host, not against an operator who edits the files
- the frozen executor writes the sealed-prediction and result artifacts non-atomically; an artifact that no receipt names is quarantined and the regenerated artifact must reproduce it exactly, a hard kill between artifact and receipt is therefore recoverable but costs a recomputation
- hist-gradient-boosting has no parameter digest in the manifest (parameter_digest is null): its identity rests on the configuration and the development-prediction digest
- n_design_columns is recorded from a nonexistent key (null everywhere) and is unchanged
- a material failure after outcomes were read (including a failed structural assertion) is not resumable: it stops for human review
- the executor produces the aggregate result file and receipts only; figures, notebook and the written report are generated afterwards from the sealed aggregate results

## parent

- **archive_sha256**: 07727bb87e8400cbf735ee539b738e5eee668ebe010668f3eb3031561b526cb8
- **durable_execution_id_sha256**: 7391bf6249c7bfdacb742a3e798946f0239350500e504b25e13370593143f07f
- **extracted_file_sha256**: 6cbdb5e8939d8cbe78acfb0bd01a263fd0f1974682178f088548ee9a9a3b6676
- **failed_execution_digest_sha256**: a8860cee8477a743cdb651d532f81c87a88788d2bd1e166b5a9dad10be3b9441
- **last_verified_checkpoint**: {"chain_head_sequence": 6, "chain_head_sha256": "0667a8c5f30b278b6b622797a205aaf0989ea80ed9788cbe44b9a3aed6cfb40c", "lifecycle_receipt_sequence": 4, "lifecycle_receipt_sha256": "27d93365336a81c7290a1fd720dc263acc4a64414f8d2120e44729c8f42f23f5", "lifecycle_state": "PREDICTORS_READ"}
- **original_authorization_digest_sha256**: 50323c5eb0f2d1cd6da65b2d3141fc76179ceafec5458749e6adc2f9321e32d8
- **original_executor_modules_digest_sha256**: 1c3a3b8dd7b744914d05409dcbfad2f3c1fa5ac87a301458053eefba074274ce
- **original_model_artifact_manifest_digest_sha256**: e09e8bbcfad3fefe35e4ee9ef50a4a10fba34c1cd6810842c090a40dd40bd3fe
- **original_protocol_digest_sha256**: 0a9da030537c1df9d2748b49d6429fbccfc563bb9923230728117f1d327af3c0
- **original_protocol_id**: final-holdout-protocol-v1
- **original_protocol_tag**: final-holdout-protocol-v1
- **predictor_stage_digest_sha256**: 0722d11c52d96829f05428d129dbe8e491c074226ba8fc3d5806e363135ce0ed
- **r1_consumption_marker_sha256**: 0667a8c5f30b278b6b622797a205aaf0989ea80ed9788cbe44b9a3aed6cfb40c
- **r1_corrected_executor_module_sha256**: {"artifacts.py": "bc1be754a925baf2a611cd0e8ffcd414feee9b1c7538d42857b91856bc9971ae", "evaluate.py": "78fe0c422055c153488c2eb9f0ef1e01785fc2f74dbe51a47d420db75758b1db", "executor.py": "c9f6fc263ca91c2ebfd7a586fa9692039329d76d513aadeed4bb5cb5188dd5bd", "fit.py": "49f77785eff7f00cfc3f3e00c27969442396b5630b0b2b2632876ec190624835", "frame.py": "ada5e99e51856a292c24b97261669ca647ca11eae7f8cc7aa3f9aae77ab3841e", "guard.py": "8557cc86ea3304d7cb98801b8a9bf2134f5aa2e9f3c9175bbfc02636c0c51b2c", "r1_executor.py": "a850c06e630044c05cc88be76f4951f00b0942d054c6aec9993fe8bc80b5da62", "r1_fingerprint.py": "16a20f2fdf8e98c63fa5b313f7541258f14eeab9f7f5dc1a5ad464b30d325028", "r1_manifest.py": "bc479b29b98e98216dd2d1a22cc86fed999ad1f283831e46bb7a75b75e33d609", "r1_run.py": "782b2c40e8cd19abf1d8535a0d16fbd78f7ff3a589ab8dbaa13a9edda6bcb7eb", "receipts.py": "9b3fc3c3fb9574af5adf412cc779ccf880466782992866a356d1d9e50f0ec19a", "run.py": "008d77015e3ee4fa0f7394b14c4a8a7b11419fd4291d8699023a48e1c5919508", "spec.py": "b1984675cc8bf6e8da48d92928a941da23b25143608bfea8b499f0cf2175a647"}
- **r1_corrected_executor_modules_digest_sha256**: 231130120abec76475b6dc070bedc9fd81450dd75160071dfdaf8fd4e9d2a3de
- **r1_recovery_protocol_digest_sha256**: 29241bdbdfc65ba588bb827809cfd8b1641660a1b57c830405c97d6c48ba1894
- **r1_recovery_protocol_freeze**: {"approved_by": "Joseph McCune", "approved_on": "2026-12-06", "approved_protocol_digest_sha256": "29241bdbdfc65ba588bb827809cfd8b1641660a1b57c830405c97d6c48ba1894", "statement": "I approve the supplemental recovery protocol phase7b-r1-mechanical-recovery, canonical digest 29241bdbdfc65ba588bb827809cfd8b1641660a1b57c830405c97d6c48ba1894, as a supplemental execution-governance correction. It separates evaluation-dependent diagnostics from invariant fitted-state verification while preserving the original development-reproduction requirements and prediction behavior. It amends no scientific specification and does not restore the holdout to an untouched state. I accept the documented recovery-consumption and receipt-chain limitations as non-blocking for this research project."}
- **r1_recovery_protocol_id**: phase7b-r1-mechanical-recovery
- **r1_replacement_authorization_digest_sha256**: f6d17560ac66a5545110f870ac56c9bf089d5e5f7884f44623638f395e17f1d4
- **r1_replacement_authorization_status**: CONSUMED (receipt 6); never reusable, superseded, deleted or reset
- **r2_verification_checkpoint**: 81358eae37677f76ce9e04c1b759e1423398066a
- **receipt_chain_head_sha256**: 0667a8c5f30b278b6b622797a205aaf0989ea80ed9788cbe44b9a3aed6cfb40c
- **six_receipt_chain_digest_sha256**: b92de0f498d6635ff14e654bdb2d40c43d46247c60c026c02cbd17679ac0df92
- **supplemental_manifest_digest_sha256**: a9f823c714ef09629e02b8d112faa673573ef07033937ae9a723322fe8f4151d
- **supplemental_manifest_file_sha256**: be477affac2865a1286546e6f87e39e2ca484b06d17c6223b6baf8f95ed7f4b6
- **supplemental_manifest_path**: configs/final_model_artifact_manifest_supplement_r1.json

## permitted_operations

- verify_original_r1_and_r3_protocol_identities
- verify_six_receipt_history_and_durable_execution_identity
- acquire_exclusive_execution_ownership
- consume_r3_authorization_once
- verify_checkpoint_artifacts_before_resume
- quarantine_unreceipted_interruption_artifacts
- repeat_predictor_stage_and_match_receipt_digest
- resume_same_execution_from_last_verified_checkpoint
- record_invocation_and_checkpoint_notes
- structural_validation
- generate_and_seal_predictions_before_outcome_scoring
- evaluate_frozen_metrics_and_hypotheses
- disclosure_reviewed_aggregate_reports

## phase

7B-R3

## prohibited_operations

- start a second or independent holdout evaluation
- reset, delete, overwrite or reorder any original receipt
- reset the holdout state to SEALED
- use the original authorization for any continuation
- refit, retune, recalibrate or reselect any model, preprocessing object or threshold
- change any transformation or unknown-category handling
- use holdout characteristics or outcomes to choose or modify the correction
- describe the holdout as sealed or untouched
- evaluate any metric not listed in the original protocol
- publish the repository, add a remote or push
- refit_or_retune_any_model_using_holdout_records
- learn_preprocessing_from_holdout_records
- select_models_thresholds_calibrators_or_capacities_using_holdout_outcomes
- evaluate_any_unlisted_metric_as_confirmatory
- open_any_other_source
- publish_or_push
- report_person_level_values
- supersede, delete, replace or reset the consumed R1 recovery authorization marker
- consume the R3 authorization more than once
- start a second or independent holdout evaluation
- regenerate, replace or refit predictions after outcomes were accessed
- resume after a FAILED_FOR_REVIEW marker without a new human decision
- resume under a different authorization, durable execution identity or executor
- run two invocations of the execution concurrently
- execute after the evaluation is complete

## r3_executor

- **added_modules**: ["r3_ownership", "r3_executor", "r3_run"]
- **command**: OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m healthcare_cost.final_holdout.r3_run execute
- **earlier_modules_unchanged**: True
- **execution_mechanism**: {"command": "OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m healthcare_cost.final_holdout.r3_run execute", "handled_signals": "SIGTERM, SIGHUP and SIGINT are converted into a recorded R3_INVOCATION_ENDED interruption note, which also documents the cause of any future interruption", "if_interrupted": "run the same command again: it resumes the same durable execution without consuming anything", "launch": "run it as a background tool call with block_until_ms: 0 and poll with AwaitShell; never as a detached subshell inside a foreground call"}
- **files_modified_not_bound_to_any_frozen_identity**: ["src/healthcare_cost/final_holdout/protocol.py (R3 module-list constants only)"]
- **module_sha256**: {"artifacts.py": "bc1be754a925baf2a611cd0e8ffcd414feee9b1c7538d42857b91856bc9971ae", "evaluate.py": "78fe0c422055c153488c2eb9f0ef1e01785fc2f74dbe51a47d420db75758b1db", "executor.py": "c9f6fc263ca91c2ebfd7a586fa9692039329d76d513aadeed4bb5cb5188dd5bd", "fit.py": "49f77785eff7f00cfc3f3e00c27969442396b5630b0b2b2632876ec190624835", "frame.py": "ada5e99e51856a292c24b97261669ca647ca11eae7f8cc7aa3f9aae77ab3841e", "guard.py": "8557cc86ea3304d7cb98801b8a9bf2134f5aa2e9f3c9175bbfc02636c0c51b2c", "r1_executor.py": "a850c06e630044c05cc88be76f4951f00b0942d054c6aec9993fe8bc80b5da62", "r1_fingerprint.py": "16a20f2fdf8e98c63fa5b313f7541258f14eeab9f7f5dc1a5ad464b30d325028", "r1_manifest.py": "bc479b29b98e98216dd2d1a22cc86fed999ad1f283831e46bb7a75b75e33d609", "r1_run.py": "782b2c40e8cd19abf1d8535a0d16fbd78f7ff3a589ab8dbaa13a9edda6bcb7eb", "r3_executor.py": "721fdba31e7efb2b3fad815c64d5dc9d2710af90033074e7699f9e4412dd1c54", "r3_ownership.py": "7457f71f489dfb5430c005f034d15f90330d096a209b7a049bd759706624089d", "r3_run.py": "aeb28bf1bba77526b02a17380cdca2455e9ebce7b104b95b3f4d24fa92243d4c", "receipts.py": "9b3fc3c3fb9574af5adf412cc779ccf880466782992866a356d1d9e50f0ec19a", "run.py": "008d77015e3ee4fa0f7394b14c4a8a7b11419fd4291d8699023a48e1c5919508", "spec.py": "b1984675cc8bf6e8da48d92928a941da23b25143608bfea8b499f0cf2175a647"}
- **modules**: ["spec", "frame", "fit", "evaluate", "receipts", "guard", "executor", "artifacts", "run", "r1_fingerprint", "r1_manifest", "r1_executor", "r1_run", "r3_ownership", "r3_executor", "r3_run"]
- **modules_digest_sha256**: 5981d36710cb4ca0ed8e1de2a9fed65960f06f6f94118f1a254a16e739e3ba2f

## required_new_authorization

- **human_fields**: ["required_human_approval.approved_by", "required_human_approval.approved_on", "required_human_approval.statement", "authorized_executor.operator_identity", "structural_assertion_mode (an explicit choice)", "re-confirmation of the documented structural expectations", "active=true and a recomputed integrity digest"]
- **original_authorization_not_reusable**: True
- **r1_authorization_not_reusable**: True
- **target_file**: configs/phase7b_r3_authorization.json
- **template**: configs/phase7b_r3_authorization_template.json

## structural_assertion

- **default_mode**: frozen_original
- **finding**: the frozen assertion conflates two populations; if any ALL5RDS=1 record fails an unchanged eligibility rule it would stop the run for human review after the outcomes were read, which no automatic resume can undo
- **proposed_clarification_mode**: proposed_clarification_raw_population_and_analytic_cohort
- **review_report**: reports/phase7b_r3_structural_review.json
- **rule**: the frozen assertion is unchanged and remains the default; the authorization must explicitly choose a mode and the choice is bound in the consumption receipt; no change is made without explicit human review

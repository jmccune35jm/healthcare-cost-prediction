# Supplemental recovery protocol: mechanical correction of the preprocessing fingerprint check

Protocol id: `phase7b-r1-mechanical-recovery`  
Status: **FROZEN**  
Digest: `29241bdbdfc65ba588bb827809cfd8b1641660a1b57c830405c97d6c48ba1894`

> A mechanical integrity-check correction that lets the failed, one-time Phase 7B execution continue under the original protocol.  The original protocol, manifest and authorization are unchanged and remain the governing documents.

## corrected executor

- **command**: python -m healthcare_cost.final_holdout.r1_run execute
- **module_sha256**: {"artifacts.py": "bc1be754a925baf2a611cd0e8ffcd414feee9b1c7538d42857b91856bc9971ae", "evaluate.py": "78fe0c422055c153488c2eb9f0ef1e01785fc2f74dbe51a47d420db75758b1db", "executor.py": "c9f6fc263ca91c2ebfd7a586fa9692039329d76d513aadeed4bb5cb5188dd5bd", "fit.py": "49f77785eff7f00cfc3f3e00c27969442396b5630b0b2b2632876ec190624835", "frame.py": "ada5e99e51856a292c24b97261669ca647ca11eae7f8cc7aa3f9aae77ab3841e", "guard.py": "8557cc86ea3304d7cb98801b8a9bf2134f5aa2e9f3c9175bbfc02636c0c51b2c", "r1_executor.py": "a850c06e630044c05cc88be76f4951f00b0942d054c6aec9993fe8bc80b5da62", "r1_fingerprint.py": "16a20f2fdf8e98c63fa5b313f7541258f14eeab9f7f5dc1a5ad464b30d325028", "r1_manifest.py": "bc479b29b98e98216dd2d1a22cc86fed999ad1f283831e46bb7a75b75e33d609", "r1_run.py": "782b2c40e8cd19abf1d8535a0d16fbd78f7ff3a589ab8dbaa13a9edda6bcb7eb", "receipts.py": "9b3fc3c3fb9574af5adf412cc779ccf880466782992866a356d1d9e50f0ec19a", "run.py": "008d77015e3ee4fa0f7394b14c4a8a7b11419fd4291d8699023a48e1c5919508", "spec.py": "b1984675cc8bf6e8da48d92928a941da23b25143608bfea8b499f0cf2175a647"}
- **modules**: ["spec", "frame", "fit", "evaluate", "receipts", "guard", "executor", "artifacts", "run", "r1_fingerprint", "r1_manifest", "r1_executor", "r1_run"]
- **modules_digest_sha256**: 231130120abec76475b6dc070bedc9fd81450dd75160071dfdaf8fd4e9d2a3de
- **original_modules_unchanged**: True

## correction

- **corrected_fingerprint_semantics**: {"components_added": ["imputation parameters (per-variable medians)", "category vocabularies (kept tokens, reference level, rare-level handling)", "structural and missing indicator rules; log transformations", "scaling parameters (means and scales)", "constant-column and redundancy masks", "raw and final feature ordering with column owners", "modeling kinds of the requested columns", "numerical conventions (minimum column count, redundancy tolerance, float64)", "digest of the transformed training matrix"], "evaluation_diagnostics": "recorded for audit, never ignored silently; must not fall below the development-only value", "fitted_state_digest_sha256": "digest_json of every prediction-relevant fitted component and of the transformed training matrix", "training_metadata_digest_sha256": "digest_json of the class A and B metadata fields"}
- **description**: Separate the fitted preprocessing identity from the evaluation-dependent diagnostics.  The corrected check keeps every original check except the evaluation-dependent preprocessing fingerprint, which is replaced by (a) a fitted-state fingerprint covering every prediction-relevant preprocessing component and (b) the digest of the training-side metadata.  The diagnostic counter remains recorded in the receipts.
- **files_added**: ["src/healthcare_cost/final_holdout/r1_fingerprint.py", "src/healthcare_cost/final_holdout/r1_manifest.py", "src/healthcare_cost/final_holdout/r1_executor.py", "src/healthcare_cost/final_holdout/r1_run.py"]
- **files_modified_not_bound_to_any_frozen_identity**: ["src/healthcare_cost/final_holdout/protocol.py"]
- **latent_issue_noted_not_changed**: fit.fit_records records n_design_columns from a key that does not exist (None in the manifest and in every run); left unchanged because it is compared identically
- **original_fingerprint_semantics**: digest_json(FoldPreprocessor.metadata()), including unseen_level_rows_transformed (class C)
- **protocol_py_change**: the default executor identity is now original plus corrected modules; the original protocol section, template and verifier keep using the original module list, so the original protocol still verifies
- **unchanged**: ["every transformation and the unknown-category handling", "every model, parameter, hyperparameter, feature policy and calibrator", "distributions, eligibility, thresholds, inference, metrics and multiplicity, the financial-risk estimand and the disclosure rules", "the nine original executor modules and all dependency directories"]

## date

2026-12-06

## evidence

- **invariance_statement**: development-only and synthetic comparisons require exact equality of parameters, development predictions, distribution digests and evaluation-row predictions across evaluation populations; see the invariance and synthetic validation reports
- **report_sha256**: {"reports/phase7b_r1_invariance.json": "349796844162303bacafa8f37ea5db4605a32f718d51ebbdc2cce0fbacfbb0ce", "reports/phase7b_r1_original_execution_evidence.json": "4f90873e2ef2d06424d880f6c0c2e1d76942a89d047c0db470dc7987ba0f837c", "reports/phase7b_r1_reproduction.json": "968c222cbe752e77608d3efd8909121f30e757f5aa1790583e4a7018769f31f7", "reports/phase7b_r1_synthetic_validation.json": "12d22291e1cfce95e10f4556cb150922c1d4e5d356881ac728ff12917ce01e71"}

## freeze

- **approved_protocol_digest_sha256**: 29241bdbdfc65ba588bb827809cfd8b1641660a1b57c830405c97d6c48ba1894
- **approved_by**: Joseph McCune
- **approved_on**: 2026-12-06
- **statement**: I approve the supplemental recovery protocol phase7b-r1-mechanical-recovery, canonical digest 29241bdbdfc65ba588bb827809cfd8b1641660a1b57c830405c97d6c48ba1894, as a supplemental execution-governance correction. It separates evaluation-dependent diagnostics from invariant fitted-state verification while preserving the original development-reproduction requirements and prediction behavior. It amends no scientific specification and does not restore the holdout to an untouched state. I accept the documented recovery-consumption and receipt-chain limitations as non-blocking for this research project.

## governance

- **formal_amendment_required**: False
- **freeze**: a human reviewer freezes this protocol by approving its exact digest (r1_protocol.freeze_recovery_protocol); no tag is created and no existing tag is moved
- **rationale**: no hypothesis, estimand, model, threshold, inference or disclosure rule changes; the original protocol itself anticipates distinguishing mechanical corrections from methodological changes after a post-access defect.  A human reviewer may nevertheless require a formal amendment before freezing.
- **signing**: no cryptographic signing is configured or claimed

## holdout status

- **classification**: ACCESSED; PREDICTORS READ; OUTCOMES REPORTEDLY UNREAD
- **never_described_as_sealed_or_untouched**: True
- **no_additional_access_during_phase_7b_r1**: True
- **outcome_unread_evidence**: {"failure_occurred_before_sealing_and_before_the_outcome_stage": true, "limitation": "evidence is receipt- and file-based; the absence of a persisted outcome artifact does not by itself prove that no outcome value was ever held in memory, but the frozen code path does not reach the outcome reader before sealed predictions exist", "no_OUTCOMES_READ_receipt": true, "no_PREDICTIONS_SEALED_receipt": true, "no_final_outputs_directory": true, "no_sealed_directory": true, "outcome_stage_reader_runs_only_after_prediction_sealing": true, "run_directory_entries": ["receipts"]}
- **predictor_access**: the predictor stage of HC-257 was read once during the failed execution (receipt PREDICTORS_READ)

## nature

- **changes_any_hypothesis_estimand_model_threshold_inference_or_disclosure**: False
- **is_amendment_of_the_original_protocol**: False
- **is_new_independent_evaluation**: False
- **modifies_original_protocol**: False
- **statement**: A mechanical integrity-check correction that lets the failed, one-time Phase 7B execution continue under the original protocol.  The original protocol, manifest and authorization are unchanged and remain the governing documents.

## parent

- **archive_sha256**: 07727bb87e8400cbf735ee539b738e5eee668ebe010668f3eb3031561b526cb8
- **checkpoints**: {"phase7a_checkpoint": "fb2882fd1cdd58328f9e89f18d48c1a42f6cd9c5", "phase7b_authorization_checkpoint": "59698f9a80167d091feb122c866d1d228b3514ab"}
- **extracted_file_sha256**: 6cbdb5e8939d8cbe78acfb0bd01a263fd0f1974682178f088548ee9a9a3b6676
- **failed_execution_digest_sha256**: a8860cee8477a743cdb651d532f81c87a88788d2bd1e166b5a9dad10be3b9441
- **original_authorization_digest_sha256**: 50323c5eb0f2d1cd6da65b2d3141fc76179ceafec5458749e6adc2f9321e32d8
- **original_error_message**: refit does not reproduce the frozen artifacts: actuarial: preprocessing_digest_sha256 differs from the manifest; nonlinear: preprocessing_digest_sha256 differs from the manifest; primary_ols: preprocessing_digest_sha256 differs from the manifest; ridge: preprocessing_digest_sha256 differs from the manifest; traditional_reduced: preprocessing_digest_sha256 differs from the manifest
- **original_executor_module_sha256**: {"artifacts.py": "bc1be754a925baf2a611cd0e8ffcd414feee9b1c7538d42857b91856bc9971ae", "evaluate.py": "78fe0c422055c153488c2eb9f0ef1e01785fc2f74dbe51a47d420db75758b1db", "executor.py": "c9f6fc263ca91c2ebfd7a586fa9692039329d76d513aadeed4bb5cb5188dd5bd", "fit.py": "49f77785eff7f00cfc3f3e00c27969442396b5630b0b2b2632876ec190624835", "frame.py": "ada5e99e51856a292c24b97261669ca647ca11eae7f8cc7aa3f9aae77ab3841e", "guard.py": "8557cc86ea3304d7cb98801b8a9bf2134f5aa2e9f3c9175bbfc02636c0c51b2c", "receipts.py": "9b3fc3c3fb9574af5adf412cc779ccf880466782992866a356d1d9e50f0ec19a", "run.py": "008d77015e3ee4fa0f7394b14c4a8a7b11419fd4291d8699023a48e1c5919508", "spec.py": "b1984675cc8bf6e8da48d92928a941da23b25143608bfea8b499f0cf2175a647"}
- **original_executor_modules_byte_identical_to_the_authorized_identity**: True
- **original_executor_modules_digest_sha256**: 1c3a3b8dd7b744914d05409dcbfad2f3c1fa5ac87a301458053eefba074274ce
- **original_manifest_digest_sha256**: e09e8bbcfad3fefe35e4ee9ef50a4a10fba34c1cd6810842c090a40dd40bd3fe
- **original_protocol_digest_sha256**: 0a9da030537c1df9d2748b49d6429fbccfc563bb9923230728117f1d327af3c0
- **original_protocol_id**: final-holdout-protocol-v1
- **original_protocol_tag**: final-holdout-protocol-v1
- **original_protocol_tag_commit**: fb2882fd1cdd58328f9e89f18d48c1a42f6cd9c5
- **predictor_stage_digest_sha256**: 0722d11c52d96829f05428d129dbe8e491c074226ba8fc3d5806e363135ce0ed
- **receipt_chain_head_sha256**: edca34d4114ae3665ef7ac954c9f4a799061431a37451f236c6cf55823385967
- **receipt_file_sha256**: {"receipt_0001_AUTHORIZED.json": "60b22090f752991b56c870dc381cc0a06357649fc9a23daa0faebcb0a795cd25", "receipt_0002_ARCHIVE_VERIFIED.json": "63c803399dded6102ce104fb2e3bf54ba27cf4d67f6932aeff2d8c676dd61f30", "receipt_0003_EXTRACTED.json": "e01659160d329bbc3300429fcc3ea27dc84685441e27cebfff0cb029014734c0", "receipt_0004_PREDICTORS_READ.json": "27d93365336a81c7290a1fd720dc263acc4a64414f8d2120e44729c8f42f23f5", "receipt_0005_FAILED_FOR_REVIEW.json": "edca34d4114ae3665ef7ac954c9f4a799061431a37451f236c6cf55823385967"}
- **state_at_failure**: PREDICTORS_READ

## permitted operations

- verify_original_and_recovery_protocol_identities
- verify_original_receipt_chain_and_failure_marker
- reverify_extracted_member_digest
- repeat_predictor_stage_and_match_receipt_digest
- record_recovery_note_receipt
- structural_validation
- generate_and_seal_predictions_before_outcome_scoring
- evaluate_frozen_metrics_and_hypotheses
- disclosure_reviewed_aggregate_reports

## phase

7B-R1

## post recovery verification

- original and recovery protocol verifiers, original manifest and supplement verifiers
- receipt chain verification including the NOTE and later receipts
- sealed prediction digest equals the PREDICTIONS_SEALED receipt and was created before the OUTCOMES_READ receipt
- result digest equals the EVALUATED receipt; disclosure review clean
- deterministic verification rerun only after REPORTED

## predictor stage artifacts

- **expected_digest_sha256**: 0722d11c52d96829f05428d129dbe8e491c074226ba8fc3d5806e363135ce0ed
- **handling**: the predictor stage exists in memory only; it is deterministically repeated after new authorization and its digest must equal the receipt digest, otherwise the continuation stops
- **persisted**: False

## prohibited operations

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

## recovery state transition

- **from**: FAILED_FOR_REVIEW marker after PREDICTORS_READ (lifecycle state PREDICTORS_READ)
- **lifecycle_path**: PREDICTORS_READ -> PREDICTIONS_SEALED -> OUTCOMES_READ -> EVALUATED -> REPORTED (kind resume)
- **never_resets_to_sealed**: True
- **second_start_permitted**: False
- **single_use**: the NOTE receipt consumes the replacement authorization and this protocol permits exactly one continuation; any later failure stops for human review and a further recovery would need a new reviewed protocol
- **steps**: ["verify original and recovery protocol identities, the supplement, the corrected executor identity and the replacement authorization", "verify the original receipt chain unchanged and the failure marker last", "append a NOTE receipt RECOVERY_AUTHORIZED naming the replacement authorization and the failed execution (chain only appended to)", "re-verify the archive checksum and member metadata, then the extracted member digest against the EXTRACTED receipt", "repeat the predictor stage deterministically and require its digest to equal the PREDICTORS_READ receipt", "refit on development rows only, apply the corrected check, seal predictions before any outcome is read, then outcomes, evaluation and report under the original protocol"]

## required new authorization

- **human_fields**: ["required_human_approval.approved_by", "required_human_approval.approved_on", "required_human_approval.statement", "authorized_executor.operator_identity", "active=true and a recomputed integrity digest"]
- **original_authorization_not_reusable**: True
- **target_file**: configs/phase7b_r1_authorization.json
- **template**: configs/phase7b_r1_authorization_template.json

## root cause

- **class_legend**: {"A": "prediction-relevant fitted preprocessing state", "B": "training-derived metadata", "C": "evaluation-dependent transformation diagnostic", "D": "other metadata (none present)"}
- **evaluation_dependent_fields**: ["unseen_level_rows_transformed"]
- **other_checks**: configuration, parameter digests, development-prediction digests, the calibrated-OLS digest and the distribution digests passed: the check accumulates every mismatch before raising and the raised message listed only the five preprocessing fingerprints
- **preprocessing_metadata_field_classification**: {"dropped_constant": "A", "dropped_redundant": "A", "final_column_names": "A", "kind": "A", "n_final_columns": "B", "n_input_columns": "B", "n_raw_columns": "B", "n_train_rows": "B", "negative_dollar_values": "B", "ordinary_missing_counts": "B", "rare_level_columns": "A", "reference_levels": "A", "structural_state_counts": "B", "unseen_level_rows_transformed": "C"}
- **reports**: {"preserved_execution": "reports/phase7b_r1_original_execution_evidence.json", "reproduction": "reports/phase7b_r1_reproduction.json"}
- **summary**: The original fingerprint was digest_json(FoldPreprocessor.metadata()).  The metadata contains unseen_level_rows_transformed, a counter incremented by every transform call (training rows and every evaluation row, counting levels not retained by the fit).  The manifest was built with an evaluation set equal to the development rows; the authorized run transforms development rows followed by candidate holdout rows, so any holdout row whose level is not retained changes the counter and hence the original fingerprint although the fitted state is identical.  The corrected check compares the fitted-state fingerprint and the training-side metadata digest, both independent of the evaluation rows, and keeps the counter as an audit diagnostic.  The original fingerprint is reconstructed as digest_json(training-side metadata + development-only diagnostic value) and equals the original manifest value.
- **why_all_five_roles_failed**: all five roles share the nominal one-hot plans that count levels outside the fitted vocabulary in unseen_level_rows_transformed, and each role's fingerprint included that counter

## supplement

- **file_sha256**: be477affac2865a1286546e6f87e39e2ca484b06d17c6223b6baf8f95ed7f4b6
- **original_manifest_digest_sha256**: e09e8bbcfad3fefe35e4ee9ef50a4a10fba34c1cd6810842c090a40dd40bd3fe
- **original_manifest_immutable**: True
- **path**: configs/final_model_artifact_manifest_supplement_r1.json
- **supplement_digest_sha256**: a9f823c714ef09629e02b8d112faa673573ef07033937ae9a723322fe8f4151d

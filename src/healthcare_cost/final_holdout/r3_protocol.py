"""Phase 7B-R3: proposed supplemental amendment / recovery protocol and inactive template.

The R3 protocol is a *supplemental execution-governance amendment*.  It does not modify the
original frozen final-holdout protocol or the frozen R1 recovery protocol (whose digests it
names), changes no hypothesis, estimand, procedure, threshold, inference rule or disclosure
rule, and is not a new independent evaluation.  It records the R2 interruption, the consumed
authorization and the durable bound-resume design, and defines the only permitted
continuation.

Status is ``PROPOSED`` until a human reviewer freezes it.  The replacement authorization
template is inactive and carries placeholders for every human field, including the explicit
choice of the structural assertion mode.  Everything here is built from committed files and
the read-only receipts; the holdout is never read.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Final

from healthcare_cost.data.specification import canonical_digest
from healthcare_cost.final_holdout import (
    protocol,
    r1_executor,
    r1_manifest,
    r3_executor,
    r3_ownership,
    receipts,
    spec,
)

DOC_PATH: Final = "docs/phase7b_r3_recovery_protocol.md"
HISTORY_PATH: Final = "reports/phase7b_r3_execution_history.json"
TERMINATION_PATH: Final = "reports/phase7b_r3_process_termination.json"
STRUCTURAL_PATH: Final = "reports/phase7b_r3_structural_review.json"
INVARIANCE_PATH: Final = "reports/phase7b_r3_prediction_invariance.json"
SYNTHETIC_PATH: Final = "reports/phase7b_r3_synthetic_validation.json"
REPORTS: Final = (
    HISTORY_PATH,
    TERMINATION_PATH,
    STRUCTURAL_PATH,
    INVARIANCE_PATH,
    SYNTHETIC_PATH,
)
PLACEHOLDER: Final = r3_executor.PLACEHOLDER
DATE: Final = "2026-12-06"
R2_CHECKPOINT: Final = "81358eae37677f76ce9e04c1b759e1423398066a"
PROTOCOL_DIGEST_EXCLUDED: Final = ("integrity", "status", "freeze")
CONTINUATION_COMMAND: Final = (
    "OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m "
    "healthcare_cost.final_holdout.r3_run execute"
)

#: official AHRQ HC-257 documentation (Panel 28 longitudinal PUF), recorded for the template
AHRQ_DOCUMENTED: Final = {
    "source": "https://meps.ahrq.gov/mepsweb/data_stats/download_data/pufs/h257/h257doc.shtml "
    "and the HC-257 codebook, variable ALL5RDS",
    "total_records": 8872,
    "all5rds_1_records": 8389,
    "all5rds_0_records": 483,
    "all5rds_1_weighted_population": 321415177,
    "all5rds_0_weighted_population": 22116533,
    "total_weighted_population": 343531710,
}

INTERRUPTION_LIMITS: Final = (
    "receipt-chain tail truncation: the chain is hash-linked but has no external "
    "anchor, so deletion of the last receipts is not detectable by the chain alone; "
    "the receipt store is not tamper-proof storage and no such claim is made",
    "execution ownership is a local advisory operating-system lock: it protects against "
    "concurrent invocations on one host, not against an operator who edits the files",
    "the frozen executor writes the sealed-prediction and result artifacts non-atomically; "
    "an artifact that no receipt names is quarantined and the regenerated artifact must "
    "reproduce it exactly, a hard kill between artifact and receipt is therefore recoverable "
    "but costs a recomputation",
    "hist-gradient-boosting has no parameter digest in the manifest (parameter_digest "
    "is null): its identity rests on the configuration and the development-prediction digest",
    "n_design_columns is recorded from a nonexistent key (null everywhere) and is unchanged",
    "a material failure after outcomes were read (including a failed structural assertion) "
    "is not resumable: it stops for human review",
    "the executor produces the aggregate result file and receipts only; figures, notebook "
    "and the written report are generated afterwards from the sealed aggregate results",
)

CHECKPOINT_TABLE: Final = (
    {
        "interruption": "before the R3 authorization is consumed",
        "state": "history of six receipts only",
        "classification": "interruption (nothing consumed)",
        "permitted": "run the command again: the authorization is consumed normally",
    },
    {
        "interruption": "immediately after consumption",
        "state": "R3_AUTHORIZATION_CONSUMED is the last receipt",
        "classification": "process interruption",
        "permitted": "resume: no second consumption; the same authorization, durable "
        "identity, executor and bindings are required",
    },
    {
        "interruption": "during predictor-stage repetition",
        "state": "PREDICTORS_READ (lifecycle), no new lifecycle receipt",
        "classification": "process interruption",
        "permitted": "resume: the predictor stage is repeated and its digest must equal "
        "the PREDICTORS_READ receipt",
    },
    {
        "interruption": "after predictor-stage verification",
        "state": "R3_CHECKPOINT predictor_stage_verified recorded",
        "classification": "process interruption",
        "permitted": "resume: the stage is repeated and verified again (deterministic)",
    },
    {
        "interruption": "during prediction generation or while writing the sealed files",
        "state": "PREDICTORS_READ; possibly unreceipted sealed files",
        "classification": "process interruption (before any outcome access)",
        "permitted": "resume: unreceipted sealed files are quarantined, predictions are "
        "regenerated by the unchanged frozen procedures and must equal the quarantined "
        "complete artifact when one exists",
    },
    {
        "interruption": "after predictions are sealed",
        "state": "PREDICTIONS_SEALED",
        "classification": "process interruption",
        "permitted": "resume: the sealed predictions and their metadata are verified "
        "against the receipt; nothing is refit or regenerated",
    },
    {
        "interruption": "after outcome access",
        "state": "OUTCOMES_READ",
        "classification": "process interruption",
        "permitted": "resume using only the verified sealed predictions; the re-read "
        "outcome-stage counts must equal the OUTCOMES_READ receipt; no refit, reselection "
        "or prediction replacement",
    },
    {
        "interruption": "during evaluation",
        "state": "OUTCOMES_READ; possibly an unreceipted result file",
        "classification": "process interruption",
        "permitted": "resume: an unreceipted result file is quarantined and the "
        "deterministic evaluation must reproduce it exactly",
    },
    {
        "interruption": "during report generation",
        "state": "EVALUATED",
        "classification": "process interruption",
        "permitted": "resume: the result file is verified against the EVALUATED receipt "
        "and the REPORTED receipt is appended",
    },
    {
        "interruption": "after completion",
        "state": "REPORTED",
        "classification": "complete",
        "permitted": "refused: nothing to resume; no second start",
    },
)

DEFINITIONS: Final = {
    "process_interruption": "the process ended without writing FAILED_FOR_REVIEW "
    "(SIGKILL, shell lifecycle, power loss, or a handled SIGTERM/SIGHUP/SIGINT that records "
    "R3_INVOCATION_ENDED); resumable under these rules",
    "material_failure": "an exception raised inside the evaluation or an integrity check "
    "failed after consumption (artifact or seal differs from its receipt, predictor "
    "stage differs, extracted file differs, structural acceptance fails, disclosure "
    "review fails); FAILED_FOR_REVIEW is written and no automatic resume exists",
    "fail_closed": "anything not listed in the checkpoint table is refused before any state "
    "change",
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(root: Path, rel: str) -> Any:
    return json.loads((root / rel).read_text("utf-8"))


def report_hashes(root: Path) -> dict[str, str]:
    return {rel: _sha(root / rel) for rel in REPORTS}


def protocol_digest(doc: dict[str, Any]) -> str:
    return canonical_digest(
        {k: v for k, v in doc.items() if k not in PROTOCOL_DIGEST_EXCLUDED}
    )


# ---------------------------------------------------------------- evidence
def build_history_evidence(root: Path) -> dict[str, Any]:
    """The six preserved receipts and the durable identity (receipts and stat only)."""
    run_dir = root / spec.RUNS_DIR / r3_executor.RUN_NAME
    ledger = receipts.Ledger(run_dir)
    files = ledger._files()
    recs = ledger.receipts()
    ident = r3_executor.history_identity(ledger)
    extracted = (
        root
        / spec.HOLDOUT_ARCHIVE["extract_destination"]
        / spec.HOLDOUT_ARCHIVE["member"]
    )
    st = os.stat(extracted)  # metadata only: the file is never opened
    return {
        "document": "phase7b_r3_execution_history",
        "schema_version": 1,
        "checkpoint_commit": R2_CHECKPOINT,
        "receipt_chain_verifies": ledger.verify() == [],
        "n_receipts": len(files),
        "receipts": [
            {
                "sequence": r["sequence"],
                "state": r["state"],
                "event": r["payload"].get("event"),
                "utc": r["utc"],
                "file": f.name,
                "file_sha256": _sha(f),
                "size_bytes": f.stat().st_size,
                "read_only": not (f.stat().st_mode & 0o222),
            }
            for f, r in zip(files, recs, strict=True)
        ],
        "lifecycle_state": ledger.state(),
        "last_receipt_state": recs[-1]["state"],
        "identity": ident,
        "r1_consumption_marker": recs[5]["payload"],
        "holdout_status": {
            "classification": "ACCESSED; PREDICTORS READ; NO PREDICTIONS SEALED; OUTCOMES "
            "NOT RECORDED AS READ",
            "never_described_as_sealed_or_untouched": True,
            "sealed_directory_present": (run_dir / "sealed").exists(),
            "outputs_directory_present": (run_dir / spec.OUTPUT_DIR_NAME).exists(),
            "lock_file_present": (run_dir / r3_ownership.LOCK_NAME).exists(),
            "unpublished_temporary_receipts": ledger.dir.is_dir()
            and sorted(p.name for p in ledger.dir.glob(f"{r3_ownership.TEMP_PREFIX}*")),
        },
        "extracted_file_metadata_only": {
            "path": f"{spec.HOLDOUT_ARCHIVE['extract_destination']}/"
            f"{spec.HOLDOUT_ARCHIVE['member']}",
            "size_bytes": st.st_size,
            "matches_documented_member_size": st.st_size
            == spec.HOLDOUT_ARCHIVE["member_size_bytes"],
            "content_read": False,
        },
        "no_holdout_record_accessed_by_this_report": True,
    }


def build_termination_report() -> dict[str, Any]:
    """Findings of the R2 process-termination investigation (existing evidence only)."""
    return {
        "document": "phase7b_r3_process_termination_investigation",
        "schema_version": 1,
        "subject": "the R2 controlled-continuation process that wrote the R1 "
        "RECOVERY_AUTHORIZED marker (receipt 6) and then produced no further receipt",
        "observations": {
            "launch": "a detached background job (a subshell running nohup) started inside a "
            "foreground tool call; the call returned after about 7 seconds, well inside "
            "its 20-second limit",
            "marker_utc": "2026-12-07T03:33:26Z (22:33:26 local)",
            "log_file": "created 22:33:21 local, size 0 bytes: no stdout, no traceback",
            "later_state": "six receipts, chain verifies, no FAILED_FOR_REVIEW marker, "
            "no sealed or output artifact, no lock or temporary file",
            "process_absent": "no process was running afterwards and no further "
            "receipt was ever written; the original run took 52 seconds from receipt 1 to "
            "receipt 5, so a live process would have progressed",
            "os_resource_records": "no memory-pressure, jetsam or crash record for the "
            "process was found in the investigation",
            "no_kill_issued": "no kill command was issued by the session for this process",
        },
        "probe_experiment": {
            "purpose": "reproduce the launch mechanism with a benign sleep process; no "
            "HC-257 access",
            "A_same_launch_style": "subshell + nohup inside a foreground call: the "
            "process was dead shortly after the call returned",
            "B_block_until_ms_0": "background call (block_until_ms 0): the process "
            "stayed alive across polls; stopped deliberately afterwards",
            "limitation": "the probes show the launch style loses its process; they "
            "cannot identify the signal that ended the R2 process",
        },
        "classification": {
            "shell_lifecycle_termination": "PROBABLE: consistent with every observation "
            "and reproduced by probe A; not proven for the R2 process (no signal record)",
            "tool_timeout": "NOT SUPPORTED: the call returned in about 7 s, before its "
            "20 s limit",
            "explicit_process_termination": "NOT SUPPORTED: no kill was issued",
            "executor_exception": "NOT SUPPORTED: an exception would have printed a "
            "traceback to the (empty) log and written a FAILED_FOR_REVIEW marker",
            "operating_system_resource_termination": "NO EVIDENCE: no memory or crash "
            "record was found; not excluded because ordinary exits are not logged",
            "unknown": "the exact signal and sender are unknown",
        },
        "conclusion": "a process interruption, not a material execution failure; the "
        "recommended cause is the shell lifecycle, with the stated uncertainty",
        "proposed_execution_mechanism": {
            "command": CONTINUATION_COMMAND,
            "launch": "run it as a background tool call with block_until_ms: 0 and poll "
            "with AwaitShell; never as a detached subshell inside a foreground call",
            "if_interrupted": "run the same command again: it resumes the same durable "
            "execution without consuming anything",
            "handled_signals": "SIGTERM, SIGHUP and SIGINT are converted into a recorded "
            "R3_INVOCATION_ENDED interruption note, which also documents the cause of "
            "any future interruption",
        },
        "no_holdout_record_accessed": True,
    }


# ---------------------------------------------------------------- protocol
def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True, check=False
    ).stdout.strip()


def build_protocol(root: Path) -> dict[str, Any]:
    hist = _json(root, HISTORY_PATH)
    term = _json(root, TERMINATION_PATH)
    struct = _json(root, STRUCTURAL_PATH)
    orig = _json(root, spec.PROTOCOL_PATH)
    r1 = _json(root, r1_executor.RECOVERY_PROTOCOL_PATH)
    r1_auth = _json(root, r1_executor.RECOVERY_AUTH_PATH)
    sup = _json(root, r1_manifest.SUPPLEMENT_PATH)
    ident = hist["identity"]
    digest, hashes = protocol.executor_modules_digest(
        root, protocol.R3_CORRECTED_EXECUTOR_MODULES
    )
    r1_digest, r1_hashes = protocol.executor_modules_digest(root)
    o_digest, _ = protocol.executor_modules_digest(
        root, protocol.ORIGINAL_EXECUTOR_MODULES
    )
    doc: dict[str, Any] = {
        "document": "phase7b_r3_recovery_protocol",
        "schema_version": 1,
        "protocol_id": r3_executor.PROTOCOL_ID,
        "phase": "7B-R3",
        "name": "Supplemental execution-governance amendment: durable bound resume of the "
        "interrupted Phase 7B continuation",
        "status": "PROPOSED",
        "date": DATE,
        "nature": {
            "is_new_independent_evaluation": False,
            "is_amendment_of_the_original_protocol": False,
            "modifies_original_protocol": False,
            "modifies_r1_recovery_protocol": False,
            "changes_any_hypothesis_estimand_model_threshold_inference_or_disclosure": False,
            "statement": "An execution-governance supplement that separates consuming "
            "an authorization from invoking a process, so that the same one-time "
            "evaluation can be resumed after a process interruption.  The original "
            "protocol, the frozen R1 recovery protocol, their manifests and "
            "authorizations are unchanged and remain governing.",
        },
        "parent": {
            "original_protocol_id": orig["protocol_id"],
            "original_protocol_digest_sha256": ident["original_protocol_digest_sha256"],
            "original_protocol_tag": spec.TAG,
            "original_authorization_digest_sha256": ident[
                "original_authorization_digest_sha256"
            ],
            "original_model_artifact_manifest_digest_sha256": ident[
                "original_model_artifact_manifest_digest_sha256"
            ],
            "supplemental_manifest_path": r1_manifest.SUPPLEMENT_PATH,
            "supplemental_manifest_digest_sha256": sup["integrity"][
                "supplement_digest_sha256"
            ],
            "supplemental_manifest_file_sha256": _sha(
                root / r1_manifest.SUPPLEMENT_PATH
            ),
            "r1_recovery_protocol_id": r1["protocol_id"],
            "r1_recovery_protocol_digest_sha256": r1["integrity"][
                "protocol_digest_sha256"
            ],
            "r1_recovery_protocol_freeze": r1["freeze"],
            "r1_replacement_authorization_digest_sha256": r1_auth["integrity"][
                "authorization_digest_sha256"
            ],
            "r1_replacement_authorization_status": "CONSUMED (receipt 6); never "
            "reusable, superseded, deleted or reset",
            "failed_execution_digest_sha256": ident["failed_execution_digest_sha256"],
            "six_receipt_chain_digest_sha256": ident["six_receipt_chain_digest_sha256"],
            "receipt_chain_head_sha256": ident["receipt_chain_head_sha256"],
            "r1_consumption_marker_sha256": ident["r1_consumption_marker_sha256"],
            "last_verified_checkpoint": ident["last_verified_checkpoint"],
            "durable_execution_id_sha256": ident["durable_execution_id_sha256"],
            "archive_sha256": ident["archive_sha256"],
            "extracted_file_sha256": ident["extracted_file_sha256"],
            "predictor_stage_digest_sha256": ident["predictor_stage_digest_sha256"],
            "r2_verification_checkpoint": R2_CHECKPOINT,
            "original_executor_modules_digest_sha256": o_digest,
            "r1_corrected_executor_modules_digest_sha256": r1_digest,
            "r1_corrected_executor_module_sha256": r1_hashes,
        },
        "holdout_status": hist["holdout_status"],
        "interruption": {
            "summary": "the R2 continuation consumed the R1 replacement authorization "
            "(receipt 6) and the process then ended without a further receipt",
            "classification": "process interruption, not a material failure",
            "investigation": term["conclusion"],
            "report": TERMINATION_PATH,
            "authorization_consumed": True,
            "lifecycle_state": hist["lifecycle_state"],
        },
        "durable_bound_resume": {
            "principle": "authorization consumption and process invocation are separate "
            "durable records bound to one durable execution identity",
            "authorization_consumption": "exactly one R3_AUTHORIZATION_CONSUMED receipt "
            "(the first invocation) records the authorization digest, the structural "
            "assertion mode and every bound identity; it can never occur twice",
            "invocation": "every invocation, including the first, appends "
            "R3_INVOCATION_STARTED naming the invocation id, host and pid, the previous "
            "invocations, the stale-owner evidence, the verified checkpoint and any "
            "quarantined artifact; a clean end or a handled signal appends "
            "R3_INVOCATION_ENDED",
            "binding": [
                "original protocol, R1 recovery protocol, this protocol",
                "original and supplemental manifests",
                "original authorization and the consumed R1 replacement authorization",
                "the R3 authorization (digest recomputed)",
                "failed-execution identity and the six-receipt chain",
                "archive and extracted-file identities and the predictor-stage digest",
                "the R3 executor identity and the durable execution identity",
                "the last verified execution checkpoint",
            ],
            "durable_execution_identity": "digest of the original protocol and "
            "authorization, the first receipt, the failed-execution identity, the R1 "
            "replacement authorization, the R1 consumption marker, the six-receipt "
            "chain, the archive, the extracted file and the predictor-stage digest",
            "exclusive_ownership": "an operating-system advisory lock on a file in the "
            "run directory held for the whole invocation; the kernel releases it on any "
            "process end, so a free lock proves a previous owner record is stale; process "
            "ids are recorded as audit information only",
            "atomic_receipts": "receipts are published by write, fsync and exclusive "
            "link (never partially visible, never duplicated) with bytes identical to "
            "the original ledger; handled signals are deferred while publishing",
            "idempotent_recovery": "a completed operation is recognized by its receipt "
            "and artifact digest and is verified, not repeated; unreceipted artifacts "
            "are quarantined (renamed, never deleted) and regenerated results must "
            "reproduce them exactly",
            "scientific_path": "the unchanged frozen executor._run with the R1 corrected "
            "development-reproduction check; R3 adds verification wrappers only",
            "reset_prohibited": "the ledger is only appended to; the consumed R1 marker "
            "cannot be superseded, deleted, replaced or reset",
        },
        "interruption_semantics": {
            "definitions": DEFINITIONS,
            "checkpoint_table": list(CHECKPOINT_TABLE),
            "after_outcome_access": "continuation uses only the sealed predictions "
            "verified against their receipt; retraining, reselection and prediction "
            "replacement are impossible and refused",
        },
        "r3_executor": {
            "command": CONTINUATION_COMMAND,
            "execution_mechanism": term["proposed_execution_mechanism"],
            "modules": list(protocol.R3_CORRECTED_EXECUTOR_MODULES),
            "added_modules": list(protocol.R3_EXECUTOR_MODULES),
            "modules_digest_sha256": digest,
            "module_sha256": hashes,
            "earlier_modules_unchanged": True,
            "files_modified_not_bound_to_any_frozen_identity": [
                f"{protocol.CODE_DIR}/protocol.py (R3 module-list constants only)",
            ],
        },
        "structural_assertion": {
            "review_report": STRUCTURAL_PATH,
            "finding": struct["finding"],
            "default_mode": r3_executor.STRUCTURAL_FROZEN,
            "proposed_clarification_mode": r3_executor.STRUCTURAL_CLARIFIED,
            "rule": "the frozen assertion is unchanged and remains the default; the "
            "authorization must explicitly choose a mode and the choice is bound in the "
            "consumption receipt; no change is made without explicit human review",
        },
        "evidence": {
            "report_sha256": {
                rel: h
                for rel, h in report_hashes(root).items()
                if rel != SYNTHETIC_PATH
            },
            "synthetic_validation": SYNTHETIC_PATH,
            "synthetic_validation_sha256": _sha(root / SYNTHETIC_PATH),
            "invariance_statement": "no model, preprocessing, calibration, prediction, "
            "metric, inference or disclosure code is modified; the R3 path seals "
            "identical predictions and results to the R1 path on synthetic data",
        },
        "limitations": list(INTERRUPTION_LIMITS),
        "permitted_operations": list(r3_executor.R3_OPERATIONS),
        "prohibited_operations": list(r3_executor.R3_PROHIBITED),
        "required_new_authorization": {
            "template": r3_executor.TEMPLATE_PATH,
            "target_file": r3_executor.AUTH_PATH,
            "human_fields": [
                "required_human_approval.approved_by",
                "required_human_approval.approved_on",
                "required_human_approval.statement",
                "authorized_executor.operator_identity",
                "structural_assertion_mode (an explicit choice)",
                "re-confirmation of the documented structural expectations",
                "active=true and a recomputed integrity digest",
            ],
            "r1_authorization_not_reusable": True,
            "original_authorization_not_reusable": True,
        },
        "governance": {
            "formal_amendment_required": False,
            "rationale": "no scientific specification changes; a human reviewer may "
            "nevertheless require a formal amendment before freezing",
            "freeze": "a human reviewer freezes this protocol by approving its exact "
            "digest; no tag is created and no existing tag is moved",
            "signing": "no cryptographic signing is configured or claimed",
        },
    }
    doc["freeze"] = {
        "approved_protocol_digest_sha256": PLACEHOLDER,
        "approved_by": PLACEHOLDER,
        "approved_on": PLACEHOLDER,
        "statement": PLACEHOLDER,
    }
    doc["integrity"] = {
        "protocol_digest_sha256": protocol_digest(doc),
        "digest_convention": "sha256 of canonical JSON of every top-level field except "
        "'integrity', 'status' and 'freeze'",
    }
    return doc


def build_template(root: Path) -> dict[str, Any]:
    """The INACTIVE R3 authorization template (placeholders only)."""
    hist = _json(root, HISTORY_PATH)
    rdoc = _json(root, r3_executor.RECOVERY_PROTOCOL_PATH)
    sup = _json(root, r1_manifest.SUPPLEMENT_PATH)
    ident = hist["identity"]
    digest = protocol.executor_modules_digest(
        root, protocol.R3_CORRECTED_EXECUTOR_MODULES
    )[0]
    doc: dict[str, Any] = {
        "document": "phase7b_r3_authorization_template",
        "schema_version": 1,
        "active": False,
        "inactive_notice": "TEMPLATE ONLY. It authorizes nothing: 'active' is false, no "
        "human approval is recorded and no approval was fabricated.  To use it a human "
        "reviewer must freeze the R3 recovery protocol (the digest named here is "
        "unaffected by freezing), copy this template to "
        f"{r3_executor.AUTH_PATH}, complete every REQUIRED_FROM_HUMAN_REVIEWER field "
        "(including the structural assertion mode), set 'active' to true and recompute "
        "the digest.  The consumed R1 authorization and the original authorization "
        "cannot be used.",
        "authorized_scope": r3_executor.SCOPE,
        "opens_holdout": False,
        "opens_holdout_when_active": True,
        "is_new_independent_evaluation": False,
        "is_bound_resume_of_same_evaluation": True,
        "single_use": True,
        "original_protocol_id": spec.PROTOCOL_ID,
        "r3_recovery_protocol_id": r3_executor.PROTOCOL_ID,
        **{k: ident[k] for k in r3_executor.HISTORY_KEYS},
        "supplemental_manifest_path": r1_manifest.SUPPLEMENT_PATH,
        "supplemental_manifest_digest_sha256": sup["integrity"][
            "supplement_digest_sha256"
        ],
        "supplemental_manifest_file_sha256": _sha(root / r1_manifest.SUPPLEMENT_PATH),
        "r3_recovery_protocol_digest_sha256": rdoc["integrity"][
            "protocol_digest_sha256"
        ],
        "r3_executor_modules_digest_sha256": digest,
        "source_id": spec.HOLDOUT_SOURCE,
        "archive_size_bytes": spec.HOLDOUT_ARCHIVE["size_bytes"],
        "authorized_member": spec.HOLDOUT_ARCHIVE["member"],
        "authorized_member_crc32": spec.HOLDOUT_ARCHIVE["member_crc32"],
        "authorized_executor": {
            "module": "healthcare_cost.final_holdout.r3_run",
            "command": "execute",
            "executor_modules_digest_sha256": digest,
            "operator_identity": PLACEHOLDER,
        },
        "permitted_operations": list(r3_executor.R3_OPERATIONS),
        "prohibited_operations": list(r3_executor.R3_PROHIBITED),
        "structural_assertion_mode": PLACEHOLDER,
        "structural_assertion_mode_choices": list(r3_executor.STRUCTURAL_MODES),
        "structural_expectations": {
            "documented_total_records": AHRQ_DOCUMENTED["total_records"],
            "documented_all5rds_cases": AHRQ_DOCUMENTED["all5rds_1_records"],
            "documented_all5rds_zero_records": AHRQ_DOCUMENTED["all5rds_0_records"],
            "documented_all5rds_population_millions": 321.4,
            "documented_all5rds_weighted_population": AHRQ_DOCUMENTED[
                "all5rds_1_weighted_population"
            ],
            "meaning": "ALL5RDS=1 means in scope and data collected in all five rounds; "
            "8,389 is the ALL5RDS=1 count, not the raw record count (8,872)",
            "source": AHRQ_DOCUMENTED["source"],
            "note": "official AHRQ documented counts; the reviewer must re-confirm them "
            "against the documentation",
        },
        "required_human_approval": {
            "approved_by": PLACEHOLDER,
            "approved_on": PLACEHOLDER,
            "statement": PLACEHOLDER,
            "statement_must_acknowledge": [
                "the HC-257 predictors were previously accessed",
                "this is a bound resume of the same one-time evaluation, not a new "
                "independent evaluation",
                "the R1 authorization was consumed and is never reused",
                "no model change, new analysis or broadened access is authorized",
            ],
            "identity_verification": "not cryptographically verified; no signature is "
            "configured or claimed",
        },
        "recovery_restrictions": [
            "the holdout is accessed and its predictors were read; it is never sealed or "
            "untouched again",
            "the receipt chain is only appended to and never reset",
            "this authorization is consumed once; later invocations resume the same "
            "durable execution",
            "no second or independent start is permitted",
            "a material failure stops for human review",
        ],
    }
    doc["integrity"] = {
        "authorization_digest_sha256": r3_executor.authorization_digest(doc),
        "digest_convention": "sha256 of canonical JSON of every top-level field except "
        "'integrity'",
    }
    return doc


def render_doc(doc: dict[str, Any]) -> str:
    def fmt(v: Any) -> str:
        return json.dumps(v, sort_keys=True) if isinstance(v, dict | list) else str(v)

    lines = [
        f"# {doc['name']}",
        "",
        f"Protocol id: `{doc['protocol_id']}`  ",
        f"Status: **{doc['status']}**  ",
        f"Digest: `{doc['integrity']['protocol_digest_sha256']}`",
        "",
        "> " + doc["nature"]["statement"],
        "",
    ]
    skip = {
        "document",
        "schema_version",
        "protocol_id",
        "name",
        "status",
        "nature",
        "integrity",
    }
    for key, value in doc.items():
        if key in skip:
            continue
        lines += [f"## {key}", ""]
        if isinstance(value, dict):
            for k, v in value.items():
                lines.append(f"- **{k}**: {fmt(v)}")
        elif isinstance(value, list):
            lines += [f"- {fmt(v)}" for v in value]
        else:
            lines.append(fmt(value))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------- verification
def verify_protocol(root: Path) -> list[str]:
    """Rebuild the protocol and template from committed files and compare."""
    path = root / r3_executor.RECOVERY_PROTOCOL_PATH
    if not path.is_file():
        return ["R3 recovery protocol missing"]
    doc = json.loads(path.read_text("utf-8"))
    problems: list[str] = []
    want = build_protocol(root)
    for k in want:
        if k in PROTOCOL_DIGEST_EXCLUDED:
            continue
        if doc.get(k) != want[k]:
            problems.append(f"section {k!r} differs from the rebuilt value")
    if protocol_digest(doc) != doc.get("integrity", {}).get("protocol_digest_sha256"):
        problems.append("R3 recovery protocol digest does not recompute")
    if doc.get("status") == "FROZEN":
        fr = doc.get("freeze", {})
        if (
            fr.get("approved_protocol_digest_sha256")
            != doc["integrity"]["protocol_digest_sha256"]
        ):
            problems.append("freeze does not name the exact digest")
    tpath = root / r3_executor.TEMPLATE_PATH
    if not tpath.is_file():
        problems.append("R3 authorization template missing")
    else:
        t = json.loads(tpath.read_text("utf-8"))
        if t.get("active") is not False or t.get("document") != (
            "phase7b_r3_authorization_template"
        ):
            problems.append("R3 template is not inactive")
        if t != build_template(root):
            problems.append("R3 template differs from the rebuilt template")
        if (
            t["r3_recovery_protocol_digest_sha256"]
            != doc["integrity"]["protocol_digest_sha256"]
        ):
            problems.append("template names a different R3 protocol digest")
    for rel in (HISTORY_PATH, TERMINATION_PATH, STRUCTURAL_PATH, INVARIANCE_PATH):
        if not (root / rel).is_file():
            problems.append(f"{rel} missing")
    # earlier governance is unchanged
    r1 = _json(root, r1_executor.RECOVERY_PROTOCOL_PATH)
    if (
        r1.get("status") != "FROZEN"
        or r1["integrity"]["protocol_digest_sha256"]
        != (doc["parent"]["r1_recovery_protocol_digest_sha256"])
    ):
        problems.append("the frozen R1 recovery protocol changed")
    orig = protocol.verify_protocol(root, check_git=False)
    problems += [f"original protocol: {p}" for p in orig]
    problems += [f"supplement: {p}" for p in r1_manifest.verify_supplement(root)]
    return problems


def authorization_problems(root: Path, ledger: receipts.Ledger) -> list[str]:
    """Verify an existing R3 authorization file without accessing HC-257."""
    path = root / r3_executor.AUTH_PATH
    if not path.is_file():
        return []
    doc = json.loads(path.read_text("utf-8"))
    problems: list[str] = []
    try:
        digest = protocol.executor_modules_digest(
            root, protocol.R3_CORRECTED_EXECUTOR_MODULES
        )[0]
        r1d = protocol.executor_modules_digest(root)[0]
        r1_executor.verify_recovery_binding(root, executor_digest=r1d)
        rdoc = r3_executor.verify_protocol_binding(root, r3_executor_digest=digest)
        expected = r3_executor.expected_bindings(
            root,
            ledger,
            r3_executor_digest=digest,
            r3_protocol_digest=rdoc["integrity"]["protocol_digest_sha256"],
        )
        r3_executor.validate_authorization(doc, expected)
    except r1_executor.RecoveryDeniedError as exc:
        problems.append(str(exc))
    return problems


def complete_authorization(
    root: Path,
    ledger: receipts.Ledger,
    *,
    approved_by: str,
    approved_on: str,
    statement: str,
    operator_identity: str,
    structural_assertion_mode: str,
    weighted_population_gate: str = "integer",
) -> dict[str, Any]:
    """Complete the inactive template with a human reviewer's explicit approval.

    Nothing is invented: every human field is required, the protocol must be FROZEN and
    the completed document is validated before it is returned.
    """
    for v in (approved_by, approved_on, statement, operator_identity):
        if not v.strip() or v == PLACEHOLDER:
            raise ValueError("every human field is required")
    if structural_assertion_mode not in r3_executor.STRUCTURAL_MODES:
        raise ValueError("the structural assertion mode must be chosen explicitly")
    rdoc = _json(root, r3_executor.RECOVERY_PROTOCOL_PATH)
    if rdoc.get("status") != "FROZEN":
        raise ValueError("the R3 recovery protocol must be frozen first")
    doc = build_template(root)
    doc["document"] = "phase7b_r3_authorization"
    doc["active"] = True
    doc["opens_holdout"] = True
    doc.pop("inactive_notice", None)
    doc.pop("opens_holdout_when_active", None)
    doc.pop("structural_assertion_mode_choices", None)
    doc["structural_assertion_mode"] = structural_assertion_mode
    if weighted_population_gate not in ("integer", "millions"):
        raise ValueError("the weighted-population gate must be chosen explicitly")
    if weighted_population_gate == "millions":
        # the frozen tolerance (millions rounded to 0.1) gates; the integer total is
        # still reported by the raw check and is recorded here as non-gating
        exp = doc["structural_expectations"]
        exp["documented_all5rds_weighted_population_integer_nongating"] = exp.pop(
            "documented_all5rds_weighted_population"
        )
        exp["weighted_population_gate"] = (
            "frozen tolerance: documented millions rounded to 0.1 (difference < 0.05)"
        )
    doc["authorized_executor"]["operator_identity"] = operator_identity
    doc["required_human_approval"].update(
        approved_by=approved_by, approved_on=approved_on, statement=statement
    )
    doc["integrity"]["authorization_digest_sha256"] = r3_executor.authorization_digest(
        doc
    )
    digest = doc["authorized_executor"]["executor_modules_digest_sha256"]
    expected = r3_executor.expected_bindings(
        root,
        ledger,
        r3_executor_digest=digest,
        r3_protocol_digest=rdoc["integrity"]["protocol_digest_sha256"],
    )
    r3_executor.validate_authorization(doc, expected)
    return doc


def freeze_protocol(
    root: Path,
    *,
    approved_digest: str,
    approved_by: str,
    approved_on: str,
    statement: str,
) -> dict[str, Any]:
    """Record a human reviewer's approval of the exact R3 protocol digest."""
    doc = _json(root, r3_executor.RECOVERY_PROTOCOL_PATH)
    digest = protocol_digest(doc)
    if approved_digest != digest:
        raise ValueError("the approved digest is not the digest of the protocol file")
    for v in (approved_by, approved_on, statement):
        if not v.strip() or v == PLACEHOLDER:
            raise ValueError("every approval field is required")
    doc["status"] = "FROZEN"
    doc["freeze"] = {
        "approved_protocol_digest_sha256": digest,
        "approved_by": approved_by,
        "approved_on": approved_on,
        "statement": statement,
    }
    return doc

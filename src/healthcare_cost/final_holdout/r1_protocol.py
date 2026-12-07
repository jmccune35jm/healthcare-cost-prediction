"""Phase 7B-R1: supplemental recovery protocol and inactive replacement authorization.

The recovery protocol is a *supplement*: it does not modify the original frozen protocol
(whose digest it names), it does not alter any hypothesis, estimand, procedure, threshold,
inference rule or disclosure rule, and it is not a new independent evaluation.  It records
the root cause and the exact mechanical correction, binds the corrected executor identity,
and defines the only permitted continuation.

Status is ``PROPOSED`` until a human reviewer freezes it (:func:`freeze_recovery_protocol`
records an explicit approval of its exact digest).  The replacement authorization template
is inactive and carries placeholders for every human field.

Everything here is built from committed files (the preserved-execution evidence report,
the supplement, the reports); the ledger and the holdout are not read.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Final

from healthcare_cost.final_holdout import (
    protocol,
    r1_evidence,
    r1_executor,
    r1_fingerprint,
    r1_manifest,
    r1_study,
    spec,
)

RECOVERY_DOC_PATH: Final = "docs/phase7b_r1_recovery_protocol.md"
SYNTHETIC_VALIDATION_PATH: Final = "reports/phase7b_r1_synthetic_validation.json"
PLACEHOLDER: Final = r1_executor.PLACEHOLDER
DATE: Final = "2026-12-06"

REPORTS: Final = (
    r1_evidence.EVIDENCE_PATH,
    r1_study.REPRODUCTION_PATH,
    r1_study.INVARIANCE_PATH,
    SYNTHETIC_VALIDATION_PATH,
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(root: Path, rel: str) -> Any:
    return json.loads((root / rel).read_text("utf-8"))


def report_hashes(root: Path) -> dict[str, str]:
    return {rel: _sha(root / rel) for rel in REPORTS}


def build_recovery_protocol(root: Path) -> dict[str, Any]:
    ev = _json(root, r1_evidence.EVIDENCE_PATH)
    sup = _json(root, r1_manifest.SUPPLEMENT_PATH)
    orig = _json(root, spec.PROTOCOL_PATH)
    digest, hashes = protocol.executor_modules_digest(root)
    o_digest, o_hashes = protocol.executor_modules_digest(
        root, protocol.ORIGINAL_EXECUTOR_MODULES
    )
    doc: dict[str, Any] = {
        "document": "phase7b_r1_recovery_protocol",
        "schema_version": 1,
        "protocol_id": r1_executor.RECOVERY_PROTOCOL_ID,
        "phase": "7B-R1",
        "name": "Supplemental recovery protocol: mechanical correction of the preprocessing "
        "fingerprint check",
        "status": "PROPOSED",
        "date": DATE,
        "nature": {
            "is_new_independent_evaluation": False,
            "is_amendment_of_the_original_protocol": False,
            "modifies_original_protocol": False,
            "changes_any_hypothesis_estimand_model_threshold_inference_or_disclosure": False,
            "statement": "A mechanical integrity-check correction that lets the failed, "
            "one-time Phase 7B execution continue under the original protocol.  The "
            "original protocol, manifest and authorization are unchanged and remain the "
            "governing documents.",
        },
        "parent": {
            "original_protocol_id": orig["protocol_id"],
            "original_protocol_digest_sha256": ev["original_identities"][
                "protocol_digest_sha256"
            ],
            "original_protocol_tag": spec.TAG,
            "original_protocol_tag_commit": ev["tags"][spec.TAG],
            "original_manifest_digest_sha256": ev["original_identities"][
                "artifact_manifest_digest_sha256"
            ],
            "original_authorization_digest_sha256": ev["original_identities"][
                "authorization_digest_sha256"
            ],
            "original_executor_modules_digest_sha256": o_digest,
            "original_executor_module_sha256": o_hashes,
            "original_executor_modules_byte_identical_to_the_authorized_identity": o_digest
            == ev["original_identities"]["executor_modules_digest_sha256"],
            "checkpoints": ev["checkpoints"],
            "failed_execution_digest_sha256": ev["receipt_chain"][
                "failed_execution_digest_sha256"
            ],
            "receipt_chain_head_sha256": ev["receipt_chain"]["chain_head_sha256"],
            "receipt_file_sha256": ev["receipt_chain"]["receipt_file_sha256"],
            "state_at_failure": ev["receipt_chain"]["state_at_failure"],
            "predictor_stage_digest_sha256": ev["predictor_stage_digest_sha256"],
            "archive_sha256": ev["archive"]["sha256"],
            "extracted_file_sha256": ev["extracted_file"][
                "sha256_from_extracted_receipt"
            ],
            "original_error_message": ev["original_error"]["full_message"],
        },
        "holdout_status": {
            "classification": "ACCESSED; PREDICTORS READ; OUTCOMES REPORTEDLY UNREAD",
            "never_described_as_sealed_or_untouched": True,
            "predictor_access": "the predictor stage of HC-257 was read once during the "
            "failed execution (receipt PREDICTORS_READ)",
            "outcome_unread_evidence": ev["outcome_unread_evidence"],
            "no_additional_access_during_phase_7b_r1": True,
        },
        "root_cause": {
            "summary": r1_manifest.EXPLANATION,
            "preprocessing_metadata_field_classification": dict(
                r1_fingerprint.FIELD_CLASSES
            ),
            "class_legend": sup["class_legend"],
            "evaluation_dependent_fields": list(r1_fingerprint.EVALUATION_DIAGNOSTICS),
            "why_all_five_roles_failed": "all five roles share the nominal one-hot "
            "plans that count levels outside the fitted vocabulary in "
            "unseen_level_rows_transformed, and each role's fingerprint included that "
            "counter",
            "other_checks": "configuration, parameter digests, development-prediction "
            "digests, the calibrated-OLS digest and the distribution digests passed: the "
            "check accumulates every mismatch before raising and the raised message "
            "listed only the five preprocessing fingerprints",
            "reports": {
                "reproduction": r1_study.REPRODUCTION_PATH,
                "preserved_execution": r1_evidence.EVIDENCE_PATH,
            },
        },
        "correction": {
            "description": "Separate the fitted preprocessing identity from the "
            "evaluation-dependent diagnostics.  The corrected check keeps every original "
            "check except the evaluation-dependent preprocessing fingerprint, which is "
            "replaced by (a) a fitted-state fingerprint covering every prediction-relevant "
            "preprocessing component and (b) the digest of the training-side metadata.  "
            "The diagnostic counter remains recorded in the receipts.",
            "original_fingerprint_semantics": "digest_json(FoldPreprocessor.metadata()), "
            "including unseen_level_rows_transformed (class C)",
            "corrected_fingerprint_semantics": {
                "fitted_state_digest_sha256": "digest_json of every prediction-relevant "
                "fitted component and of the transformed training matrix",
                "training_metadata_digest_sha256": "digest_json of the class A and B "
                "metadata fields",
                "evaluation_diagnostics": "recorded for audit, never ignored silently; "
                "must not fall below the development-only value",
                "components_added": list(r1_fingerprint.ADDED_FITTED_COMPONENTS),
            },
            "files_added": [
                f"{protocol.CODE_DIR}/{m}.py" for m in protocol.R1_EXECUTOR_MODULES
            ],
            "files_modified_not_bound_to_any_frozen_identity": [
                f"{protocol.CODE_DIR}/protocol.py"
            ],
            "protocol_py_change": "the default executor identity is now original plus "
            "corrected modules; the original protocol section, template and verifier "
            "keep using the original module list, so the original protocol still verifies",
            "unchanged": [
                "every transformation and the unknown-category handling",
                "every model, parameter, hyperparameter, feature policy and calibrator",
                "distributions, eligibility, thresholds, inference, metrics and "
                "multiplicity, the financial-risk estimand and the disclosure rules",
                "the nine original executor modules and all dependency directories",
            ],
            "latent_issue_noted_not_changed": "fit.fit_records records n_design_columns "
            "from a key that does not exist (None in the manifest and in every run); "
            "left unchanged because it is compared identically",
        },
        "corrected_executor": {
            "command": "python -m healthcare_cost.final_holdout.r1_run execute",
            "modules": list(protocol.CORRECTED_EXECUTOR_MODULES),
            "modules_digest_sha256": digest,
            "module_sha256": hashes,
            "original_modules_unchanged": True,
        },
        "supplement": {
            "path": r1_manifest.SUPPLEMENT_PATH,
            "file_sha256": _sha(root / r1_manifest.SUPPLEMENT_PATH),
            "supplement_digest_sha256": sup["integrity"]["supplement_digest_sha256"],
            "original_manifest_digest_sha256": sup["original_manifest"][
                "manifest_digest_sha256"
            ],
            "original_manifest_immutable": True,
        },
        "evidence": {
            "report_sha256": report_hashes(root),
            "invariance_statement": "development-only and synthetic comparisons require "
            "exact equality of parameters, development predictions, distribution "
            "digests and evaluation-row predictions across evaluation populations; "
            "see the invariance and synthetic validation reports",
        },
        "permitted_operations": list(r1_executor.CONTINUATION_OPERATIONS),
        "prohibited_operations": list(r1_executor.RECOVERY_PROHIBITED),
        "recovery_state_transition": {
            "from": "FAILED_FOR_REVIEW marker after PREDICTORS_READ (lifecycle state "
            "PREDICTORS_READ)",
            "steps": [
                "verify original and recovery protocol identities, the supplement, the "
                "corrected executor identity and the replacement authorization",
                "verify the original receipt chain unchanged and the failure marker last",
                "append a NOTE receipt RECOVERY_AUTHORIZED naming the replacement "
                "authorization and the failed execution (chain only appended to)",
                "re-verify the archive checksum and member metadata, then the extracted "
                "member digest against the EXTRACTED receipt",
                "repeat the predictor stage deterministically and require its digest to "
                "equal the PREDICTORS_READ receipt",
                "refit on development rows only, apply the corrected check, seal "
                "predictions before any outcome is read, then outcomes, evaluation and "
                "report under the original protocol",
            ],
            "never_resets_to_sealed": True,
            "second_start_permitted": False,
            "lifecycle_path": "PREDICTORS_READ -> PREDICTIONS_SEALED -> OUTCOMES_READ -> "
            "EVALUATED -> REPORTED (kind resume)",
            "single_use": "the NOTE receipt consumes the replacement authorization and this "
            "protocol permits exactly one continuation; any later failure stops for "
            "human review and a further recovery would need a new reviewed protocol",
        },
        "predictor_stage_artifacts": {
            "persisted": False,
            "handling": "the predictor stage exists in memory only; it is deterministically "
            "repeated after new authorization and its digest must equal the receipt "
            "digest, otherwise the continuation stops",
            "expected_digest_sha256": ev["predictor_stage_digest_sha256"],
        },
        "required_new_authorization": {
            "template": r1_executor.RECOVERY_TEMPLATE_PATH,
            "target_file": r1_executor.RECOVERY_AUTH_PATH,
            "human_fields": [
                "required_human_approval.approved_by",
                "required_human_approval.approved_on",
                "required_human_approval.statement",
                "authorized_executor.operator_identity",
                "active=true and a recomputed integrity digest",
            ],
            "original_authorization_not_reusable": True,
        },
        "post_recovery_verification": [
            "original and recovery protocol verifiers, original manifest and supplement "
            "verifiers",
            "receipt chain verification including the NOTE and later receipts",
            "sealed prediction digest equals the PREDICTIONS_SEALED receipt and was "
            "created before the OUTCOMES_READ receipt",
            "result digest equals the EVALUATED receipt; disclosure review clean",
            "deterministic verification rerun only after REPORTED",
        ],
        "governance": {
            "formal_amendment_required": False,
            "rationale": "no hypothesis, estimand, model, threshold, inference or "
            "disclosure rule changes; the original protocol itself anticipates "
            "distinguishing mechanical corrections from methodological changes after a "
            "post-access defect.  A human reviewer may nevertheless require a formal "
            "amendment before freezing.",
            "freeze": "a human reviewer freezes this protocol by approving its exact digest "
            "(r1_protocol.freeze_recovery_protocol); no tag is created and no existing "
            "tag is moved",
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
        "protocol_digest_sha256": r1_executor.recovery_protocol_digest(doc),
        "digest_convention": "sha256 of canonical JSON of every top-level field except "
        "'integrity', 'status' and 'freeze'",
    }
    return doc


def build_recovery_template(root: Path) -> dict[str, Any]:
    """The INACTIVE replacement authorization template (placeholders only)."""
    ev = _json(root, r1_evidence.EVIDENCE_PATH)
    rdoc = _json(root, r1_executor.RECOVERY_PROTOCOL_PATH)
    orig_auth = _json(root, spec.AUTHORIZATION_PATH)
    digest = protocol.executor_modules_digest(root)[0]
    doc: dict[str, Any] = {
        "document": "phase7b_r1_authorization_template",
        "schema_version": 1,
        "active": False,
        "inactive_notice": "TEMPLATE ONLY. It authorizes nothing: 'active' is false, no "
        "human approval is recorded, the original authorization cannot be used for any "
        "continuation and no approval was fabricated.  To use it a human reviewer must "
        "freeze the recovery protocol (the digest named here is unaffected by freezing), "
        f"copy this template to {r1_executor.RECOVERY_AUTH_PATH}, complete every "
        "REQUIRED_FROM_HUMAN_REVIEWER "
        "field, set 'active' to true and recompute the digest.",
        "authorized_scope": r1_executor.RECOVERY_SCOPE,
        "opens_holdout": False,
        "opens_holdout_when_active": True,
        "is_new_independent_evaluation": False,
        "replaces_for_continuation_only": True,
        "original_protocol_id": spec.PROTOCOL_ID,
        "original_protocol_digest_sha256": ev["original_identities"][
            "protocol_digest_sha256"
        ],
        "recovery_protocol_id": r1_executor.RECOVERY_PROTOCOL_ID,
        "recovery_protocol_digest_sha256": rdoc["integrity"]["protocol_digest_sha256"],
        "original_authorization_digest_sha256": ev["original_identities"][
            "authorization_digest_sha256"
        ],
        "original_executor_modules_digest_sha256": ev["original_identities"][
            "executor_modules_digest_sha256"
        ],
        "corrected_executor_modules_digest_sha256": digest,
        "original_model_artifact_manifest_digest_sha256": rdoc["supplement"][
            "original_manifest_digest_sha256"
        ],
        "supplemental_manifest_path": rdoc["supplement"]["path"],
        "supplemental_manifest_digest_sha256": rdoc["supplement"][
            "supplement_digest_sha256"
        ],
        "supplemental_manifest_file_sha256": rdoc["supplement"]["file_sha256"],
        "source_id": spec.HOLDOUT_SOURCE,
        "archive_sha256": ev["archive"]["sha256"],
        "archive_size_bytes": ev["archive"]["size_bytes"],
        "authorized_member": ev["archive"]["member"],
        "authorized_member_crc32": ev["archive"]["member_crc32"],
        "extracted_file_sha256": ev["extracted_file"]["sha256_from_extracted_receipt"],
        "failed_execution_digest_sha256": ev["receipt_chain"][
            "failed_execution_digest_sha256"
        ],
        "receipt_chain_head_sha256": ev["receipt_chain"]["chain_head_sha256"],
        "predictor_stage_digest_sha256": ev["predictor_stage_digest_sha256"],
        "authorized_executor": {
            "module": "healthcare_cost.final_holdout.r1_run",
            "command": "execute",
            "executor_modules_digest_sha256": digest,
            "operator_identity": PLACEHOLDER,
        },
        "permitted_operations": list(r1_executor.CONTINUATION_OPERATIONS),
        "prohibited_operations": list(r1_executor.RECOVERY_PROHIBITED),
        "single_use": True,
        "required_human_approval": {
            "approved_by": PLACEHOLDER,
            "approved_on": PLACEHOLDER,
            "statement": PLACEHOLDER,
            "identity_verification": "not cryptographically verified; no signature is "
            "configured or claimed",
        },
        "structural_expectations": {
            "documented_all5rds_cases": orig_auth["structural_expectations"][
                "documented_all5rds_cases"
            ],
            "documented_all5rds_population_millions": orig_auth[
                "structural_expectations"
            ]["documented_all5rds_population_millions"],
            "note": "carried over from the original human-completed authorization; the "
            "reviewer must re-confirm them against the official documentation",
        },
        "recovery_restrictions": [
            "the holdout is accessed and its predictors were read; it is never sealed or "
            "untouched again",
            "the receipt chain is only appended to and never reset",
            "no second or independent start is permitted",
            "the predictor stage is repeated deterministically and must match the receipt",
            "a further post-access defect stops execution for human review",
        ],
    }
    doc["integrity"] = {
        "authorization_digest_sha256": r1_executor.recovery_authorization_digest(doc),
        "digest_convention": "sha256 of canonical JSON of every top-level field except "
        "'integrity'",
    }
    return doc


def verify_recovery_protocol(root: Path) -> list[str]:
    """Rebuild the protocol from committed files and compare (no data, no ledger)."""
    path = root / r1_executor.RECOVERY_PROTOCOL_PATH
    if not path.is_file():
        return ["recovery protocol missing"]
    doc = json.loads(path.read_text("utf-8"))
    problems: list[str] = []
    want = build_recovery_protocol(root)
    for k in want:
        if k in r1_executor.PROTOCOL_DIGEST_EXCLUDED:
            continue
        if doc.get(k) != want[k]:
            problems.append(f"section {k!r} differs from the rebuilt value")
    if r1_executor.recovery_protocol_digest(doc) != doc.get("integrity", {}).get(
        "protocol_digest_sha256"
    ):
        problems.append("recovery protocol digest does not recompute")
    if doc.get("status") == "FROZEN":
        fr = doc.get("freeze", {})
        if (
            fr.get("approved_protocol_digest_sha256")
            != doc["integrity"]["protocol_digest_sha256"]
        ):
            problems.append("freeze does not name the exact digest")
    # the original protocol is untouched
    orig = protocol.verify_protocol(root, check_git=False)
    problems += [f"original protocol: {p}" for p in orig]
    tpath = root / r1_executor.RECOVERY_TEMPLATE_PATH
    if not tpath.is_file():
        problems.append("replacement authorization template missing")
    else:
        t = json.loads(tpath.read_text("utf-8"))
        if t.get("active") is not False or t.get("document") != (
            "phase7b_r1_authorization_template"
        ):
            problems.append("template is not inactive")
        if t != build_recovery_template(root):
            problems.append("template differs from the rebuilt template")
        if (
            t["recovery_protocol_digest_sha256"]
            != doc["integrity"]["protocol_digest_sha256"]
        ):
            problems.append("template names a different recovery protocol digest")
    return problems


EXPLICIT_BINDINGS: Final = (
    "original_model_artifact_manifest_digest_sha256",
    "supplemental_manifest_path",
    "supplemental_manifest_digest_sha256",
    "supplemental_manifest_file_sha256",
)


def explicit_binding_problems(root: Path, doc: dict[str, Any]) -> list[str]:
    """The manifest identities a replacement authorization names explicitly.

    The runtime enforcer binds them transitively (authorization -> frozen recovery
    protocol digest -> supplement, which is re-verified against the original manifest);
    this check makes the explicit fields match too, before and after activation.
    """
    rdoc = json.loads((root / r1_executor.RECOVERY_PROTOCOL_PATH).read_text("utf-8"))
    sup = rdoc["supplement"]
    want = {
        "original_model_artifact_manifest_digest_sha256": sup[
            "original_manifest_digest_sha256"
        ],
        "supplemental_manifest_path": sup["path"],
        "supplemental_manifest_digest_sha256": sup["supplement_digest_sha256"],
        "supplemental_manifest_file_sha256": sup["file_sha256"],
    }
    return [
        f"{k} does not name the exact value" for k, v in want.items() if doc.get(k) != v
    ]


def authorization_problems(root: Path, ledger: Any) -> list[str]:
    """Verify an existing replacement authorization file without accessing HC-257."""
    path = root / r1_executor.RECOVERY_AUTH_PATH
    if not path.is_file():
        return []
    doc = json.loads(path.read_text("utf-8"))
    problems = explicit_binding_problems(root, doc)
    try:
        digest = protocol.executor_modules_digest(root)[0]
        rdoc = r1_executor.verify_recovery_binding(root, executor_digest=digest)
        expected = r1_executor.expected_bindings(
            root,
            ledger,
            executor_digest=digest,
            recovery_protocol_digest=rdoc["integrity"]["protocol_digest_sha256"],
        )
        r1_executor.validate_recovery_authorization(doc, expected)
    except r1_executor.RecoveryDeniedError as exc:
        problems.append(str(exc))
    return problems


def complete_recovery_authorization(
    root: Path,
    ledger: Any,
    *,
    approved_by: str,
    approved_on: str,
    statement: str,
    operator_identity: str,
) -> dict[str, Any]:
    """Complete the inactive template with a human reviewer's explicit approval.

    Nothing is invented: every human field is required, the recovery protocol must be
    FROZEN, and the completed document is validated before it is returned.
    """
    for v in (approved_by, approved_on, statement, operator_identity):
        if not v.strip() or v == PLACEHOLDER:
            raise ValueError("every human field is required")
    rdoc = json.loads((root / r1_executor.RECOVERY_PROTOCOL_PATH).read_text("utf-8"))
    if rdoc.get("status") != "FROZEN":
        raise ValueError("the recovery protocol must be frozen first")
    doc = build_recovery_template(root)
    doc["document"] = "phase7b_r1_authorization"
    doc["active"] = True
    doc["opens_holdout"] = True
    doc.pop("inactive_notice", None)
    doc.pop("opens_holdout_when_active", None)
    doc["authorized_executor"]["operator_identity"] = operator_identity
    doc["required_human_approval"].update(
        approved_by=approved_by, approved_on=approved_on, statement=statement
    )
    doc["integrity"]["authorization_digest_sha256"] = (
        r1_executor.recovery_authorization_digest(doc)
    )
    bad = explicit_binding_problems(root, doc)
    digest = protocol.executor_modules_digest(root)[0]
    expected = r1_executor.expected_bindings(
        root,
        ledger,
        executor_digest=digest,
        recovery_protocol_digest=rdoc["integrity"]["protocol_digest_sha256"],
    )
    r1_executor.validate_recovery_authorization(doc, expected)
    if bad:
        raise ValueError("; ".join(bad))
    return doc


def freeze_recovery_protocol(
    root: Path,
    *,
    approved_digest: str,
    approved_by: str,
    approved_on: str,
    statement: str,
) -> dict[str, Any]:
    """Record a human reviewer's approval of the exact recovery protocol digest."""
    path = root / r1_executor.RECOVERY_PROTOCOL_PATH
    doc = json.loads(path.read_text("utf-8"))
    digest = r1_executor.recovery_protocol_digest(doc)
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
    for key, value in doc.items():
        if key in (
            "document",
            "schema_version",
            "protocol_id",
            "name",
            "status",
            "integrity",
        ):
            continue
        lines.append(f"## {key.replace('_', ' ')}")
        lines.append("")
        if isinstance(value, dict):
            for k, v in value.items():
                lines.append(f"- **{k}**: {fmt(v)}")
        elif isinstance(value, list):
            lines += [f"- {fmt(v)}" for v in value]
        else:
            lines.append(fmt(value))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"

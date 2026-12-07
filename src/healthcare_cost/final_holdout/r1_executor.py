"""Phase 7B-R1: corrected manifest check and the guarded controlled continuation.

Phase 7B-R1 prepares, but does not perform, the continuation.  This module contains:

* :func:`manifest_checks_r1`, the corrected development-reproduction check.  It verifies
  every item of the original check (configuration, parameter digests, development
  prediction digests, calibration and distribution digests) unchanged and replaces only the
  evaluation-dependent preprocessing fingerprint by the supplement's fitted-state
  fingerprint and training-side metadata digest, which are independent of the evaluation
  rows.  The evaluation diagnostics are returned for audit, never ignored silently;
* :func:`execute_r1`, the controlled continuation.  It refuses unless a *separate*, active,
  single-use, human-completed recovery authorization exists that names the original and
  recovery protocol digests, the archive and extracted-file identities, the corrected
  executor identity, the original authorization digest, the failed execution and the
  receipt chain, and the permitted continuation operations.  It never resets the state,
  never starts a second time and never accepts the original authorization.

No path in this module runs during Phase 7B-R1; no recovery authorization exists.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, Final
from unittest import mock

from healthcare_cost.data.specification import canonical_digest
from healthcare_cost.final_holdout import (
    executor,
    fit,
    guard,
    r1_fingerprint,
    r1_manifest,
    receipts,
    spec,
)

RECOVERY_PROTOCOL_PATH: Final = "configs/phase7b_r1_recovery_protocol.json"
RECOVERY_TEMPLATE_PATH: Final = "configs/phase7b_r1_authorization_template.json"
RECOVERY_AUTH_PATH: Final = "configs/phase7b_r1_authorization.json"
RECOVERY_PROTOCOL_ID: Final = "phase7b-r1-mechanical-recovery"
RECOVERY_SCOPE: Final = "phase7b_r1_controlled_continuation"
RECOVERY_NOTE_STATE: Final = "NOTE"
RECOVERY_NOTE_EVENT: Final = "RECOVERY_AUTHORIZED"
RUN_NAME: Final = "final_run"
PLACEHOLDER: Final = guard.PLACEHOLDER

#: lifecycle operations the continuation may use (a subset of the frozen operations)
CONTINUATION_FROZEN_OPERATIONS: Final = (
    "structural_validation",
    "generate_and_seal_predictions_before_outcome_scoring",
    "evaluate_frozen_metrics_and_hypotheses",
    "disclosure_reviewed_aggregate_reports",
)
#: recovery-specific verification steps performed by this module
CONTINUATION_RECOVERY_OPERATIONS: Final = (
    "verify_original_and_recovery_protocol_identities",
    "verify_original_receipt_chain_and_failure_marker",
    "reverify_extracted_member_digest",
    "repeat_predictor_stage_and_match_receipt_digest",
    "record_recovery_note_receipt",
)
CONTINUATION_OPERATIONS: Final = (
    *CONTINUATION_RECOVERY_OPERATIONS,
    *CONTINUATION_FROZEN_OPERATIONS,
)
RECOVERY_PROHIBITED: Final = (
    "start a second or independent holdout evaluation",
    "reset, delete, overwrite or reorder any original receipt",
    "reset the holdout state to SEALED",
    "use the original authorization for any continuation",
    "refit, retune, recalibrate or reselect any model, preprocessing object or threshold",
    "change any transformation or unknown-category handling",
    "use holdout characteristics or outcomes to choose or modify the correction",
    "describe the holdout as sealed or untouched",
    "evaluate any metric not listed in the original protocol",
    "publish the repository, add a remote or push",
    *spec.PROHIBITED_OPERATIONS,
)


class RecoveryDeniedError(guard.HoldoutDeniedError):
    """The controlled continuation is not authorized."""


def _deny(msg: str) -> None:
    raise RecoveryDeniedError(msg)


# ------------------------------------------------------------- corrected check
def manifest_checks_r1(
    ctx: executor.ExecutionContext,
    preds: fit.FinalPredictions,
    supplement: Mapping[str, Any],
    state_digests: Mapping[str, str],
) -> dict[str, Any]:
    """Corrected development-reproduction check (see the module docstring).

    ``state_digests`` are the independently computed fitted-state fingerprints per role.
    """
    rec = fit.fit_records(preds)
    want = ctx.manifest["fitted_procedures"]
    problems: list[str] = []
    for role, r in rec["mean"].items():
        w = want["mean"].get(role)
        if w is None:
            problems.append(f"{role}: not in the frozen manifest")
            continue
        for k in (
            "configuration",
            "parameter_digest_sha256",
            "development_prediction_digest_sha256",
        ):
            if r[k] != w[k]:
                problems.append(f"{role}: {k} differs from the manifest")
    cal = rec["calibrated_ols"]
    if (
        cal
        and cal["development_prediction_digest_sha256"]
        != want["calibrated_ols"]["development_prediction_digest_sha256"]
    ):
        problems.append("calibrated_ols: development prediction digest differs")
    for cand, r in rec["distributions"].items():
        w = want["distributions"].get(cand)
        if (
            w is None
            or r["development_parameter_digests_sha256"]
            != w["development_parameter_digests_sha256"]
        ):
            problems.append(f"{cand}: development parameter digests differ")
    diagnostics: dict[str, Any] = {}
    sroles = supplement.get("roles", {})
    for role, f in preds.mean.items():
        if role not in sroles:
            problems.append(f"{role}: not in the supplemental manifest")
            continue
        sr = sroles[role]
        training_meta, diag = r1_fingerprint.split_metadata(f.preprocessing)
        if fit.digest_json(training_meta) != sr["training_metadata_digest_sha256"]:
            problems.append(f"{role}: training-side preprocessing metadata differs")
        state = state_digests.get(role)
        if state is None:
            problems.append(f"{role}: fitted-state fingerprint was not computed")
        elif state != sr["fitted_state_digest_sha256"]:
            problems.append(f"{role}: fitted preprocessing state differs")
        ref = sr["evaluation_diagnostic_reference_development_only"]
        attributable = {
            k: int(diag[k]) - int(ref[k]) for k in r1_fingerprint.EVALUATION_DIAGNOSTICS
        }
        if any(v < 0 for v in attributable.values()):
            problems.append(
                f"{role}: evaluation diagnostic below its development value"
            )
        diagnostics[role] = {
            "evaluation_diagnostics": diag,
            "development_reference": ref,
            "evaluation_only_increment": attributable,
        }
    if problems:
        raise executor.ExecutionError(
            "refit does not reproduce the frozen artifacts: " + "; ".join(problems)
        )
    return {
        "fitted_records_digest_sha256": fit.digest_json(rec),
        "verified": True,
        "corrected_check": "phase7b_r1_fitted_state_fingerprint",
        "evaluation_diagnostics_recorded": diagnostics,
    }


def fitted_state_digests(
    combined: Any,
    n_dev: int,
    columns_by_policy: Mapping[str, tuple[str, ...]],
    roles: Mapping[str, Mapping[str, str]],
    preds: fit.FinalPredictions,
) -> dict[str, str]:
    """Fitted-state digest of every mean role (independent refit of the preprocessor)."""
    fps = r1_fingerprint.role_fingerprints(
        combined,
        n_dev,
        columns_by_policy,
        roles,
        {r: f.preprocessing for r, f in preds.mean.items()},
    )
    return {r: fp["fitted_state_digest_sha256"] for r, fp in fps.items()}


def corrected_checker(
    supplement: Mapping[str, Any], combined_holder: dict[str, Any]
) -> Callable[[executor.ExecutionContext, fit.FinalPredictions], dict[str, Any]]:
    """Replacement for ``executor._manifest_checks`` (signature-compatible).

    ``combined_holder`` receives the combined table captured by the wrapped
    ``build_combined`` so the independent fitted-state fingerprints use the same rows.
    """

    def check(
        ctx: executor.ExecutionContext, preds: fit.FinalPredictions
    ) -> dict[str, Any]:
        combined = combined_holder["combined"]
        digests = fitted_state_digests(
            combined, preds.n_dev, ctx.columns_by_policy, ctx.roles, preds
        )
        return manifest_checks_r1(ctx, preds, supplement, digests)

    return check


# ----------------------------------------------------------------- identities
def _sha(path: Path) -> str:
    return receipts.sha256_file(path)


def failed_execution_identity(ledger: receipts.Ledger) -> dict[str, Any]:
    """Aggregate identity of the failed execution and its receipt chain."""
    files = sorted(ledger.dir.glob("receipt_*.json")) if ledger.dir.is_dir() else []
    if not files:
        _deny("no original execution exists")
    recs = ledger.receipts()
    shas = {p.name: _sha(p) for p in files}
    by_state = {r["state"]: r for r in recs}
    first = recs[0]["payload"]
    out = {
        "n_receipts": len(files),
        "receipt_file_sha256": shas,
        "first_receipt_sha256": shas[files[0].name],
        "chain_head_sha256": shas[files[-1].name],
        "state_at_failure": ledger.state(),
        "last_receipt_state": recs[-1]["state"],
        "failed_marker_sha256": shas[files[-1].name],
        "original_protocol_digest_sha256": first.get("protocol_digest_sha256"),
        "original_authorization_digest_sha256": first.get(
            "authorization_digest_sha256"
        ),
        "original_executor_modules_digest_sha256": first.get(
            "executor_modules_digest_sha256"
        ),
        "original_manifest_digest_sha256": first.get("artifact_manifest_digest_sha256"),
        "extracted_file_sha256": by_state.get("EXTRACTED", {})
        .get("payload", {})
        .get("extracted_file_sha256"),
        "extracted_size_bytes": by_state.get("EXTRACTED", {})
        .get("payload", {})
        .get("extracted_size_bytes"),
        "predictor_stage_digest_sha256": by_state.get("PREDICTORS_READ", {})
        .get("payload", {})
        .get("predictor_stage_digest_sha256"),
    }
    out["failed_execution_digest_sha256"] = fit.digest_json(
        {"receipt_file_sha256": shas}
    )
    return out


def _recovery_notes(ledger: receipts.Ledger) -> list[dict[str, Any]]:
    return [
        r
        for r in ledger.receipts()
        if r["state"] == RECOVERY_NOTE_STATE
        and r["payload"].get("event") == RECOVERY_NOTE_EVENT
    ]


def require_recoverable(ledger: receipts.Ledger) -> dict[str, Any]:
    """The failed original execution, intact and not yet continued."""
    problems = ledger.verify()
    if problems:
        _deny("receipt chain does not verify: " + "; ".join(problems))
    recs = ledger.receipts()
    if not recs:
        _deny("no failed execution exists; a new start is prohibited")
    if _recovery_notes(ledger):
        _deny("a recovery continuation was already authorized for this execution")
    if recs[-1]["state"] != receipts.FAILURE_STATE:
        _deny("the execution is not in the FAILED_FOR_REVIEW state")
    if ledger.state() != "PREDICTORS_READ":
        _deny(f"unexpected lifecycle state {ledger.state()!r} at failure")
    return failed_execution_identity(ledger)


def expected_bindings(
    root: Path,
    ledger: receipts.Ledger,
    *,
    executor_digest: str,
    recovery_protocol_digest: str,
) -> dict[str, Any]:
    """The identities the recovery authorization must name (all from committed files and
    the preserved receipts; nothing is read from the holdout)."""
    ident = require_recoverable(ledger)
    proto = json.loads((root / spec.PROTOCOL_PATH).read_text("utf-8"))
    return {
        "original_protocol_digest_sha256": proto["integrity"]["protocol_digest_sha256"],
        "recovery_protocol_digest_sha256": recovery_protocol_digest,
        "original_authorization_digest_sha256": ident[
            "original_authorization_digest_sha256"
        ],
        "corrected_executor_modules_digest_sha256": executor_digest,
        "original_executor_modules_digest_sha256": ident[
            "original_executor_modules_digest_sha256"
        ],
        "archive_sha256": spec.HOLDOUT_ARCHIVE["sha256"],
        "extracted_file_sha256": ident["extracted_file_sha256"],
        "failed_execution_digest_sha256": ident["failed_execution_digest_sha256"],
        "receipt_chain_head_sha256": ident["chain_head_sha256"],
        "predictor_stage_digest_sha256": ident["predictor_stage_digest_sha256"],
    }


def recovery_authorization_digest(doc: Mapping[str, Any]) -> str:
    return canonical_digest({k: v for k, v in doc.items() if k != "integrity"})


def validate_recovery_authorization(
    doc: Mapping[str, Any],
    expected: Mapping[str, Any],
    *,
    target: guard.Target = guard.REAL_TARGET,
) -> None:
    """Every check of a human-completed recovery authorization (raises on any defect)."""
    if doc.get("document") != "phase7b_r1_authorization":
        _deny("the file is not a recovery authorization (templates never authorize)")
    if doc.get("active") is not True:
        _deny("recovery authorization is not active")
    if (
        doc.get("authorized_scope") != RECOVERY_SCOPE
        or doc.get("opens_holdout") is not True
    ):
        _deny(f"recovery authorization scope must be {RECOVERY_SCOPE}")
    if doc.get("single_use") is not True:
        _deny("recovery authorization must be single-use")
    if doc.get("is_new_independent_evaluation") is not False:
        _deny("a recovery authorization cannot describe a new independent evaluation")
    for key, want in expected.items():
        if doc.get(key) != want:
            _deny(f"recovery authorization field {key!r} does not name the exact value")
    ae = doc.get("authorized_executor", {})
    if (
        ae.get("executor_modules_digest_sha256")
        != expected["corrected_executor_modules_digest_sha256"]
    ):
        _deny("recovery authorization does not name the corrected executor identity")
    for field_, want in (
        ("source_id", target.source_id),
        ("archive_size_bytes", target.archive_size_bytes),
        ("authorized_member", target.member),
        ("authorized_member_crc32", target.member_crc32),
    ):
        if doc.get(field_) != want:
            _deny(f"recovery authorization field {field_!r} does not name the target")
    if tuple(doc.get("permitted_operations", ())) != CONTINUATION_OPERATIONS:
        _deny("permitted operations differ from the recovery operation list")
    if not set(RECOVERY_PROHIBITED) <= set(doc.get("prohibited_operations", ())):
        _deny("recovery authorization must carry every prohibited operation")
    approval = doc.get("required_human_approval", {})
    for k in ("approved_by", "approved_on", "statement"):
        v = approval.get(k)
        if not isinstance(v, str) or not v.strip() or v == PLACEHOLDER:
            _deny(f"human approval field {k!r} is missing or still a placeholder")
    operator = ae.get("operator_identity")
    if not isinstance(operator, str) or not operator.strip() or operator == PLACEHOLDER:
        _deny("authorized operator identity is missing or a placeholder")
    if doc.get("integrity", {}).get(
        "authorization_digest_sha256"
    ) != recovery_authorization_digest(doc):
        _deny("recovery authorization digest does not recompute")
    if (
        doc["integrity"]["authorization_digest_sha256"]
        == expected["original_authorization_digest_sha256"]
    ):
        _deny("the replacement authorization equals the original authorization")


# ------------------------------------------------------------- recovery protocol
#: top-level fields excluded from the recovery protocol digest, so freezing it (status and
#: freeze record) does not change the digest that the authorization binds
PROTOCOL_DIGEST_EXCLUDED: Final = ("integrity", "status", "freeze")


def recovery_protocol_digest(doc: Mapping[str, Any]) -> str:
    return canonical_digest(
        {k: v for k, v in doc.items() if k not in PROTOCOL_DIGEST_EXCLUDED}
    )


def verify_recovery_binding(root: Path, *, executor_digest: str) -> dict[str, Any]:
    """Light checks of the FROZEN recovery protocol and supplement (no data access)."""
    path = root / RECOVERY_PROTOCOL_PATH
    if not path.is_file():
        _deny("the recovery protocol does not exist")
    doc = json.loads(path.read_text("utf-8"))
    if doc.get("status") != "FROZEN":
        _deny(
            f"recovery protocol status is {doc.get('status')!r}; execution needs FROZEN"
        )
    digest = recovery_protocol_digest(doc)
    if digest != doc.get("integrity", {}).get("protocol_digest_sha256"):
        _deny("recovery protocol digest does not recompute")
    freeze = doc.get("freeze", {})
    if freeze.get("approved_protocol_digest_sha256") != digest:
        _deny("the recovery protocol freeze does not name its exact digest")
    for k in ("approved_by", "approved_on", "statement"):
        v = freeze.get(k)
        if not isinstance(v, str) or not v.strip() or v == PLACEHOLDER:
            _deny(f"recovery protocol freeze field {k!r} is missing")
    if doc["corrected_executor"]["modules_digest_sha256"] != executor_digest:
        _deny("recovery protocol does not name the live corrected executor identity")
    problems = r1_manifest.verify_supplement(root)
    if problems:
        _deny("supplemental manifest does not verify: " + "; ".join(problems))
    sup = json.loads((root / r1_manifest.SUPPLEMENT_PATH).read_text("utf-8"))
    if (
        doc["supplement"]["supplement_digest_sha256"]
        != sup["integrity"]["supplement_digest_sha256"]
    ):
        _deny("recovery protocol names a different supplement")
    return doc


def require_recovery_authorization(
    root: Path,
    ledger: receipts.Ledger,
    *,
    path: str = RECOVERY_AUTH_PATH,
    executor_digest: str,
    check_git: bool = True,
) -> tuple[guard.VerifiedAuthorization, dict[str, Any], dict[str, Any]]:
    """Verify protocols, supplement, receipt chain and the replacement authorization."""
    from healthcare_cost.final_holdout import protocol
    from healthcare_cost.financial_risk import guard as guard6

    guard6.require_authorization(root)
    proto = json.loads((root / spec.PROTOCOL_PATH).read_text("utf-8"))
    if proto.get("status") != "FROZEN":
        _deny("the original protocol is not FROZEN")
    perr = protocol.verify_protocol(root, check_git=check_git)
    if perr:
        _deny("original protocol does not verify: " + "; ".join(perr))
    rdoc = verify_recovery_binding(root, executor_digest=executor_digest)
    auth_file = root / path
    if not auth_file.is_file():
        _deny("no active recovery authorization exists (default deny)")
    doc = json.loads(auth_file.read_text("utf-8"))
    expected = expected_bindings(
        root,
        ledger,
        executor_digest=executor_digest,
        recovery_protocol_digest=rdoc["integrity"]["protocol_digest_sha256"],
    )
    validate_recovery_authorization(doc, expected)
    # the replacement authorization must be consumable as a verified authorization of
    # the frozen executor: it carries the frozen operations the executor checks
    verified = guard.VerifiedAuthorization(
        dict(doc), guard.REAL_TARGET, guard._TOKEN, True
    )
    return verified, expected, rdoc


# -------------------------------------------------------------------- execution
def _verified_extract(
    inner: Callable[[guard.HoldoutGate, Path], Path], expected_sha: str
) -> Callable[[guard.HoldoutGate, Path], Path]:
    def extract(gate: guard.HoldoutGate, archive: Path) -> Path:
        p = inner(gate, archive)
        if _sha(p) != expected_sha:
            raise executor.ExecutionError(
                "the extracted file differs from the EXTRACTED receipt"
            )
        return p

    return extract


def execute_r1(
    ctx: executor.ExecutionContext, *, supplement: Mapping[str, Any]
) -> dict[str, Any]:
    """Controlled continuation of the failed execution (requires verified inputs).

    ``ctx.auth`` must be the verified recovery authorization.  The original lifecycle
    machinery is reused unchanged except for the corrected manifest check; the receipt
    chain is only appended to.
    """
    for op in ("structural_validation",):
        guard.require_operation(ctx.auth, op)
    for op in CONTINUATION_OPERATIONS:
        if op not in ctx.auth.document.get("permitted_operations", ()):
            _deny(f"operation {op!r} is not permitted")
    if ctx.auth.document.get("document") != "phase7b_r1_authorization":
        _deny("a recovery authorization is required")
    if ctx.dev.digest() != ctx.dev_digest:
        raise executor.ExecutionError(
            "development table digest differs from the frozen artifacts"
        )
    ledger = receipts.Ledger(ctx.run_dir)
    ident = require_recoverable(ledger)
    if (
        ctx.executor_digest
        != ctx.auth.document["authorized_executor"]["executor_modules_digest_sha256"]
    ):
        _deny("the executing code is not the authorized corrected executor")
    if ident["predictor_stage_digest_sha256"] is None:
        _deny("no predictor-stage digest to verify against")
    # the archive named by the authorization is re-verified (checksum, size, member
    # metadata only; no record content) before it is extracted again
    executor.verify_archive(ctx.archive_path, ctx.auth.target)
    auth_digest = ctx.auth.document["integrity"]["authorization_digest_sha256"]
    ledger.append(
        RECOVERY_NOTE_STATE,
        {
            "event": RECOVERY_NOTE_EVENT,
            "recovery_authorization_digest_sha256": auth_digest,
            "recovery_protocol_digest_sha256": ctx.auth.document[
                "recovery_protocol_digest_sha256"
            ],
            "corrected_executor_modules_digest_sha256": ctx.executor_digest,
            "failed_execution_digest_sha256": ident["failed_execution_digest_sha256"],
            "receipt_chain_head_sha256": ident["chain_head_sha256"],
            "never_reset_to_sealed": True,
            "holdout_status": "accessed; predictors read; outcomes not read before this "
            "continuation",
        },
        kind="resume",
    )
    gate = guard.HoldoutGate(ctx.auth)
    wrapped = replace(
        ctx, extract=_verified_extract(ctx.extract, ident["extracted_file_sha256"])
    )
    holder: dict[str, Any] = {}
    orig_build = fit.build_combined

    def capture(*a: Any, **k: Any) -> Any:
        out = orig_build(*a, **k)
        holder["combined"] = out[0]
        return out

    checker = corrected_checker(supplement, holder)
    try:
        with (
            mock.patch.object(executor, "_manifest_checks", checker),
            mock.patch.object(fit, "build_combined", capture),
        ):
            return executor._run(wrapped, ledger, gate, "resume")
    except Exception as e:
        executor._fail(ledger, e)
        raise

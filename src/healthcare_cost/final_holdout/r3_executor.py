"""Phase 7B-R3: durable bound resume of the interrupted Phase 7B evaluation.

The R1 continuation consumed its single-use authorization (a ``RECOVERY_AUTHORIZED`` marker,
receipt 6) and the process was then interrupted by the shell.  Authorization *consumption*
and process *invocation* were one act, so nothing could resume.  This module separates them:

* a new, human-completed, single-use R3 authorization is consumed **once**, by one
  ``R3_AUTHORIZATION_CONSUMED`` marker that records every bound identity;
* every later process invocation is a *resume of the same durable execution*: it consumes
  nothing, starts nothing and appends an ``R3_INVOCATION_STARTED`` marker bound to the same
  durable execution identity, the same corrected executor, the same authorization and the
  same six-receipt history;
* one invocation at a time may advance the execution (kernel-backed exclusive lock,
  :mod:`r3_ownership`);
* checkpoints are the immutable lifecycle receipts plus the artifacts they name; an artifact
  that no receipt names (an interrupted write) is quarantined, never trusted, and the
  regenerated artifact must reproduce it exactly;
* a *process interruption* (the process ends without writing ``FAILED_FOR_REVIEW``) may be
  resumed; a *material failure* (an exception inside the evaluation, a failed integrity check
  after consumption) writes ``FAILED_FOR_REVIEW`` and is never resumed without a new human
  decision.

The scientific path is the unchanged frozen ``executor._run`` with the R1 corrected
development-reproduction check; this module adds verification wrappers only and changes no
model, preprocessing, calibration, prediction, metric, inference or disclosure rule.  After
outcomes have been read, continuation uses only the sealed predictions (verified against
their receipt) and never refits.
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Callable, Mapping
from contextlib import ExitStack, suppress
from dataclasses import replace
from pathlib import Path
from typing import Any, Final
from unittest import mock

import numpy as np

from healthcare_cost.data.specification import canonical_digest
from healthcare_cost.final_holdout import (
    evaluate,
    executor,
    fit,
    frame,
    guard,
    r1_executor,
    r3_ownership,
    receipts,
    spec,
)

RECOVERY_PROTOCOL_PATH: Final = "configs/phase7b_r3_recovery_protocol.json"
TEMPLATE_PATH: Final = "configs/phase7b_r3_authorization_template.json"
AUTH_PATH: Final = "configs/phase7b_r3_authorization.json"
PROTOCOL_ID: Final = "phase7b-r3-durable-bound-resume"
SCOPE: Final = "phase7b_r3_durable_bound_resume"
RUN_NAME: Final = r1_executor.RUN_NAME
PLACEHOLDER: Final = guard.PLACEHOLDER
QUARANTINE_DIR: Final = "r3_quarantine"

CONSUMED_EVENT: Final = "R3_AUTHORIZATION_CONSUMED"
INVOCATION_EVENT: Final = "R3_INVOCATION_STARTED"
CHECKPOINT_EVENT: Final = "R3_CHECKPOINT"
ENDED_EVENT: Final = "R3_INVOCATION_ENDED"
PREDICTOR_CHECKPOINT: Final = "predictor_stage_verified"

#: the frozen structural assertion (unchanged, default) and the proposed clarification
STRUCTURAL_FROZEN: Final = "frozen_original"
STRUCTURAL_CLARIFIED: Final = (
    "proposed_clarification_raw_population_and_analytic_cohort"
)
STRUCTURAL_MODES: Final = (STRUCTURAL_FROZEN, STRUCTURAL_CLARIFIED)

#: the six receipts that are the history of the execution being resumed
HISTORY_STATES: Final = (
    "AUTHORIZED",
    "ARCHIVE_VERIFIED",
    "EXTRACTED",
    "PREDICTORS_READ",
    receipts.FAILURE_STATE,
    "NOTE",
)

R3_RECOVERY_OPERATIONS: Final = (
    "verify_original_r1_and_r3_protocol_identities",
    "verify_six_receipt_history_and_durable_execution_identity",
    "acquire_exclusive_execution_ownership",
    "consume_r3_authorization_once",
    "verify_checkpoint_artifacts_before_resume",
    "quarantine_unreceipted_interruption_artifacts",
    "repeat_predictor_stage_and_match_receipt_digest",
    "resume_same_execution_from_last_verified_checkpoint",
    "record_invocation_and_checkpoint_notes",
)
R3_OPERATIONS: Final = (
    *R3_RECOVERY_OPERATIONS,
    *r1_executor.CONTINUATION_FROZEN_OPERATIONS,
)
R3_PROHIBITED: Final = (
    *r1_executor.RECOVERY_PROHIBITED,
    "supersede, delete, replace or reset the consumed R1 recovery authorization marker",
    "consume the R3 authorization more than once",
    "start a second or independent holdout evaluation",
    "regenerate, replace or refit predictions after outcomes were accessed",
    "resume after a FAILED_FOR_REVIEW marker without a new human decision",
    "resume under a different authorization, durable execution identity or executor",
    "run two invocations of the execution concurrently",
    "execute after the evaluation is complete",
)

#: identity fields derived from the six-receipt history (recomputed under the lock)
HISTORY_KEYS: Final = (
    "original_protocol_digest_sha256",
    "original_authorization_digest_sha256",
    "original_executor_modules_digest_sha256",
    "original_model_artifact_manifest_digest_sha256",
    "archive_sha256",
    "extracted_file_sha256",
    "predictor_stage_digest_sha256",
    "failed_execution_digest_sha256",
    "r1_replacement_authorization_digest_sha256",
    "r1_recovery_protocol_digest_sha256",
    "r1_corrected_executor_modules_digest_sha256",
    "r1_consumption_marker_sha256",
    "six_receipt_chain_digest_sha256",
    "receipt_chain_head_sha256",
    "last_verified_checkpoint",
    "durable_execution_id_sha256",
)
#: identity fields derived from committed files (checked against the history at build time)
FILE_KEYS: Final = (
    "supplemental_manifest_path",
    "supplemental_manifest_digest_sha256",
    "supplemental_manifest_file_sha256",
    "r3_recovery_protocol_digest_sha256",
    "r3_executor_modules_digest_sha256",
)
BINDING_KEYS: Final = (*HISTORY_KEYS, *FILE_KEYS)


class ResumeDeniedError(r1_executor.RecoveryDeniedError):
    """The bound resume is not permitted (refused before any state change)."""


def _deny(msg: str) -> None:
    raise ResumeDeniedError(msg)


def _sha(path: Path) -> str:
    return receipts.sha256_file(path)


# ------------------------------------------------------------ durable identity
def history_identity(ledger: receipts.Ledger) -> dict[str, Any]:
    """Identity of the original execution, from its first six immutable receipts only."""
    files = ledger._files()
    if len(files) < len(HISTORY_STATES):
        _deny("the six-receipt history of the original execution does not exist")
    recs = ledger.receipts()
    if tuple(r["state"] for r in recs[: len(HISTORY_STATES)]) != HISTORY_STATES:
        _deny("the first six receipts are not the original execution history")
    marker = recs[5]["payload"]
    if marker.get("event") != r1_executor.RECOVERY_NOTE_EVENT:
        _deny("receipt 6 is not the consumed R1 recovery authorization marker")
    shas = {f.name: _sha(f) for f in files[:6]}
    names = list(shas)
    failed = fit.digest_json({"receipt_file_sha256": {n: shas[n] for n in names[:5]}})
    if marker.get("failed_execution_digest_sha256") != failed:
        _deny("the R1 marker does not name the failed execution identity")
    if marker.get("receipt_chain_head_sha256") != shas[names[4]]:
        _deny("the R1 marker does not name the original failure receipt")
    first, arch, ext, pred = (recs[i]["payload"] for i in range(4))
    six = fit.digest_json({"receipt_file_sha256": shas})
    head = shas[names[5]]
    out: dict[str, Any] = {
        "original_protocol_digest_sha256": first.get("protocol_digest_sha256"),
        "original_authorization_digest_sha256": first.get(
            "authorization_digest_sha256"
        ),
        "original_executor_modules_digest_sha256": first.get(
            "executor_modules_digest_sha256"
        ),
        "original_model_artifact_manifest_digest_sha256": first.get(
            "artifact_manifest_digest_sha256"
        ),
        "archive_sha256": arch.get("archive_sha256"),
        "extracted_file_sha256": ext.get("extracted_file_sha256"),
        "predictor_stage_digest_sha256": pred.get("predictor_stage_digest_sha256"),
        "failed_execution_digest_sha256": failed,
        "r1_replacement_authorization_digest_sha256": marker.get(
            "recovery_authorization_digest_sha256"
        ),
        "r1_recovery_protocol_digest_sha256": marker.get(
            "recovery_protocol_digest_sha256"
        ),
        "r1_corrected_executor_modules_digest_sha256": marker.get(
            "corrected_executor_modules_digest_sha256"
        ),
        "r1_consumption_marker_sha256": head,
        "six_receipt_chain_digest_sha256": six,
        "receipt_chain_head_sha256": head,
        "last_verified_checkpoint": {
            "lifecycle_state": "PREDICTORS_READ",
            "lifecycle_receipt_sequence": 4,
            "lifecycle_receipt_sha256": shas[names[3]],
            "chain_head_sequence": 6,
            "chain_head_sha256": head,
        },
    }
    for k, v in out.items():
        if v is None:
            _deny(f"the history does not record {k}")
    out["durable_execution_id_sha256"] = fit.digest_json(
        {
            "purpose": "phase7b_durable_execution_identity_v1",
            "original_protocol_digest_sha256": out["original_protocol_digest_sha256"],
            "original_authorization_digest_sha256": out[
                "original_authorization_digest_sha256"
            ],
            "first_receipt_sha256": shas[names[0]],
            "failed_execution_digest_sha256": failed,
            "r1_replacement_authorization_digest_sha256": out[
                "r1_replacement_authorization_digest_sha256"
            ],
            "r1_consumption_marker_sha256": head,
            "six_receipt_chain_digest_sha256": six,
            "archive_sha256": out["archive_sha256"],
            "extracted_file_sha256": out["extracted_file_sha256"],
            "predictor_stage_digest_sha256": out["predictor_stage_digest_sha256"],
        }
    )
    return out


def expected_bindings(
    root: Path,
    ledger: receipts.Ledger,
    *,
    r3_executor_digest: str,
    r3_protocol_digest: str,
) -> dict[str, Any]:
    """Every identity the R3 authorization must name: history from the receipts, the rest
    from committed files, each cross-checked.  Nothing is read from the holdout."""
    from healthcare_cost.final_holdout import r1_manifest

    hist = history_identity(ledger)
    proto = json.loads((root / spec.PROTOCOL_PATH).read_text("utf-8"))
    manifest = json.loads((root / spec.MANIFEST_PATH).read_text("utf-8"))
    orig_auth = json.loads((root / spec.AUTHORIZATION_PATH).read_text("utf-8"))
    r1_proto = json.loads(
        (root / r1_executor.RECOVERY_PROTOCOL_PATH).read_text("utf-8")
    )
    r1_auth = json.loads((root / r1_executor.RECOVERY_AUTH_PATH).read_text("utf-8"))
    sup_path = root / r1_manifest.SUPPLEMENT_PATH
    sup = json.loads(sup_path.read_text("utf-8"))
    pairs = (
        (
            "original protocol",
            proto["integrity"]["protocol_digest_sha256"],
            hist["original_protocol_digest_sha256"],
        ),
        (
            "original authorization",
            orig_auth["integrity"]["authorization_digest_sha256"],
            hist["original_authorization_digest_sha256"],
        ),
        (
            "original manifest",
            manifest["integrity"]["manifest_digest_sha256"],
            hist["original_model_artifact_manifest_digest_sha256"],
        ),
        (
            "R1 recovery protocol",
            r1_proto["integrity"]["protocol_digest_sha256"],
            hist["r1_recovery_protocol_digest_sha256"],
        ),
        (
            "R1 replacement authorization",
            r1_auth["integrity"]["authorization_digest_sha256"],
            hist["r1_replacement_authorization_digest_sha256"],
        ),
        ("archive", spec.HOLDOUT_ARCHIVE["sha256"], hist["archive_sha256"]),
    )
    for label, from_file, from_ledger in pairs:
        if from_file != from_ledger:
            _deny(f"the committed {label} differs from the identity in the receipts")
    out = {k: hist[k] for k in HISTORY_KEYS}
    out.update(
        supplemental_manifest_path=r1_manifest.SUPPLEMENT_PATH,
        supplemental_manifest_digest_sha256=sup["integrity"][
            "supplement_digest_sha256"
        ],
        supplemental_manifest_file_sha256=_sha(sup_path),
        r3_recovery_protocol_digest_sha256=r3_protocol_digest,
        r3_executor_modules_digest_sha256=r3_executor_digest,
    )
    return out


# ------------------------------------------------------------- authorization
def authorization_digest(doc: Mapping[str, Any]) -> str:
    return canonical_digest({k: v for k, v in doc.items() if k != "integrity"})


def validate_authorization(
    doc: Mapping[str, Any],
    expected: Mapping[str, Any],
    *,
    target: guard.Target = guard.REAL_TARGET,
) -> None:
    """Every check of a human-completed R3 authorization (raises on any defect)."""
    if doc.get("document") != "phase7b_r3_authorization":
        _deny("the file is not an R3 authorization (templates never authorize)")
    if doc.get("active") is not True:
        _deny("the R3 authorization is not active")
    if doc.get("authorized_scope") != SCOPE or doc.get("opens_holdout") is not True:
        _deny(f"R3 authorization scope must be {SCOPE}")
    if doc.get("single_use") is not True:
        _deny("the R3 authorization must be single-use")
    if (
        doc.get("is_new_independent_evaluation") is not False
        or doc.get("is_bound_resume_of_same_evaluation") is not True
    ):
        _deny("the R3 authorization must be a bound resume of the same evaluation")
    for key in BINDING_KEYS:
        if key not in doc or doc.get(key) != expected.get(key):
            _deny(f"R3 authorization field {key!r} does not name the exact value")
    ae = doc.get("authorized_executor", {})
    if (
        ae.get("executor_modules_digest_sha256")
        != expected["r3_executor_modules_digest_sha256"]
    ):
        _deny("the R3 authorization does not name the R3 executor identity")
    for field_, want in (
        ("source_id", target.source_id),
        ("archive_size_bytes", target.archive_size_bytes),
        ("authorized_member", target.member),
        ("authorized_member_crc32", target.member_crc32),
    ):
        if doc.get(field_) != want:
            _deny(f"R3 authorization field {field_!r} does not name the target")
    if tuple(doc.get("permitted_operations", ())) != R3_OPERATIONS:
        _deny("permitted operations differ from the R3 operation list")
    if not set(R3_PROHIBITED) <= set(doc.get("prohibited_operations", ())):
        _deny("the R3 authorization must carry every prohibited operation")
    if doc.get("structural_assertion_mode") not in STRUCTURAL_MODES:
        _deny("structural_assertion_mode must be explicitly chosen by the reviewer")
    approval = doc.get("required_human_approval", {})
    for k in ("approved_by", "approved_on", "statement"):
        v = approval.get(k)
        if not isinstance(v, str) or not v.strip() or v == PLACEHOLDER:
            _deny(f"human approval field {k!r} is missing or still a placeholder")
    operator = ae.get("operator_identity")
    if not isinstance(operator, str) or not operator.strip() or operator == PLACEHOLDER:
        _deny("authorized operator identity is missing or a placeholder")
    got = doc.get("integrity", {}).get("authorization_digest_sha256")
    if got != authorization_digest(doc):
        _deny("R3 authorization digest does not recompute")
    if got in (
        expected["original_authorization_digest_sha256"],
        expected["r1_replacement_authorization_digest_sha256"],
    ):
        _deny("the R3 authorization equals an earlier authorization")


def verify_protocol_binding(root: Path, *, r3_executor_digest: str) -> dict[str, Any]:
    """Light checks of the FROZEN R3 recovery protocol (no data access)."""
    path = root / RECOVERY_PROTOCOL_PATH
    if not path.is_file():
        _deny("the R3 recovery protocol does not exist")
    doc = json.loads(path.read_text("utf-8"))
    if doc.get("status") != "FROZEN":
        _deny(f"R3 recovery protocol status is {doc.get('status')!r}; needs FROZEN")
    digest = canonical_digest(
        {k: v for k, v in doc.items() if k not in ("integrity", "status", "freeze")}
    )
    if digest != doc.get("integrity", {}).get("protocol_digest_sha256"):
        _deny("R3 recovery protocol digest does not recompute")
    freeze = doc.get("freeze", {})
    if freeze.get("approved_protocol_digest_sha256") != digest:
        _deny("the R3 recovery protocol freeze does not name its exact digest")
    for k in ("approved_by", "approved_on", "statement"):
        v = freeze.get(k)
        if not isinstance(v, str) or not v.strip() or v == PLACEHOLDER:
            _deny(f"R3 recovery protocol freeze field {k!r} is missing")
    if doc["r3_executor"]["modules_digest_sha256"] != r3_executor_digest:
        _deny("the R3 recovery protocol does not name the live R3 executor identity")
    return doc


def require_authorization(
    root: Path,
    ledger: receipts.Ledger,
    *,
    r3_executor_digest: str,
    r1_executor_digest: str,
    path: str = AUTH_PATH,
    check_git: bool = True,
) -> tuple[guard.VerifiedAuthorization, dict[str, Any], dict[str, Any]]:
    """Verify every protocol, the supplement, the history and the R3 authorization."""
    from healthcare_cost.final_holdout import protocol
    from healthcare_cost.financial_risk import guard as guard6

    guard6.require_authorization(root)
    proto = json.loads((root / spec.PROTOCOL_PATH).read_text("utf-8"))
    if proto.get("status") != "FROZEN":
        _deny("the original protocol is not FROZEN")
    perr = protocol.verify_protocol(root, check_git=check_git)
    if perr:
        _deny("original protocol does not verify: " + "; ".join(perr))
    r1_executor.verify_recovery_binding(root, executor_digest=r1_executor_digest)
    r3doc = verify_protocol_binding(root, r3_executor_digest=r3_executor_digest)
    auth_file = root / path
    if not auth_file.is_file():
        _deny("no active R3 authorization exists (default deny)")
    doc = json.loads(auth_file.read_text("utf-8"))
    expected = expected_bindings(
        root,
        ledger,
        r3_executor_digest=r3_executor_digest,
        r3_protocol_digest=r3doc["integrity"]["protocol_digest_sha256"],
    )
    validate_authorization(doc, expected)
    verified = guard.VerifiedAuthorization(
        dict(doc), guard.REAL_TARGET, guard._TOKEN, True
    )
    return verified, expected, r3doc


# ------------------------------------------------------------- classification
def _notes(ledger: receipts.Ledger, event: str) -> list[dict[str, Any]]:
    return [
        r
        for r in ledger.receipts()
        if r["state"] == "NOTE" and r["payload"].get("event") == event
    ]


def classify(
    ledger: receipts.Ledger, expected: Mapping[str, Any], doc: Mapping[str, Any]
) -> str:
    """``"consume"`` (first invocation) or ``"resume"``; refuses everything else."""
    recs = ledger.receipts()
    consumed = _notes(ledger, CONSUMED_EVENT)
    if len(consumed) > 1:
        _deny("more than one R3 consumption marker exists")
    state = ledger.state()
    if not consumed:
        if len(recs) != len(HISTORY_STATES):
            _deny(
                "unrecognized receipts follow the R1 marker without an R3 consumption"
            )
        if state != "PREDICTORS_READ":
            _deny(f"unexpected lifecycle state {state!r} for a first R3 invocation")
        return "consume"
    marker = recs[len(HISTORY_STATES)]
    if marker["state"] != "NOTE" or marker["payload"].get("event") != CONSUMED_EVENT:
        _deny("the R3 consumption marker does not directly follow the history")
    p = marker["payload"]
    if (
        p.get("r3_authorization_digest_sha256")
        != doc["integrity"]["authorization_digest_sha256"]
    ):
        _deny("the presented authorization is not the one that was consumed")
    if p.get("bindings") != dict(expected):
        _deny("the durable execution bindings differ from the consumed authorization")
    if p.get("structural_assertion_mode") != doc.get("structural_assertion_mode"):
        _deny("the structural assertion mode differs from the consumed authorization")
    if any(r["state"] == receipts.FAILURE_STATE for r in recs[len(HISTORY_STATES) :]):
        _deny(
            "a material failure was recorded after consumption (FAILED_FOR_REVIEW); "
            "a new human decision is required"
        )
    if state == "REPORTED":
        _deny("the execution is complete; nothing to resume")
    if spec.STATES.index(state) < spec.STATES.index("PREDICTORS_READ"):
        _deny(f"unexpected lifecycle state {state!r} after consumption")
    return "resume"


# ----------------------------------------------------------------- checkpoints
def _results_path(run_dir: Path) -> Path:
    return run_dir / spec.OUTPUT_DIR_NAME / "final_holdout_results.json"


def _sealed_files(run_dir: Path) -> list[Path]:
    sdir = run_dir / "sealed"
    return sorted(p for p in sdir.rglob("*") if p.is_file()) if sdir.is_dir() else []


def verify_checkpoint(ledger: receipts.Ledger, run_dir: Path) -> dict[str, Any]:
    """Last verified checkpoint: lifecycle receipt plus the artifacts it names.

    Raises :class:`executor.ExecutionError` when a receipted artifact is missing or differs.
    Artifacts that no receipt names are reported as orphans (never trusted).
    """
    state = ledger.state()
    idx = spec.STATES.index(state)
    recs = ledger.receipts()
    by_state = {r["state"]: r for r in recs if r["state"] in spec.STATES}
    files = ledger._files()
    last_life = max(i for i, r in enumerate(recs) if r["state"] in spec.STATES)
    info: dict[str, Any] = {
        "lifecycle_state": state,
        "lifecycle_receipt_sequence": recs[last_life]["sequence"],
        "lifecycle_receipt_sha256": _sha(files[last_life]),
        "chain_head_sequence": len(files),
        "chain_head_sha256": _sha(files[-1]),
        "sealed_predictions_verified": False,
        "results_verified": False,
        "orphans": [],
    }
    sealed = run_dir / "sealed" / "sealed_predictions.npz"
    if idx >= spec.STATES.index("PREDICTIONS_SEALED"):
        if not sealed.is_file() or not ledger.verify_seal(sealed):
            raise executor.ExecutionError(
                "sealed predictions are missing or differ from their receipt"
            )
        meta = run_dir / "sealed" / "sealed_meta.json"
        want = by_state["PREDICTIONS_SEALED"]["payload"]["seal_meta_sha256"]
        if not meta.is_file() or _sha(meta) != want:
            raise executor.ExecutionError(
                "sealed prediction metadata is missing or differs from its receipt"
            )
        info["sealed_predictions_verified"] = True
    elif _sealed_files(run_dir):
        info["orphans"].append("sealed")
    results = _results_path(run_dir)
    if idx >= spec.STATES.index("EVALUATED"):
        want = by_state["EVALUATED"]["payload"]["result_sha256"]
        if not results.is_file() or _sha(results) != want:
            raise executor.ExecutionError(
                "results file is missing or differs from its receipt"
            )
        info["results_verified"] = True
    elif results.is_file():
        info["orphans"].append("results")
    return info


def _orphan_seal_digest(run_dir: Path) -> str | None:
    """Seal digest of a complete orphaned sealed archive (None if unreadable)."""
    npz = run_dir / "sealed" / "sealed_predictions.npz"
    try:
        with np.load(npz, allow_pickle=False) as z:
            arrays = {k.replace("__", "/"): z[k] for k in z.files}
        return receipts.seal_digest(arrays)
    except Exception:
        return None


def quarantine_orphans(
    run_dir: Path, orphans: list[str], sequence: int
) -> dict[str, Any]:
    """Move unreceipted artifacts aside (rename, atomic); never delete, never trust."""
    out: dict[str, Any] = {
        "orphan_seal_digest_sha256": None,
        "orphan_result_sha256": None,
    }
    qdir = run_dir / QUARANTINE_DIR
    moved: list[dict[str, Any]] = []
    if "sealed" in orphans:
        out["orphan_seal_digest_sha256"] = _orphan_seal_digest(run_dir)
        files = {str(p.relative_to(run_dir)): _sha(p) for p in _sealed_files(run_dir)}
        qdir.mkdir(parents=True, exist_ok=True)
        dest = qdir / f"sealed.before_receipt_{sequence:04d}"
        os.rename(run_dir / "sealed", dest)
        moved.append({"artifact": "sealed", "files_sha256": files, "to": dest.name})
    if "results" in orphans:
        src = _results_path(run_dir)
        out["orphan_result_sha256"] = _sha(src)
        qdir.mkdir(parents=True, exist_ok=True)
        dest = qdir / f"results.before_receipt_{sequence:04d}.json"
        os.rename(src, dest)
        moved.append(
            {
                "artifact": "results",
                "files_sha256": {src.name: out["orphan_result_sha256"]},
                "to": dest.name,
            }
        )
    out["quarantined"] = moved
    return out


# ------------------------------------------------------------ clarified structure
def structural_clarified(
    ctx: executor.ExecutionContext,
    inp: evaluate.EvalInputs,
    stage1: frame.PredictorStage,
) -> dict[str, Any]:
    """PROPOSED clarification of the frozen structural assertion (opt-in only).

    The documented ALL5RDS population (raw records of the file) is verified separately
    from the analytical B/C cohort (estimand A intersected with ALL5RDS = 1, the unchanged
    eligibility rules), which is reported with an aggregate decomposition of any shortfall.
    """
    exp = ctx.structural
    flags = stage1.flags
    all5 = flags["all5rds"].to_numpy()
    in5 = all5 == 1
    w = stage1.weight
    raw = {
        "total_in_file": int(stage1.n_records),
        "all5rds_1_in_file": int(in5.sum()),
        "all5rds_0_in_file": int((all5 == 0).sum()),
        "all5rds_1_weighted_population": float(w[in5].sum()),
    }
    checks: dict[str, Any] = {}
    for key, name, observed in (
        (
            "documented_total_records",
            "raw_documented_total_in_file",
            raw["total_in_file"],
        ),
        (
            "documented_all5rds_cases",
            "raw_documented_all5rds_1",
            raw["all5rds_1_in_file"],
        ),
        (
            "documented_all5rds_zero_records",
            "raw_documented_all5rds_0",
            raw["all5rds_0_in_file"],
        ),
    ):
        if key in exp:
            checks[name] = {
                "documented": exp[key],
                "observed": observed,
                "ok": exp[key] == observed,
            }
    if "documented_all5rds_weighted_population" in exp:
        want = float(exp["documented_all5rds_weighted_population"])
        checks["raw_documented_all5rds_weighted_population"] = {
            "documented": want,
            "observed": round(raw["all5rds_1_weighted_population"], 1),
            "ok": abs(raw["all5rds_1_weighted_population"] - want) <= 1.0,
        }
    elif "documented_all5rds_population_millions" in exp:
        want = float(exp["documented_all5rds_population_millions"])
        got = round(raw["all5rds_1_weighted_population"] / 1e6, 1)
        checks["raw_documented_all5rds_population_millions"] = {
            "documented": want,
            "observed": got,
            "ok": abs(got - want) < 0.05,
        }
    n_bc = int(inp.in_bc.sum())
    w_bc = float(inp.weight[inp.in_bc].sum())
    candidates5 = int((stage1.candidate & in5).sum())
    yi = flags["yearind"].to_numpy()
    lw = flags["longwt_positive"].to_numpy().astype(bool)
    y1 = flags["totexpy1_applicable"].to_numpy().astype(bool)
    f1 = in5 & (yi != 1)
    f2 = in5 & (yi == 1) & ~lw
    f3 = in5 & (yi == 1) & lw & ~y1
    other = int((in5 & ~stage1.candidate).sum()) - int(f1.sum() + f2.sum() + f3.sum())
    shortfall = int(in5.sum()) - n_bc
    analytic = {
        "population": "estimand A intersected with ALL5RDS = 1 (unchanged eligibility)",
        "primary_bc_cases": evaluate._c(n_bc),
        "primary_bc_weighted_population_millions": round(w_bc / 1e6, 1),
        "equals_documented_all5rds_population": shortfall == 0,
        "shortfall_from_documented_all5rds_cases": evaluate._c(shortfall),
        "shortfall_decomposition_sequential": {
            "all5rds_1_not_in_both_years": evaluate._c(int(f1.sum())),
            "all5rds_1_longwt_not_positive": evaluate._c(int(f2.sum())),
            "all5rds_1_first_year_expenditure_not_applicable": evaluate._c(
                int(f3.sum())
            ),
            "all5rds_1_other_predictor_stage_rules": evaluate._c(max(other, 0)),
            "all5rds_1_candidates_outcome_not_applicable": evaluate._c(
                candidates5 - n_bc
            ),
        },
    }
    checks["analytic_cohort_not_larger_than_documented_all5rds_population"] = {
        "documented": int(in5.sum()),
        "observed": n_bc,
        "ok": 0 <= n_bc <= int(in5.sum()),
    }
    return {
        "assertion": STRUCTURAL_CLARIFIED,
        "expectations_supplied": bool(exp),
        "raw_population_observed": raw,
        "analytic_cohort": analytic,
        "checks": checks,
        "ok": all(c["ok"] for c in checks.values()),
    }


# ---------------------------------------------------------------------- ledger
class _Ledger(r3_ownership.AtomicLedger):
    """Atomic ledger with a pre-append verification hook (reproduction of orphans)."""

    def __init__(self, base: Path) -> None:
        super().__init__(base)
        self.pre_append: Callable[[str, Mapping[str, Any]], None] | None = None

    def append(
        self, state: str, payload: Mapping[str, Any], *, kind: str = "start"
    ) -> Path:
        if self.pre_append is not None:
            self.pre_append(state, payload)
        return super().append(state, payload, kind=kind)


def _invocation_history(ledger: receipts.Ledger) -> list[dict[str, Any]]:
    ended = {r["payload"].get("invocation_id") for r in _notes(ledger, ENDED_EVENT)}
    return [
        {
            "invocation_id": r["payload"].get("invocation_id"),
            "sequence": r["sequence"],
            "ended_with_record": r["payload"].get("invocation_id") in ended,
        }
        for r in _notes(ledger, INVOCATION_EVENT)
    ]


# ------------------------------------------------------------------- execution
def execute_r3(
    ctx: executor.ExecutionContext,
    *,
    supplement: Mapping[str, Any],
    expected: Mapping[str, Any],
) -> dict[str, Any]:
    """Consume the R3 authorization once (first invocation) or resume the same execution.

    ``ctx.auth`` carries the verified R3 authorization; ``expected`` the bindings
    (:func:`expected_bindings`).  Every refusal happens before any state change except the
    documented markers; a material failure after consumption writes FAILED_FOR_REVIEW.
    """
    doc = ctx.auth.document
    guard.require_operation(ctx.auth, "structural_validation")
    for op in R3_OPERATIONS:
        if op not in doc.get("permitted_operations", ()):
            _deny(f"operation {op!r} is not permitted")
    validate_authorization(doc, expected, target=ctx.auth.target)
    if ctx.dev.digest() != ctx.dev_digest:
        raise executor.ExecutionError(
            "development table digest differs from the frozen artifacts"
        )
    if ctx.executor_digest != expected["r3_executor_modules_digest_sha256"]:
        _deny("the executing code is not the authorized R3 executor")
    ledger = _Ledger(ctx.run_dir)
    problems = ledger.verify()
    if problems:
        _deny("receipt chain does not verify: " + "; ".join(problems))
    hist = history_identity(ledger)
    for k in HISTORY_KEYS:
        if hist[k] != expected[k]:
            _deny(f"the durable execution identity differs ({k})")
    with r3_ownership.ExecutionLock(
        ctx.run_dir, durable_execution_id=hist["durable_execution_id_sha256"]
    ) as lock:
        restore = (
            r3_ownership.install_interrupt_handlers()
            if threading.current_thread() is threading.main_thread()
            else (lambda: None)
        )
        try:
            return _locked(ctx, supplement, expected, hist, ledger, lock)
        finally:
            restore()


def _locked(
    ctx: executor.ExecutionContext,
    supplement: Mapping[str, Any],
    expected: Mapping[str, Any],
    hist: Mapping[str, Any],
    ledger: _Ledger,
    lock: r3_ownership.ExecutionLock,
) -> dict[str, Any]:
    doc = ctx.auth.document
    # re-verify under the lock (the state may have changed before it was acquired)
    problems = ledger.verify()
    if problems:
        _deny("receipt chain does not verify: " + "; ".join(problems))
    if history_identity(ledger) != dict(hist):
        _deny("the six-receipt history changed")
    mode = classify(ledger, expected, doc)
    try:
        checkpoint = verify_checkpoint(ledger, ctx.run_dir)
    except executor.ExecutionError as exc:
        if mode == "resume":
            executor._fail(ledger, exc)
        raise
    auth_digest = doc["integrity"]["authorization_digest_sha256"]
    structural_mode = str(doc["structural_assertion_mode"])
    previous = _invocation_history(ledger)
    stale = ledger.stale_temporary_files()
    if mode == "consume":
        ledger.append(
            "NOTE",
            {
                "event": CONSUMED_EVENT,
                "r3_authorization_digest_sha256": auth_digest,
                "structural_assertion_mode": structural_mode,
                "bindings": dict(expected),
                "never_reset_to_sealed": True,
                "holdout_status": "accessed; predictors read; the consumed R1 marker is "
                "preserved; this is a bound resume of the same evaluation",
            },
            kind="resume",
        )
    holder: dict[str, Any] = {"orphans": {}}
    try:
        removed = ledger.remove_stale_temporary_files() if stale else []
        orphans = list(checkpoint["orphans"])
        if orphans:
            holder["orphans"] = quarantine_orphans(
                ctx.run_dir, orphans, len(ledger._files()) + 1
            )
        ledger.append(
            "NOTE",
            {
                "event": INVOCATION_EVENT,
                "invocation_id": lock.invocation_id,
                "pid": os.getpid(),
                "host": lock.owner_record()["host"],
                "r3_authorization_digest_sha256": auth_digest,
                "durable_execution_id_sha256": hist["durable_execution_id_sha256"],
                "consumed_in_this_invocation": mode == "consume",
                "resume_from_checkpoint": checkpoint,
                "previous_invocations": previous,
                "previous_owner_record": lock.previous_owner,
                "previous_owner_stale_by_lock": lock.previous_owner_is_stale(),
                "previous_owner_pid_alive_advisory": lock.pid_alive_advisory(),
                "unpublished_temporary_receipts_removed": removed,
                "orphan_artifacts_quarantined": holder["orphans"].get(
                    "quarantined", []
                ),
                "structural_assertion_mode": structural_mode,
            },
            kind="resume",
        )
        return _run_bound(ctx, supplement, hist, ledger, lock, holder, structural_mode)
    except r3_ownership.ProcessInterrupted as pi:
        with suppress(Exception):
            ledger.append(
                "NOTE",
                {
                    "event": ENDED_EVENT,
                    "invocation_id": lock.invocation_id,
                    "outcome": "interrupted_by_signal",
                    "signal": pi.signum,
                    "lifecycle_state": ledger.state(),
                },
                kind="resume",
            )
        raise
    except Exception as exc:
        executor._fail(ledger, exc)
        raise


def _run_bound(
    ctx: executor.ExecutionContext,
    supplement: Mapping[str, Any],
    hist: Mapping[str, Any],
    ledger: _Ledger,
    lock: r3_ownership.ExecutionLock,
    holder: dict[str, Any],
    structural_mode: str,
) -> dict[str, Any]:
    orphans = holder["orphans"]
    recs = {r["state"]: r for r in ledger.receipts() if r["state"] in spec.STATES}
    gate = guard.HoldoutGate(ctx.auth)
    wrapped = replace(
        ctx,
        extract=r1_executor._verified_extract(
            ctx.extract, hist["extracted_file_sha256"]
        ),
    )
    captured: dict[str, Any] = {}
    orig_build = fit.build_combined
    orig_read = frame.read_predictor_stage
    orig_load = executor._load_sealed
    orig_eval_inputs = executor._eval_inputs
    orig_structural = executor._structural

    def capture(*a: Any, **k: Any) -> Any:
        out = orig_build(*a, **k)
        captured["combined"] = out[0]
        return out

    def read_predictor(*a: Any, **k: Any) -> Any:
        stage = orig_read(*a, **k)
        want = recs["PREDICTORS_READ"]["payload"]["predictor_stage_digest_sha256"]
        digest = stage.digest()
        if digest != want:
            raise executor.ExecutionError(
                "predictor stage differs from the receipt on resume"
            )
        holder["stage1"] = stage
        if structural_mode == STRUCTURAL_CLARIFIED and ctx.structural:
            raw = structural_raw_check(ctx, stage)
            holder["raw_population_check"] = raw
            if not raw["ok"]:
                raise executor.ExecutionError(
                    "documented raw population differs from the documentation "
                    "(stop for human review)"
                )
        if not holder.get("predictor_checkpoint"):
            holder["predictor_checkpoint"] = True
            ledger.append(
                "NOTE",
                {
                    "event": CHECKPOINT_EVENT,
                    "checkpoint": PREDICTOR_CHECKPOINT,
                    "invocation_id": lock.invocation_id,
                    "predictor_stage_digest_sha256": digest,
                    "matches_receipt": True,
                },
                kind="resume",
            )
        return stage

    def load_sealed(run_dir: Path) -> Any:
        meta = run_dir / "sealed" / "sealed_meta.json"
        want = ledger_recs()["PREDICTIONS_SEALED"]["payload"]["seal_meta_sha256"]
        if _sha(meta) != want:
            raise executor.ExecutionError(
                "sealed prediction metadata differs from its receipt"
            )
        return orig_load(run_dir)

    def ledger_recs() -> dict[str, Any]:
        return {r["state"]: r for r in ledger.receipts() if r["state"] in spec.STATES}

    def eval_inputs(*a: Any, **k: Any) -> Any:
        inp, info = orig_eval_inputs(*a, **k)
        rec = ledger_recs().get("OUTCOMES_READ")
        if rec is not None:
            for key, value in info.items():
                if key in rec["payload"] and rec["payload"][key] != value:
                    raise executor.ExecutionError(
                        f"outcome-stage {key} differs from the OUTCOMES_READ receipt"
                    )
        return inp, info

    def structural(ctx_: Any, inp: Any, stage1: Any) -> dict[str, Any]:
        if structural_mode == STRUCTURAL_CLARIFIED:
            return structural_clarified(ctx_, inp, stage1)
        return orig_structural(ctx_, inp, stage1)

    def pre_append(state: str, payload: Mapping[str, Any]) -> None:
        if state == "PREDICTIONS_SEALED":
            want = orphans.get("orphan_seal_digest_sha256")
            if want is not None and payload.get("seal_digest_sha256") != want:
                raise executor.ExecutionError(
                    "regenerated predictions differ from the interrupted attempt's "
                    "complete artifacts"
                )
        if state == "EVALUATED":
            want = orphans.get("orphan_result_sha256")
            if want is not None and payload.get("result_sha256") != want:
                raise executor.ExecutionError(
                    "regenerated results differ from the interrupted attempt's "
                    "complete artifacts"
                )

    ledger.pre_append = pre_append
    checker = r1_executor.corrected_checker(supplement, captured)
    with ExitStack() as stack:
        stack.enter_context(mock.patch.object(executor, "_manifest_checks", checker))
        stack.enter_context(mock.patch.object(fit, "build_combined", capture))
        stack.enter_context(
            mock.patch.object(frame, "read_predictor_stage", read_predictor)
        )
        stack.enter_context(mock.patch.object(executor, "_load_sealed", load_sealed))
        stack.enter_context(mock.patch.object(executor, "_eval_inputs", eval_inputs))
        stack.enter_context(mock.patch.object(executor, "_structural", structural))
        out = executor._run(wrapped, ledger, gate, "resume")
    ledger.pre_append = None
    ledger.append(
        "NOTE",
        {
            "event": ENDED_EVENT,
            "invocation_id": lock.invocation_id,
            "outcome": "completed",
            "lifecycle_state": ledger.state(),
            "orphan_artifacts_reproduced": {
                "seal": orphans.get("orphan_seal_digest_sha256") is not None,
                "results": orphans.get("orphan_result_sha256") is not None,
            },
        },
        kind="resume",
    )
    return {**out, "durable_execution_id_sha256": hist["durable_execution_id_sha256"]}


def structural_raw_check(
    ctx: executor.ExecutionContext, stage1: frame.PredictorStage
) -> dict[str, Any]:
    """Raw documented-population check using predictor-stage fields only (clarified mode)."""
    exp = ctx.structural
    flags = stage1.flags
    all5 = flags["all5rds"].to_numpy()
    in5 = all5 == 1
    checks: dict[str, Any] = {}
    for key, observed in (
        ("documented_total_records", int(stage1.n_records)),
        ("documented_all5rds_cases", int(in5.sum())),
        ("documented_all5rds_zero_records", int((all5 == 0).sum())),
    ):
        if key in exp:
            checks[key] = {
                "documented": exp[key],
                "observed": observed,
                "ok": exp[key] == observed,
            }
    if "documented_all5rds_weighted_population" in exp:
        want = float(exp["documented_all5rds_weighted_population"])
        got = float(stage1.weight[in5].sum())
        checks["documented_all5rds_weighted_population"] = {
            "documented": want,
            "observed": round(got, 1),
            "ok": abs(got - want) <= 1.0,
        }
    return {"checks": checks, "ok": all(c["ok"] for c in checks.values())}


def describe(ledger: receipts.Ledger, run_dir: Path) -> dict[str, Any]:
    """Read-only status from the receipts and artifact metadata (no record, no lock)."""
    out: dict[str, Any] = {
        "state": ledger.state(),
        "n_receipts": len(ledger.receipts()),
        "chain_problems": ledger.verify(),
        "r3_consumed": bool(_notes(ledger, CONSUMED_EVENT)),
        "invocations": _invocation_history(ledger),
        "failed_after_consumption": any(
            r["state"] == receipts.FAILURE_STATE
            for r in ledger.receipts()[len(HISTORY_STATES) :]
        ),
    }
    with suppress(Exception):
        out["durable_execution_id_sha256"] = history_identity(ledger)[
            "durable_execution_id_sha256"
        ]
    with suppress(Exception):
        out["checkpoint"] = verify_checkpoint(ledger, run_dir)
    lock_file = run_dir / r3_ownership.LOCK_NAME
    out["lock_file_present"] = lock_file.exists()
    return out

"""Phase 7B-R1: synthetic end-to-end recovery validation.

The manifest is constructed from the synthetic development rows only; the evaluation set
is development rows plus synthetic holdout-like rows whose nominal levels lie outside the
development support (the Phase 7A synthetic holdout had none, which hid the defect).

Shown here, on synthetic data only:

* the original check fails (only on the five preprocessing fingerprints) while the corrected
  check passes, with every other original check unchanged;
* the failure leaves the same FAILED_FOR_REVIEW state as the real run, and the controlled
  continuation (a synthetic replacement authorization) completes without ever resetting
  or starting twice;
* sealed predictions and results equal those of the original machinery with the
  evaluation-dependent comparison bypassed (the correction changes no prediction);
* denial cases of the recovery path.
"""

from __future__ import annotations

import copy
import json
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Final
from unittest import mock

import numpy as np
import pandas as pd

from healthcare_cost.final_holdout import (
    executor,
    fit,
    guard,
    pipeline_fixtures,
    r1_executor,
    r1_manifest,
    r1_synthetic,
    receipts,
    spec,
    synthetic,
)
from healthcare_cost.final_holdout.synthetic_validation import _Report

REPORT_PATH: Final = "reports/phase7b_r1_synthetic_validation.json"
EXEC_ID: Final = "e" * 64


def zero_combined(world: synthetic.SyntheticWorld) -> tuple[Any, int]:
    empty = pd.DataFrame({c: np.zeros(0) for c in world.dev.features.columns})
    emptyc = pd.DataFrame(
        {c: np.zeros(0, dtype=np.int64) for c in world.dev.features.columns}
    )
    return fit.build_combined(
        world.dev,
        empty,
        emptyc,
        household=[],
        psu_cell=[],
        weight=np.zeros(0),
        y_prev=np.zeros(0),
        label=synthetic.SYN_SOURCE,
    )


def synthetic_supplement(fx: pipeline_fixtures.Fixture) -> dict[str, Any]:
    """Supplement-equivalent roles of the synthetic fixture (development rows only)."""
    comb, n = zero_combined(fx.world)
    roles = r1_manifest.build_roles(
        comb,
        n,
        fx.columns_by_policy,
        spec.PROCEDURES,
        fx.zero_preds,
        fx.manifest["fitted_procedures"],
    )
    return {"roles": roles}


def unseen_level_records(
    world: synthetic.SyntheticWorld,
    columns: Sequence[str],
    *,
    n_fields: int = 3,
    stride: int = 97,
    level: int = 9,
) -> list[Any]:
    recs = list(world.hold_records)
    fields_ = r1_synthetic.nominal_source_fields(world, columns)
    for i, (_c, src) in enumerate(fields_[:n_fields]):
        rows = list(range(i, len(recs), stride))
        recs = r1_synthetic.with_nominal_level(recs, world.schema, src, rows, level)
    return recs


def recovery_document(
    expected: Mapping[str, Any],
    target: guard.Target,
    *,
    executor_digest: str = EXEC_ID,
) -> dict[str, Any]:
    """A *synthetic* active replacement authorization (never accepted for HC-257)."""
    doc: dict[str, Any] = {
        "document": "phase7b_r1_authorization",
        "schema_version": 1,
        "active": True,
        "authorized_scope": r1_executor.RECOVERY_SCOPE,
        "opens_holdout": True,
        "is_new_independent_evaluation": False,
        "single_use": True,
        **dict(expected),
        "source_id": target.source_id,
        "archive_size_bytes": target.archive_size_bytes,
        "authorized_member": target.member,
        "authorized_member_crc32": target.member_crc32,
        "authorized_executor": {
            "module": "healthcare_cost.final_holdout.r1_run",
            "command": "execute",
            "executor_modules_digest_sha256": executor_digest,
            "operator_identity": "synthetic test operator",
        },
        "permitted_operations": list(r1_executor.CONTINUATION_OPERATIONS),
        "prohibited_operations": list(r1_executor.RECOVERY_PROHIBITED),
        "required_human_approval": {
            "approved_by": "synthetic",
            "approved_on": "synthetic",
            "statement": "synthetic validation only",
        },
        "structural_expectations": {},
    }
    doc["integrity"] = {
        "authorization_digest_sha256": r1_executor.recovery_authorization_digest(doc)
    }
    return doc


def synthetic_expected(
    ledger: receipts.Ledger, *, executor_digest: str = EXEC_ID
) -> dict[str, Any]:
    ident = r1_executor.require_recoverable(ledger)
    return {
        "original_protocol_digest_sha256": ident["original_protocol_digest_sha256"],
        "recovery_protocol_digest_sha256": "r" * 64,
        "original_authorization_digest_sha256": ident[
            "original_authorization_digest_sha256"
        ],
        "corrected_executor_modules_digest_sha256": executor_digest,
        "original_executor_modules_digest_sha256": ident[
            "original_executor_modules_digest_sha256"
        ],
        "archive_sha256": ledger.receipts()[1]["payload"]["archive_sha256"],
        "extracted_file_sha256": ident["extracted_file_sha256"],
        "failed_execution_digest_sha256": ident["failed_execution_digest_sha256"],
        "receipt_chain_head_sha256": ident["chain_head_sha256"],
        "predictor_stage_digest_sha256": ident["predictor_stage_digest_sha256"],
    }


def _states(ctx: executor.ExecutionContext) -> list[str]:
    return [r["state"] for r in receipts.Ledger(ctx.run_dir).receipts()]


def _bypass_check(
    ctx: executor.ExecutionContext, preds: fit.FinalPredictions
) -> dict[str, Any]:
    return {"fitted_records_digest_sha256": fit.digest_json(fit.fit_records(preds))}


def failed_ledger(base: Path) -> receipts.Ledger:
    """A synthetic ledger in the same FAILED_FOR_REVIEW state as the real failure."""
    led = receipts.Ledger(base)
    led.append(
        "AUTHORIZED",
        {
            "protocol_digest_sha256": "1" * 64,
            "authorization_digest_sha256": "2" * 64,
            "executor_modules_digest_sha256": "3" * 64,
            "artifact_manifest_digest_sha256": "4" * 64,
            "source_id": synthetic.SYN_SOURCE,
            "operator_identity": "synthetic test operator",
        },
    )
    led.append("ARCHIVE_VERIFIED", {"archive_sha256": "5" * 64})
    led.append(
        "EXTRACTED", {"extracted_file_sha256": "6" * 64, "extracted_size_bytes": 10}
    )
    led.append("PREDICTORS_READ", {"predictor_stage_digest_sha256": "7" * 64})
    led.append(
        receipts.FAILURE_STATE, {"exception": "ExecutionError", "message": "synthetic"}
    )
    return led


def run(
    root: Path,
    *,
    n_replicates: int = 100,
    draws: int = 40,
    workdir: Path | None = None,
    n_dev_households: int = 1100,
    n_hold_households: int = 2300,
) -> dict[str, Any]:
    registry = json.loads((root / "configs/variable_registry.json").read_text("utf-8"))
    prices = json.loads((root / "configs/price_index.json").read_text("utf-8"))
    world = synthetic.make_world(
        registry,
        prices,
        n_dev_households=n_dev_households,
        n_hold_households=n_hold_households,
    )
    fx = pipeline_fixtures.make_fixture(world)
    sup = synthetic_supplement(fx)
    rep = _Report()
    tmp = workdir or Path(tempfile.mkdtemp(prefix="r1_synthetic_"))
    out: dict[str, Any] = {}
    try:
        unseen = unseen_level_records(world, fx.columns_by_policy["primary"])
        ctx = pipeline_fixtures.make_context(
            fx,
            tmp / "failing",
            hold_records=unseen,
            n_replicates=n_replicates,
            draws=draws,
        )
        comb, n_dev = r1_synthetic.combined_for(world, unseen)
        preds = fit.fit_and_predict(comb, n_dev, fx.columns_by_policy)
        # ---- the original check fails, the corrected check passes
        msg = ""
        try:
            executor._manifest_checks(ctx, preds)
        except executor.ExecutionError as e:
            msg = str(e)
        parts = [p for p in msg.split(": ", 1)[-1].split("; ") if p]
        rep.add("original_check_fails_with_unseen_levels", bool(msg), msg[:120])
        rep.add(
            "original_failure_is_only_preprocessing_fingerprints",
            bool(parts) and all("preprocessing_digest_sha256" in p for p in parts),
            f"{len(parts)} roles",
        )
        digests = r1_executor.fitted_state_digests(
            comb, n_dev, fx.columns_by_policy, spec.PROCEDURES, preds
        )
        ok = r1_executor.manifest_checks_r1(ctx, preds, sup, digests)
        rep.add("corrected_check_passes_with_unseen_levels", ok["verified"] is True)
        inc = {
            r: v["evaluation_only_increment"]
            for r, v in ok["evaluation_diagnostics_recorded"].items()
        }
        rep.add(
            "diagnostics_recorded_and_attributable_to_evaluation_rows",
            all(v["unseen_level_rows_transformed"] > 0 for v in inc.values()),
            json.dumps(inc, sort_keys=True),
        )
        out["evaluation_only_increment"] = inc
        # ---- clean holdout: both pass (unchanged behavior)
        clean_comb, clean_n = r1_synthetic.combined_for(world, world.hold_records)
        clean = fit.fit_and_predict(clean_comb, clean_n, fx.columns_by_policy)
        try:
            executor._manifest_checks(ctx, clean)
            clean_original = True
        except executor.ExecutionError:
            clean_original = False
        cd = r1_executor.fitted_state_digests(
            clean_comb, clean_n, fx.columns_by_policy, spec.PROCEDURES, clean
        )
        clean_corrected = r1_executor.manifest_checks_r1(ctx, clean, sup, cd)[
            "verified"
        ]
        rep.add(
            "both_checks_pass_on_a_clean_population", clean_original and clean_corrected
        )
        # ---- the corrected check still detects changed fitted state
        bad = copy.deepcopy(sup)
        role = sorted(bad["roles"])[0]
        bad["roles"][role]["fitted_state_digest_sha256"] = "0" * 64
        rep.raises(
            "corrected_check_detects_a_changed_fitted_state",
            executor.ExecutionError,
            lambda: r1_executor.manifest_checks_r1(ctx, preds, bad, digests),
        )
        bad2 = copy.deepcopy(ctx.manifest)
        bad2["fitted_procedures"]["mean"]["primary_ols"]["parameter_digest_sha256"] = (
            "1" * 64
        )
        ctx_bad = replace(ctx, manifest=bad2)
        rep.raises(
            "corrected_check_detects_a_changed_model_parameter",
            executor.ExecutionError,
            lambda: r1_executor.manifest_checks_r1(ctx_bad, preds, sup, digests),
        )
        # ---- original execution fails exactly like the real run
        rep.raises(
            "original_execution_fails_for_review",
            executor.ExecutionError,
            lambda: executor.execute(ctx, kind="start"),
        )
        led = receipts.Ledger(ctx.run_dir)
        rep.add(
            "failed_state_matches_the_real_failure",
            _states(ctx)
            == [
                "AUTHORIZED",
                "ARCHIVE_VERIFIED",
                "EXTRACTED",
                "PREDICTORS_READ",
                "FAILED_FOR_REVIEW",
            ],
            ",".join(_states(ctx)),
        )
        before = {
            p.name: p.read_bytes() for p in sorted(led.dir.glob("receipt_*.json"))
        }
        # ---- denial cases
        expected = synthetic_expected(led)
        target = ctx.auth.target
        good = recovery_document(expected, target)
        r1_executor.validate_recovery_authorization(good, expected, target=target)
        rep.add("complete_synthetic_replacement_authorization_validates", True)

        def refused(doc: dict[str, Any]) -> None:
            doc["integrity"] = {
                "authorization_digest_sha256": r1_executor.recovery_authorization_digest(
                    doc
                )
            }
            r1_executor.validate_recovery_authorization(doc, expected, target=target)

        for key in (
            "original_protocol_digest_sha256",
            "recovery_protocol_digest_sha256",
            "original_authorization_digest_sha256",
            "corrected_executor_modules_digest_sha256",
            "archive_sha256",
            "extracted_file_sha256",
            "failed_execution_digest_sha256",
            "receipt_chain_head_sha256",
            "predictor_stage_digest_sha256",
        ):
            bad_doc = copy.deepcopy(good)
            bad_doc[key] = "f" * 64
            rep.raises(
                f"replacement_authorization_with_wrong_{key}_refused",
                guard.HoldoutDeniedError,
                lambda d=bad_doc: refused(d),
            )
        for name, mut in (
            ("inactive", {"active": False}),
            ("template_document", {"document": "phase7b_r1_authorization_template"}),
            ("not_single_use", {"single_use": False}),
            ("new_independent_evaluation", {"is_new_independent_evaluation": True}),
            ("operations_changed", {"permitted_operations": ["structural_validation"]}),
        ):
            bad_doc = {**copy.deepcopy(good), **mut}
            rep.raises(
                f"replacement_authorization_{name}_refused",
                guard.HoldoutDeniedError,
                lambda d=bad_doc: refused(d),
            )
        bad_doc = copy.deepcopy(good)
        bad_doc["required_human_approval"]["approved_by"] = guard.PLACEHOLDER
        rep.raises(
            "replacement_authorization_placeholder_approval_refused",
            guard.HoldoutDeniedError,
            lambda: refused(bad_doc),
        )
        bad_doc = copy.deepcopy(good)
        bad_doc["integrity"] = {"authorization_digest_sha256": "0" * 64}
        rep.raises(
            "replacement_authorization_digest_must_recompute",
            guard.HoldoutDeniedError,
            lambda: r1_executor.validate_recovery_authorization(
                bad_doc, expected, target=target
            ),
        )
        orig_doc = copy.deepcopy(good)
        orig_doc["integrity"] = {
            "authorization_digest_sha256": expected[
                "original_authorization_digest_sha256"
            ]
        }
        rep.raises(
            "authorization_equal_to_the_original_refused",
            guard.HoldoutDeniedError,
            lambda: r1_executor.validate_recovery_authorization(
                orig_doc, expected, target=target
            ),
        )
        rep.raises(
            "second_start_refused",
            receipts.LifecycleError,
            lambda: led.classify_invocation(
                "start",
                protocol_digest=expected["original_protocol_digest_sha256"],
                authorization_digest=expected["original_authorization_digest_sha256"],
            ),
        )
        rep.raises(
            "reset_to_authorized_refused",
            receipts.LifecycleError,
            lambda: led.append("AUTHORIZED", {}, kind="start"),
        )
        first = sorted(led.dir.glob("receipt_*.json"))[0]
        try:
            first.write_bytes(b"x")
            overwritten = True
        except PermissionError:
            overwritten = False
        rep.add("receipts_are_read_only", not overwritten)
        # ---- controlled continuation
        vauth = guard.VerifiedAuthorization(good, target, guard._TOKEN, False)
        ctx_r = replace(ctx, auth=vauth, executor_digest=EXEC_ID)
        result = r1_executor.execute_r1(ctx_r, supplement=sup)
        led = receipts.Ledger(ctx.run_dir)
        after = {p.name: p.read_bytes() for p in sorted(led.dir.glob("receipt_*.json"))}
        rep.add("continuation_reaches_reported", result["state"] == "REPORTED")
        rep.add("receipt_chain_verifies_after_continuation", led.verify() == [])
        rep.add(
            "original_five_receipts_unchanged",
            all(after[k] == v for k, v in before.items()),
        )
        states = _states(ctx)
        rep.add(
            "note_receipt_follows_the_failure_marker_and_state_never_reset",
            states[:7]
            == [
                "AUTHORIZED",
                "ARCHIVE_VERIFIED",
                "EXTRACTED",
                "PREDICTORS_READ",
                "FAILED_FOR_REVIEW",
                "NOTE",
                "PREDICTIONS_SEALED",
            ]
            and states.count("AUTHORIZED") == 1
            and "SEALED" not in states,
            ",".join(states),
        )
        rep.add("sealed_before_outcomes", led.sealed_before_outcomes())
        rep.raises(
            "second_continuation_with_the_same_authorization_refused",
            r1_executor.RecoveryDeniedError,
            lambda: r1_executor.execute_r1(ctx_r, supplement=sup),
        )
        recs = led.receipts()
        sealed = next(r for r in recs if r["state"] == "PREDICTIONS_SEALED")
        evaluated = next(r for r in recs if r["state"] == "EVALUATED")
        rep.add(
            "diagnostics_recorded_in_the_sealing_receipt",
            "evaluation_diagnostics_recorded" in sealed["payload"],
        )
        # ---- prediction/result invariance against the original machinery
        ref_ctx = pipeline_fixtures.make_context(
            fx,
            tmp / "reference",
            hold_records=unseen,
            n_replicates=n_replicates,
            draws=draws,
        )
        with mock.patch.object(executor, "_manifest_checks", _bypass_check):
            executor.execute(ref_ctx, kind="start")
        ref = receipts.Ledger(ref_ctx.run_dir).receipts()
        ref_seal = next(r for r in ref if r["state"] == "PREDICTIONS_SEALED")
        ref_eval = next(r for r in ref if r["state"] == "EVALUATED")
        rep.add(
            "sealed_predictions_equal_the_original_machinery",
            ref_seal["payload"]["seal_digest_sha256"]
            == sealed["payload"]["seal_digest_sha256"],
        )
        rep.add(
            "results_equal_the_original_machinery",
            ref_eval["payload"]["result_sha256"]
            == evaluated["payload"]["result_sha256"],
        )
        direct = fit.fit_and_predict(comb, n_dev, fx.columns_by_policy)
        rep.add(
            "sealed_predictions_equal_a_direct_original_fit",
            receipts.seal_digest(direct.sealed_arrays())
            == sealed["payload"]["seal_digest_sha256"],
        )
        out["n_hold_records"] = len(unseen)
        out["workdirs"] = [str(tmp)] if workdir is not None else []
    finally:
        if workdir is None:
            shutil.rmtree(tmp, ignore_errors=True)
    return {
        "document": "phase7b_r1_synthetic_validation",
        "schema_version": 1,
        "passed": all(c["passed"] for c in rep.checks),
        "n_failed": sum(1 for c in rep.checks if not c["passed"]),
        "checks": rep.checks,
        "scenario": {
            "manifest_population": "synthetic development rows only",
            "evaluation_population": "synthetic development rows plus holdout-like rows "
            "with nominal levels outside the development support",
            "n_development_persons": world.dev.n,
            "n_holdout_like_records": out.get("n_hold_records"),
            "unseen_level_value": 9,
            "synthetic_source_key": synthetic.SYN_SOURCE,
            "evaluation_only_increment": out.get("evaluation_only_increment"),
        },
        "data_scope": "synthetic records only; no HC-257 record was used",
    }

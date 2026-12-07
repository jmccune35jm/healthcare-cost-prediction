"""Phase 7B-R3: synthetic end-to-end interruption validation (no HC-257 record is used).

A synthetic world reproduces the real failure (the original execution stops at the
development-reproduction check with unseen nominal levels) and the consumed R1 marker, giving
the same six-receipt history as the real execution.  The R3 durable bound resume is then run
in *separate operating-system processes* that are killed (``SIGKILL``) or terminated
(``SIGTERM``) at every supported checkpoint and resumed; every resumed execution must
produce results identical to an uninterrupted one and to the unchanged R1 machinery.

The worker (``python -m healthcare_cost.final_holdout.r3_validation worker ...``) contains
the test-only kill hooks; none of them exists in the executor modules.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Final

import numpy as np

from healthcare_cost.final_holdout import (
    evaluate,
    executor,
    fit,
    frame,
    guard,
    pipeline_fixtures,
    r1_executor,
    r1_validation,
    r3_executor,
    r3_ownership,
    receipts,
    spec,
    synthetic,
)
from healthcare_cost.final_holdout.synthetic_validation import _Report

ROOT: Final = Path(__file__).resolve().parents[3]
EXEC_R3: Final = "d" * 64
WORLD: Final = {"n_dev_households": 600, "n_hold_households": 1500}
RESULTS_NAME: Final = "final_holdout_results.json"
REPORT_PATH: Final = "reports/phase7b_r3_synthetic_validation.json"
EXIT_REFUSED: Final = 3
EXIT_SIGNAL: Final = 143


# ------------------------------------------------------------------ fixtures
def load_world(root: Path = ROOT) -> synthetic.SyntheticWorld:
    reg = json.loads((root / "configs/variable_registry.json").read_text("utf-8"))
    prices = json.loads((root / "configs/price_index.json").read_text("utf-8"))
    return synthetic.make_world(reg, prices, **WORLD)


def build_assets(assets: Path, root: Path = ROOT) -> None:
    """Fit the synthetic development procedures once; cache manifest and supplement."""
    assets.mkdir(parents=True, exist_ok=True)
    fx = pipeline_fixtures.make_fixture(load_world(root))
    sup = r1_validation.synthetic_supplement(fx)
    (assets / "manifest.json").write_text(
        json.dumps(fx.manifest, sort_keys=True, default=float), "utf-8"
    )
    (assets / "supplement.json").write_text(
        json.dumps(sup, sort_keys=True, default=float), "utf-8"
    )


def make_ctx(
    assets: Path,
    workdir: Path,
    *,
    structural: Mapping[str, Any] | None = None,
    records: list[Any] | None = None,
    root: Path = ROOT,
) -> tuple[executor.ExecutionContext, dict[str, Any]]:
    world = load_world(root)
    manifest = json.loads((assets / "manifest.json").read_text("utf-8"))
    sup = json.loads((assets / "supplement.json").read_text("utf-8"))
    fx = pipeline_fixtures.Fixture(
        world,
        pipeline_fixtures.policy_columns(world.registry),
        manifest,
        zero_preds=None,  # type: ignore[arg-type]
    )
    recs = (
        records
        if records is not None
        else r1_validation.unseen_level_records(world, fx.columns_by_policy["primary"])
    )
    ctx = pipeline_fixtures.make_context(
        fx,
        workdir,
        hold_records=recs,
        n_replicates=20,
        draws=10,
        structural=structural,
    )
    return ctx, sup


def r1_marker_payload(ledger: receipts.Ledger) -> dict[str, Any]:
    ident = r1_executor.failed_execution_identity(ledger)
    return {
        "event": r1_executor.RECOVERY_NOTE_EVENT,
        "recovery_authorization_digest_sha256": "a1" * 32,
        "recovery_protocol_digest_sha256": "b2" * 32,
        "corrected_executor_modules_digest_sha256": "c3" * 32,
        "failed_execution_digest_sha256": ident["failed_execution_digest_sha256"],
        "receipt_chain_head_sha256": ident["chain_head_sha256"],
        "never_reset_to_sealed": True,
        "holdout_status": "synthetic: consumed R1 marker",
    }


def build_history(
    assets: Path,
    workdir: Path,
    *,
    structural: Mapping[str, Any] | None = None,
    records: list[Any] | None = None,
    with_r1_marker: bool = True,
) -> executor.ExecutionContext:
    """The original failed execution (five receipts) plus the consumed R1 marker."""
    ctx, _sup = make_ctx(assets, workdir, structural=structural, records=records)
    with contextlib.suppress(executor.ExecutionError):
        executor.execute(ctx, kind="start")
    ledger = receipts.Ledger(ctx.run_dir)
    if with_r1_marker:
        ledger.append("NOTE", r1_marker_payload(ledger), kind="resume")
    return ctx


def synthetic_expected(
    ledger: receipts.Ledger, *, r3_executor_digest: str = EXEC_R3
) -> dict[str, Any]:
    hist = r3_executor.history_identity(ledger)
    out = {k: hist[k] for k in r3_executor.HISTORY_KEYS}
    out.update(
        supplemental_manifest_path="configs/final_model_artifact_manifest_supplement_r1.json",
        supplemental_manifest_digest_sha256="5" * 64,
        supplemental_manifest_file_sha256="6" * 64,
        r3_recovery_protocol_digest_sha256="7" * 64,
        r3_executor_modules_digest_sha256=r3_executor_digest,
    )
    return out


def r3_document(
    expected: Mapping[str, Any],
    target: guard.Target,
    *,
    structural_mode: str = r3_executor.STRUCTURAL_FROZEN,
    operator: str = "synthetic test operator",
) -> dict[str, Any]:
    """A *synthetic* active R3 authorization (never accepted for HC-257)."""
    doc: dict[str, Any] = {
        "document": "phase7b_r3_authorization",
        "schema_version": 1,
        "active": True,
        "authorized_scope": r3_executor.SCOPE,
        "opens_holdout": True,
        "is_new_independent_evaluation": False,
        "is_bound_resume_of_same_evaluation": True,
        "single_use": True,
        **dict(expected),
        "source_id": target.source_id,
        "archive_size_bytes": target.archive_size_bytes,
        "authorized_member": target.member,
        "authorized_member_crc32": target.member_crc32,
        "authorized_executor": {
            "module": "healthcare_cost.final_holdout.r3_run",
            "command": "execute",
            "executor_modules_digest_sha256": expected[
                "r3_executor_modules_digest_sha256"
            ],
            "operator_identity": operator,
        },
        "permitted_operations": list(r3_executor.R3_OPERATIONS),
        "prohibited_operations": list(r3_executor.R3_PROHIBITED),
        "structural_assertion_mode": structural_mode,
        "required_human_approval": {
            "approved_by": "synthetic",
            "approved_on": "synthetic",
            "statement": "synthetic validation only",
        },
        "structural_expectations": {},
    }
    return finalize(doc)


def finalize(doc: dict[str, Any]) -> dict[str, Any]:
    doc["integrity"] = {
        "authorization_digest_sha256": r3_executor.authorization_digest(doc)
    }
    return doc


def r3_context(
    ctx: executor.ExecutionContext,
    expected: Mapping[str, Any],
    *,
    structural_mode: str = r3_executor.STRUCTURAL_FROZEN,
    doc: dict[str, Any] | None = None,
) -> executor.ExecutionContext:
    doc = doc or r3_document(expected, ctx.auth.target, structural_mode=structural_mode)
    vauth = guard.VerifiedAuthorization(doc, ctx.auth.target, guard._TOKEN, False)
    return replace(ctx, auth=vauth, executor_digest=EXEC_R3)


def results_digests(run_dir: Path) -> dict[str, str | None]:
    led = receipts.Ledger(run_dir)
    sealed = next(
        (r for r in led.receipts() if r["state"] == "PREDICTIONS_SEALED"), None
    )
    results = run_dir / spec.OUTPUT_DIR_NAME / RESULTS_NAME
    return {
        "seal_digest_sha256": sealed["payload"]["seal_digest_sha256"]
        if sealed
        else None,
        "result_sha256": receipts.sha256_file(results) if results.is_file() else None,
    }


def states(run_dir: Path) -> list[str]:
    return [r["state"] for r in receipts.Ledger(run_dir).receipts()]


def events(run_dir: Path) -> list[str]:
    return [
        str(r["payload"].get("event", r["state"]))
        for r in receipts.Ledger(run_dir).receipts()
    ]


# --------------------------------------------------------------------- worker
def _hook(spec_text: str, workdir: Path) -> None:
    """Install one test-only interruption hook (kill/terminate/hold at a checkpoint)."""
    mode, _, arg = spec_text.partition(":")

    def die() -> None:
        os.kill(os.getpid(), signal.SIGKILL)

    if mode in {
        "before_append",
        "after_append",
        "sigterm_before_append",
        "hold_after_append",
    }:
        orig = r3_ownership.AtomicLedger.append

        def patched(
            self: r3_ownership.AtomicLedger,
            state: str,
            payload: Mapping[str, Any],
            *,
            kind: str = "start",
        ) -> Path:
            key = payload.get("event") if state == "NOTE" else state
            if mode == "before_append" and key == arg:
                die()
            if mode == "sigterm_before_append" and key == arg:
                os.kill(os.getpid(), signal.SIGTERM)
                time.sleep(5)
            out = orig(self, state, payload, kind=kind)
            if mode == "after_append" and key == arg:
                die()
            if mode == "hold_after_append" and key == arg:
                (workdir / "held.flag").write_text("held", "ascii")
                time.sleep(120)
            return out

        r3_ownership.AtomicLedger.append = patched  # type: ignore[method-assign]
    elif mode == "enter":
        target = {
            "read_predictor_stage": (frame, "read_predictor_stage"),
            "fit_and_predict": (fit, "fit_and_predict"),
            "evaluate_all": (evaluate, "evaluate_all"),
        }[arg]
        orig_fn = getattr(*target)

        def entering(*a: Any, **k: Any) -> Any:
            die()
            return orig_fn(*a, **k)

        setattr(target[0], target[1], entering)
    elif mode == "after_savez":
        orig_savez = np.savez

        def savez(file: Any, *a: Any, **k: Any) -> None:
            orig_savez(file, *a, **k)
            if str(file).endswith("sealed_predictions.npz"):
                die()

        np.savez = savez  # type: ignore[assignment]
    else:  # pragma: no cover
        raise ValueError(f"unknown hook {spec_text!r}")


def worker_main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--workdir", type=Path, required=True)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--hook", default=None)
    p.add_argument("--structural-mode", default=r3_executor.STRUCTURAL_FROZEN)
    p.add_argument("--structural-json", default=None)
    a = p.parse_args(argv)
    structural = json.loads(a.structural_json) if a.structural_json else None
    ctx, sup = make_ctx(a.assets, a.workdir, structural=structural)
    expected = synthetic_expected(receipts.Ledger(ctx.run_dir))
    ctx_r = r3_context(ctx, expected, structural_mode=a.structural_mode)
    if a.hook:
        _hook(a.hook, a.workdir)
    try:
        out = r3_executor.execute_r3(ctx_r, supplement=sup, expected=expected)
    except r3_ownership.ProcessInterrupted:
        return EXIT_SIGNAL
    except (
        r3_ownership.OwnershipError,
        r3_executor.ResumeDeniedError,
        executor.ExecutionError,
        receipts.LifecycleError,
    ) as exc:
        print(json.dumps({"error": type(exc).__name__, "message": str(exc)[:300]}))
        return EXIT_REFUSED
    print(json.dumps({"ok": True, "state": out["state"]}))
    return 0


def run_worker(
    workdir: Path,
    assets: Path,
    *,
    hook: str | None = None,
    structural_mode: str = r3_executor.STRUCTURAL_FROZEN,
    structural: Mapping[str, Any] | None = None,
    timeout: float = 600.0,
    wait: bool = True,
) -> Any:
    cmd = [
        sys.executable,
        "-m",
        "healthcare_cost.final_holdout.r3_validation",
        "worker",
        "--workdir",
        str(workdir),
        "--assets",
        str(assets),
        "--structural-mode",
        structural_mode,
    ]
    if hook:
        cmd += ["--hook", hook]
    if structural is not None:
        cmd += ["--structural-json", json.dumps(structural)]
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT / "src"),
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
    }
    if not wait:
        return subprocess.Popen(
            cmd,
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    return subprocess.run(
        cmd,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


# ------------------------------------------------------------------- scenarios
def _copy(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst, symlinks=True)
    return dst


def _tamper_npz(path: Path) -> None:
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k].copy() for k in z.files}
    key = sorted(arrays)[0]
    arrays[key].flat[0] = arrays[key].flat[0] + 1.0
    os.chmod(path, 0o644)
    np.savez(path, **arrays)


class _LoggedReport(_Report):
    """Report that also prints each check with the elapsed time (progress and audit)."""

    def __init__(self) -> None:
        super().__init__()
        self._t0 = time.time()

    def add(self, name: str, passed: bool, detail: str = "") -> None:
        super().add(name, passed, detail)
        if os.environ.get("R3_VALIDATION_VERBOSE"):
            print(
                f"[{time.time() - self._t0:7.1f}s] {'PASS' if passed else 'FAIL'} "
                f"{name} {detail[:160]}",
                file=sys.stderr,
                flush=True,
            )


def documented_expectations(
    world: synthetic.SyntheticWorld, records: Sequence[Any]
) -> dict[str, Any]:
    """Documented raw-population values of a synthetic file (as AHRQ would document it)."""
    stage = frame.read_predictor_stage(
        records,
        schema=world.schema,
        registry=world.registry,
        source_key=synthetic.SYN_SOURCE,
        panel=synthetic.SYN_PANEL,
        years=synthetic.SYN_YEARS,
        reserved=world.reserved,
        prices=world.prices,
        allowed_source_keys=(synthetic.SYN_SOURCE,),
    )
    in5 = stage.flags["all5rds"].to_numpy() == 1
    return {
        "documented_total_records": int(stage.n_records),
        "documented_all5rds_cases": int(in5.sum()),
        "documented_all5rds_weighted_population": float(round(stage.weight[in5].sum())),
    }


def run_scenarios(base: Path, *, root: Path = ROOT) -> dict[str, Any]:
    """The 14 synthetic interruption scenarios; every one must pass."""
    rep = _LoggedReport()
    assets = base / "assets"
    build_assets(assets, root)
    history = base / "history"
    hist_ctx = build_history(assets, history)
    led0 = receipts.Ledger(hist_ctx.run_dir)
    rep.add(
        "synthetic_history_has_the_six_receipts",
        states(hist_ctx.run_dir)
        == [
            "AUTHORIZED",
            "ARCHIVE_VERIFIED",
            "EXTRACTED",
            "PREDICTORS_READ",
            "FAILED_FOR_REVIEW",
            "NOTE",
        ]
        and led0.verify() == [],
    )
    six = {p.name: p.read_bytes() for p in sorted(led0.dir.glob("receipt_*.json"))}

    # ---- uninterrupted baseline (also the reference for identical results)
    baseline = _copy(history, base / "baseline")
    r = run_worker(baseline, assets)
    base_digests = results_digests(baseline / "run")
    rep.add("uninterrupted_resume_completes", r.returncode == 0, r.stdout[-120:])
    rep.add(
        "consumption_and_invocation_are_separate_records",
        events(baseline / "run").count(r3_executor.CONSUMED_EVENT) == 1
        and events(baseline / "run").count(r3_executor.INVOCATION_EVENT) == 1,
        ",".join(events(baseline / "run")),
    )

    # ---- scenario chain in one durable execution, real process terminations
    chain = _copy(history, base / "chain")
    steps: list[tuple[str, str | None, str]] = [
        (
            "1_interruption_immediately_after_consumption",
            "after_append:" + r3_executor.CONSUMED_EVENT,
            "kill",
        ),
        (
            "2_interruption_during_predictor_processing",
            "enter:read_predictor_stage",
            "kill",
        ),
        (
            "3_interruption_during_prediction_generation",
            "enter:fit_and_predict",
            "kill",
        ),
        (
            "3b_interruption_while_writing_the_seal_orphan_artifacts",
            "after_savez:x",
            "kill",
        ),
        (
            "4_interruption_after_prediction_sealing",
            "after_append:PREDICTIONS_SEALED",
            "kill",
        ),
        (
            "4b_handled_sigterm_before_outcome_access",
            "sigterm_before_append:OUTCOMES_READ",
            "term",
        ),
        ("5_interruption_after_outcome_access", "after_append:OUTCOMES_READ", "kill"),
        (
            "5b_interruption_with_unreceipted_results_artifact",
            "before_append:EVALUATED",
            "kill",
        ),
        ("6_interruption_during_report_generation", "before_append:REPORTED", "kill"),
    ]
    snapshots: dict[str, Path] = {}
    for name, hook, how in steps:
        r = run_worker(chain, assets, hook=hook)
        want = -signal.SIGKILL if how == "kill" else EXIT_SIGNAL
        rep.add(
            f"{name}_process_ended",
            r.returncode == want,
            f"returncode {r.returncode}",
        )
        rep.add(
            f"{name}_chain_verifies_and_no_failure_marker",
            receipts.Ledger(chain / "run").verify() == []
            and receipts.FAILURE_STATE not in states(chain / "run")[6:],
            ",".join(states(chain / "run")[6:]),
        )
        if name.startswith("1_"):
            snapshots["consumed"] = _copy(chain, base / "snap_consumed")
        if name.startswith("4_"):
            snapshots["sealed"] = _copy(chain, base / "snap_sealed")
    r = run_worker(chain, assets)
    final = results_digests(chain / "run")
    ev = events(chain / "run")
    rep.add("chained_resume_completes", r.returncode == 0, r.stdout[-120:])
    rep.add(
        "authorization_consumed_exactly_once_across_all_invocations",
        ev.count(r3_executor.CONSUMED_EVENT) == 1
        and ev.count(r3_executor.INVOCATION_EVENT) == len(steps),
        f"{ev.count(r3_executor.INVOCATION_EVENT)} invocations",
    )
    rep.add(
        "resumed_results_equal_the_uninterrupted_results",
        final == base_digests and final["result_sha256"] is not None,
        json.dumps({k: (v or "")[:12] for k, v in final.items()}),
    )
    chain_after = {
        p.name: p.read_bytes()
        for p in sorted((chain / "run/receipts").glob("receipt_*.json"))
    }
    rep.add(
        "original_six_receipts_preserved_byte_for_byte",
        all(chain_after[k] == v for k, v in six.items()),
    )
    rep.add(
        "state_never_reset_and_single_authorization_receipt",
        states(chain / "run").count("AUTHORIZED") == 1
        and "SEALED" not in states(chain / "run")
        and receipts.Ledger(chain / "run").verify() == []
        and receipts.Ledger(chain / "run").sealed_before_outcomes(),
    )
    expected_stale: list[bool] = []
    seen: list[bool] = []
    after_clean_end = False
    for x in receipts.Ledger(chain / "run").receipts():
        event = x["payload"].get("event")
        if event == r3_executor.INVOCATION_EVENT:
            expected_stale.append(not after_clean_end)
            seen.append(x["payload"]["previous_owner_stale_by_lock"])
            after_clean_end = False
        elif event == r3_executor.ENDED_EVENT:
            after_clean_end = True
    rep.add(
        "stale_owners_and_interruptions_are_recorded",
        len(seen) == len(steps) and seen == expected_stale and not all(seen),
        f"stale={seen}",
    )
    quarantined = sorted(p.name for p in (chain / "run/r3_quarantine").glob("*"))
    rep.add(
        "unreceipted_artifacts_were_quarantined_not_deleted",
        any(q.startswith("sealed.") for q in quarantined)
        and any(q.startswith("results.") for q in quarantined),
        ",".join(quarantined),
    )

    # ---- 7 concurrent execution attempt (real processes)
    conc = _copy(snapshots["sealed"], base / "concurrent")
    holder = run_worker(
        conc,
        assets,
        hook="hold_after_append:" + r3_executor.INVOCATION_EVENT,
        wait=False,
    )
    deadline = time.time() + 120
    while time.time() < deadline and not (conc / "held.flag").exists():
        time.sleep(0.5)
    n_inv = events(conc / "run").count(r3_executor.INVOCATION_EVENT)
    second = run_worker(conc, assets)
    rep.add(
        "7_concurrent_invocation_refused",
        second.returncode == EXIT_REFUSED and "OwnershipError" in second.stdout,
        second.stdout[-140:],
    )
    rep.add(
        "7_refused_invocation_wrote_no_receipt",
        events(conc / "run").count(r3_executor.INVOCATION_EVENT) == n_inv,
    )
    holder.kill()
    holder.communicate()  # reaps the process and closes both pipes
    third = run_worker(conc, assets)
    cev = events(conc / "run")
    rep.add(
        "7_stale_owner_detected_and_execution_resumed",
        third.returncode == 0
        and results_digests(conc / "run") == base_digests
        and cev.count(r3_executor.CONSUMED_EVENT) == 1,
        third.stdout[-100:],
    )

    # ---- denial cases from preserved snapshots (in-process)

    def fresh(
        src: Path, name: str
    ) -> tuple[executor.ExecutionContext, dict[str, Any], dict[str, Any]]:
        d = _copy(src, base / name)
        c, sup = make_ctx(assets, d)
        exp = synthetic_expected(receipts.Ledger(c.run_dir))
        return c, exp, sup

    c8, e8, s8 = fresh(snapshots["consumed"], "deny_auth")
    other = r3_document(e8, c8.auth.target, operator="a different operator")
    rep.raises(
        "8_incorrect_authorization_digest_refused",
        r3_executor.ResumeDeniedError,
        lambda: r3_executor.execute_r3(
            r3_context(c8, e8, doc=other), supplement=s8, expected=e8
        ),
    )
    forged = r3_document(e8, c8.auth.target)
    forged["integrity"] = {"authorization_digest_sha256": "0" * 64}
    rep.raises(
        "8_authorization_digest_that_does_not_recompute_refused",
        r3_executor.ResumeDeniedError,
        lambda: r3_executor.execute_r3(
            r3_context(c8, e8, doc=forged), supplement=s8, expected=e8
        ),
    )
    rep.add(
        "8_refusals_changed_no_receipt",
        states(c8.run_dir) == states(snapshots["consumed"] / "run"),
    )
    c9, e9, s9 = fresh(snapshots["consumed"], "deny_identity")
    wrong = copy.deepcopy(e9)
    wrong["durable_execution_id_sha256"] = "f" * 64
    rep.raises(
        "9_incorrect_durable_execution_identity_refused",
        r3_executor.ResumeDeniedError,
        lambda: r3_executor.execute_r3(
            r3_context(c9, wrong), supplement=s9, expected=wrong
        ),
    )
    rep.raises(
        "9_document_naming_another_durable_identity_refused",
        r3_executor.ResumeDeniedError,
        lambda: r3_executor.execute_r3(
            r3_context(c9, e9, doc=r3_document(wrong, c9.auth.target)),
            supplement=s9,
            expected=e9,
        ),
    )
    rep.raises(
        "9_executor_identity_that_differs_refused",
        r3_executor.ResumeDeniedError,
        lambda: r3_executor.execute_r3(
            replace(r3_context(c9, e9), executor_digest="9" * 64),
            supplement=s9,
            expected=e9,
        ),
    )
    c10, e10, s10 = fresh(snapshots["sealed"], "tamper_meta")
    meta = c10.run_dir / "sealed" / "sealed_meta.json"
    os.chmod(meta, 0o644)
    meta.write_text(meta.read_text("ascii") + " ", "ascii")
    rep.raises(
        "10_modified_checkpoint_artifact_refused",
        executor.ExecutionError,
        lambda: r3_executor.execute_r3(
            r3_context(c10, e10), supplement=s10, expected=e10
        ),
    )
    rep.add(
        "10_material_integrity_failure_recorded_for_human_review",
        states(c10.run_dir)[-1] == receipts.FAILURE_STATE,
    )
    rep.raises(
        "10_no_resume_after_the_failure_marker",
        r3_executor.ResumeDeniedError,
        lambda: r3_executor.execute_r3(
            r3_context(c10, e10), supplement=s10, expected=e10
        ),
    )
    c11, e11, s11 = fresh(snapshots["sealed"], "tamper_seal")
    _tamper_npz(c11.run_dir / "sealed" / "sealed_predictions.npz")
    rep.raises(
        "11_modified_sealed_predictions_refused",
        executor.ExecutionError,
        lambda: r3_executor.execute_r3(
            r3_context(c11, e11), supplement=s11, expected=e11
        ),
    )
    rep.add(
        "11_no_outcome_was_read_after_the_modified_seal",
        "OUTCOMES_READ" not in states(c11.run_dir),
    )
    c12, _e12, _s12 = fresh(snapshots["consumed"], "second_start")
    rep.raises(
        "12_second_independent_start_refused",
        receipts.LifecycleError,
        lambda: executor.execute(c12, kind="start"),
    )
    rep.raises(
        "12_reset_to_authorized_refused",
        receipts.LifecycleError,
        lambda: receipts.Ledger(c12.run_dir).append("AUTHORIZED", {}, kind="start"),
    )
    rep.raises(
        "12_r1_consumed_marker_cannot_be_reused",
        r1_executor.RecoveryDeniedError,
        lambda: r1_executor.require_recoverable(receipts.Ledger(c12.run_dir)),
    )
    rep.raises(
        "13_execution_after_completion_refused",
        r3_executor.ResumeDeniedError,
        lambda: _after_completion(base, assets, chain),
    )
    rep.add(
        "13_completed_state_is_unchanged",
        states(chain / "run")[-2:] == ["REPORTED", "NOTE"],
        ",".join(states(chain / "run")[-3:]),
    )
    c14, e14, s14 = fresh(snapshots["sealed"], "material_failure")

    def boom(*a: Any, **k: Any) -> Any:
        raise RuntimeError("synthetic material failure during evaluation")

    saved = evaluate.evaluate_all
    evaluate.evaluate_all = boom  # type: ignore[assignment]
    try:
        rep.raises(
            "14_material_failure_raises",
            RuntimeError,
            lambda: r3_executor.execute_r3(
                r3_context(c14, e14), supplement=s14, expected=e14
            ),
        )
    finally:
        evaluate.evaluate_all = saved  # type: ignore[assignment]
    rep.add(
        "14_material_failure_marks_the_execution_for_human_review",
        states(c14.run_dir)[-1] == receipts.FAILURE_STATE
        and states(c14.run_dir).count("PREDICTIONS_SEALED") == 1,
        ",".join(states(c14.run_dir)[-3:]),
    )
    rep.raises(
        "14_no_automatic_resume_after_a_material_failure",
        r3_executor.ResumeDeniedError,
        lambda: r3_executor.execute_r3(
            r3_context(c14, e14), supplement=s14, expected=e14
        ),
    )
    rep.add(
        "14_sealed_predictions_were_not_replaced_after_failure",
        results_digests(c14.run_dir)["seal_digest_sha256"]
        == base_digests["seal_digest_sha256"],
    )
    # ---- structural assertion: an ALL5RDS = 1 record that is analytically ineligible
    world = load_world(root)
    doc_exp = documented_expectations(
        world,
        r1_validation.unseen_level_records(
            world, pipeline_fixtures.policy_columns(world.registry)["primary"]
        ),
    )
    frozen_dir = _copy(snapshots["sealed"], base / "structural_frozen")
    r = run_worker(frozen_dir, assets, structural=doc_exp)
    rep.add(
        "S1_frozen_assertion_stops_when_an_all5rds_record_is_ineligible",
        r.returncode == EXIT_REFUSED
        and "structural acceptance failed" in r.stdout
        and states(frozen_dir / "run")[-1] == receipts.FAILURE_STATE
        and "OUTCOMES_READ" in states(frozen_dir / "run"),
        r.stdout[-160:],
    )
    c_s, e_s, s_s = fresh(snapshots["sealed"], "structural_mode_mismatch")
    rep.raises(
        "S2_changing_the_structural_mode_after_consumption_is_refused",
        r3_executor.ResumeDeniedError,
        lambda: r3_executor.execute_r3(
            r3_context(c_s, e_s, structural_mode=r3_executor.STRUCTURAL_CLARIFIED),
            supplement=s_s,
            expected=e_s,
        ),
    )
    clar = _copy(history, base / "structural_clarified")
    r = run_worker(
        clar,
        assets,
        structural_mode=r3_executor.STRUCTURAL_CLARIFIED,
        structural=doc_exp,
    )
    cres = (
        json.loads(
            (clar / "run" / spec.OUTPUT_DIR_NAME / RESULTS_NAME).read_text("ascii")
        )
        if r.returncode == 0
        else {}
    )
    sa = cres.get("structural_acceptance", {})
    ac = sa.get("analytic_cohort", {})
    rep.add(
        "S3_clarified_assertion_verifies_the_raw_population_and_reports_the_cohort",
        r.returncode == 0
        and sa.get("ok") is True
        and sa.get("assertion") == r3_executor.STRUCTURAL_CLARIFIED
        and all(c["ok"] for c in sa.get("checks", {}).values())
        and ac.get("equals_documented_all5rds_population") is False,
        json.dumps(
            {
                "cohort": ac.get("primary_bc_cases"),
                "shortfall": ac.get("shortfall_from_documented_all5rds_cases"),
                "raw": sa.get("raw_population_observed"),
            }
        ),
    )
    base_res = json.loads(
        (baseline / "run" / spec.OUTPUT_DIR_NAME / RESULTS_NAME).read_text("ascii")
    )
    rep.add(
        "S4_scientific_results_identical_under_either_assertion",
        {k: v for k, v in cres.items() if k != "structural_acceptance"}
        == {k: v for k, v in base_res.items() if k != "structural_acceptance"}
        and bool(cres),
    )
    r1_path = invariance_against_r1_path(base, assets)
    rep.add(
        "I1_r3_path_seals_identical_predictions_and_results_to_the_r1_path",
        r1_path == base_digests and r1_path["result_sha256"] is not None,
        json.dumps({k: (v or "")[:12] for k, v in r1_path.items()}),
    )
    return {
        "document": "phase7b_r3_synthetic_validation",
        "schema_version": 1,
        "passed": all(c["passed"] for c in rep.checks),
        "n_checks": len(rep.checks),
        "n_failed": sum(1 for c in rep.checks if not c["passed"]),
        "checks": rep.checks,
        "scenario": {
            "world": WORLD,
            "process_termination": "real subprocesses ended by SIGKILL (and one handled "
            "SIGTERM) at each checkpoint, then resumed in new processes",
            "synthetic_source_key": synthetic.SYN_SOURCE,
            "structural_demo": {
                "documented_raw_expectations": doc_exp,
                "analytic_cohort_reported": ac,
            },
            "uninterrupted_digests_prefix": {
                k: (v or "")[:12] for k, v in base_digests.items()
            },
        },
        "data_scope": "synthetic records only; no HC-257 record was used",
    }


def _after_completion(base: Path, assets: Path, chain: Path) -> None:
    c, sup = make_ctx(assets, chain)
    exp = synthetic_expected(receipts.Ledger(c.run_dir))
    r3_executor.execute_r3(r3_context(c, exp), supplement=sup, expected=exp)


def invariance_against_r1_path(base: Path, assets: Path) -> dict[str, Any]:
    """The R3 resume and the unchanged R1 machinery seal identical predictions/results."""
    ref_ctx, sup = make_ctx(assets, base / "r1_reference")
    with contextlib.suppress(executor.ExecutionError):
        executor.execute(ref_ctx, kind="start")
    led = receipts.Ledger(ref_ctx.run_dir)
    expected = r1_validation.synthetic_expected(led)
    good = r1_validation.recovery_document(expected, ref_ctx.auth.target)
    vauth = guard.VerifiedAuthorization(good, ref_ctx.auth.target, guard._TOKEN, False)
    r1_executor.execute_r1(
        replace(ref_ctx, auth=vauth, executor_digest=r1_validation.EXEC_ID),
        supplement=sup,
    )
    return results_digests(ref_ctx.run_dir)


def main(argv: Sequence[str] | None = None) -> int:
    args_in = list(sys.argv[1:] if argv is None else argv)
    if args_in and args_in[0] == "worker":
        return worker_main(args_in[1:])
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("worker")
    sc = sub.add_parser("scenarios")
    sc.add_argument("--write", action="store_true")
    args = parser.parse_args(args_in)
    tmp = Path(tempfile.mkdtemp(prefix="r3_synthetic_"))
    try:
        rep = run_scenarios(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    text = json.dumps(rep, indent=1, sort_keys=True) + "\n"
    if args.write:
        (ROOT / REPORT_PATH).write_text(text, "utf-8")
    print(json.dumps({"passed": rep["passed"], "n_checks": rep["n_checks"]}))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

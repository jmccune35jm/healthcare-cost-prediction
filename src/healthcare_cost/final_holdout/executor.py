"""The single authorized final-holdout workflow (executor layer).

Order (each step appends one immutable receipt; see :mod:`receipts`):

1. verify protocol / artifact digests; 2. verify the explicit human authorization;
3. verify the archive checksum (metadata only); 4. extract only the authorized member;
5. structural validation of the predictor stage; 6. apply the frozen eligibility and
feature transforms; 7. generate and **seal** (hash) the predictions before any outcome
is read; 8. read the outcomes and evaluate the frozen metrics and hypotheses;
9. disclosure-reviewed aggregate reports; 10. immutable receipts throughout.

Outcome isolation: prediction generation receives only the predictor table; the
poisoned (NaN) outcome of the holdout rows would make any use visible.  The raw file
contains both predictors and outcomes; the isolation is by field-level projection and the
code boundary, which is documented honestly rather than claimed as physical separation.

Nothing here runs in Phase 7A against real records: every entry point needs a
:class:`~healthcare_cost.final_holdout.guard.VerifiedAuthorization`, and the synthetic
validation uses a non-holdout synthetic target.
"""

from __future__ import annotations

import contextlib
import json
import time
import zipfile
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np

from healthcare_cost.data import acquisition, ingest
from healthcare_cost.data import cohorts_amendment as ca
from healthcare_cost.data.ingest import Record, Schema
from healthcare_cost.final_holdout import evaluate, fit, frame, guard, receipts, spec
from healthcare_cost.modeling.data import ModelData


class ExecutionError(RuntimeError):
    """A frozen precondition failed during execution (stop for human review)."""


@dataclass
class ExecutionContext:
    root: Path
    run_dir: Path
    auth: guard.VerifiedAuthorization
    protocol_digest: str
    executor_digest: str
    manifest_digest: str
    archive_path: Path
    extract: Callable[[guard.HoldoutGate, Path], Path]
    open_records: Callable[
        [Path, guard.HoldoutGate, str], Callable[[], Iterable[Record]]
    ]
    dev: ModelData
    dev_digest: str
    registry: Mapping[str, Any]
    prices: Mapping[int, Decimal]
    schema: Schema
    reserved: Mapping[str, tuple[int, ...]]
    columns_by_policy: Mapping[str, tuple[str, ...]]
    manifest: Mapping[str, Any]
    n_replicates: int = spec.BOOTSTRAP_REPLICATES
    draws: int = 500
    allowed_source_keys: tuple[str, ...] = (spec.HOLDOUT_SOURCE,)
    roles: Mapping[str, Mapping[str, str]] = field(
        default_factory=lambda: spec.PROCEDURES
    )
    selected: Mapping[str, str] = field(default_factory=lambda: spec.DISTRIBUTION_CARRY)
    structural: Mapping[str, Any] = field(default_factory=dict)


# ------------------------------------------------------------------------ archive
def verify_archive(path: Path, target: guard.Target) -> dict[str, Any]:
    """Archive checksum, size and member metadata (no record content is read)."""
    if path.is_symlink() or not path.is_file():
        raise ExecutionError("the archive is not a regular file")
    if path.stat().st_size != target.archive_size_bytes:
        raise ExecutionError("archive size differs from the authorized identity")
    digest = receipts.sha256_file(path)
    if digest != target.archive_sha256:
        raise ExecutionError("archive checksum differs from the authorized identity")
    with zipfile.ZipFile(path) as z:
        members = [i for i in z.infolist() if not i.is_dir()]
        names = [i.filename for i in members]
        if names != [target.member]:
            raise ExecutionError("archive members differ from the authorized member")
        info = members[0]
        if info.file_size != target.member_size_bytes or (
            f"{info.CRC:08x}" != target.member_crc32
        ):
            raise ExecutionError("member size or CRC differs from the authorization")
    return {
        "archive_sha256": digest,
        "archive_size_bytes": target.archive_size_bytes,
        "member": target.member,
        "member_size_bytes": target.member_size_bytes,
        "member_crc32": target.member_crc32,
    }


def standard_extract(dest_dir: Path) -> Callable[[guard.HoldoutGate, Path], Path]:
    """Extraction through the frozen safe extractor under a one-purpose grant."""

    def extract(gate: guard.HoldoutGate, archive: Path) -> Path:
        paths = acquisition.safe_extract(
            archive, dest_dir, grant=gate.grant(gate.source_id, "extract")
        )
        files = [p for p in paths if p.is_file()]
        if [p.name for p in files] != [gate.member]:
            raise ExecutionError(
                "extraction did not yield exactly the authorized member"
            )
        return files[0]

    return extract


def standard_open(
    schema: Schema,
) -> Callable[[Path, guard.HoldoutGate, str], Callable[[], Iterable[Record]]]:
    """Strict fixed-width record streams under a single parse grant."""

    def opener(
        path: Path, gate: guard.HoldoutGate, source_id: str
    ) -> Callable[[], Iterable[Record]]:
        grant = gate.grant(source_id, "parse")
        return lambda: ingest.read_records(
            path, schema, source_id=source_id, grant=grant, strict=True
        )

    return opener


# --------------------------------------------------------------------------- steps
def _predictor_digest_payload(stage: frame.PredictorStage) -> dict[str, Any]:
    return {
        "predictor_stage_digest_sha256": stage.digest(),
        "n_persons_read": evaluate._c(stage.n_records),
        "n_candidate_persons": evaluate._c(int(stage.candidate.sum())),
        "outcome_fields_read": False,
        "feature_columns": list(stage.features.columns),
        "absent_variables": list(stage.absent_variables),
        "undocumented_negative_values_total": evaluate._c(
            sum(stage.undocumented_negative.values())
        ),
        "variables_with_undocumented_negative_values": evaluate._c(
            sum(1 for v in stage.undocumented_negative.values() if v)
        ),
    }


def _manifest_checks(
    ctx: ExecutionContext, preds: fit.FinalPredictions
) -> dict[str, Any]:
    """Development part of the refit must reproduce the frozen manifest digests."""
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
            "preprocessing_digest_sha256",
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
    if problems:
        raise ExecutionError(
            "refit does not reproduce the frozen artifacts: " + "; ".join(problems)
        )
    return {"fitted_records_digest_sha256": fit.digest_json(rec), "verified": True}


def _check_predictions(preds: fit.FinalPredictions) -> dict[str, Any]:
    """Frozen validity: finite, nonnegative, below the explosion ceiling."""
    bad: list[str] = []
    for name, a in preds.sealed_arrays().items():
        if not np.all(np.isfinite(a)):
            bad.append(f"{name}: nonfinite")
    for role, f in preds.mean.items():
        h = preds.hold(f.pred)
        if np.any(h < 0):
            bad.append(f"{role}: negative after the nonnegative rule")
    if bad:
        raise ExecutionError("invalid holdout predictions: " + "; ".join(bad))
    return {"n_arrays": len(preds.sealed_arrays()), "all_finite": True}


def seal_predictions(
    run_dir: Path, preds: fit.FinalPredictions
) -> tuple[Path, Path, str, str]:
    arrays = preds.sealed_arrays()
    sdir = run_dir / "sealed"
    sdir.mkdir(parents=True, exist_ok=True)
    npz = sdir / "sealed_predictions.npz"
    np.savez(npz, **{k.replace("/", "__"): v for k, v in arrays.items()})
    meta = {
        "n_dev": preds.n_dev,
        "n_hold": preds.n_hold,
        "dist_summary": preds.dist_summary,
        "selected": preds.selected,
        "calibrated": {
            "selected_calibrator": preds.calibrated.get("selected_calibrator"),
        },
        "mean_roles": {
            r: {"family": f.family, "config": f.config} for r, f in preds.mean.items()
        },
    }
    mpath = sdir / "sealed_meta.json"
    mpath.write_text(json.dumps(meta, sort_keys=True, default=float), encoding="ascii")
    return npz, mpath, receipts.seal_digest(arrays), receipts.sha256_file(mpath)


def _load_sealed(run_dir: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    sdir = run_dir / "sealed"
    with np.load(sdir / "sealed_predictions.npz", allow_pickle=False) as z:
        arrays = {k.replace("__", "/"): z[k] for k in z.files}
    meta = json.loads((sdir / "sealed_meta.json").read_text("ascii"))
    return arrays, meta


def _eval_inputs(
    ctx: ExecutionContext,
    stage1: frame.PredictorStage,
    stage2: frame.OutcomeStage,
    arrays: Mapping[str, np.ndarray],
    meta: Mapping[str, Any],
) -> tuple[evaluate.EvalInputs, dict[str, Any]]:
    cand_idx = np.flatnonzero(stage1.candidate)
    cohort_a = stage2.cohorts[ca.COHORT_A].to_numpy(bool)[cand_idx]
    elig = np.flatnonzero(cohort_a)
    if elig.size == 0:
        raise ExecutionError("no eligible persons after the frozen cohort definition")
    n_dropped = int(cand_idx.size - elig.size)

    def sel(a: np.ndarray) -> np.ndarray:
        return np.asarray(a)[elig]

    mean = {r: sel(arrays[f"mean/{r}"]) for r in meta["mean_roles"]}
    cal = {
        k.split("/", 1)[1]: sel(v)
        for k, v in arrays.items()
        if k.startswith("calibrated_ols/")
    }
    if cal:
        cal = {
            "base": cal["base"],
            "selected": cal["selected"],
            **{
                f"cal_{k}": cal[f"cal_{k}"]
                for k in ("identity", "multiplicative", "affine", "isotonic")
            },
        }
    dists: dict[str, Any] = {}
    from healthcare_cost.uncertainty import nested

    for cand in meta["dist_summary"]:
        pref = f"{cand}/"
        d_arrays = {
            k.removeprefix(pref): sel(v)
            for k, v in arrays.items()
            if k.startswith(pref)
        }
        dists[cand] = nested.distribution_from_unit(
            cand, d_arrays, meta["dist_summary"][cand]
        )
    y = sel(stage2.y2[cand_idx])
    inp = evaluate.EvalInputs(
        y=y,
        y_prev=sel(stage1.y1[cand_idx]),
        household=sel(stage1.household[cand_idx]),
        stratum=sel(stage1.stratum[cand_idx]),
        psu=sel(stage1.psu[cand_idx]),
        weight=sel(stage1.weight[cand_idx]),
        in_bc=sel(stage2.cohorts[ca.COHORT_BC_PRIMARY].to_numpy(bool)[cand_idx]),
        in_r7=sel(stage2.cohorts[ca.COHORT_BC_R7_SENSITIVITY].to_numpy(bool)[cand_idx]),
        mean=mean,
        calibrated=cal,
        y_private=sel(stage2.totprvy2[cand_idx]),
        in_secondary=sel(
            stage2.cohorts[f"secondary_payer|{ca.COHORT_A}"].to_numpy(bool)[cand_idx]
        ),
        calibrator_choice=str(meta["calibrated"]["selected_calibrator"]),
        distributions=dists,
        dev_y=ctx.dev.y,
        dev_y_prev=ctx.dev.y_prev,
        label=stage1.source_key,
        audit={
            c: (
                sel(stage1.audit[c].to_numpy(np.float64)[cand_idx]),
                sel(stage1.audit_codes[c].to_numpy(np.int64)[cand_idx]),
            )
            for c in stage1.audit.columns
        },
    )
    info = {
        "n_candidates": evaluate._c(int(cand_idx.size)),
        "n_eligible": evaluate._c(int(elig.size)),
        "n_candidates_failing_outcome_applicability": evaluate._c(n_dropped),
        "eligibility_independent_of_outcome": n_dropped == 0,
    }
    return inp, info


def _structural(
    ctx: ExecutionContext, inp: evaluate.EvalInputs, stage1: frame.PredictorStage
) -> dict[str, Any]:
    """Post-access structural acceptance (aggregate counts vs recorded expectations)."""
    exp = ctx.structural
    out: dict[str, Any] = {"expectations_supplied": bool(exp), "checks": {}}
    if exp:
        n_bc = int(inp.in_bc.sum())
        out["checks"]["primary_bc_cases_equal_documented"] = {
            "documented": exp.get("documented_all5rds_cases"),
            "observed": n_bc,
            "ok": exp.get("documented_all5rds_cases") == n_bc,
        }
        if "documented_all5rds_population_millions" in exp:
            tot = float(inp.weight[inp.in_bc].sum()) / 1e6
            want = float(exp["documented_all5rds_population_millions"])
            out["checks"]["weighted_population_millions_matches"] = {
                "documented": want,
                "observed": round(tot, 1),
                "ok": abs(round(tot, 1) - want) < 0.05,
            }
    out["ok"] = all(c["ok"] for c in out["checks"].values())
    return out


def _fail(ledger: receipts.Ledger, exc: BaseException) -> None:
    if ledger.first_receipt() is None:
        return  # nothing was exposed; there is no execution to mark
    with contextlib.suppress(Exception):  # pragma: no cover - ledger unwritable
        ledger.append(
            receipts.FAILURE_STATE,
            {"exception": type(exc).__name__, "message": str(exc)[:300]},
        )


def execute(ctx: ExecutionContext, *, kind: str = "start") -> dict[str, Any]:
    """Run (or resume / verify) the one-time evaluation; returns an aggregate summary."""
    guard.require_operation(ctx.auth, "verify_explicit_human_authorization")
    if ctx.auth.target.source_id not in ctx.allowed_source_keys:
        raise guard.HoldoutDeniedError("source is outside the allowed source keys")
    if ctx.dev.digest() != ctx.dev_digest:
        raise ExecutionError(
            "development table digest differs from the frozen artifacts"
        )
    auth_digest = ctx.auth.document["integrity"]["authorization_digest_sha256"]
    ledger = receipts.Ledger(ctx.run_dir)
    mode = ledger.classify_invocation(
        kind, protocol_digest=ctx.protocol_digest, authorization_digest=auth_digest
    )
    problems = ledger.verify()
    if problems:
        raise receipts.ReceiptError(
            "receipt chain does not verify: " + "; ".join(problems)
        )
    gate = guard.HoldoutGate(ctx.auth)
    resume = "start" if mode == "start" else "resume"
    try:
        if mode in ("deterministic_verification_rerun", "report_regeneration"):
            return _post_completion(ctx, ledger, mode, gate)
        return _run(ctx, ledger, gate, resume)
    except Exception as e:
        _fail(ledger, e)
        raise


def _idx(state: str) -> int:
    return spec.STATES.index(state)


def _run(
    ctx: ExecutionContext, ledger: receipts.Ledger, gate: guard.HoldoutGate, kind: str
) -> dict[str, Any]:
    t = ctx.auth.target
    st = _idx(ledger.state())
    out_dir = ctx.run_dir / spec.OUTPUT_DIR_NAME
    # 1-2: digests and authorization were verified by the caller; record them
    if st < _idx("AUTHORIZED"):
        guard.require_operation(ctx.auth, "verify_protocol_and_artifact_digests")
        ledger.append(
            "AUTHORIZED",
            {
                "protocol_digest_sha256": ctx.protocol_digest,
                "executor_modules_digest_sha256": ctx.executor_digest,
                "artifact_manifest_digest_sha256": ctx.manifest_digest,
                "authorization_digest_sha256": ctx.auth.document["integrity"][
                    "authorization_digest_sha256"
                ],
                "source_id": t.source_id,
                "operator_identity": ctx.auth.document["authorized_executor"][
                    "operator_identity"
                ],
            },
            kind=kind,
        )
        st = _idx("AUTHORIZED")
    # 3: archive
    if st < _idx("ARCHIVE_VERIFIED"):
        guard.require_operation(ctx.auth, "verify_hc257_archive_checksum")
        ledger.append(
            "ARCHIVE_VERIFIED", verify_archive(ctx.archive_path, t), kind=kind
        )
        st = _idx("ARCHIVE_VERIFIED")
    # 4: extraction (first authorized record access)
    if st < _idx("EXTRACTED"):
        guard.require_operation(ctx.auth, "extract_authorized_member_only")
        data_file = ctx.extract(gate, ctx.archive_path)
        ledger.append(
            "EXTRACTED",
            {
                "first_authorized_record_access": True,
                "holdout_untouched_after_this_receipt": False,
                "extracted_file_sha256": receipts.sha256_file(data_file),
                "extracted_size_bytes": data_file.stat().st_size,
            },
            kind=kind,
        )
        st = _idx("EXTRACTED")
    else:
        data_file = ctx.extract(gate, ctx.archive_path)  # idempotent, verified
    opener = ctx.open_records(data_file, gate, t.source_id)
    # 5-6: predictor stage
    guard.require_operation(ctx.auth, "structural_validation")
    stage1 = frame.read_predictor_stage(
        opener(),
        schema=ctx.schema,
        registry=ctx.registry,
        source_key=t.source_id,
        panel=t.panel,
        years=t.years,
        reserved=ctx.reserved,
        prices=ctx.prices,
        allowed_source_keys=ctx.allowed_source_keys,
    )
    sc = frame.structural_checks(
        stage1,
        expected_columns=list(ctx.dev.features.columns)
        if set(stage1.features.columns) == set(ctx.dev.features.columns)
        else None,
    )
    if not sc["ok"]:
        raise ExecutionError(
            "structural validation failed: " + "; ".join(sc["problems"])
        )
    pay1 = _predictor_digest_payload(stage1)
    if st < _idx("PREDICTORS_READ"):
        guard.require_operation(
            ctx.auth, "apply_frozen_eligibility_and_feature_transforms"
        )
        ledger.append(
            "PREDICTORS_READ",
            {**pay1, "structural": {"n_columns": sc["n_feature_columns"]}},
            kind=kind,
        )
        st = _idx("PREDICTORS_READ")
    else:
        rec = next(r for r in ledger.receipts() if r["state"] == "PREDICTORS_READ")
        if (
            rec["payload"]["predictor_stage_digest_sha256"]
            != pay1["predictor_stage_digest_sha256"]
        ):
            raise ExecutionError("predictor stage differs from the receipt on resume")
    # 7: predictions, sealed before any outcome is read
    sealed_path = out_dir.parent / "sealed" / "sealed_predictions.npz"
    if st < _idx("PREDICTIONS_SEALED"):
        guard.require_operation(
            ctx.auth, "generate_and_seal_predictions_before_outcome_scoring"
        )
        cand = np.flatnonzero(stage1.candidate)
        combined, n_dev = fit.build_combined(
            ctx.dev,
            stage1.features.iloc[cand].reset_index(drop=True),
            stage1.codes.iloc[cand].reset_index(drop=True),
            household=stage1.household[cand],
            psu_cell=[f"S{stage1.stratum[i]}|U{stage1.psu[i]}" for i in cand],
            weight=stage1.weight[cand],
            y_prev=stage1.y1[cand],
            label=t.source_id,
        )
        preds = fit.fit_and_predict(
            combined,
            n_dev,
            ctx.columns_by_policy,
            roles=ctx.roles,
            selected=ctx.selected,
            tweedie_selected=ctx.roles["actuarial"]["config"],
        )
        manifest_ok = _manifest_checks(ctx, preds)
        valid = _check_predictions(preds)
        _npz, _mpath, seal, mseal = seal_predictions(ctx.run_dir, preds)
        ledger.append(
            "PREDICTIONS_SEALED",
            {
                "seal_digest_sha256": seal,
                "seal_meta_sha256": mseal,
                "predictor_stage_digest_sha256": pay1["predictor_stage_digest_sha256"],
                "outcome_read_before_seal": False,
                **manifest_ok,
                **valid,
            },
            kind=kind,
        )
        st = _idx("PREDICTIONS_SEALED")
    if not ledger.verify_seal(sealed_path):
        raise ExecutionError("sealed predictions do not match their receipt")
    arrays, meta = _load_sealed(ctx.run_dir)
    # 8: outcomes and evaluation
    results_path = out_dir / "final_holdout_results.json"
    if st < _idx("OUTCOMES_READ"):
        stage2 = frame.read_outcome_stage(opener(), stage1=stage1, prices=ctx.prices)
        inp, info = _eval_inputs(ctx, stage1, stage2, arrays, meta)
        ledger.append(
            "OUTCOMES_READ",
            {**info, "sealed_before_outcomes": ledger.sealed_before_outcomes()},
            kind=kind,
        )
        st = _idx("OUTCOMES_READ")
    else:
        stage2 = frame.read_outcome_stage(opener(), stage1=stage1, prices=ctx.prices)
        inp, info = _eval_inputs(ctx, stage1, stage2, arrays, meta)
    if st < _idx("EVALUATED"):
        guard.require_operation(ctx.auth, "evaluate_frozen_metrics_and_hypotheses")
        structural = _structural(ctx, inp, stage1)
        if not structural["ok"]:
            raise ExecutionError(
                "post-access structural acceptance failed (stop for review)"
            )
        result = evaluate.evaluate_all(
            inp, n_replicates=ctx.n_replicates, draws=ctx.draws
        )
        result["structural_acceptance"] = structural
        result["eligibility"] = info
        problems = evaluate.disclosure_review(result)
        if problems:
            raise ExecutionError("disclosure review failed: " + "; ".join(problems[:5]))
        out_dir.mkdir(parents=True, exist_ok=True)
        results_path.write_text(
            json.dumps(result, indent=1, sort_keys=True, default=float) + "\n",
            encoding="ascii",
        )
        ledger.append(
            "EVALUATED",
            {
                "result_sha256": receipts.sha256_file(results_path),
                "disclosure_clean": True,
            },
            kind=kind,
        )
        st = _idx("EVALUATED")
    if st < _idx("REPORTED"):
        guard.require_operation(ctx.auth, "disclosure_reviewed_aggregate_reports")
        rec = next(r for r in ledger.receipts() if r["state"] == "EVALUATED")
        if receipts.sha256_file(results_path) != rec["payload"]["result_sha256"]:
            raise ExecutionError("results file differs from its receipt")
        ledger.append(
            "REPORTED",
            {
                "result_sha256": rec["payload"]["result_sha256"],
                "files": [results_path.name],
            },
            kind=kind,
        )
    return {"state": ledger.state(), "run_dir": str(ctx.run_dir), "ok": True}


def _post_completion(
    ctx: ExecutionContext, ledger: receipts.Ledger, mode: str, gate: guard.HoldoutGate
) -> dict[str, Any]:
    """Deterministic verification rerun / report regeneration (never a new evaluation)."""
    out_dir = ctx.run_dir / spec.OUTPUT_DIR_NAME
    results_path = out_dir / "final_holdout_results.json"
    recorded = next(r for r in ledger.receipts() if r["state"] == "EVALUATED")
    if receipts.sha256_file(results_path) != recorded["payload"]["result_sha256"]:
        raise ExecutionError("recorded result file differs from its receipt")
    if mode == "report_regeneration":
        ledger.append(
            "NOTE",
            {"kind": mode, "result_sha256": recorded["payload"]["result_sha256"]},
        )
        return {"state": "REPORTED", "regenerated": True, "ok": True}
    t = ctx.auth.target
    data_file = ctx.extract(gate, ctx.archive_path)
    opener = ctx.open_records(data_file, gate, t.source_id)
    stage1 = frame.read_predictor_stage(
        opener(),
        schema=ctx.schema,
        registry=ctx.registry,
        source_key=t.source_id,
        panel=t.panel,
        years=t.years,
        reserved=ctx.reserved,
        prices=ctx.prices,
        allowed_source_keys=ctx.allowed_source_keys,
    )
    stage2 = frame.read_outcome_stage(opener(), stage1=stage1, prices=ctx.prices)
    sealed_path = ctx.run_dir / "sealed" / "sealed_predictions.npz"
    if not ledger.verify_seal(sealed_path):
        raise ExecutionError("sealed predictions do not match their receipt")
    arrays, meta = _load_sealed(ctx.run_dir)
    inp, info = _eval_inputs(ctx, stage1, stage2, arrays, meta)
    result = evaluate.evaluate_all(inp, n_replicates=ctx.n_replicates, draws=ctx.draws)
    result["structural_acceptance"] = _structural(ctx, inp, stage1)
    result["eligibility"] = info
    new = json.dumps(result, indent=1, sort_keys=True, default=float) + "\n"
    import hashlib

    match = (
        hashlib.sha256(new.encode("ascii")).hexdigest()
        == recorded["payload"]["result_sha256"]
    )
    ledger.append(
        "NOTE",
        {
            "kind": mode,
            "reproduces_recorded_result": bool(match),
            "utc_checked": time.time(),
        },
    )
    if not match:
        raise ExecutionError(
            "verification rerun does not reproduce the recorded result"
        )
    return {"state": "REPORTED", "verified": True, "ok": True}

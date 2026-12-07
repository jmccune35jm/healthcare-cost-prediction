"""Synthetic end-to-end and adversarial validation of the final-holdout machinery.

Synthetic data only: the synthetic target is the development source key HC-244 with seeded
synthetic fixed-width records.  No HC-257 record exists in this process; the denial checks
call the frozen access policy only to prove it refuses.  Every check records a name, a
boolean and an aggregate detail.  The report is deterministic.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import stat
import tempfile
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from healthcare_cost.data import cohorts_amendment as ca
from healthcare_cost.data.access import (
    ROLE_DEVELOPMENT,
    ROLE_HOLDOUT,
    AccessPolicy,
    SealedHoldoutError,
)
from healthcare_cost.data.dev_frame import build_panel_frame
from healthcare_cost.final_holdout import (
    evaluate,
    executor,
    fit,
    frame,
    guard,
    pipeline_fixtures,
    receipts,
    spec,
    synthetic,
)
from healthcare_cost.inference import conditions


class _Report:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []

    def add(self, name: str, passed: bool, detail: str = "") -> None:
        self.checks.append({"name": name, "passed": bool(passed), "detail": detail})

    def raises(
        self, name: str, exc: type[BaseException], fn: Callable[[], Any]
    ) -> None:
        try:
            fn()
        except exc as e:
            self.add(name, True, f"refused: {type(e).__name__}")
        except Exception as e:  # wrong exception type is a failure
            self.add(name, False, f"unexpected {type(e).__name__}")
        else:
            self.add(name, False, "no exception was raised")


# ------------------------------------------------------------------------- small cases
def _small_inputs(
    n: int = 400, seed: int = 3, n_strata: int = 4
) -> evaluate.EvalInputs:
    rng = np.random.default_rng(seed)
    y = np.round(np.exp(rng.normal(6, 1.5, n)))
    prev = np.round(np.exp(rng.normal(6, 1.5, n)))
    base = y * 0 + y.mean()
    mean = {
        "primary_ols": np.clip(y * 0.5 + rng.normal(0, 200, n) + 100, 0, None),
        "traditional_reduced": base,
        "actuarial": np.clip(y * 0.4 + 150 + rng.normal(0, 200, n), 0, None),
        "nonlinear": np.clip(y * 0.45 + 120 + rng.normal(0, 200, n), 0, None),
        "ridge": np.clip(y * 0.3 + 200, 0, None),
    }
    strata = np.repeat(np.arange(n_strata), n // n_strata + 1)[:n].astype(object)
    psu = (np.arange(n) % 2 + 1).astype(object)
    return evaluate.EvalInputs(
        y=y,
        y_prev=prev,
        household=np.arange(n).astype(object).astype(str),
        stratum=strata,
        psu=psu,
        weight=np.ones(n),
        in_bc=np.ones(n, dtype=bool),
        in_r7=np.ones(n, dtype=bool),
        mean=mean,
        calibrated={},
        distributions={},
        dev_y=y.copy(),
        dev_y_prev=prev.copy(),
    )


def _authorization_checks(rep: _Report, root: Path) -> None:
    try:
        guard.deny_without_authorization(root)
        rep.add("default_deny_without_authorization_file", True, "refused")
    except Exception as e:  # pragma: no cover - reported
        rep.add("default_deny_without_authorization_file", False, type(e).__name__)
    tmpl = guard.build_template(protocol_digest="a" * 64, executor_digest="b" * 64)
    rep.add(
        "template_is_inactive",
        tmpl["active"] is False and tmpl["opens_holdout"] is False,
    )
    target = guard.REAL_TARGET
    kw: dict[str, Any] = {"target": target, "protocol_digest": "a" * 64}
    rep.raises(
        "template_cannot_authorize",
        guard.HoldoutDeniedError,
        lambda: guard.validate_authorization_document(tmpl, **kw),
    )
    good = pipeline_fixtures.synthetic_authorization(
        target, protocol_digest="a" * 64
    ).document
    good["source_id"] = target.source_id
    good["archive_sha256"] = target.archive_sha256
    good["archive_size_bytes"] = target.archive_size_bytes
    good["authorized_member"] = target.member
    good["authorized_member_crc32"] = target.member_crc32
    good["integrity"] = {
        "authorization_digest_sha256": guard.authorization_digest(good)
    }
    try:
        guard.validate_authorization_document(good, **kw)
        rep.add("a_complete_authorization_document_validates_structurally", True)
    except Exception as e:
        rep.add(
            "a_complete_authorization_document_validates_structurally", False, str(e)
        )

    def mutated(fn: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
        doc = copy.deepcopy(good)
        fn(doc)
        doc["integrity"] = {
            "authorization_digest_sha256": guard.authorization_digest(doc)
        }
        return doc

    cases: dict[str, Callable[[dict[str, Any]], None]] = {
        "inactive": lambda d: d.update(active=False),
        "wrong_protocol_digest": lambda d: d.update(protocol_digest_sha256="c" * 64),
        "wrong_archive_digest": lambda d: d.update(archive_sha256="d" * 64),
        "wrong_member": lambda d: d.update(authorized_member="other.dat"),
        "wrong_source": lambda d: d.update(source_id="HC-244"),
        "placeholder_approver": lambda d: d["required_human_approval"].update(
            approved_by=guard.PLACEHOLDER
        ),
        "missing_statement": lambda d: d["required_human_approval"].update(
            statement=""
        ),
        "placeholder_operator": lambda d: d["authorized_executor"].update(
            operator_identity=guard.PLACEHOLDER
        ),
        "not_single_use": lambda d: d.update(single_use=False),
        "extra_permitted_operation": lambda d: d.update(
            permitted_operations=[*spec.OPERATIONS, "refit_on_holdout"]
        ),
        "dropped_prohibition": lambda d: d.update(
            prohibited_operations=list(spec.PROHIBITED_OPERATIONS)[:-1]
        ),
        "no_recovery_restrictions": lambda d: d.update(recovery_restrictions=[]),
    }
    for name, fn in cases.items():
        doc = mutated(fn)
        rep.raises(
            f"authorization_refused_{name}",
            guard.HoldoutDeniedError,
            lambda doc=doc: guard.validate_authorization_document(doc, **kw),
        )
    tampered = copy.deepcopy(good)
    tampered["notes"] = "edited after digest"
    rep.raises(
        "authorization_refused_digest_mismatch",
        guard.HoldoutDeniedError,
        lambda: guard.validate_authorization_document(tampered, **kw),
    )
    rep.raises(
        "authorization_refused_wrong_executor_identity",
        guard.HoldoutDeniedError,
        lambda: guard.validate_authorization_document(
            good, **kw, executor_digest="f" * 64
        ),
    )
    forged = guard.VerifiedAuthorization(good, target, object(), True)
    rep.raises(
        "forged_authorization_token_refused",
        guard.HoldoutDeniedError,
        lambda: guard.require_operation(forged, "verify_explicit_human_authorization"),
    )
    synth = guard.VerifiedAuthorization(good, target, guard._TOKEN, False)
    rep.raises(
        "synthetic_authorization_cannot_open_hc257",
        guard.HoldoutDeniedError,
        lambda: guard.HoldoutGate(synth),
    )
    rep.raises(
        "gate_refuses_non_authorization",
        guard.HoldoutDeniedError,
        lambda: guard.HoldoutGate("yes"),  # type: ignore[arg-type]
    )
    rep.raises(
        "frozen_access_policy_never_grants_the_holdout",
        SealedHoldoutError,
        lambda: AccessPolicy(
            {"HC-257": ROLE_HOLDOUT, "HC-244": ROLE_DEVELOPMENT},
            authorized=["HC-257"],
        ),
    )
    rep.raises(
        "frozen_access_policy_denies_holdout_parse",
        SealedHoldoutError,
        lambda: AccessPolicy(
            {"HC-257": ROLE_HOLDOUT, "HC-244": ROLE_DEVELOPMENT},
            authorized=["HC-244"],
        ).grant("HC-257", "parse"),
    )


def _evaluation_checks(rep: _Report) -> None:
    inp = _small_inputs()
    # known-answer capture: perfect model captures hindsight, ties ascending index
    y = np.array([10.0, 0.0, 0.0, 30.0, 0.0, 0.0, 0.0, 0.0, 0.0, 60.0] * 40)
    n = y.size
    small = _small_inputs(n)
    small.y = y
    small.y_prev = y.copy()
    small.mean["primary_ols"] = y.copy()
    cap = evaluate.capture_block(small)["capacities"]["top_5pct"]
    k = int(np.ceil(0.05 * n))
    rep.add("capture_capacity_is_ceil", cap["capacity_k"] == k, f"k={k}")
    rep.add(
        "capture_perfect_model_equals_hindsight",
        abs(cap["fraction_of_hindsight_model"] - 1.0) < 1e-12,
    )
    rep.add(
        "capture_random_expectation_uses_actual_k_over_n",
        abs(cap["random_expectation_share"] - k / n) < 1e-12,
    )
    rep.add(
        "capture_improvement_zero_when_equal_rankings",
        abs(cap["absolute_improvement_percentage_points"]) < 1e-9,
    )
    # inclusive high-cost event at the threshold
    inclusive = _small_inputs(200)
    inclusive.y = np.full(200, 25_000.0)
    inclusive.y[:20] = 100.0
    hc = evaluate.high_cost_discrimination(inclusive, {"fixed_25000": 25_000.0})
    rep.add(
        "high_cost_event_is_inclusive",
        hc["thresholds"]["fixed_25000"]["n_events"] == 180,
    )
    # sparse events are suppressed
    sparse = _small_inputs(200)
    sparse.y = np.zeros(200)
    sparse.y[:3] = 50_000.0
    hc2 = evaluate.high_cost_discrimination(sparse, {"fixed_25000": 25_000.0})
    rep.add(
        "sparse_high_cost_events_suppressed",
        hc2["thresholds"]["fixed_25000"]["n_events"] is None
        and all(
            "suppressed" in m.get("status", "")
            for m in hc2["thresholds"]["fixed_25000"]["models"].values()
        ),
    )
    # financial risk identities need distributions; known-answer for threshold convention
    dev_y = np.arange(1, 101, dtype=float)
    thr = evaluate.thresholds(dev_y)
    rep.add(
        "development_percentile_is_lower_empirical_order_statistic",
        thr["development_p95"] == 95.0,
        f"value={thr['development_p95']}",
    )
    # inference: too few design df -> descriptive, placeholder p = 1, four slots
    res = evaluate.hypothesis_inference(inp, n_replicates=0)
    fam = res["holm_family"]
    rep.add("holm_family_has_four_slots", sorted(fam) == ["H1", "H2", "H3", "H4"])
    rep.add(
        "low_design_df_downgrades_to_descriptive",
        all(fam[h]["mode"] != "formal" for h in ("H1", "H2", "H3")),
    )
    rep.add(
        "h4_slot_is_inactive_placeholder_never_tested",
        fam["H4"]["placeholder"] is True
        and fam["H4"]["slot_status"] != "tested"
        and fam["H4"]["multiplicity_input"] == 1.0,
    )
    # identical predictions: zero variance, descriptive
    same = _small_inputs(4000, n_strata=200)
    same.mean["actuarial"] = same.mean["primary_ols"].copy()
    r2 = evaluate.hypothesis_inference(same, n_replicates=0)
    h2 = r2["hypotheses"]["H2"]
    rep.add(
        "identical_predictions_are_descriptive_not_rejected",
        h2["mode"] == "descriptive_only" and r2["holm_family"]["H2"]["reject"] is False,
        ",".join(h2["failed_conditions"]),
    )
    # direction: a clearly better candidate has positive effect and positive statistic
    better = _small_inputs(4000, n_strata=200)
    better.mean["primary_ols"] = better.y.copy()
    r3 = evaluate.hypothesis_inference(better, n_replicates=0)
    h1 = r3["hypotheses"]["H1"]
    rep.add(
        "better_candidate_has_positive_effect_and_statistic",
        h1["effect_rmse_baseline_minus_candidate"] > 0
        and h1["mse_difference_theta"] > 0,
    )
    rep.add(
        "squared_loss_interval_is_labeled_not_dollar_rmse",
        h1["squared_loss_interval"] is None
        or "NOT a dollar-RMSE interval" in h1["squared_loss_interval"]["scale"],
    )
    rep.add(
        "condition_policy_matches_amendment_001",
        conditions.MIN_DESIGN_DF == 100 and conditions.PLACEHOLDER_P_VALUE == 1.0,
    )
    # disclosure
    rep.add(
        "disclosure_audit_rejects_identifier_like_digits",
        bool(evaluate.disclosure_review({"id": "123456789012345"})),
    )
    rep.add(
        "disclosure_audit_accepts_aggregate_report",
        not evaluate.disclosure_review({"rmse": 1.5, "n_groups": 3}),
    )
    # subgroup suppression
    masks = {
        "a": np.arange(300) < 250,
        "b": (np.arange(300) >= 250) & (np.arange(300) < 330),
        "c": np.arange(300) >= 330,
    }
    hidden = evaluate._suppress_complementary({k: v[:300] for k, v in masks.items()})
    rep.add(
        "small_group_suppressed_with_complement",
        len(hidden) >= 1,
        f"hidden={sorted(hidden)}",
    )


def _frame_checks(rep: _Report, world: synthetic.SyntheticWorld) -> None:
    recs = world.hold_records
    s1 = frame.read_predictor_stage(
        recs,
        schema=world.schema,
        registry=world.registry,
        source_key=synthetic.SYN_SOURCE,
        panel=synthetic.SYN_PANEL,
        years=synthetic.SYN_YEARS,
        reserved=world.reserved,
        prices=world.prices,
        allowed_source_keys=(synthetic.SYN_SOURCE,),
    )
    rep.raises(
        "predictor_allowlist_refuses_an_outcome_field",
        frame.OutcomeAccessError,
        lambda: frame._stage1_allowed([SimpleNamespace(source="TOTEXPY2")], []),
    )
    rep.add(
        "predictor_allowlist_contains_no_outcome_field",
        not (set(spec.OUTCOME_FIELDS) & set(frame._stage1_allowed([], []))),
    )
    mod = synthetic.modify_outcomes(recs, world.schema, 3)
    s1b = frame.read_predictor_stage(
        mod,
        schema=world.schema,
        registry=world.registry,
        source_key=synthetic.SYN_SOURCE,
        panel=synthetic.SYN_PANEL,
        years=synthetic.SYN_YEARS,
        reserved=world.reserved,
        prices=world.prices,
        allowed_source_keys=(synthetic.SYN_SOURCE,),
    )
    rep.add(
        "predictor_stage_is_independent_of_outcomes",
        s1.digest() == s1b.digest(),
    )
    pr = frame.ProjectedRecord(recs[0], frozenset({"DUID"}))
    rep.raises(
        "projected_record_refuses_outcome_field",
        frame.OutcomeAccessError,
        lambda: pr.raw("TOTEXPY2"),
    )
    rep.raises(
        "frame_refuses_holdout_source_outside_allowlist",
        Exception,
        lambda: frame.read_predictor_stage(
            recs,
            schema=world.schema,
            registry=world.registry,
            source_key="HC-257",
            panel=28,
            years=(2023, 2024),
            reserved=world.reserved,
            prices=world.prices,
            allowed_source_keys=(synthetic.SYN_SOURCE,),
        ),
    )
    rep.raises(
        "outcome_stage_refuses_record_count_mismatch",
        frame.FrameError,
        lambda: frame.read_outcome_stage(recs[:-1], stage1=s1, prices=world.prices),
    )
    s2 = frame.read_outcome_stage(recs, stage1=s1, prices=world.prices)
    pf = build_panel_frame(
        recs,
        schema=world.schema,
        registry=world.registry,
        source_id=synthetic.SYN_SOURCE,
        panel=synthetic.SYN_PANEL,
        years=synthetic.SYN_YEARS,
        reserved=world.reserved,
        prices=world.prices,
    )
    same_x = np.allclose(
        pf.features.to_numpy(np.float64),
        s1.features.to_numpy(np.float64),
        equal_nan=True,
    ) and list(pf.features.columns) == list(s1.features.columns)
    rep.add("frame_features_equal_development_pipeline", bool(same_x))
    rep.add(
        "frame_reserved_codes_equal_development_pipeline",
        bool((pf.codes.to_numpy(np.int64) == s1.codes.to_numpy(np.int64)).all()),
    )
    rep.add(
        "frame_outcomes_equal_development_pipeline",
        bool(
            np.allclose(pf.outcomes["y1"].to_numpy(), s1.y1, equal_nan=True)
            and np.allclose(pf.outcomes["y2"].to_numpy(), s2.y2, equal_nan=True)
        ),
    )
    cohort_a = s2.cohorts[ca.COHORT_A].to_numpy(bool)
    cohort_bc = s2.cohorts[ca.COHORT_BC_PRIMARY].to_numpy(bool)
    rep.add(
        "frame_cohorts_equal_development_pipeline",
        bool(
            (pf.mask(ca.COHORT_A) == cohort_a).all()
            and (pf.mask(ca.COHORT_BC_PRIMARY) == cohort_bc).all()
        ),
    )
    rep.add(
        "frame_candidates_are_an_outcome_independent_superset_of_cohort_a",
        bool((~cohort_a | s1.candidate).all()),
    )


def _state_names(ctx: executor.ExecutionContext) -> list[str]:
    return [r["state"] for r in receipts.Ledger(ctx.run_dir).receipts()]


def _flaky(
    inner: Callable[..., Callable[[], Any]], fail_from_call: int
) -> Callable[..., Callable[[], Any]]:
    calls = {"n": 0}

    def opener(path: Path, gate: guard.HoldoutGate, sid: str) -> Callable[[], Any]:
        stream = inner(path, gate, sid)

        def make() -> Any:
            calls["n"] += 1
            if calls["n"] >= fail_from_call:
                raise OSError("simulated interruption")
            return stream()

        return make

    return opener


def _execution_checks(
    rep: _Report, fx: pipeline_fixtures.Fixture, tmp: Path
) -> dict[str, Any]:
    world = fx.world
    out: dict[str, Any] = {}
    # ---- early failures (no fit needed)
    ctx = pipeline_fixtures.make_context(fx, tmp / "bad_dev", dev_digest="0" * 64)
    rep.raises(
        "dev_digest_mismatch_refused_before_any_receipt",
        executor.ExecutionError,
        lambda: executor.execute(ctx),
    )
    rep.add("no_receipt_after_pre_access_refusal", _state_names(ctx) == [])
    ctx = pipeline_fixtures.make_context(fx, tmp / "bad_archive")
    bad_t = guard.Target(**{**ctx.auth.target.__dict__, "archive_sha256": "9" * 64})
    ctx.auth = pipeline_fixtures.synthetic_authorization(bad_t)
    rep.raises(
        "archive_checksum_mismatch_stops_before_extraction",
        executor.ExecutionError,
        lambda: executor.execute(ctx),
    )
    st = _state_names(ctx)
    rep.add(
        "archive_failure_recorded_and_no_extraction",
        st == ["AUTHORIZED", "FAILED_FOR_REVIEW"],
        ",".join(st),
    )
    ctx_b = pipeline_fixtures.make_context(fx, tmp / "bad_member")
    bad_m = guard.Target(**{**ctx_b.auth.target.__dict__, "member_crc32": "00000000"})
    ctx_b.auth = pipeline_fixtures.synthetic_authorization(bad_m)
    rep.raises(
        "member_crc_mismatch_refused",
        executor.ExecutionError,
        lambda: executor.execute(ctx_b),
    )
    rep.raises(
        "second_start_after_failure_refused",
        receipts.LifecycleError,
        lambda: executor.execute(ctx_b),
    )
    short = list(world.hold_records)
    short[5] = type(short[5])(short[5]._text[:-3], world.schema)
    ctx_s = pipeline_fixtures.make_context(fx, tmp / "short_record", hold_records=short)
    rep.raises(
        "malformed_record_stops_the_run",
        Exception,
        lambda: executor.execute(ctx_s),
    )
    rep.add(
        "malformed_record_run_never_reaches_predictions",
        "PREDICTIONS_SEALED" not in _state_names(ctx_s),
        ",".join(_state_names(ctx_s)),
    )
    # ---- nonfinite / negative prediction detection
    zero = fx.zero_preds
    probe = fit.FinalPredictions(n_dev=0, n_hold=3)
    for role, f in zero.mean.items():
        probe.mean[role] = fit.FamilyFit(
            role,
            f.family,
            f.config,
            np.array([1.0, np.nan, 3.0]),
            np.array([1.0, np.nan, 3.0]),
            0,
            {},
            {},
        )
    rep.raises(
        "nonfinite_prediction_stops_execution",
        executor.ExecutionError,
        lambda: executor._check_predictions(probe),
    )
    for role in probe.mean:
        probe.mean[role].pred = np.array([1.0, -2.0, 3.0])
    rep.raises(
        "negative_prediction_after_floor_stops_execution",
        executor.ExecutionError,
        lambda: executor._check_predictions(probe),
    )
    bad_manifest = copy.deepcopy(fx.manifest)
    role0 = sorted(bad_manifest["fitted_procedures"]["mean"])[0]
    bad_manifest["fitted_procedures"]["mean"][role0]["parameter_digest_sha256"] = (
        "0" * 64
    )
    ctx_m = pipeline_fixtures.make_context(
        fx, tmp / "bad_manifest", manifest=bad_manifest
    )
    rep.raises(
        "manifest_parameter_digest_mismatch_blocks_release",
        executor.ExecutionError,
        lambda: executor._manifest_checks(ctx_m, zero),
    )
    # ---- full interrupted run and resume
    base = pipeline_fixtures.make_context(fx, tmp / "run_a")
    base.open_records = _flaky(base.open_records, fail_from_call=2)
    rep.raises(
        "interrupted_run_marks_failure_for_review",
        OSError,
        lambda: executor.execute(base),
    )
    states = _state_names(base)
    rep.add(
        "interruption_after_sealing_keeps_the_seal",
        "PREDICTIONS_SEALED" in states and states[-1] == receipts.FAILURE_STATE,
        ",".join(states),
    )
    sealed_file = base.run_dir / "sealed" / "sealed_predictions.npz"
    before = receipts.sha256_file(sealed_file)
    rep.raises(
        "start_after_interruption_refused",
        receipts.LifecycleError,
        lambda: executor.execute(base, kind="start"),
    )
    fits = {"n": 0}
    original = fit.fit_and_predict

    def counting(*a: Any, **k: Any) -> Any:
        fits["n"] += 1
        return original(*a, **k)

    fit.fit_and_predict = counting  # type: ignore[assignment]
    try:
        good = replace(base, open_records=executor.standard_open(world.schema))
        res = executor.execute(good, kind="resume")
    finally:
        fit.fit_and_predict = original  # type: ignore[assignment]
    rep.add("resume_completes", res["state"] == "REPORTED", res["state"])
    rep.add("resume_does_not_refit", fits["n"] == 0, f"refits={fits['n']}")
    rep.add(
        "resume_preserves_sealed_predictions",
        receipts.sha256_file(sealed_file) == before,
    )
    led = receipts.Ledger(good.run_dir)
    rep.add(
        "receipt_chain_verifies_after_resume",
        led.verify() == [],
        ";".join(led.verify()),
    )
    rep.add(
        "sealed_before_outcomes_in_receipts",
        led.sealed_before_outcomes(),
    )
    rep.raises(
        "second_start_after_completion_refused",
        receipts.LifecycleError,
        lambda: executor.execute(good, kind="start"),
    )
    rep.raises(
        "resume_after_completion_refused",
        receipts.LifecycleError,
        lambda: executor.execute(good, kind="resume"),
    )
    rerun = executor.execute(good, kind="deterministic_verification_rerun")
    rep.add(
        "deterministic_verification_rerun_reproduces_result",
        rerun.get("verified") is True,
    )
    regen = executor.execute(good, kind="report_regeneration")
    rep.add(
        "report_regeneration_allowed_after_completion", regen.get("regenerated") is True
    )
    wrong_digest = replace(good, protocol_digest="1" * 64)
    rep.raises(
        "protocol_digest_change_on_resume_refused",
        receipts.LifecycleError,
        lambda: executor.execute(wrong_digest, kind="deterministic_verification_rerun"),
    )
    results_path = good.run_dir / spec.OUTPUT_DIR_NAME / "final_holdout_results.json"
    result = json.loads(results_path.read_text("utf-8"))
    out["result_a"] = result
    out["seal_a"] = led.receipts()[
        [r["state"] for r in led.receipts()].index("PREDICTIONS_SEALED")
    ]["payload"]["seal_digest_sha256"]
    rep.add(
        "results_are_aggregate_and_disclosure_clean",
        not evaluate.disclosure_review(result),
    )
    fam = result["inference"]["holm_family"]
    rep.add("end_to_end_four_slot_holm", sorted(fam) == ["H1", "H2", "H3", "H4"])
    rep.add(
        "end_to_end_h4_placeholder_not_tested",
        fam["H4"]["placeholder"] and fam["H4"]["slot_status"] != "tested",
    )
    rep.add(
        "end_to_end_distribution_roles_recorded",
        "D3_tweedie_cpg" in result["distributions"]["roles"]["diagnostic_only"]
        and "excluded" in result["distributions"]["anchoring"]["status"],
    )
    sec = result["secondary_private_payment"]
    rep.add(
        "end_to_end_secondary_private_payment_is_descriptive_only",
        sec.get("status") in ("reported", "suppressed_small_cell")
        and "no model" in sec["role"],
        str(sec.get("status")),
    )
    rep.add(
        "end_to_end_holdout_threshold_not_estimated_on_holdout",
        result["thresholds"]["development_p95"]
        == evaluate.thresholds(world.dev.y)["development_p95"],
    )
    # ---- tamper tests on the finished run
    rcpt_dir = good.run_dir / "receipts"
    victim = sorted(rcpt_dir.glob("receipt_0003_*.json"))[0]
    rep.add("receipts_are_read_only", not (victim.stat().st_mode & stat.S_IWUSR))
    os.chmod(victim, 0o644)
    original_text = victim.read_text("ascii")
    victim.write_text(
        original_text.replace(
            '"first_authorized_record_access":true',
            '"first_authorized_record_access":false',
        ),
        "ascii",
    )
    problems = receipts.Ledger(good.run_dir).verify()
    rep.add("tampered_receipt_detected", bool(problems), f"{len(problems)} problem(s)")
    rep.raises(
        "execution_refused_on_tampered_receipts",
        receipts.ReceiptError,
        lambda: executor.execute(good, kind="deterministic_verification_rerun"),
    )
    victim.write_text(original_text, "ascii")
    os.chmod(victim, 0o444)
    rep.add(
        "restored_receipt_verifies_again", receipts.Ledger(good.run_dir).verify() == []
    )
    rres = good.run_dir / spec.OUTPUT_DIR_NAME / "final_holdout_results.json"
    keep = rres.read_text("ascii")
    rres.write_text(keep.replace("0.", "9.", 1), "ascii")
    rep.raises(
        "tampered_result_file_refused_on_rerun",
        executor.ExecutionError,
        lambda: executor.execute(good, kind="deterministic_verification_rerun"),
    )
    rres.write_text(keep, "ascii")
    npz = good.run_dir / "sealed" / "sealed_predictions.npz"
    raw = npz.read_bytes()
    with np.load(npz, allow_pickle=False) as z:
        arrays = {k: z[k].copy() for k in z.files}
    k0 = sorted(arrays)[0]
    arrays[k0] = arrays[k0] + 1.0
    np.savez(npz, **arrays)
    rep.add(
        "tampered_sealed_predictions_detected",
        not receipts.Ledger(good.run_dir).verify_seal(npz),
    )
    npz.write_bytes(raw)
    rep.add(
        "restored_seal_verifies_again", receipts.Ledger(good.run_dir).verify_seal(npz)
    )
    # ---- outcome independence of the sealed predictions (second full run)
    mod = synthetic.modify_outcomes(world.hold_records, world.schema, 3)
    ctx_b2 = pipeline_fixtures.make_context(fx, tmp / "run_b", hold_records=mod)
    executor.execute(ctx_b2)
    led_b = receipts.Ledger(ctx_b2.run_dir)
    seal_b = led_b.receipts()[
        [r["state"] for r in led_b.receipts()].index("PREDICTIONS_SEALED")
    ]["payload"]["seal_digest_sha256"]
    rep.add(
        "sealed_predictions_identical_when_every_outcome_is_changed",
        seal_b == out["seal_a"],
    )
    result_b = json.loads(
        (
            ctx_b2.run_dir / spec.OUTPUT_DIR_NAME / "final_holdout_results.json"
        ).read_text()
    )
    rep.add(
        "evaluation_does_depend_on_outcomes",
        result_b["mean_metrics"] != result["mean_metrics"],
    )
    out["workdirs"] = [str(tmp)]
    return out


def run(root: Path, *, n_replicates: int = 100, draws: int = 40) -> dict[str, Any]:
    """Run every synthetic check; returns the deterministic report."""
    rep = _Report()
    registry = json.loads((root / "configs/variable_registry.json").read_text("utf-8"))
    price_cfg = json.loads((root / "configs/price_index.json").read_text("utf-8"))
    _authorization_checks(rep, root)
    _evaluation_checks(rep)
    world = synthetic.make_world(registry, price_cfg)
    _frame_checks(rep, world)
    fx = pipeline_fixtures.make_fixture(world)
    tmp = Path(tempfile.mkdtemp(prefix="final_holdout_synthetic_"))
    try:
        _execution_checks(rep, fx, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return {
        "document": "final_holdout_synthetic_validation",
        "schema_version": 1,
        "passed": all(c["passed"] for c in rep.checks),
        "n_failed": sum(1 for c in rep.checks if not c["passed"]),
        "checks": rep.checks,
        "synthetic_world": {
            "source_key": synthetic.SYN_SOURCE,
            "n_development_persons": world.dev.n,
            "n_holdout_like_records": len(world.hold_records),
            "seed": 20260101,
            "note": "all records are seeded synthetic text; no real record was used",
        },
        "statement": "synthetic validation checks mechanics against known answers; it says nothing about validity for the MEPS population",
    }

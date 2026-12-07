"""Phase 7A: two-stage frame, outcome isolation, receipts and lifecycle (synthetic)."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from healthcare_cost.data import cohorts_amendment as ca
from healthcare_cost.data.dev_frame import build_panel_frame
from healthcare_cost.final_holdout import frame, receipts, spec, synthetic

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def world():
    reg = json.loads((ROOT / "configs/variable_registry.json").read_text("utf-8"))
    prices = json.loads((ROOT / "configs/price_index.json").read_text("utf-8"))
    return synthetic.make_world(
        reg, prices, n_dev_households=120, n_hold_households=120
    )


def _stage1(world, recs):
    return frame.read_predictor_stage(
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


def test_predictor_stage_is_independent_of_outcomes(world):
    recs = world.hold_records
    base = _stage1(world, recs)
    poisoned = _stage1(world, synthetic.modify_outcomes(recs, world.schema, 5))
    assert base.digest() == poisoned.digest()


def test_projected_record_refuses_outcome_fields(world):
    pr = frame.ProjectedRecord(world.hold_records[0], frozenset({"DUID"}))
    for name in spec.OUTCOME_FIELDS:
        with pytest.raises(frame.OutcomeAccessError):
            pr.raw(name)
        with pytest.raises(frame.OutcomeAccessError):
            pr.numeric(name)
    assert "redacted" in repr(pr)


def test_stage_one_allowlist_has_no_outcome_field():
    assert not set(spec.OUTCOME_FIELDS) & set(frame._stage1_allowed([], []))
    with pytest.raises(frame.OutcomeAccessError):
        frame._stage1_allowed([SimpleNamespace(source="TOTEXPY2")], [])


def test_real_holdout_source_outside_allowlist_is_refused(world):
    with pytest.raises(Exception, match="not an allowed source"):
        frame.read_predictor_stage(
            world.hold_records,
            schema=world.schema,
            registry=world.registry,
            source_key="HC-244",
            panel=26,
            years=(2021, 2022),
            reserved=world.reserved,
            prices=world.prices,
            allowed_source_keys=(spec.HOLDOUT_SOURCE,),
        )


def test_outcome_stage_refuses_record_count_mismatch(world):
    s1 = _stage1(world, world.hold_records)
    with pytest.raises(frame.FrameError):
        frame.read_outcome_stage(
            world.hold_records[:-1], stage1=s1, prices=world.prices
        )


def test_frame_equals_the_development_pipeline(world):
    recs = world.dev_records
    s1 = _stage1(world, recs)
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
    assert list(pf.features.columns) == list(s1.features.columns)
    np.testing.assert_allclose(
        pf.features.to_numpy(np.float64), s1.features.to_numpy(np.float64)
    )
    assert (pf.codes.to_numpy(np.int64) == s1.codes.to_numpy(np.int64)).all()
    np.testing.assert_allclose(pf.outcomes["y2"].to_numpy(), s2.y2)
    for cohort in (ca.COHORT_A, ca.COHORT_BC_PRIMARY):
        assert (pf.mask(cohort) == s2.cohorts[cohort].to_numpy(bool)).all()
    assert (~s2.cohorts[ca.COHORT_A].to_numpy(bool) | s1.candidate).all()


# ------------------------------------------------------------------ receipts
def _walk(ledger: receipts.Ledger, upto: str) -> None:
    for state in spec.STATES[1 : spec.STATES.index(upto) + 1]:
        ledger.append(state, {"digest": "x"})


def test_receipts_chain_and_are_read_only(tmp_path):
    led = receipts.Ledger(tmp_path)
    assert led.state() == "SEALED"
    _walk(led, "EVALUATED")
    assert led.verify() == []
    assert led.state() == "EVALUATED"
    first = sorted(led.dir.glob("receipt_*.json"))[0]
    assert not first.stat().st_mode & stat.S_IWUSR


def test_lifecycle_order_is_enforced(tmp_path):
    led = receipts.Ledger(tmp_path)
    with pytest.raises(receipts.LifecycleError):
        led.append("EXTRACTED", {})  # skips AUTHORIZED
    led.append("AUTHORIZED", {})
    with pytest.raises(receipts.LifecycleError):
        led.append("AUTHORIZED", {})  # a second start


def test_tampered_receipt_is_detected(tmp_path):
    led = receipts.Ledger(tmp_path)
    _walk(led, "PREDICTORS_READ")
    victim = sorted(led.dir.glob("receipt_0002_*.json"))[0]
    os.chmod(victim, 0o644)
    victim.write_text(victim.read_text("ascii").replace('"x"', '"y"'), "ascii")
    assert any("chain broken" in p or "altered" in p for p in led.verify())


def test_receipts_cannot_be_overwritten(tmp_path):
    led = receipts.Ledger(tmp_path)
    path = led.append("AUTHORIZED", {})
    with pytest.raises(OSError):
        os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444))


def test_invocation_classification(tmp_path):
    led = receipts.Ledger(tmp_path)
    kw = {"protocol_digest": "p" * 64, "authorization_digest": "a" * 64}
    with pytest.raises(receipts.LifecycleError):
        led.classify_invocation("resume", **kw)  # nothing to resume
    assert led.classify_invocation("start", **kw) == "start"
    led.append(
        "AUTHORIZED",
        {"protocol_digest_sha256": "p" * 64, "authorization_digest_sha256": "a" * 64},
    )
    with pytest.raises(receipts.LifecycleError):
        led.classify_invocation("start", **kw)  # would reset the one-time state
    assert led.classify_invocation("resume", **kw) == "resume"
    with pytest.raises(receipts.LifecycleError):
        led.classify_invocation(
            "resume", protocol_digest="z" * 64, authorization_digest="a" * 64
        )
    with pytest.raises(receipts.LifecycleError):
        led.classify_invocation("report_regeneration", **kw)  # not complete
    for s in spec.STATES[2:]:
        led.append(s, {})
    assert led.classify_invocation("report_regeneration", **kw) == (
        "report_regeneration"
    )
    with pytest.raises(receipts.LifecycleError):
        led.classify_invocation("resume", **kw)  # complete: nothing to resume
    with pytest.raises(receipts.LifecycleError):
        led.classify_invocation("retrain", **kw)


def test_seal_digest_is_order_independent_and_value_sensitive():
    a = {"x": np.arange(5.0), "y": np.ones(3)}
    b = {"y": np.ones(3), "x": np.arange(5.0)}
    assert receipts.seal_digest(a) == receipts.seal_digest(b)
    c = {"x": np.arange(5.0) + 1e-9, "y": np.ones(3)}
    assert receipts.seal_digest(a) != receipts.seal_digest(c)


def test_failure_marker_does_not_change_lifecycle_state(tmp_path):
    led = receipts.Ledger(tmp_path)
    _walk(led, "EXTRACTED")
    led.append(receipts.FAILURE_STATE, {"exception": "X"})
    assert led.is_failed()
    assert led.state() == "EXTRACTED"
    assert led.first_access_recorded()

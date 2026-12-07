"""Phase 7B-R2: focused recovery code-review evidence (synthetic and committed files only).

C. fitted-state completeness and fail-closed classification.
D. HGB identity checks are preserved; its development-prediction digest is documented as
   not being a complete parameter fingerprint.
E. recovery authorization consumption and interruption behavior.
No holdout record is read.
"""

from __future__ import annotations

import copy
import json
import re
import stat
from dataclasses import fields, replace
from pathlib import Path
from unittest import mock

import pytest

from healthcare_cost.final_holdout import (
    executor,
    guard,
    pipeline_fixtures,
    r1_executor,
    r1_fingerprint,
    r1_validation,
    receipts,
    spec,
    synthetic,
)
from healthcare_cost.modeling import preprocess as pp
from healthcare_cost.modeling import spec as m4
from platform_fixtures import make_platform_fixture

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_AUTH_DIGEST = (
    "50323c5eb0f2d1cd6da65b2d3141fc76179ceafec5458749e6adc2f9321e32d8"
)


@pytest.fixture(scope="module")
def small():
    reg = json.loads((ROOT / "configs/variable_registry.json").read_text("utf-8"))
    prices = json.loads((ROOT / "configs/price_index.json").read_text("utf-8"))
    world = synthetic.make_world(
        reg, prices, n_dev_households=120, n_hold_households=120
    )
    return world, pipeline_fixtures.policy_columns(reg)


# ------------------------------------------------------------------------------ C
#: instance attributes of a fitted FoldPreprocessor and where the fingerprint covers them
COVERED_ATTRIBUTES = {
    "kind": "kind",
    "columns": "columns",
    "kinds": "column_kinds",
    "min_count": "conventions",
    "redundancy_tolerance": "conventions",
    "_plans": "plans",
    "_raw_names": "raw_names",
    "_raw_owner": "raw_owner",
    "_keep_constant": "keep_constant",
    "_mean": "mean",
    "_scale": "scale",
    "_keep_final": "keep_final",
    "names_": "final_names",
    "dropped_constant_": "dropped_constant",
    "dropped_redundant_": "dropped_redundant",
    "n_train_": "n_train_rows",
}
#: deliberately outside the fitted-state fingerprint
EXCLUDED_ATTRIBUTES = {
    "unseen_level_rows_": "class C evaluation diagnostic",
    "_fitted": "constant True after fit",
}


def _fitted(world, cols, role="primary_ols"):
    p = spec.PROCEDURES[role]
    pre = pp.FoldPreprocessor(
        m4.PREPROCESSING_KIND[p["family"]], tuple(cols[p["policy"]]), world.dev.kinds
    )
    d = world.dev
    pre.fit(d.features, d.codes)
    return pre, pre.transform(d.features, d.codes)


@pytest.mark.parametrize("role", sorted(spec.PROCEDURES))
def test_every_fitted_attribute_is_covered_or_explicitly_excluded(small, role):
    world, cols = small
    pre, xtr = _fitted(world, cols, role)
    state = r1_fingerprint.fitted_state(pre, xtr)
    attrs = set(vars(pre))
    assert attrs <= set(COVERED_ATTRIBUTES) | set(EXCLUDED_ATTRIBUTES), (
        "a new preprocessor attribute must be classified",
        attrs - set(COVERED_ATTRIBUTES) - set(EXCLUDED_ATTRIBUTES),
    )
    for attr in attrs & set(COVERED_ATTRIBUTES):
        assert COVERED_ATTRIBUTES[attr] in state


def test_every_variable_plan_field_is_in_the_fingerprint(small):
    world, cols = small
    pre, xtr = _fitted(world, cols)
    plan_keys = set(r1_fingerprint.fitted_state(pre, xtr)["plans"][0])
    assert {f.name for f in fields(pp._VarPlan)} <= plan_keys


def test_metadata_fields_are_all_classified():
    assert set(r1_fingerprint.FIELD_CLASSES) >= {
        "kind",
        "final_column_names",
        "unseen_level_rows_transformed",
    }
    with pytest.raises(r1_fingerprint.FingerprintError):
        r1_fingerprint.split_metadata({"brand_new_field": 1})


def test_the_evaluation_counter_is_never_read_by_the_transformation():
    text = (ROOT / "src/healthcare_cost/modeling/preprocess.py").read_text("utf-8")
    uses = [ln.strip() for ln in text.splitlines() if "unseen_level_rows_" in ln]
    assert uses == [
        "self.unseen_level_rows_ = 0",
        "self.unseen_level_rows_ += int((~in_kept).sum())",
        '"unseen_level_rows_transformed": int(self.unseen_level_rows_),',
    ]


def test_transforming_evaluation_rows_cannot_change_the_fitted_state(small):
    world, cols = small
    pre, xtr = _fitted(world, cols)
    before = r1_fingerprint.fitted_state_digest(r1_fingerprint.fitted_state(pre, xtr))
    f = world.dev.features.copy()
    f.iloc[:, :] = 9.0  # levels outside every fitted vocabulary
    pre.transform(f, world.dev.codes)
    after = r1_fingerprint.fitted_state_digest(r1_fingerprint.fitted_state(pre, xtr))
    assert before == after
    assert pre.metadata()["unseen_level_rows_transformed"] > 0


# ------------------------------------------------------------------------------ D
def test_hgb_integrity_checks_are_preserved_and_documented():
    manifest = json.loads((ROOT / spec.MANIFEST_PATH).read_text("utf-8"))
    mean = manifest["fitted_procedures"]["mean"]
    # documented limitation: the HGB parameter digest is not recorded
    assert mean["nonlinear"]["parameter_digest_sha256"] is None
    for role in ("primary_ols", "ridge", "actuarial", "traditional_reduced"):
        assert mean[role]["parameter_digest_sha256"]
    assert mean["nonlinear"]["configuration"] == spec.PROCEDURES["nonlinear"]["config"]
    assert mean["nonlinear"]["development_prediction_digest_sha256"]


def test_corrected_check_still_verifies_hgb_configuration_and_predictions(
    small, tmp_path
):
    world, _cols = small
    fx = pipeline_fixtures.make_fixture(world)
    sup = r1_validation.synthetic_supplement(fx)
    preds = fx.zero_preds
    digests = {r: sup["roles"][r]["fitted_state_digest_sha256"] for r in preds.mean}
    for key in ("configuration", "development_prediction_digest_sha256"):
        ctx = pipeline_fixtures.make_context(fx, tmp_path / key)
        manifest = copy.deepcopy(ctx.manifest)
        manifest["fitted_procedures"]["mean"]["nonlinear"][key] = "tampered"
        ctx.manifest = manifest
        with pytest.raises(executor.ExecutionError, match="nonlinear"):
            r1_executor.manifest_checks_r1(ctx, preds, sup, digests)


def test_the_original_manifest_check_and_the_corrected_check_compare_the_same_keys():
    original = (ROOT / "src/healthcare_cost/final_holdout/executor.py").read_text(
        "utf-8"
    )
    corrected = (ROOT / "src/healthcare_cost/final_holdout/r1_executor.py").read_text(
        "utf-8"
    )
    keys = (
        "configuration",
        "parameter_digest_sha256",
        "development_prediction_digest_sha256",
    )
    for k in keys:
        assert f'"{k}"' in original and f'"{k}"' in corrected
    assert '"preprocessing_digest_sha256"' in original
    assert '"preprocessing_digest_sha256"' not in corrected


# ------------------------------------------------------------------------------ E
def _recovery_ledger(base: Path) -> receipts.Ledger:
    return r1_validation.failed_ledger(base)


def _note(led: receipts.Ledger) -> None:
    led.append(
        "NOTE",
        {
            "event": r1_executor.RECOVERY_NOTE_EVENT,
            "recovery_authorization_digest_sha256": "a" * 64,
        },
        kind="resume",
    )


def test_a_consumed_authorization_blocks_every_further_continuation(tmp_path):
    led = _recovery_ledger(tmp_path / "run")
    r1_executor.require_recoverable(led)
    _note(led)
    with pytest.raises(r1_executor.RecoveryDeniedError, match="already authorized"):
        r1_executor.require_recoverable(led)
    _note(led)  # a duplicate marker changes nothing: still denied
    with pytest.raises(r1_executor.RecoveryDeniedError):
        r1_executor.require_recoverable(led)
    with pytest.raises(receipts.LifecycleError):
        led.classify_invocation(
            "start", protocol_digest="1" * 64, authorization_digest="2" * 64
        )


def test_removing_the_consumption_marker_is_detected_once_later_receipts_exist(
    tmp_path,
):
    led = _recovery_ledger(tmp_path / "run")
    _note(led)
    led.append("PREDICTIONS_SEALED", {"seal_digest_sha256": "b" * 64}, kind="resume")
    note = sorted(led.dir.glob("receipt_*_NOTE.json"))[0]
    note.unlink()
    assert led.verify()


def test_known_limit_tail_truncation_is_not_detectable_by_the_chain_alone(tmp_path):
    """Documented limit of any append-only hash chain without an external anchor.

    Removing the *last* receipt (here the consumption marker, before anything else was
    appended) leaves a valid chain.  The authorization binds the chain head, the head is
    recorded in the committed recovery documents and in the reports, and the files are read-only;
    deliberate truncation by the operator is outside the tamper-evidence guarantee.
    """
    led = _recovery_ledger(tmp_path / "run")
    _note(led)
    note = sorted(led.dir.glob("receipt_*_NOTE.json"))[0]
    assert not (note.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    note.unlink()
    assert led.verify() == []


def test_the_marker_binds_the_same_chain_authorization_and_executor():
    text = (ROOT / "src/healthcare_cost/final_holdout/r1_executor.py").read_text(
        "utf-8"
    )
    block = text[
        text.index("RECOVERY_NOTE_STATE,\n        {") : text.index(
            "gate = guard.HoldoutGate"
        )
    ]
    for key in (
        "recovery_authorization_digest_sha256",
        "recovery_protocol_digest_sha256",
        "corrected_executor_modules_digest_sha256",
        "failed_execution_digest_sha256",
        "receipt_chain_head_sha256",
    ):
        assert key in block
    assert re.search(r"kind=\"resume\"", block)


def test_interruption_after_consumption_requires_human_review(tmp_path):
    """Exact behavior: a failure after the marker is recorded, the authorization stays
    consumed and no code path can resume or start without a new human decision."""
    reg = json.loads((ROOT / "configs/variable_registry.json").read_text("utf-8"))
    prices = json.loads((ROOT / "configs/price_index.json").read_text("utf-8"))
    world = synthetic.make_world(
        reg, prices, n_dev_households=600, n_hold_households=1500
    )
    fx = make_platform_fixture(world)
    sup = r1_validation.synthetic_supplement(fx)
    unseen = r1_validation.unseen_level_records(world, fx.columns_by_policy["primary"])
    ctx = pipeline_fixtures.make_context(
        fx, tmp_path / "run", hold_records=unseen, n_replicates=20, draws=10
    )
    with pytest.raises(executor.ExecutionError):
        executor.execute(ctx, kind="start")
    led = receipts.Ledger(ctx.run_dir)
    expected = r1_validation.synthetic_expected(led)
    doc = r1_validation.recovery_document(expected, ctx.auth.target)
    vauth = guard.VerifiedAuthorization(doc, ctx.auth.target, guard._TOKEN, False)
    ctx_r = replace(ctx, auth=vauth, executor_digest=r1_validation.EXEC_ID)

    def boom(*a, **k):
        raise RuntimeError("interrupted during evaluation")

    with (
        mock.patch.object(executor.evaluate, "evaluate_all", boom),
        pytest.raises(RuntimeError),
    ):
        r1_executor.execute_r1(ctx_r, supplement=sup)
    states = [r["state"] for r in receipts.Ledger(ctx.run_dir).receipts()]
    assert states == [
        "AUTHORIZED",
        "ARCHIVE_VERIFIED",
        "EXTRACTED",
        "PREDICTORS_READ",
        "FAILED_FOR_REVIEW",
        "NOTE",
        "PREDICTIONS_SEALED",
        "OUTCOMES_READ",
        "FAILED_FOR_REVIEW",
    ]
    assert receipts.Ledger(ctx.run_dir).verify() == []
    with pytest.raises(r1_executor.RecoveryDeniedError):
        r1_executor.execute_r1(ctx_r, supplement=sup)
    with pytest.raises(receipts.LifecycleError):
        receipts.Ledger(ctx.run_dir).append("AUTHORIZED", {}, kind="start")


# ------------------------------------------------------- A. historical-test pinning
def test_the_original_authorization_is_pinned():
    doc = json.loads((ROOT / spec.AUTHORIZATION_PATH).read_text("utf-8"))
    assert doc["integrity"]["authorization_digest_sha256"] == ORIGINAL_AUTH_DIGEST
    assert guard.authorization_digest(doc) == ORIGINAL_AUTH_DIGEST


# ------------------------------------------- replacement-authorization explicit bindings
def test_the_template_names_the_manifests_explicitly_and_they_match_the_protocol():
    from healthcare_cost.final_holdout import r1_protocol

    tpl = json.loads((ROOT / r1_executor.RECOVERY_TEMPLATE_PATH).read_text("utf-8"))
    assert r1_protocol.explicit_binding_problems(ROOT, tpl) == []
    assert tpl["original_model_artifact_manifest_digest_sha256"] == (
        "e09e8bbcfad3fefe35e4ee9ef50a4a10fba34c1cd6810842c090a40dd40bd3fe"
    )
    tpl["supplemental_manifest_digest_sha256"] = "0" * 64
    assert r1_protocol.explicit_binding_problems(ROOT, tpl)


def test_completing_the_authorization_requires_every_human_field_and_a_frozen_protocol(
    tmp_path,
):
    from healthcare_cost.final_holdout import r1_protocol

    full = dict(approved_by="x", approved_on="y", statement="z", operator_identity="o")
    for field in full:
        bad = {**full, field: r1_protocol.PLACEHOLDER}
        with pytest.raises(ValueError, match="every human field"):
            r1_protocol.complete_recovery_authorization(ROOT, None, **bad)
    proto = json.loads((ROOT / r1_executor.RECOVERY_PROTOCOL_PATH).read_text("utf-8"))
    proto["status"] = "PROPOSED"
    dest = tmp_path / r1_executor.RECOVERY_PROTOCOL_PATH
    dest.parent.mkdir(parents=True)
    dest.write_text(json.dumps(proto), "utf-8")
    with pytest.raises(ValueError, match="frozen"):
        r1_protocol.complete_recovery_authorization(tmp_path, None, **full)

"""Phase 7B-R3: durable bound resume, ownership, atomic receipts and governance tests.

Only committed documents, synthetic fixtures and the metadata of the existing receipts are
used.  No HC-257 record is opened and no test can start the real continuation.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import signal
import time
from pathlib import Path

import pytest

from healthcare_cost.final_holdout import (
    guard,
    pipeline_fixtures,
    protocol,
    r1_executor,
    r3_executor,
    r3_ownership,
    r3_protocol,
    r3_tools,
    r3_validation,
    receipts,
    spec,
)
from platform_fixtures import make_platform_fixture

ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / spec.RUNS_DIR / "final_run"
needs_run = pytest.mark.skipif(
    not (RUN_DIR / "receipts").is_dir(), reason="the local run receipts are not present"
)


def _json(rel):
    return json.loads((ROOT / rel).read_text("utf-8"))


def _expected():
    t = _json(r3_executor.TEMPLATE_PATH)
    return {k: t[k] for k in r3_executor.BINDING_KEYS}


def _good(**kw):
    return r3_validation.r3_document(_expected(), guard.REAL_TARGET, **kw)


# ------------------------------------------------------------ atomic receipts
def _fixed_time(monkeypatch):
    monkeypatch.setattr(time, "strftime", lambda *_a, **_k: "2026-12-06T00:00:00Z")


def test_atomic_ledger_writes_bytes_identical_to_the_original_ledger(
    tmp_path, monkeypatch
):
    _fixed_time(monkeypatch)
    plain, atomic = tmp_path / "plain", tmp_path / "atomic"
    steps = (
        ("AUTHORIZED", {"a": 1}),
        ("NOTE", {"event": "x"}),
        ("ARCHIVE_VERIFIED", {"b": [1, 2]}),
    )
    a, b = receipts.Ledger(plain), r3_ownership.AtomicLedger(atomic)
    for state, payload in steps:
        a.append(state, payload)
        b.append(state, payload)
    names = sorted(p.name for p in (plain / "receipts").glob("receipt_*"))
    assert names == sorted(p.name for p in (atomic / "receipts").glob("receipt_*"))
    for n in names:
        assert (plain / "receipts" / n).read_bytes() == (
            atomic / "receipts" / n
        ).read_bytes()
    assert receipts.Ledger(atomic).verify() == []


def test_atomic_ledger_receipts_are_read_only_and_leave_no_temporary_file(tmp_path):
    ledger = r3_ownership.AtomicLedger(tmp_path)
    path = ledger.append("AUTHORIZED", {})
    assert not path.stat().st_mode & 0o222
    assert ledger.stale_temporary_files() == []


def test_a_temporary_receipt_is_never_part_of_the_chain(tmp_path):
    ledger = r3_ownership.AtomicLedger(tmp_path)
    ledger.append("AUTHORIZED", {})
    stray = ledger.dir / f"{r3_ownership.TEMP_PREFIX}1_dead"
    stray.write_bytes(b"{partial")
    assert ledger.stale_temporary_files() == [stray.name]
    assert len(ledger.receipts()) == 1 and ledger.verify() == []
    assert ledger.remove_stale_temporary_files() == [stray.name]
    assert ledger.stale_temporary_files() == []


def test_atomic_ledger_keeps_the_lifecycle_rules(tmp_path):
    ledger = r3_ownership.AtomicLedger(tmp_path)
    ledger.append("AUTHORIZED", {})
    with pytest.raises(receipts.LifecycleError):
        ledger.append("AUTHORIZED", {})  # a second start is refused
    with pytest.raises(receipts.LifecycleError):
        ledger.append("EXTRACTED", {})  # skipping a state is refused


# -------------------------------------------------------------- ownership lock
def test_a_second_concurrent_owner_is_refused(tmp_path):
    first = r3_ownership.ExecutionLock(tmp_path, durable_execution_id="d").acquire()
    try:
        with pytest.raises(r3_ownership.OwnershipError):
            r3_ownership.ExecutionLock(tmp_path, durable_execution_id="d").acquire()
    finally:
        first.release()
    again = r3_ownership.ExecutionLock(tmp_path, durable_execution_id="d").acquire()
    assert again.previous_owner and again.previous_owner["released"] is True
    assert again.previous_owner_is_stale() is False
    again.release()


def test_an_owner_that_never_released_is_detected_as_stale(tmp_path):
    crashed = r3_ownership.ExecutionLock(tmp_path, durable_execution_id="d").acquire()
    os.close(crashed._fd)  # the kernel drops the lock exactly as when a process dies
    crashed._fd = None
    nxt = r3_ownership.ExecutionLock(tmp_path, durable_execution_id="d").acquire()
    assert nxt.previous_owner_is_stale() is True
    assert nxt.previous_owner["pid"] == os.getpid()
    assert nxt.pid_alive_advisory() is True  # advisory only, never decisive
    nxt.release()


def test_ownership_never_relies_on_a_process_id_alone(tmp_path):
    lock = r3_ownership.ExecutionLock(tmp_path, durable_execution_id="d")
    lock.previous_owner = {"pid": 2**30, "host": "h"}
    assert lock.pid_alive_advisory() is False
    assert lock.previous_owner_is_stale() is True  # staleness comes from the lock
    # a live pid does not make an unlocked record "owned"
    lock.previous_owner = {"pid": os.getpid(), "host": "h"}
    assert lock.pid_alive_advisory() is True


def test_an_owner_record_from_another_host_stops_for_review(tmp_path):
    (tmp_path / r3_ownership.LOCK_NAME).write_text(
        json.dumps({"host": "some-other-host.invalid", "pid": 1})
    )
    with pytest.raises(r3_ownership.OwnershipError):
        r3_ownership.ExecutionLock(tmp_path, durable_execution_id="d").acquire()


def _signal_self(signum):
    os.kill(os.getpid(), signum)
    time.sleep(1)


def _signal_while_blocked(signum):
    with r3_ownership.signals_blocked():
        os.kill(os.getpid(), signum)
        time.sleep(0.2)  # the signal stays pending: nothing is raised in the block
    time.sleep(1)  # delivered once the publication has ended


def test_termination_signals_are_converted_and_deferred_during_publication():
    restore = r3_ownership.install_interrupt_handlers()
    try:
        with pytest.raises(r3_ownership.ProcessInterrupted) as exc:
            _signal_self(signal.SIGTERM)
        assert exc.value.signum == signal.SIGTERM
        with pytest.raises(r3_ownership.ProcessInterrupted):
            _signal_while_blocked(signal.SIGHUP)
    finally:
        restore()


# --------------------------------------------------- authorization governance
def test_a_complete_synthetic_authorization_validates():
    r3_executor.validate_authorization(_good(), _expected())
    r3_executor.validate_authorization(
        _good(structural_mode=r3_executor.STRUCTURAL_CLARIFIED), _expected()
    )


def _wrong(key):
    return lambda d: d.update({key: "0" * 64})


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.update(active=False),
        lambda d: d.update(document="phase7b_r3_authorization_template"),
        lambda d: d.update(is_new_independent_evaluation=True),
        lambda d: d.update(is_bound_resume_of_same_evaluation=False),
        lambda d: d.update(single_use=False),
        lambda d: d.update(structural_assertion_mode=r3_executor.PLACEHOLDER),
        lambda d: d.update(structural_assertion_mode="whatever"),
        lambda d: d["required_human_approval"].update(approved_by=""),
        lambda d: d["required_human_approval"].update(
            statement=r3_executor.PLACEHOLDER
        ),
        lambda d: d["authorized_executor"].update(
            operator_identity=r3_executor.PLACEHOLDER
        ),
        lambda d: d.update(permitted_operations=["read_outcomes"]),
        lambda d: d.update(prohibited_operations=[]),
        lambda d: d.update(source_id="HC-252"),
    ]
    + [_wrong(k) for k in r3_executor.BINDING_KEYS if k != "last_verified_checkpoint"]
    + [lambda d: d.update(last_verified_checkpoint={"lifecycle_state": "EVALUATED"})],
)
def test_every_defect_in_an_r3_authorization_is_refused(mutate):
    doc = copy.deepcopy(_good())
    mutate(doc)
    doc = r3_validation.finalize(doc)  # a correct digest must not rescue a defect
    with pytest.raises(r3_executor.ResumeDeniedError):
        r3_executor.validate_authorization(doc, _expected())


def test_a_stale_digest_is_refused():
    doc = copy.deepcopy(_good())
    doc["required_human_approval"]["approved_by"] = "someone else"
    with pytest.raises(r3_executor.ResumeDeniedError, match="recompute"):
        r3_executor.validate_authorization(doc, _expected())


def test_neither_earlier_authorization_can_be_reused():
    exp = _expected()
    orig = _json(spec.AUTHORIZATION_PATH)
    r1 = _json(r1_executor.RECOVERY_AUTH_PATH)
    for old in (orig, r1):
        with pytest.raises(r3_executor.ResumeDeniedError):
            r3_executor.validate_authorization(old, exp)
    assert (
        exp["r1_replacement_authorization_digest_sha256"]
        == (r1["integrity"]["authorization_digest_sha256"])
    )


def test_the_template_is_inactive_and_cannot_authorize():
    t = _json(r3_executor.TEMPLATE_PATH)
    assert t["active"] is False
    assert t["structural_assertion_mode"] == r3_executor.PLACEHOLDER
    assert t["required_human_approval"]["approved_by"] == r3_executor.PLACEHOLDER
    assert t["authorized_executor"]["operator_identity"] == r3_executor.PLACEHOLDER
    assert t["integrity"]["authorization_digest_sha256"] == (
        r3_executor.authorization_digest(t)
    )
    with pytest.raises(r3_executor.ResumeDeniedError):
        r3_executor.validate_authorization(t, _expected())


def test_the_r3_authorization_is_the_human_approved_clarified_single_use_document():
    """Completed in R4 from the inactive template (2026-12-07, Joseph McCune)."""
    doc = _json(r3_executor.AUTH_PATH)
    assert doc["document"] == "phase7b_r3_authorization" and doc["active"] is True
    assert doc["integrity"]["authorization_digest_sha256"] == (
        "932afb0789a09b0fd6a7dd72c3753ab15bcae35af81cf0d636acddc93d86a2e2"
    )
    assert doc["integrity"]["authorization_digest_sha256"] == (
        r3_executor.authorization_digest(doc)
    )
    assert doc["structural_assertion_mode"] == r3_executor.STRUCTURAL_CLARIFIED
    assert doc["single_use"] is True
    assert doc["is_new_independent_evaluation"] is False
    assert doc["is_bound_resume_of_same_evaluation"] is True
    ap = doc["required_human_approval"]
    assert (ap["approved_by"], ap["approved_on"]) == ("Joseph McCune", "2026-12-07")
    assert doc["authorized_executor"]["operator_identity"] == "Joseph McCune"
    exp = doc["structural_expectations"]
    assert "documented_all5rds_weighted_population" not in exp
    assert exp["documented_all5rds_population_millions"] == 321.4
    assert exp["documented_all5rds_weighted_population_integer_nongating"] == (
        321_415_177
    )
    t = _json(r3_executor.TEMPLATE_PATH)
    for k in r3_executor.BINDING_KEYS:
        assert doc[k] == t[k]


def test_completing_an_authorization_requires_a_frozen_protocol_and_every_field():
    ledger = receipts.Ledger(RUN_DIR)
    status = _json(r3_executor.RECOVERY_PROTOCOL_PATH)["status"]
    if status != "FROZEN":
        with pytest.raises(ValueError, match="frozen"):
            r3_protocol.complete_authorization(
                ROOT,
                ledger,
                approved_by="a",
                approved_on="b",
                statement="c",
                operator_identity="d",
                structural_assertion_mode=r3_executor.STRUCTURAL_FROZEN,
            )
    with pytest.raises(ValueError):
        r3_protocol.complete_authorization(
            ROOT,
            ledger,
            approved_by="",
            approved_on="b",
            statement="c",
            operator_identity="d",
            structural_assertion_mode=r3_executor.STRUCTURAL_FROZEN,
        )
    with pytest.raises(ValueError, match="structural"):
        r3_protocol.complete_authorization(
            ROOT,
            ledger,
            approved_by="a",
            approved_on="b",
            statement="c",
            operator_identity="d",
            structural_assertion_mode="unchosen",
        )


def test_freezing_requires_the_exact_digest_and_every_approval_field():
    digest = r3_protocol.protocol_digest(_json(r3_executor.RECOVERY_PROTOCOL_PATH))
    with pytest.raises(ValueError, match="digest"):
        r3_protocol.freeze_protocol(
            ROOT,
            approved_digest="0" * 64,
            approved_by="a",
            approved_on="b",
            statement="c",
        )
    with pytest.raises(ValueError):
        r3_protocol.freeze_protocol(
            ROOT, approved_digest=digest, approved_by="", approved_on="b", statement="c"
        )


def test_an_unfrozen_protocol_cannot_authorize_an_execution():
    doc = _json(r3_executor.RECOVERY_PROTOCOL_PATH)
    if doc["status"] == "FROZEN":
        pytest.skip("frozen by a human reviewer")
    digest = protocol.executor_modules_digest(
        ROOT, protocol.R3_CORRECTED_EXECUTOR_MODULES
    )[0]
    with pytest.raises(r3_executor.ResumeDeniedError, match="FROZEN"):
        r3_executor.verify_protocol_binding(ROOT, r3_executor_digest=digest)


# ---------------------------------------------- history, classification, state
def _copy_run(tmp_path):
    dest = tmp_path / "run"
    (dest / "receipts").mkdir(parents=True)
    # the six-receipt history only (the real run has since been completed in R4)
    for f in sorted((RUN_DIR / "receipts").glob("receipt_*.json"))[:6]:
        shutil.copy2(f, dest / "receipts" / f.name)
    return dest


@needs_run
def test_the_six_receipt_history_identity_matches_the_preserved_evidence():
    hist = _json(r3_protocol.HISTORY_PATH)
    ident = r3_executor.history_identity(receipts.Ledger(RUN_DIR))
    assert ident == hist["identity"]
    assert hist["n_receipts"] == 6 and hist["receipt_chain_verifies"] is True
    assert [r["state"] for r in hist["receipts"]] == list(r3_executor.HISTORY_STATES)
    assert ident["receipt_chain_head_sha256"] == hist["receipts"][5]["file_sha256"]
    assert ident["r1_consumption_marker_sha256"] == hist["receipts"][5]["file_sha256"]
    assert ident["failed_execution_digest_sha256"] == (
        "a8860cee8477a743cdb651d532f81c87a88788d2bd1e166b5a9dad10be3b9441"
    )


@needs_run
def test_the_durable_identity_is_deterministic_and_binds_the_history(tmp_path):
    a = r3_executor.history_identity(receipts.Ledger(RUN_DIR))
    b = r3_executor.history_identity(receipts.Ledger(_copy_run(tmp_path)))
    assert a == b and len(a["durable_execution_id_sha256"]) == 64
    assert a["last_verified_checkpoint"]["lifecycle_state"] == "PREDICTORS_READ"


@needs_run
def test_a_history_that_differs_is_refused(tmp_path):
    run = _copy_run(tmp_path)
    marker = sorted((run / "receipts").glob("receipt_0006_*"))[0]
    os.chmod(marker, 0o644)
    marker.write_text(marker.read_text().replace("RECOVERY_AUTHORIZED", "OTHER"))
    with pytest.raises(r3_executor.ResumeDeniedError):
        r3_executor.history_identity(receipts.Ledger(run))
    run2 = _copy_run(tmp_path / "again")
    only5 = sorted((run2 / "receipts").glob("receipt_0006_*"))[0]
    os.chmod(only5, 0o644)
    only5.unlink()
    with pytest.raises(r3_executor.ResumeDeniedError):
        r3_executor.history_identity(receipts.Ledger(run2))


def _consume(ledger, doc, exp):
    ledger.append(
        "NOTE",
        {
            "event": r3_executor.CONSUMED_EVENT,
            "r3_authorization_digest_sha256": doc["integrity"][
                "authorization_digest_sha256"
            ],
            "structural_assertion_mode": doc["structural_assertion_mode"],
            "bindings": dict(exp),
            "never_reset_to_sealed": True,
        },
        kind="resume",
    )


@needs_run
def test_classification_consume_resume_and_every_refusal(tmp_path):
    run = _copy_run(tmp_path)
    ledger = r3_ownership.AtomicLedger(run)
    exp = r3_executor.expected_bindings(
        ROOT,
        ledger,
        r3_executor_digest=_expected()["r3_executor_modules_digest_sha256"],
        r3_protocol_digest=_expected()["r3_recovery_protocol_digest_sha256"],
    )
    assert exp == _expected()
    doc = _good()
    assert r3_executor.classify(ledger, exp, doc) == "consume"
    _consume(ledger, doc, exp)
    assert r3_executor.classify(ledger, exp, doc) == "resume"
    other = r3_validation.r3_document(
        exp, guard.REAL_TARGET, operator="a different operator"
    )
    with pytest.raises(r3_executor.ResumeDeniedError, match="not the one"):
        r3_executor.classify(ledger, exp, other)
    with pytest.raises(r3_executor.ResumeDeniedError, match="bindings differ"):
        r3_executor.classify(ledger, {**exp, "archive_sha256": "0" * 64}, doc)
    flip = r3_validation.r3_document(
        exp, guard.REAL_TARGET, structural_mode=r3_executor.STRUCTURAL_CLARIFIED
    )
    with pytest.raises(r3_executor.ResumeDeniedError):
        r3_executor.classify(ledger, exp, flip)
    # a second consumption marker is refused
    _consume(ledger, doc, exp)
    with pytest.raises(r3_executor.ResumeDeniedError, match="more than one"):
        r3_executor.classify(ledger, exp, doc)


@needs_run
def test_a_material_failure_after_consumption_denies_any_automatic_resume(tmp_path):
    run = _copy_run(tmp_path)
    ledger = r3_ownership.AtomicLedger(run)
    exp = _expected()
    doc = _good()
    _consume(ledger, doc, exp)
    ledger.append(receipts.FAILURE_STATE, {"exception": "ExecutionError"})
    with pytest.raises(r3_executor.ResumeDeniedError, match="material failure"):
        r3_executor.classify(ledger, exp, doc)


@needs_run
def test_unrecognized_receipts_after_the_history_are_refused(tmp_path):
    run = _copy_run(tmp_path)
    ledger = r3_ownership.AtomicLedger(run)
    ledger.append("NOTE", {"event": "SOMETHING_ELSE"}, kind="resume")
    with pytest.raises(r3_executor.ResumeDeniedError, match="unrecognized"):
        r3_executor.classify(ledger, _expected(), _good())


@needs_run
def test_the_preserved_run_state_is_unchanged_and_never_reset():
    ledger = receipts.Ledger(RUN_DIR)
    hist = _json(r3_protocol.HISTORY_PATH)
    files = ledger._files()
    assert len(files) >= 6
    for f, want in zip(files, hist["receipts"], strict=False):
        assert r3_protocol._sha(f) == want["file_sha256"]
    assert ledger.verify() == []
    assert not any(r["state"] == "SEALED" for r in ledger.receipts())
    assert ledger.state() in spec.STATES


# --------------------------------------------------- committed governance files
def test_the_r3_protocol_is_frozen_by_the_recorded_human_approval_and_verifies():
    """Frozen in R4 (2026-12-07); the canonical digest is unchanged by freezing."""
    doc = _json(r3_executor.RECOVERY_PROTOCOL_PATH)
    assert doc["status"] == "FROZEN"
    assert doc["freeze"]["approved_by"] == "Joseph McCune"
    assert doc["freeze"]["approved_on"] == "2026-12-07"
    assert doc["freeze"]["approved_protocol_digest_sha256"] == (
        "2e99e763bb59e4bc50e5f261fdef98930aec485f00e41d3d22b98d4437cdc1fe"
    )
    assert doc["integrity"]["protocol_digest_sha256"] == (
        r3_protocol.protocol_digest(doc)
    )
    assert len(doc["integrity"]["protocol_digest_sha256"]) == 64
    assert r3_protocol.verify_protocol(ROOT) == []
    assert doc["nature"]["modifies_original_protocol"] is False
    assert doc["nature"]["modifies_r1_recovery_protocol"] is False
    assert doc["nature"]["is_new_independent_evaluation"] is False


def test_the_protocol_documents_every_checkpoint_and_the_limitations():
    doc = _json(r3_executor.RECOVERY_PROTOCOL_PATH)
    table = doc["interruption_semantics"]["checkpoint_table"]
    assert len(table) == 10
    assert {"definitions", "checkpoint_table"} <= set(doc["interruption_semantics"])
    text = json.dumps(doc["limitations"]).lower()
    for phrase in (
        "tail",
        "not tamper-proof",
        "advisory",
        "hist-gradient-boosting",
        "non-atomically",
    ):
        assert phrase in text
    cmd = doc["r3_executor"]["command"]
    assert "r3_run execute" in cmd and "OMP_NUM_THREADS=2" in cmd


def test_executor_identities_are_unchanged_and_r3_extends_r1():
    orig = _json(spec.PROTOCOL_PATH)["code_reference"]["executor_modules_digest_sha256"]
    r1 = _json(r1_executor.RECOVERY_PROTOCOL_PATH)["corrected_executor"]
    assert (
        protocol.executor_modules_digest(ROOT, protocol.ORIGINAL_EXECUTOR_MODULES)[0]
        == orig
    )
    assert (
        protocol.executor_modules_digest(ROOT)[0]
        == r1["modules_digest_sha256"]
        == "231130120abec76475b6dc070bedc9fd81450dd75160071dfdaf8fd4e9d2a3de"
    )
    for name, want in r1["module_sha256"].items():
        assert r3_protocol._sha(ROOT / protocol.CODE_DIR / name) == want
    r3 = _json(r3_executor.RECOVERY_PROTOCOL_PATH)["r3_executor"]
    assert (
        protocol.executor_modules_digest(ROOT, protocol.R3_CORRECTED_EXECUTOR_MODULES)[
            0
        ]
        == r3["modules_digest_sha256"]
    )
    assert protocol.R3_CORRECTED_EXECUTOR_MODULES[
        : len(protocol.CORRECTED_EXECUTOR_MODULES)
    ] == tuple(protocol.CORRECTED_EXECUTOR_MODULES)


def test_the_consumed_r1_authorization_and_the_frozen_protocols_are_untouched():
    r1p = _json(r1_executor.RECOVERY_PROTOCOL_PATH)
    assert r1p["status"] == "FROZEN"
    assert r1p["integrity"]["protocol_digest_sha256"] == (
        "29241bdbdfc65ba588bb827809cfd8b1641660a1b57c830405c97d6c48ba1894"
    )
    r1a = _json(r1_executor.RECOVERY_AUTH_PATH)
    assert r1a["integrity"]["authorization_digest_sha256"] == (
        "f6d17560ac66a5545110f870ac56c9bf089d5e5f7884f44623638f395e17f1d4"
    )
    assert _json(spec.PROTOCOL_PATH)["integrity"]["protocol_digest_sha256"] == (
        "0a9da030537c1df9d2748b49d6429fbccfc563bb9923230728117f1d327af3c0"
    )
    assert protocol.verify_protocol(ROOT) == []


def test_the_template_carries_the_documented_structural_expectations():
    t = _json(r3_executor.TEMPLATE_PATH)
    e = t["structural_expectations"]
    assert e["documented_total_records"] == 8872
    assert e["documented_all5rds_cases"] == 8389
    assert e["documented_all5rds_zero_records"] == 483
    assert e["documented_all5rds_weighted_population"] == 321_415_177
    assert 8389 + 483 == 8872
    assert t["is_bound_resume_of_same_evaluation"] is True
    assert t["is_new_independent_evaluation"] is False
    assert (
        t["r3_recovery_protocol_digest_sha256"]
        == (
            _json(r3_executor.RECOVERY_PROTOCOL_PATH)["integrity"][
                "protocol_digest_sha256"
            ]
        )
    )
    assert "8,389" in t["structural_expectations"]["meaning"]


def test_the_termination_report_does_not_overclaim():
    rep = _json(r3_protocol.TERMINATION_PATH)
    c = rep["classification"]
    assert c["shell_lifecycle_termination"].startswith("PROBABLE")
    assert "not proven" in c["shell_lifecycle_termination"]
    assert c["tool_timeout"].startswith("NOT SUPPORTED")
    assert c["executor_exception"].startswith("NOT SUPPORTED")
    assert "block_until_ms: 0" in rep["proposed_execution_mechanism"]["launch"]
    assert rep["no_holdout_record_accessed"] is True


def test_the_history_report_never_calls_the_holdout_untouched():
    h = _json(r3_protocol.HISTORY_PATH)["holdout_status"]
    assert h["never_described_as_sealed_or_untouched"] is True
    assert h["classification"].startswith("ACCESSED")
    assert (
        _json(r3_protocol.HISTORY_PATH)["extracted_file_metadata_only"]["content_read"]
        is False
    )


def test_the_structural_review_separates_the_two_populations():
    rep = _json(r3_protocol.STRUCTURAL_PATH)
    assert rep["documented_populations"]["all5rds_1_records"] == 8389
    assert rep["documented_populations"]["total_records"] == 8872
    assert rep["documented_populations"]["internally_consistent"] is True
    assert "subset" in rep["distinction"]["relationship"]
    assert rep["proposed_mechanical_clarification"]["requires_explicit_human_review"]
    assert rep["proposed_mechanical_clarification"]["changes_no_scientific_procedure"]
    demo = rep["synthetic_fixture"]
    assert all(
        demo[k] is True
        for k in (
            "frozen_mode_stops_for_review",
            "clarified_mode_verifies_raw_and_reports_cohort",
            "mode_cannot_change_after_consumption",
            "scientific_results_identical",
        )
    )


def test_the_invariance_report_records_no_scientific_change():
    rep = _json(r3_protocol.INVARIANCE_PATH)
    s = rep["static_evidence"]
    assert s["frozen_identity_modules_changed_since_baseline"] == []
    assert s["scientific_source_files_changed_since_baseline"] == []
    assert s["scientific_source_files_added_since_baseline"] == []
    assert s["original_digest_equals_frozen_protocol"] is True
    assert s["r1_digest_equals_frozen_r1_protocol"] is True
    assert s["dependency_files_match_original_protocol"] is True
    d = rep["dynamic_evidence_synthetic"]
    assert d["r3_resume_vs_uninterrupted_identical"] is True
    assert d["r3_vs_r1_path_identical_seal_and_results"] is True


def test_the_committed_synthetic_validation_passed_and_covers_every_scenario():
    rep = _json(r3_protocol.SYNTHETIC_PATH)
    assert rep["passed"] is True and rep["n_checks"] == len(rep["checks"])
    assert all(c["passed"] for c in rep["checks"])
    names = " ".join(c["name"] for c in rep["checks"])
    for n in range(1, 15):
        assert f"{n}_" in names
    assert "actual" in json.dumps(rep).lower() or "returncode -9" in json.dumps(rep)


def test_r3_modules_never_name_the_extracted_data_file_for_reading():
    for mod in ("r3_ownership", "r3_executor", "r3_run", "r3_protocol", "r3_tools"):
        src = (ROOT / protocol.CODE_DIR / f"{mod}.py").read_text("utf-8")
        assert "open(" not in src.replace("os.open(", "")
        assert "read_text(extracted" not in src and "read_bytes(extracted" not in src


def test_the_tools_verify_command_passes_on_the_committed_state():
    assert r3_tools.cmd_verify(ROOT) == 0


# ------------------------------------------------------- end-to-end scenarios
def test_synthetic_interruption_scenarios_all_pass(tmp_path, monkeypatch):
    """Actual subprocess termination at every checkpoint, concurrency and refusals."""
    # platform-local manifest digests off the macOS arm64 reference (tests/platform_fixtures.py):
    # the parent builds the assets, the worker subprocesses refit on the same machine
    monkeypatch.setattr(pipeline_fixtures, "make_fixture", make_platform_fixture)
    rep = r3_validation.run_scenarios(tmp_path)
    failed = [c["name"] for c in rep["checks"] if not c["passed"]]
    assert failed == [] and rep["passed"] is True
    committed = _json(r3_protocol.SYNTHETIC_PATH)
    assert rep["n_checks"] == committed["n_checks"]
    assert {c["name"] for c in rep["checks"]} == {
        c["name"] for c in committed["checks"]
    }

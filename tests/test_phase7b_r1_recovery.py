"""Phase 7B-R1: manifest preservation, recovery governance and denial tests.

Adversarial regression tests 11-16 plus integrity, identity and end-to-end checks.  Real
files are only read through committed documents and receipts; no holdout record is opened
and no test can start the real continuation.
"""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from healthcare_cost.final_holdout import (
    fit,
    guard,
    pipeline_fixtures,
    protocol,
    r1_evidence,
    r1_executor,
    r1_manifest,
    r1_protocol,
    r1_validation,
    receipts,
    spec,
)
from platform_fixtures import make_platform_fixture

ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / spec.RUNS_DIR / "final_run"
PKG = ROOT / "src/healthcare_cost/final_holdout"


def _json(rel):
    return json.loads((ROOT / rel).read_text("utf-8"))


def _mirror(tmp_path: Path, copy: tuple[str, ...] = ("configs",)) -> Path:
    """A root whose ``copy`` directories are private copies and the rest symlinks."""
    out = tmp_path / "mirror"
    out.mkdir()
    for entry in ROOT.iterdir():
        if entry.name in (".git",):
            continue
        if entry.name in copy:
            shutil.copytree(entry, out / entry.name)
        else:
            os.symlink(entry, out / entry.name)
    return out


# ------------------------------------------- 11. the original frozen manifest
def test_11_changing_the_original_manifest_fails_the_supplement_verification(tmp_path):
    assert r1_manifest.verify_supplement(ROOT) == []
    mirror = _mirror(tmp_path)
    assert r1_manifest.verify_supplement(mirror) == []
    path = mirror / spec.MANIFEST_PATH
    doc = json.loads(path.read_text("utf-8"))
    doc["fitted_procedures"]["mean"]["ridge"]["parameter_digest_sha256"] = "0" * 64
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    problems = r1_manifest.verify_supplement(mirror)
    assert problems
    assert any("original manifest" in p for p in problems)


def test_11_the_original_manifest_digest_is_the_approved_one():
    doc = _json(spec.MANIFEST_PATH)
    assert (
        doc["integrity"]["manifest_digest_sha256"]
        == r1_manifest.ORIGINAL_MANIFEST_DIGEST
    )
    sup = _json(r1_manifest.SUPPLEMENT_PATH)
    assert sup["original_manifest"]["manifest_digest_sha256"] == (
        r1_manifest.ORIGINAL_MANIFEST_DIGEST
    )
    assert sup["original_manifest"]["immutable"] is True


def test_11_supplement_reconstructs_every_original_fingerprint():
    sup = _json(r1_manifest.SUPPLEMENT_PATH)
    orig = _json(spec.MANIFEST_PATH)
    assert set(sup["roles"]) == set(spec.PROCEDURES)
    for role, r in sup["roles"].items():
        assert r["original_digest_reconstructed_exactly"] is True
        assert (
            r["original_preprocessing_digest_sha256"]
            == orig["fitted_procedures"]["mean"][role]["preprocessing_digest_sha256"]
        )
    assert sup["no_holdout_derived_value"] is True


def test_supplement_tampering_is_detected(tmp_path):
    mirror = _mirror(tmp_path)
    path = mirror / r1_manifest.SUPPLEMENT_PATH
    doc = json.loads(path.read_text("utf-8"))
    doc["roles"]["ridge"]["fitted_state_digest_sha256"] = "0" * 64
    path.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    assert any("does not recompute" in p for p in r1_manifest.verify_supplement(mirror))


# ----------------------------------- 12. unauthorized recovery execution refused
def test_12_recovery_without_authorization_is_refused(tmp_path):
    led = r1_validation.failed_ledger(tmp_path / "run")
    digest = protocol.executor_modules_digest(ROOT)[0]
    with pytest.raises(r1_executor.RecoveryDeniedError):
        r1_executor.require_recovery_authorization(
            ROOT, led, executor_digest=digest, check_git=False
        )
    # since R2 the only replacement authorization is the CONSUMED R1 one (it can never
    # authorize another execution: its marker is already in the real ledger)
    assert (
        _json(r1_executor.RECOVERY_AUTH_PATH)["integrity"][
            "authorization_digest_sha256"
        ]
        == "f6d17560ac66a5545110f870ac56c9bf089d5e5f7884f44623638f395e17f1d4"
    )


def test_12_template_never_authorizes(tmp_path):
    t = _json(r1_executor.RECOVERY_TEMPLATE_PATH)
    assert t["active"] is False
    led = r1_validation.failed_ledger(tmp_path / "run")
    expected = r1_validation.synthetic_expected(led)
    with pytest.raises(r1_executor.RecoveryDeniedError):
        r1_executor.validate_recovery_authorization(t, expected)


def test_12_execute_refuses_an_original_authorization_document(tmp_path):
    from healthcare_cost.final_holdout import pipeline_fixtures, synthetic

    reg = _json("configs/variable_registry.json")
    prices = _json("configs/price_index.json")
    world = synthetic.make_world(
        reg, prices, n_dev_households=120, n_hold_households=120
    )
    fx = pipeline_fixtures.make_fixture(world)
    ctx = pipeline_fixtures.make_context(fx, tmp_path / "ctx")
    with pytest.raises(r1_executor.RecoveryDeniedError):
        r1_executor.execute_r1(ctx, supplement={"roles": {}})
    assert not (ctx.run_dir / "receipts").exists()


def test_recovery_protocol_was_frozen_by_a_human_and_an_unfrozen_copy_is_refused(
    tmp_path,
):
    """Updated in R3: the R1 protocol was frozen in R2 (digest unchanged by freezing)."""
    doc = _json(r1_executor.RECOVERY_PROTOCOL_PATH)
    assert doc["status"] == "FROZEN"
    assert doc["integrity"]["protocol_digest_sha256"] == (
        "29241bdbdfc65ba588bb827809cfd8b1641660a1b57c830405c97d6c48ba1894"
    )
    assert (
        doc["freeze"]["approved_protocol_digest_sha256"]
        == (doc["integrity"]["protocol_digest_sha256"])
    )
    assert doc["freeze"]["approved_by"] != guard.PLACEHOLDER
    assert doc["nature"]["is_new_independent_evaluation"] is False
    digest = protocol.executor_modules_digest(ROOT)[0]
    assert r1_executor.verify_recovery_binding(ROOT, executor_digest=digest)
    # an unfrozen copy is still refused
    mirror = _mirror(tmp_path)
    path = mirror / r1_executor.RECOVERY_PROTOCOL_PATH
    unfrozen = {**doc, "status": "PROPOSED"}
    path.write_text(json.dumps(unfrozen, indent=1, sort_keys=True) + "\n", "utf-8")
    with pytest.raises(r1_executor.RecoveryDeniedError):
        r1_executor.verify_recovery_binding(mirror, executor_digest=digest)


# ----------------------------- 13. an incorrect replacement authorization refused
@pytest.mark.parametrize(
    "key",
    [
        "original_protocol_digest_sha256",
        "recovery_protocol_digest_sha256",
        "original_authorization_digest_sha256",
        "corrected_executor_modules_digest_sha256",
        "archive_sha256",
        "extracted_file_sha256",
        "failed_execution_digest_sha256",
        "receipt_chain_head_sha256",
        "predictor_stage_digest_sha256",
    ],
)
def test_13_wrong_binding_is_refused(tmp_path, key):
    led = r1_validation.failed_ledger(tmp_path / "run")
    expected = r1_validation.synthetic_expected(led)
    target = guard.Target(
        source_id="SYN",
        archive_sha256=expected["archive_sha256"],
        archive_size_bytes=1,
        member="m",
        member_size_bytes=1,
        member_crc32="0" * 8,
        panel=1,
        years=(1, 2),
    )
    good = r1_validation.recovery_document(expected, target)
    r1_executor.validate_recovery_authorization(good, expected, target=target)
    bad = copy.deepcopy(good)
    bad[key] = "f" * 64
    bad["integrity"] = {
        "authorization_digest_sha256": r1_executor.recovery_authorization_digest(bad)
    }
    with pytest.raises(r1_executor.RecoveryDeniedError):
        r1_executor.validate_recovery_authorization(bad, expected, target=target)


def test_13_original_authorization_is_not_a_replacement(tmp_path):
    led = r1_validation.failed_ledger(tmp_path / "run")
    expected = r1_validation.synthetic_expected(led)
    orig = _json(spec.AUTHORIZATION_PATH)
    with pytest.raises(r1_executor.RecoveryDeniedError):
        r1_executor.validate_recovery_authorization(orig, expected)


def test_13_original_authorization_cannot_start_any_continuation():
    """The default executor identity is the corrected one; the original authorization
    names only the original identity, so the original command refuses."""
    corrected = protocol.executor_modules_digest(ROOT)[0]
    original = protocol.executor_modules_digest(
        ROOT, protocol.ORIGINAL_EXECUTOR_MODULES
    )[0]
    assert corrected != original
    assert original == r1_manifest.ORIGINAL_EXECUTOR_DIGEST
    with pytest.raises(guard.HoldoutDeniedError, match="executor identity"):
        guard.require_final_authorization(
            ROOT, executor_digest=corrected, chain=False, check_git=False
        )


def test_13_placeholder_and_missing_human_fields_are_refused(tmp_path):
    led = r1_validation.failed_ledger(tmp_path / "run")
    expected = r1_validation.synthetic_expected(led)
    target = guard.Target(
        source_id="SYN",
        archive_sha256=expected["archive_sha256"],
        archive_size_bytes=1,
        member="m",
        member_size_bytes=1,
        member_crc32="0" * 8,
        panel=1,
        years=(1, 2),
    )
    good = r1_validation.recovery_document(expected, target)
    for path in (
        ("required_human_approval", "approved_by"),
        ("authorized_executor", "operator_identity"),
    ):
        bad = copy.deepcopy(good)
        bad[path[0]][path[1]] = guard.PLACEHOLDER
        bad["integrity"] = {
            "authorization_digest_sha256": r1_executor.recovery_authorization_digest(
                bad
            )
        }
        with pytest.raises(r1_executor.RecoveryDeniedError):
            r1_executor.validate_recovery_authorization(bad, expected, target=target)


# --------------------- 14. a new independent holdout start stays prohibited
def test_14_new_start_after_failure_is_refused(tmp_path):
    led = r1_validation.failed_ledger(tmp_path / "run")
    with pytest.raises(receipts.LifecycleError):
        led.classify_invocation(
            "start", protocol_digest="1" * 64, authorization_digest="2" * 64
        )
    with pytest.raises(receipts.LifecycleError):
        led.append("AUTHORIZED", {}, kind="start")
    with pytest.raises(receipts.LifecycleError):
        led.append("SEALED", {}, kind="resume")


def test_14_recovery_cannot_describe_a_new_evaluation(tmp_path):
    led = r1_validation.failed_ledger(tmp_path / "run")
    expected = r1_validation.synthetic_expected(led)
    target = guard.Target(
        source_id="SYN",
        archive_sha256=expected["archive_sha256"],
        archive_size_bytes=1,
        member="m",
        member_size_bytes=1,
        member_crc32="0" * 8,
        panel=1,
        years=(1, 2),
    )
    doc = r1_validation.recovery_document(expected, target)
    doc["is_new_independent_evaluation"] = True
    doc["integrity"] = {
        "authorization_digest_sha256": r1_executor.recovery_authorization_digest(doc)
    }
    with pytest.raises(r1_executor.RecoveryDeniedError):
        r1_executor.validate_recovery_authorization(doc, expected, target=target)
    assert (
        "start a second or independent holdout evaluation"
        in r1_executor.RECOVERY_PROHIBITED
    )


def test_14_recoverable_requires_the_failed_state(tmp_path):
    empty = receipts.Ledger(tmp_path / "none")
    with pytest.raises(r1_executor.RecoveryDeniedError):
        r1_executor.require_recoverable(empty)


# -------------- 15. the failed receipt chain cannot be reset or overwritten
def test_15_receipts_cannot_be_overwritten_or_reset(tmp_path):
    led = r1_validation.failed_ledger(tmp_path / "run")
    files = sorted(led.dir.glob("receipt_*.json"))
    assert len(files) == 5 and led.verify() == []
    for f in files:
        assert not (f.stat().st_mode & 0o222)
        with pytest.raises(PermissionError):
            f.write_bytes(b"x")
    # exclusive creation: an existing receipt number is never replaced
    with pytest.raises(FileExistsError):
        os.close(os.open(files[0], os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444))
    before = [f.read_bytes() for f in files]
    with pytest.raises(receipts.LifecycleError):
        led.append("AUTHORIZED", {}, kind="start")
    assert [f.read_bytes() for f in sorted(led.dir.glob("receipt_*.json"))] == before


def test_15_altered_receipt_is_detected(tmp_path):
    led = r1_validation.failed_ledger(tmp_path / "run")
    f = sorted(led.dir.glob("receipt_*.json"))[2]
    f.chmod(0o644)
    f.write_bytes(f.read_bytes().replace(b"extracted", b"EXTRACTED"))
    problems = led.verify()
    assert problems


@pytest.mark.skipif(not RUN_DIR.is_dir(), reason="local execution receipts not present")
def test_15_real_receipt_chain_is_preserved():
    ev = _json(r1_evidence.EVIDENCE_PATH)
    led = receipts.Ledger(RUN_DIR)
    assert led.verify() == []
    ident = r1_executor.failed_execution_identity(led)
    first5 = dict(list(ident["receipt_file_sha256"].items())[:5])
    assert first5 == ev["receipt_chain"]["receipt_file_sha256"]
    # updated in R3: the chain now also holds the consumed recovery marker (receipt 6),
    # so the failed-execution identity is that of the first five receipts only
    assert (
        fit.digest_json({"receipt_file_sha256": first5})
        == ev["receipt_chain"]["failed_execution_digest_sha256"]
    )
    assert (
        led.receipts()[0]["payload"]["protocol_digest_sha256"]
        == ev["original_identities"]["protocol_digest_sha256"]
    )


# ------------ 16. holdout outcomes remain inaccessible during recovery preparation
PREP_MODULES = (
    "r1_fingerprint",
    "r1_manifest",
    "r1_protocol",
    "r1_evidence",
    "r1_study",
    "r1_tools",
)
FORBIDDEN = (
    "read_outcome_stage",
    "read_predictor_stage",
    "safe_extract",
    "standard_extract",
    "standard_open",
    "read_records",
    "OutcomeStage",
    'HOLDOUT_ARCHIVE["path"]',
)


@pytest.mark.parametrize("module", PREP_MODULES)
def test_16_preparation_code_cannot_read_holdout_records_or_outcomes(module):
    text = (PKG / f"{module}.py").read_text("utf-8")
    code = re.sub(r'"""[\s\S]*?"""', "", text)
    for token in FORBIDDEN:
        assert token not in code, f"{module} references {token}"


def test_16_evidence_module_only_stats_the_extracted_file():
    text = (PKG / "r1_evidence.py").read_text("utf-8")
    assert "extracted.stat()" in text
    assert not re.search(r"extracted\.(read|open)", text)
    assert "sha256_file(extracted" not in text and "_sha(extracted" not in text


@pytest.mark.skipif(not RUN_DIR.is_dir(), reason="local execution receipts not present")
def test_16_no_outcome_artifact_exists():
    # the preserved R1-era history is the first six receipts; the run was later
    # completed (R4), so only that history is asserted outcome-free here
    states = [r["state"] for r in receipts.Ledger(RUN_DIR).receipts()[:6]]
    assert "OUTCOMES_READ" not in states and "PREDICTIONS_SEALED" not in states
    ev = _json(r1_evidence.EVIDENCE_PATH)
    assert ev["extracted_file"]["content_read_or_hashed_in_r1"] is False
    assert ev["extracted_file"]["size_matches_receipt"] is True


# ----------------------------------------- identities and original verifiers
def test_original_protocol_manifest_and_executor_identities_are_unchanged():
    assert protocol.verify_protocol(ROOT, check_git=False) == []
    from healthcare_cost.final_holdout import artifacts

    assert artifacts.verify_manifest(ROOT) == []
    d, hashes = protocol.executor_modules_digest(
        ROOT, protocol.ORIGINAL_EXECUTOR_MODULES
    )
    assert d == r1_manifest.ORIGINAL_EXECUTOR_DIGEST
    ev = _json(r1_evidence.EVIDENCE_PATH)
    assert ev["original_identities"]["executor_identity_unchanged"] is True
    assert hashes == ev["original_identities"]["executor_module_sha256"]


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_original_modules_are_byte_identical_to_the_phase7a_checkpoint():
    paths = [
        f"src/healthcare_cost/final_holdout/{m}.py"
        for m in protocol.ORIGINAL_EXECUTOR_MODULES
    ]
    paths += list(protocol.DEPENDENCY_DIRS)
    paths += [
        spec.PROTOCOL_PATH,
        spec.MANIFEST_PATH,
        spec.AUTHORIZATION_PATH,
        spec.AUTH_TEMPLATE_PATH,
    ]
    out = subprocess.run(
        ["git", "diff", "--stat", "fb2882f", "--", *paths],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if out.returncode != 0:
        pytest.skip("checkpoint not available")
    changed = [line for line in out.stdout.splitlines() if "|" in line]
    # only the Phase 7B authorization file was added after the checkpoint
    assert all(spec.AUTHORIZATION_PATH in line for line in changed), changed


def test_recovery_protocol_and_template_verify():
    assert r1_protocol.verify_recovery_protocol(ROOT) == []
    doc = _json(r1_executor.RECOVERY_PROTOCOL_PATH)
    assert (
        doc["corrected_executor"]["modules_digest_sha256"]
        == (protocol.executor_modules_digest(ROOT)[0])
    )
    assert doc["parent"][
        "original_executor_modules_byte_identical_to_the_authorized_identity"
    ]
    assert doc["holdout_status"]["never_described_as_sealed_or_untouched"] is True
    t = _json(r1_executor.RECOVERY_TEMPLATE_PATH)
    assert (
        t["recovery_protocol_digest_sha256"]
        == doc["integrity"]["protocol_digest_sha256"]
    )
    assert t["is_new_independent_evaluation"] is False
    assert (
        t["corrected_executor_modules_digest_sha256"]
        == doc["corrected_executor"]["modules_digest_sha256"]
    )
    assert t["authorized_executor"]["operator_identity"] == guard.PLACEHOLDER


def test_freeze_requires_the_exact_digest_and_complete_approval(tmp_path):
    mirror = _mirror(tmp_path)
    doc = _json(r1_executor.RECOVERY_PROTOCOL_PATH)
    digest = doc["integrity"]["protocol_digest_sha256"]
    with pytest.raises(ValueError, match="digest"):
        r1_protocol.freeze_recovery_protocol(
            mirror,
            approved_digest="0" * 64,
            approved_by="a",
            approved_on="b",
            statement="c",
        )
    with pytest.raises(ValueError, match="approval"):
        r1_protocol.freeze_recovery_protocol(
            mirror,
            approved_digest=digest,
            approved_by=guard.PLACEHOLDER,
            approved_on="b",
            statement="c",
        )
    frozen = r1_protocol.freeze_recovery_protocol(
        mirror, approved_digest=digest, approved_by="a", approved_on="b", statement="c"
    )
    assert frozen["status"] == "FROZEN"
    # freezing does not change the digest the authorization binds
    assert r1_executor.recovery_protocol_digest(frozen) == digest


def test_freeze_command_writes_only_the_given_root(tmp_path):
    from healthcare_cost.final_holdout import r1_tools

    mirror = _mirror(tmp_path, copy=("configs", "docs"))
    real_before = (ROOT / r1_executor.RECOVERY_PROTOCOL_PATH).read_bytes()
    digest = _json(r1_executor.RECOVERY_PROTOCOL_PATH)["integrity"][
        "protocol_digest_sha256"
    ]
    assert (
        r1_tools.cmd_freeze(mirror, digest, "reviewer", "2026-01-01", "approved") == 0
    )
    frozen = json.loads(
        (mirror / r1_executor.RECOVERY_PROTOCOL_PATH).read_text("utf-8")
    )
    assert frozen["status"] == "FROZEN"
    assert (ROOT / r1_executor.RECOVERY_PROTOCOL_PATH).read_bytes() == real_before
    # the frozen copy still verifies as the same protocol; the command never touches
    # the replacement authorization (updated in R3: it is the consumed R1 one)
    assert r1_executor.recovery_protocol_digest(frozen) == digest
    assert (mirror / r1_executor.RECOVERY_AUTH_PATH).read_bytes() == (
        ROOT / r1_executor.RECOVERY_AUTH_PATH
    ).read_bytes()


def test_default_executor_identity_covers_corrected_modules():
    d, hashes = protocol.executor_modules_digest(ROOT)
    assert set(hashes) == {f"{m}.py" for m in protocol.CORRECTED_EXECUTOR_MODULES}
    assert d != r1_manifest.ORIGINAL_EXECUTOR_DIGEST


def test_corrected_continuation_operations_are_a_subset_of_frozen_operations():
    assert set(r1_executor.CONTINUATION_FROZEN_OPERATIONS) <= set(spec.OPERATIONS)
    for op in r1_executor.CONTINUATION_FROZEN_OPERATIONS:
        assert op not in spec.PROHIBITED_OPERATIONS


# ---------------------------------------------------------- end to end (synthetic)
def test_synthetic_recovery_validation_end_to_end(tmp_path, monkeypatch):
    # The harness builds its synthetic manifest with ``pipeline_fixtures.make_fixture``;
    # off the macOS arm64 reference the manifest's development-prediction digests are
    # regenerated platform-locally (tests/platform_fixtures.py); identical on the reference.
    monkeypatch.setattr(pipeline_fixtures, "make_fixture", make_platform_fixture)
    rep = r1_validation.run(
        ROOT,
        n_replicates=30,
        draws=15,
        workdir=tmp_path / "wd",
        n_dev_households=600,
        n_hold_households=1500,
    )
    failed = [c for c in rep["checks"] if not c["passed"]]
    assert rep["passed"], failed


def test_committed_synthetic_validation_report_passed():
    rep = _json(r1_protocol.SYNTHETIC_VALIDATION_PATH)
    assert rep["passed"] is True and rep["n_failed"] == 0
    names = {c["name"] for c in rep["checks"]}
    for must in (
        "original_check_fails_with_unseen_levels",
        "corrected_check_passes_with_unseen_levels",
        "continuation_reaches_reported",
        "original_five_receipts_unchanged",
        "sealed_predictions_equal_the_original_machinery",
        "results_equal_the_original_machinery",
    ):
        assert must in names


def test_reports_name_no_personal_path():
    for rel in r1_protocol.REPORTS:
        text = (ROOT / rel).read_text("utf-8")
        assert ("/Us" + "ers/") not in text and "/home/" not in text

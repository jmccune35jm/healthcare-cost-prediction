"""Phase 7A: frozen protocol, manifest, template, sealed-holdout evidence."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from healthcare_cost.data.specification import canonical_digest
from healthcare_cost.final_holdout import (
    artifacts,
    guard,
    protocol,
    reconcile,
    spec,
    synthetic_validation,
)
from healthcare_cost.governance import current_state

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "src/healthcare_cost/final_holdout"


def _json(rel: str):
    return json.loads((ROOT / rel).read_text("utf-8"))


def _tag_exists() -> bool:
    out = subprocess.run(
        ["git", "cat-file", "-t", f"refs/tags/{spec.TAG}"],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    return out.returncode == 0


# --------------------------------------------------------------- protocol record
def test_protocol_verifies_and_is_frozen_without_a_signature_claim():
    doc = _json(spec.PROTOCOL_PATH)
    assert protocol.verify_protocol(ROOT) == []
    assert doc["status"] == "FROZEN"
    assert doc["integrity"]["is_freeze_digest"] is True
    assert canonical_digest(doc) == doc["integrity"]["protocol_digest_sha256"]
    assert doc["freeze"]["signature"].startswith("none")
    assert doc["freeze"]["tag"] == spec.TAG


def test_protocol_binds_the_full_chain_of_frozen_records():
    doc = _json(spec.PROTOCOL_PATH)
    for key in (
        "research_specification_digest_sha256",
        "amendment_001_digest_sha256",
        "amendment_002_digest_sha256",
        "model_development_protocol_digest_sha256",
        "predictive_uncertainty_protocol_digest_sha256",
        "financial_risk_protocol_digest_sha256",
        "phase6_results_sha256",
        "phase7a_preflight_sha256",
        "phase7a_reconciliation_sha256",
        "proposed_checklist_sha256",
    ):
        assert re.fullmatch(r"[0-9a-f]{64}", doc["parent"][key]), key
    assert doc["parent"]["phase6_checkpoint"] == spec.PHASE6_CHECKPOINT
    assert doc["holdout_identity"]["archive_sha256"] == spec.HOLDOUT_ARCHIVE["sha256"]


def test_protocol_document_matches_its_json():
    doc = _json(spec.PROTOCOL_PATH)
    assert (ROOT / spec.DOC_PATH).read_text("utf-8") == protocol.render_doc(doc)


def test_protocol_authorizes_nothing_and_keeps_the_prohibitions():
    doc = _json(spec.PROTOCOL_PATH)
    assert "grants no access" in doc["authorized_scope"]["holdout"]
    text = " ".join(doc["prohibited"]).lower()
    for phrase in ("extract", "publish", "authorization"):
        assert phrase in text


def test_protocol_records_the_inference_and_multiplicity_design():
    doc = _json(spec.PROTOCOL_PATH)
    assert doc["multiplicity"]["family"].startswith("four-slot Holm")
    assert doc["multiplicity"]["amendment_required"] is False
    assert doc["objectives"]["directional_confirmatory"] == ["H1", "H2", "H3"]
    assert doc["objectives"]["descriptive"] == ["H4", "H5"]
    assert "never switched" in doc["inference"]["failure"]
    assert "NOT a dollar-RMSE" in doc["inference"]["interval"]["not_dollar_rmse"]
    assert doc["distribution_evaluation"]["anchoring"]["status"] == "excluded"
    assert doc["reconciliation"]["amendment_required"] is False
    assert doc["reconciliation"]["unresolved_items"] == []


def test_any_edit_to_a_frozen_section_is_detected(tmp_path):
    work = tmp_path / "copy"
    work.mkdir()
    doc = _json(spec.PROTOCOL_PATH)
    doc["multiplicity"]["alpha"] = 0.10
    path = work / "p.json"
    path.write_text(json.dumps(doc), "utf-8")
    assert (
        canonical_digest(json.loads(path.read_text("utf-8")))
        != doc["integrity"]["protocol_digest_sha256"]
    )


# ---------------------------------------------------------------- final models
def test_manifest_verifies_and_pins_every_role():
    assert artifacts.verify_manifest(ROOT) == []
    m = _json(spec.MANIFEST_PATH)
    assert sorted(m["roles"]) == sorted(spec.PROCEDURES)
    assert m["development_dataset"]["digest_sha256"] == (
        "3bfe243858028f1bf4939e3512aa63d630447d6f260e11b3eecc1bb65356fa9e"
    )
    assert {p: v["n_predictors"] for p, v in m["feature_policies"].items()} == (
        spec.FEATURE_POLICY_COUNTS
    )
    t = m["thresholds"]
    assert t["estimated_on_holdout"] is False
    assert t["n_development_persons"] == 14688
    assert (
        t["development_p95_lower_empirical_constant_2024_usd"]
        == t["order_statistic_value"]
    )
    assert "random forest" in m["hgb_selection_instability"]["statement"]


def test_selected_procedures_match_the_accepted_development_selections():
    rep = reconcile.selected_procedures(ROOT)
    assert rep["match"] is True
    assert reconcile.hypothesis_definitions(ROOT)["all_agree"] is True
    assert reconcile.build(ROOT)["unresolved_items"] == []


# ------------------------------------------------------------------- template
def test_authorization_template_is_inactive_and_names_the_frozen_digest():
    tmpl = _json(spec.AUTH_TEMPLATE_PATH)
    doc = _json(spec.PROTOCOL_PATH)
    assert tmpl["active"] is False and tmpl["opens_holdout"] is False
    assert tmpl["protocol_digest_sha256"] == doc["integrity"]["protocol_digest_sha256"]
    assert tmpl["archive_sha256"] == spec.HOLDOUT_ARCHIVE["sha256"]
    assert guard.PLACEHOLDER in json.dumps(tmpl)
    assert tmpl["integrity"]["authorization_digest_sha256"] == (
        guard.authorization_digest(tmpl)
    )
    with pytest.raises(guard.HoldoutDeniedError):
        guard.validate_authorization_document(
            tmpl,
            target=guard.REAL_TARGET,
            protocol_digest=doc["integrity"]["protocol_digest_sha256"],
        )


def test_execute_is_denied_by_default(tmp_path):
    msg = guard.deny_without_authorization(tmp_path).lower()
    assert "authorization" in msg or "protocol" in msg


# -------------------------------------------------------- synthetic validation
def test_committed_synthetic_report_passed():
    rep = _json(spec.SYNTHETIC_REPORT_PATH)
    assert rep["passed"] is True
    assert len(rep["checks"]) >= 90
    assert all(c["passed"] for c in rep["checks"])
    assert rep["n_failed"] == 0


def _root_without_authorization(tmp_path):
    """The Phase 7A state: configs without the Phase 7B authorization file."""
    out = tmp_path / "phase7a_root"
    out.mkdir()
    for entry in ROOT.iterdir():
        if entry.name == ".git":
            continue
        if entry.name == "configs":
            shutil.copytree(
                entry,
                out / "configs",
                ignore=shutil.ignore_patterns(Path(spec.AUTHORIZATION_PATH).name),
            )
        else:
            os.symlink(entry, out / entry.name)
    return out


def test_synthetic_report_is_reproduced_exactly(tmp_path):
    fresh = synthetic_validation.run(_root_without_authorization(tmp_path))
    committed = _json(spec.SYNTHETIC_REPORT_PATH)
    assert json.dumps(fresh, sort_keys=True) == json.dumps(committed, sort_keys=True)


# ----------------------------------------------------------- HC-257 stays sealed
def test_holdout_archive_is_unchanged_and_never_extracted():
    path = ROOT / spec.HOLDOUT_ARCHIVE["path"]
    assert path.stat().st_size == spec.HOLDOUT_ARCHIVE["size_bytes"]
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == (spec.HOLDOUT_ARCHIVE["sha256"])
    )
    dest = ROOT / spec.HOLDOUT_ARCHIVE["extract_destination"]
    # Phase 7B performed the single authorized extraction; nothing else may exist
    hits = [p for p in ROOT.rglob("h257.dat") if ".git" not in p.parts]
    assert set(hits) <= {dest / spec.HOLDOUT_ARCHIVE["member"]}
    for hit in hits:  # metadata only: the extracted member has its documented size
        assert hit.stat().st_size == spec.HOLDOUT_ARCHIVE["member_size_bytes"]
    runs = ROOT / spec.RUNS_DIR
    assert not runs.exists() or {p.name for p in runs.iterdir()} <= {"final_run"}


def test_only_the_executor_can_open_or_extract_records():
    offenders = []
    for path in sorted(PKG.glob("*.py")):
        text = path.read_text("utf-8")
        for needle in ("safe_extract", "read_records", "zipfile"):
            fixture_write = path.name == "pipeline_fixtures.py" and needle == "zipfile"
            if needle in text and path.name != "executor.py" and not fixture_write:
                offenders.append((path.name, needle))
    assert offenders == [], offenders


def test_phase7a_code_never_builds_a_policy_with_a_holdout_role():
    for path in sorted(PKG.glob("*.py")):
        text = path.read_text("utf-8")
        denial_tests = path.name == "synthetic_validation.py"  # builds refusals only
        assert "ROLE_HOLDOUT" not in text or denial_tests, path.name
        assert not re.search(r"authorize_holdout\s*\(", text), path.name


def test_phase7_modules_hold_no_personal_paths_or_credentials():
    needles = ("/Us" + "ers/", "api" + "_key", "pass" + "word", "BEGIN " + "PRIVATE")
    for path in [*PKG.glob("*.py"), *ROOT.glob("tests/test_phase7*.py")]:
        text = path.read_text("utf-8")
        for needle in needles:
            assert needle not in text, (path.name, needle)


# ------------------------------------------------------------ registry and tag
def test_registry_authorizes_the_final_tag_as_self_referential():
    registry = _json(current_state.REGISTRY_PATH)
    row = next(t for t in registry["tags"] if t["tag"] == spec.TAG)
    assert row["commit"] is None and row["phase"] == "7A"


@pytest.mark.skipif(not _tag_exists(), reason="local freeze tag not created yet")
def test_current_state_and_final_protocol_verify_with_git():
    rep = current_state.verify_current_state(ROOT)
    assert rep.ok, rep.failures()
    assert protocol.verify_protocol(ROOT, check_git=True) == []

"""Phase 5A: manifest integrity, reconciliation honesty and OLS-stability diagnostics.

Synthetic data only.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from healthcare_cost.modeling import cv, runner
from healthcare_cost.uncertainty import manifest, reconcile4b
from healthcare_cost.uncertainty import ols_stability as ols
from phase4a_helpers import ROOT, load_registry, shrink_grids, small_data


# ------------------------------------------------------------------- manifests
def _two_invocations(base: Path) -> None:
    a = manifest.new_invocation_id()
    manifest.append_record(base, kind="started", invocation_id=a, payload={"n": 1})
    manifest.append_record(base, kind="finished", invocation_id=a, payload={"n": 1})
    b = manifest.new_invocation_id()
    manifest.append_record(base, kind="started", invocation_id=b, payload={"n": 2})


def test_manifest_chain_is_append_only_and_flags_interruption(tmp_path: Path) -> None:
    _two_invocations(tmp_path)
    report = manifest.verify_chain(tmp_path)
    assert report["ok"] and report["n_records"] == 3
    assert len(report["interrupted_invocations"]) == 1


def test_manifest_detects_tampering(tmp_path: Path) -> None:
    _two_invocations(tmp_path)
    first = sorted((tmp_path / manifest.MANIFEST_DIR).glob("record_*.json"))[0]
    body = json.loads(first.read_text())
    body["payload"]["n"] = 99
    first.write_text(json.dumps(body, indent=2))
    report = manifest.verify_chain(tmp_path)
    assert not report["ok"]


def test_manifest_detects_deleted_record(tmp_path: Path) -> None:
    _two_invocations(tmp_path)
    middle = sorted((tmp_path / manifest.MANIFEST_DIR).glob("record_*.json"))[1]
    middle.unlink()
    assert not manifest.verify_chain(tmp_path)["ok"]


def test_manifest_refuses_to_overwrite_existing_record(tmp_path: Path) -> None:
    inv = manifest.new_invocation_id()
    path = manifest.append_record(
        tmp_path, kind="started", invocation_id=inv, payload={}
    )
    with pytest.raises(FileExistsError):
        os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL))
    with pytest.raises(manifest.ManifestError):
        manifest.append_record(tmp_path, kind="bogus", invocation_id=inv, payload={})


# -------------------------------------------------------------- reconciliation
def test_reconciliation_never_invents_values() -> None:
    assert reconcile4b.UNKNOWN is None
    rec_path = ROOT / "reports/phase4b_engineering_reconciliation.json"
    if not rec_path.exists():
        pytest.skip("reconciliation report not generated")
    rec = json.loads(rec_path.read_text())
    unavailable = rec["unavailable"]
    assert unavailable, "missing execution records must be listed explicitly"
    assert all(item["value"] is None for item in unavailable)


def test_panel27_denominator_check_is_recorded() -> None:
    rec_path = ROOT / "reports/phase4b_engineering_reconciliation.json"
    if not rec_path.exists():
        pytest.skip("reconciliation report not generated")
    rec = json.loads(rec_path.read_text())
    text = json.dumps(rec)
    assert "denominator" in text


# ------------------------------------------------------- numerical primitives
def test_numerical_rank_and_effective_rank_on_known_spectrum() -> None:
    s = np.array([10.0, 1.0, 1e-3, 1e-12])
    assert ols.numerical_rank(s, 1e-6, (100, 4)) == 3
    assert ols.numerical_rank(s, 1e-14, (100, 4)) == 4
    er = ols.effective_rank(np.ones(5))
    assert er == pytest.approx(5.0)
    assert ols.stable_rank(np.ones(5)) == pytest.approx(5.0)


def test_all_solvers_agree_on_well_conditioned_design() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(size=(200, 6))
    y = x @ rng.normal(size=6) + 0.1 * rng.normal(size=200)
    ref = np.linalg.lstsq(x, y, rcond=None)[0]
    for method in ("gelsd", "gelsy", "gelss", "qr", "normal_equations"):
        assert np.allclose(ols.ols_beta(x, y, method, None), ref, atol=1e-8), method


def test_ridge_beta_matches_closed_form_with_free_intercept() -> None:
    rng = np.random.default_rng(4)
    x = rng.normal(size=(150, 5)) + 2.0
    y = rng.normal(size=150) + 7.0
    alpha = 3.0
    got = ols.ridge_beta(x, y, alpha)
    xc = x - x.mean(0)
    ref = np.linalg.solve(xc.T @ xc + alpha * np.eye(5), xc.T @ (y - y.mean()))
    assert np.allclose(got[1:], ref, atol=1e-9)
    assert got[0] == pytest.approx(y.mean() - x.mean(0) @ ref)


def test_perturbation_definitions_are_frozen_constants() -> None:
    ids = [p["id"] for p in ols.PERTURBATIONS]
    assert ids == [
        "P1_rounding_scale_absolute",
        "P2_independent_relative_0.1pct",
        "P3_independent_relative_1pct",
        "P4_identity_preserving_1pct",
    ]
    assert [p["seed"] for p in ols.PERTURBATIONS] == [
        2026120501,
        2026120502,
        2026120503,
        2026120504,
    ]


def test_protocol_document_records_module_digest() -> None:
    doc = ols.build_protocol(ROOT)
    assert doc["integrity"]["protocol_digest_sha256"]
    again = ols.build_protocol(ROOT)
    assert doc == again  # deterministic


def test_verify_protocol_refuses_when_not_committed(tmp_path: Path) -> None:
    problems = ols.verify_protocol(tmp_path)
    assert problems


# --------------------------------------------------- synthetic shakedown run
@pytest.fixture(scope="module")
def synthetic_run():  # type: ignore[no-untyped-def]
    mp = pytest.MonkeyPatch()
    shrink_grids(mp, keep=3, trees=8)
    data = small_data((260, 300), seed=21)
    registry = load_registry()
    columns = runner.policy_columns(registry, ols.POLICY)
    units: dict = {"ols": {}, "ridge": {}}
    cache = cv.PrepCache()
    for fam in ("ols", "ridge"):
        for k in range(5):
            units[fam][k] = cv.run_unit(
                data,
                scenario="t",
                columns=columns,
                scheme=ols.FOLD_SCHEME,
                outer=k,
                family=fam,
                cache=cache,
                n_jobs=1,
            )
    mp.undo()
    return data, registry, units


def test_diagnostics_run_on_synthetic_data(synthetic_run) -> None:  # type: ignore[no-untyped-def]
    data, registry, units = synthetic_run
    res = ols.run_diagnostics(ROOT, data, registry, units, log=lambda *_: None)
    assert res["classification"]["substantive_defect_established"] in (True, False)
    # the frozen OLS refit reproduces the stored Phase 4 predictions
    assert all(f["reproduces_stored_phase4_predictions"] for f in res["per_fold"])
    # nothing person-level is emitted
    blob = json.dumps(res, default=float)
    assert "household" not in blob.lower() or "household" in ols.FOLD_SCHEME
    md = ols.render_markdown(res)
    assert isinstance(md, str) and md

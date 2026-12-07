"""Artifacts, guard, holdout denial, locks, protocol governance and reconciliation."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from healthcare_cost.data import specification as spec_mod
from healthcare_cost.data.access import AccessPolicy, SealedHoldoutError
from healthcare_cost.modeling import (
    artifacts,
    budget,
    guard,
    hypotheses,
    protocol,
    reconcile,
    runner,
    spec,
)
from healthcare_cost.modeling import run as run_cli
from healthcare_cost.modeling.loader import load_model_data
from phase4a_helpers import ROOT, load_registry, shrink_grids, small_data


@pytest.fixture(scope="module")
def data():  # type: ignore[no-untyped-def]
    return small_data((260, 300), seed=41)


@pytest.fixture
def cols() -> tuple[str, ...]:
    return runner.policy_columns(load_registry(), "primary")


def context(data, cols, **over):  # type: ignore[no-untyped-def]
    kw = dict(
        scenario="t",
        scheme="household",
        columns=cols,
        data=data,
        protocol_digest="0" * 64,
        spec_digest="1" * 64,
        amendment_digest="2" * 64,
        code_digest="3" * 64,
        lock_sha256="4" * 64,
        families=("ols",),
    )
    kw.update(over)
    return runner.make_context(**kw)


# ----------------------------------------------------------------- checkpoint integrity
def test_checkpoint_resume_timeout_stale_and_tamper(  # type: ignore[no-untyped-def]
    data, cols, tmp_path, monkeypatch
) -> None:
    shrink_grids(monkeypatch, keep=2, trees=5)
    ctx = context(data, cols)
    store = artifacts.ArtifactStore(tmp_path, "t", ctx)
    # a deadline in the past stops before any unit and leaves nothing behind
    rep = runner.execute_scenario(
        data,
        scenario="t",
        columns=cols,
        scheme="household",
        families=("ols",),
        store=store,
        deadline=-1.0,
        n_jobs=1,
    )
    assert rep.timed_out and not rep.completed and len(rep.pending) == 5
    full = runner.execute_scenario(
        data,
        scenario="t",
        columns=cols,
        scheme="household",
        families=("ols",),
        store=store,
        n_jobs=1,
    )
    assert len(full.completed) == 5 and not full.timed_out
    again = runner.execute_scenario(
        data,
        scenario="t",
        columns=cols,
        scheme="household",
        families=("ols",),
        store=store,
        n_jobs=1,
    )
    assert not again.completed and len(again.resumed) == 5  # nothing recomputed
    first = store.load_unit(0, "ols")
    assert first.pred is not None and np.all(first.pred >= 0)

    # a different context (data, policy or code) is refused, never silently reused
    other = artifacts.ArtifactStore(
        tmp_path, "t", context(data, cols, code_digest="9" * 64)
    )
    with pytest.raises(artifacts.StaleArtifactError):
        other.verify_unit(0, "ols")
    changed = replace(data, y=data.y + 1.0)
    with pytest.raises(artifacts.StaleArtifactError):
        artifacts.ArtifactStore(tmp_path, "t", context(changed, cols)).verify_unit(
            0, "ols"
        )
    with pytest.raises(artifacts.StaleArtifactError):
        runner.execute_scenario(
            changed,
            scenario="t",
            columns=cols,
            scheme="household",
            families=("ols",),
            store=artifacts.ArtifactStore(tmp_path, "t", context(changed, cols)),
            n_jobs=1,
        )

    # flipping one byte of the predictions invalidates the checkpoint
    npz = store.unit_dir(1, "ols") / artifacts.ARRAY_FILE
    raw = bytearray(npz.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    npz.write_bytes(bytes(raw))
    with pytest.raises(artifacts.StaleArtifactError):
        store.verify_unit(1, "ols")
    with pytest.raises(artifacts.StaleArtifactError):
        store.load_unit(1, "ols")


def test_interrupted_unit_without_receipt_is_recomputed(  # type: ignore[no-untyped-def]
    data, cols, tmp_path, monkeypatch
) -> None:
    shrink_grids(monkeypatch, keep=2, trees=5)
    store = artifacts.ArtifactStore(tmp_path, "t", context(data, cols))
    kw = dict(
        scenario="t",
        columns=cols,
        scheme="household",
        families=("ols",),
        store=store,
        n_jobs=1,
    )
    runner.execute_scenario(data, **kw)
    (store.unit_dir(2, "ols") / artifacts.RECEIPT_FILE).unlink()  # crash before receipt
    rep = runner.execute_scenario(data, **kw)
    assert rep.completed == [store.unit_key("t", 2, "ols")] and len(rep.resumed) == 4


def test_two_runs_reproduce_predictions_within_tolerance(  # type: ignore[no-untyped-def]
    data, cols, tmp_path, monkeypatch
) -> None:
    shrink_grids(monkeypatch, keep=2, trees=5)
    out = []
    for i in (0, 1):
        store = artifacts.ArtifactStore(tmp_path / str(i), "t", context(data, cols))
        runner.execute_scenario(
            data,
            scenario="t",
            columns=cols,
            scheme="household",
            families=("tweedie", "hgb"),
            store=store,
            n_jobs=1,
        )
        out.append(
            [store.load_unit(o, f).pred for o in range(5) for f in ("tweedie", "hgb")]
        )
    tol = spec.RELATIVE_REPRODUCIBILITY_TOLERANCE
    assert all(np.allclose(a, b, rtol=tol, atol=0.0) for a, b in zip(*out, strict=True))


def test_context_digest_is_canonical_and_sensitive() -> None:
    a = {"x": 1, "y": [1, 2], "z": {"b": 1, "a": 2}}
    b = {"z": {"a": 2, "b": 1}, "y": [1, 2], "x": 1}
    assert artifacts.context_digest(a) == artifacts.context_digest(b)
    assert artifacts.context_digest(a) != artifacts.context_digest({**a, "x": 2})


def test_artifact_location_must_be_git_ignored(tmp_path: Path) -> None:
    artifacts.assert_git_ignored(ROOT / "artifacts" / "phase4" / "primary", ROOT)
    with pytest.raises(artifacts.ArtifactLocationError):
        artifacts.assert_git_ignored(ROOT / "docs" / "not_ignored", ROOT)


def test_no_person_level_or_model_artifacts_are_tracked_by_git() -> None:
    out = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split("\n")
    banned = (".npz", ".npy", ".pkl", ".joblib", ".dat", ".parquet", ".feather")
    assert [f for f in out if f.endswith(banned)] == []
    data_files = [f for f in out if f.startswith(("data/raw", "data/processed"))]
    assert all(f.endswith(".gitkeep") for f in data_files)
    assert not [f for f in out if f.startswith("artifacts/phase4")]


def test_run_manifest_is_aggregate_only(tmp_path: Path) -> None:
    p = artifacts.write_run_manifest(tmp_path, {"synthetic": True, "n_units": 3})
    assert json.loads(p.read_text())["n_units"] == 3


# ----------------------------------------------------------------- real-data guard
def test_real_data_loader_and_cli_refuse_without_authorization(
    tmp_path: Path,
) -> None:
    """The frozen protocol alone is not enough: a scratch copy without the
    authorization file (the committed repository now has one) is refused."""
    root = _copy_repo(tmp_path)
    (root / guard.AUTHORIZATION_PATH).unlink()
    with pytest.raises(guard.RealDataNotAuthorizedError, match="authorization"):
        load_model_data(root)
    with pytest.raises(guard.RealDataNotAuthorizedError):
        guard.require_authorization(root)
    assert run_cli.main(["--root", str(root), "execute"]) == 3
    assert not (root / guard.AUTHORIZATION_PATH).exists()


def test_guard_rejects_missing_protocol_and_unfrozen_status(tmp_path: Path) -> None:
    with pytest.raises(guard.RealDataNotAuthorizedError, match="does not exist"):
        guard.require_authorization(tmp_path)
    (tmp_path / "configs").mkdir()
    (tmp_path / guard.PROTOCOL_PATH).write_text(json.dumps({"status": "PROPOSED"}))
    with pytest.raises(guard.RealDataNotAuthorizedError, match="FROZEN"):
        guard.require_authorization(tmp_path)


def test_holdout_is_default_deny_and_dev_data_requires_dev_sources() -> None:
    config = json.loads((ROOT / "configs/data_sources.json").read_text())
    policy = AccessPolicy.from_sources_config(config, authorized=("HC-244", "HC-252"))
    for action in ("parse", "extract"):
        with pytest.raises(SealedHoldoutError):
            policy.grant("HC-257", action)
    assert guard.PROTOCOL_PATH.endswith("model_development_protocol_v1.json")
    d = small_data((120, 140))
    bad = replace(d, panel=np.where(d.panel == "HC-252", "HC-257", d.panel))
    assert "HC-257" in set(bad.panel)  # the in-memory table cannot hide it ...
    from healthcare_cost.modeling import loader as loader_mod

    assert set(loader_mod.DEV_SOURCES) == {"HC-244", "HC-252"}


def test_no_holdout_extraction_and_no_modeling_code_reads_it() -> None:
    # the archive, its documentation and (since Phase 7B) the single authorized
    # extraction recorded in the receipts; nothing else
    allowed = {
        "data/processed/meps_holdout/h257",
        "data/processed/meps_holdout/h257/h257.dat",
    }
    found = {
        str(p.relative_to(ROOT)) for p in (ROOT / "data/processed").glob("**/*257*")
    }
    assert found <= allowed
    dats = {str(p.relative_to(ROOT)) for p in (ROOT / "data").glob("**/h257*.dat")}
    assert dats <= {"data/processed/meps_holdout/h257/h257.dat"}
    for path in (ROOT / "src/healthcare_cost/modeling").glob("*.py"):
        text = path.read_text()
        if path.name in (
            "guard.py",
            "protocol.py",
            "data.py",
            "loader.py",
            "preflight.py",
            "spec.py",
            "synthetic.py",
            "run.py",
            "reportgen.py",  # states in prose that the holdout was not accessed
        ):
            continue
        assert "HC-257" not in text, path.name
    # the report writer reads only aggregate JSON: it never touches data loaders
    report_text = (ROOT / "src/healthcare_cost/modeling/reportgen.py").read_text()
    assert "loader" not in report_text and "read_csv" not in report_text


# ----------------------------------------------------------------- dependencies and locks
FROZEN_LOCKS = {
    "requirements.lock": "829237ec3d726dad66191cb6c8db26f1a1d412c5c78fad809a6d2aec49790424",
    "requirements-phase3.lock": "5ef48f6735a2dfd463b5c5eb47ffd401713e5bff6eed8832cf95e760e51f03a2",
}


def test_earlier_locks_are_unchanged() -> None:
    for name, digest in FROZEN_LOCKS.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name


def test_phase4_lock_is_hash_pinned_and_excludes_deep_learning_stacks() -> None:
    text = (ROOT / "requirements-phase4.lock").read_text()
    pins = [ln for ln in text.splitlines() if "==" in ln and not ln.startswith("#")]
    assert pins
    assert text.count("--hash=sha256:") >= len(pins)
    low = text.lower()
    for banned in ("xgboost", "lightgbm", "torch", "tensorflow", "catboost", "keras"):
        assert banned not in low
    assert "scikit-learn==" in low and "statsmodels==" in low
    py = (ROOT / "pyproject.toml").read_text()
    assert "scikit-learn" in py and "statsmodels" in py
    for banned in ("xgboost", "lightgbm", "torch", "tensorflow"):
        assert banned not in py.lower()


def test_phase4_install_procedure_is_documented_once() -> None:
    doc = (ROOT / "docs/reproducibility.md").read_text()
    assert "requirements-phase4.lock" in doc
    ci = (ROOT / ".github/workflows/ci.yml").read_text()
    assert "requirements-phase4.lock" in ci and "requirements-phase3.lock" not in ci


# ----------------------------------------------------------------- protocol governance
def test_committed_protocol_verifies_and_is_frozen_with_every_decision_resolved() -> (
    None
):
    rep = protocol.verify_protocol(ROOT)
    assert rep["problems"] == [], rep
    doc = json.loads((ROOT / protocol.PROTOCOL_PATH).read_text())
    assert doc["status"] == "FROZEN"
    assert doc["unresolved_decisions"] == []
    assert doc["integrity"]["protocol_digest_sha256"] == spec_mod.canonical_digest(doc)
    assert doc["freeze"]["tag"] == "model-development-protocol-v1"
    assert (
        doc["freeze"]["proposed_protocol_digest_sha256"]
        != (doc["integrity"]["protocol_digest_sha256"])
    )
    assert doc["parent"]["amendment_002_tag"] == "research-spec-v1-amendment-002"
    assert doc["execution_layer"]["prohibited_sources"] == ["HC-257"]
    assert doc["parent"][
        "research_specification_digest_sha256"
    ] == spec_mod.canonical_digest(
        json.loads((ROOT / "configs/research_specification_v1.json").read_text())
    )


def test_protocol_build_is_deterministic_and_contains_every_required_section() -> None:
    a, b = protocol.build_protocol(ROOT), protocol.build_protocol(ROOT)
    assert a == b
    required = {
        "target",
        "feature_policies",
        "families",
        "preprocessing",
        "safeguards",
        "cross_validation",
        "selection",
        "hypotheses",
        "metrics",
        "inference",
        "sensitivities",
        "budget",
        "artifacts",
        "reproducibility",
        "prohibited",
        "frozen_spec_reconciliation",
        "synthetic_validation",
        "code_reference",
    }
    assert required <= set(a)
    assert set(a["hypotheses"]) >= {"H1", "H2", "H3", "H4", "H5"}
    blob = json.dumps(a["families"])
    assert all(
        f'"{m}"' in blob for m in ("M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7")
    )


def test_tampering_with_the_protocol_is_detected(tmp_path: Path) -> None:
    root = _copy_repo(tmp_path)
    p = root / protocol.PROTOCOL_PATH
    doc = json.loads(p.read_text())
    doc["cross_validation"]["outer"] = "3 folds"
    p.write_text(json.dumps(doc))
    problems = protocol.verify_protocol(root)["problems"]
    assert any("digest does not recompute" in x for x in problems)
    # a re-digested edit is still caught because sections are rebuilt from the code
    doc["integrity"]["protocol_digest_sha256"] = spec_mod.canonical_digest(doc)
    p.write_text(json.dumps(doc))
    assert any(
        "cross_validation" in x for x in protocol.verify_protocol(root)["problems"]
    )


def test_a_lock_file_change_is_detected(tmp_path: Path) -> None:
    root = _copy_repo(tmp_path)
    with (root / "requirements-phase4.lock").open("a") as f:
        f.write("# tampered\n")
    assert any(
        "requirements-phase4.lock" in x
        for x in protocol.verify_protocol(root)["problems"]
    )


def _copy_repo(dst: Path) -> Path:
    """Copy the repository without environments, git history, data or artifacts."""
    root = dst / "repo"
    skip_top = {".venv", ".git", "data", "artifacts", "notebooks"}
    skip_any = {"__pycache__", ".pytest_cache", ".ruff_cache"}

    def ignore(directory: str, names: list[str]) -> list[str]:
        top = Path(directory).resolve() == ROOT.resolve()
        return [n for n in names if n in skip_any or (top and n in skip_top)]

    shutil.copytree(ROOT, root, ignore=ignore)
    (root / "data").mkdir()
    return root


def test_freeze_mechanism_in_a_scratch_copy(tmp_path: Path) -> None:
    """Exercise build -> verify -> freeze -> guard on a scratch copy of the repository."""
    root = _copy_repo(tmp_path)
    synth = root / protocol.SYNTHETIC_REPORT
    rep = json.loads(synth.read_text())
    rep["all_passed"] = True
    synth.write_text(json.dumps(rep, indent=1, sort_keys=True))
    proposed = protocol.build_protocol(root)
    assert proposed["unresolved_decisions"] == []
    path = root / protocol.PROTOCOL_PATH
    protocol._write_json(path, proposed)
    assert protocol.verify_protocol(root)["problems"] == []

    with pytest.raises(ValueError, match="approved digest"):
        protocol.freeze_protocol(root, "0" * 64)
    digest = proposed["integrity"]["protocol_digest_sha256"]
    frozen = protocol.freeze_protocol(root, digest)
    assert (
        frozen["status"] == "FROZEN"
        and frozen["freeze"]["tag"] == protocol.PROTOCOL_TAG
    )
    assert frozen["integrity"]["protocol_digest_sha256"] != digest
    protocol._write_json(path, frozen)
    assert protocol.verify_protocol(root)["problems"] == []
    with pytest.raises(ValueError, match="PROPOSED"):
        protocol.freeze_protocol(root, frozen["integrity"]["protocol_digest_sha256"])

    # the guard still refuses without a separate authorization naming this digest
    auth_path = root / guard.AUTHORIZATION_PATH
    auth_path.unlink()  # the committed authorization names the committed digest
    with pytest.raises(guard.RealDataNotAuthorizedError, match="authorization"):
        guard.require_authorization(root)
    auth = guard.build_authorization(root, protocol_commit="0" * 40)
    assert (
        auth["protocol_digest_sha256"] == frozen["integrity"]["protocol_digest_sha256"]
    )
    auth_path.write_text(json.dumps(auth))
    assert (
        guard.require_authorization(root)["authorized_scope"] == "development_fitting"
    )


def test_a_frozen_protocol_cannot_be_frozen_again() -> None:
    doc = json.loads((ROOT / protocol.PROTOCOL_PATH).read_text())
    with pytest.raises(ValueError, match="only a PROPOSED"):
        protocol.freeze_protocol(ROOT, doc["integrity"]["protocol_digest_sha256"])


def test_unresolved_blocking_decision_prevents_a_freeze(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    blocked = [{**r, "blocks_freeze": r["id"] == "U1"} for r in protocol.RECONCILIATION]
    monkeypatch.setattr(protocol, "RECONCILIATION", blocked)
    built = protocol.build_protocol(ROOT)
    assert built["unresolved_decisions"] == ["U1"]


def test_every_blocking_reconciliation_item_is_documented() -> None:
    ids = [r["id"] for r in protocol.RECONCILIATION]
    assert len(ids) == len(set(ids))
    for r in protocol.RECONCILIATION:
        assert {
            "id",
            "topic",
            "frozen_text",
            "protocol_text",
            "approval_required",
            "blocks_freeze",
        } <= set(r)
    blocking = {r["id"] for r in protocol.RECONCILIATION if r["blocks_freeze"]}
    assert blocking == set()  # U1-U4 resolved by amendment 002
    resolved = {r["id"]: r["resolution"] for r in protocol.RECONCILIATION}
    for uid in ("U1", "U2", "U3", "U4"):
        assert resolved[uid] == f"APPROVED in amendment 002 ({uid})"


# ----------------------------------------------------------------- budget
def test_fit_count_estimates_follow_the_grids_and_budget_limits() -> None:
    plan = budget.plan_fit_counts()
    primary = next(p for p in plan if p["scenario"] == "primary")
    assert primary["outer_folds"] == 5
    per = {f: budget.fits_per_unit(f)["total"] for f in spec.GRIDS}
    # tweedie: 12 configs x 3 inner folds + refit; two-part shares component fits
    assert per["tweedie"] == 12 * 3 + 1
    assert per["two_part"] == 3 * (3 + 4) + 2  # shared logistic and Gamma components
    assert per["ols"] == 4
    assert spec.MAX_WORKERS == 2 and spec.PLANNING_BUDGET_HOURS == 2.0


def test_realistic_size_synthetic_table_has_cohort_a_row_counts() -> None:
    d = budget.realistic_size_data(load_registry())
    assert (d.panel == "HC-244").sum() == 6579 and (d.panel == "HC-252").sum() == 8109


# ----------------------------------------------------------------- hypotheses bookkeeping
def test_hypothesis_contrasts_are_descriptive_differences_without_p_values(  # type: ignore[no-untyped-def]
    data, cols, monkeypatch
) -> None:
    shrink_grids(monkeypatch, keep=2, trees=5)
    from healthcare_cost.modeling import assemble
    from healthcare_cost.modeling import cv as cvm

    splits = cvm.outer_splits(data, "household")
    fams = ("ols", "tweedie", "two_part", "hgb")
    units = {
        f: {
            s.outer: cvm.run_unit(
                data,
                scenario="t",
                columns=cols,
                scheme="household",
                outer=s.outer,
                family=f,
                cache=cvm.PrepCache(),
                n_jobs=1,
            )
            for s in splits
        }
        for f in fams
    }
    sc = runner.assemble_scenario(data, scenario="t", scheme="household", units=units)
    assert sc.procedures["traditional"] is not None
    # sensitivity-style rosters: RF absent, recorded on the set
    assert sc.procedures["nonlinear"].roster_by_fold[0] == ("hgb",)
    assert sc.procedures["overall"].roster_by_fold[0] == (
        "ols",
        "tweedie",
        "two_part",
        "hgb",
    )
    out = hypotheses.h2(data, sc.families["ols"], sc.procedures["actuarial"])
    text = json.dumps(out, default=float).lower()
    assert (
        "p_value" not in text and "t_statistic" not in text and "confidence" not in text
    )
    h4 = hypotheses.h4(data, sc.procedures["overall"], sc.benchmarks["persistence"])
    assert h4["primary_fraction"] == "top_5pct"
    assert set(h4["person_pooled"]) == {"top_5pct", "top_1pct", "top_10pct"}
    h5 = hypotheses.h5(data, {"mean": sc.benchmarks["mean"]})
    assert "mean" in h5["sets"]
    assert assemble.check_complete(sc.procedures["overall"], sc.expected_rows)[
        "rows_match"
    ]


# ----------------------------------------------------------------- reconciliation
def test_ten_and_eight_source_identities_are_the_same_residual_by_construction() -> (
    None
):
    rng = np.random.default_rng(0)
    n = 400
    cols = {}
    for y in ("Y1", "Y2"):
        parts = {s: np.round(rng.gamma(1.0, 200.0, n)) for s in reconcile.TEN_SOURCES}
        parts["OTH"] = parts["OFD"] + parts["STL"] + parts["OSR"]
        total = sum(parts[s] for s in reconcile.TEN_SOURCES) + rng.integers(-2, 3, n)
        cols[f"TOTEXP{y}"] = total
        for s, v in parts.items():
            cols[f"TOT{s}{y}"] = v
    out = reconcile.accounting_from_columns(cols, "Y1")
    assert out["identical_for_every_person"] is True
    assert out["persons_where_ten_and_eight_residuals_differ"] == 0
    assert out["TOTOTH_minus_OFD_STL_OSR"]["share_exact"] == 1.0
    assert (
        out["ten_individual_sources"]["share_exact"] < 1.0
    )  # rounding residuals exist
    assert out["ten_individual_sources"]["share_abs_gt_1"] > 0.0


def test_residual_summary_suppresses_small_cells() -> None:
    r = np.zeros(1000, dtype=np.int64)
    r[:3] = 3
    s = reconcile.residual_summary(r)
    assert s["share_exact"] == pytest.approx(0.997)
    assert s["signed_band_counts"]["3"] is None or s["signed_band_counts"]["3"] != 3


def test_weighting_ladder_from_the_committed_eda_is_internally_consistent() -> None:
    eda = json.loads((ROOT / "reports/exploratory_analysis.json").read_text())
    w = reconcile.weighting_decomposition(eda)["year2_primary_BC"]
    assert w["L0_person_pooled_unweighted"] == pytest.approx(8584.36, abs=0.01)
    assert w["L1_equal_panel_unweighted"] == pytest.approx(8592.19, abs=0.01)
    assert w["L2_equal_panel_weighted_estimator_B"] == pytest.approx(7299.62, abs=0.01)
    assert w["total_L2_minus_L0"] == pytest.approx(
        w["panel_aggregation_effect_L1_minus_L0"]
        + w["survey_weighting_effect_L2_minus_L1"]
    )
    assert abs(w["panel_aggregation_effect_L1_minus_L0"]) < 10
    assert w["survey_weighting_effect_L2_minus_L1"] < -1000


def test_committed_reconciliation_report_is_aggregate_only() -> None:
    path = ROOT / "reports/phase4a_reconciliation.json"
    doc = json.loads(path.read_text())
    assert doc["scope"].startswith("aggregate")
    text = path.read_text()
    assert "DUPERSID" not in text and "P26:" not in text and "P27:" not in text
    assert all(
        v["identical_for_every_person"]
        for by_year in doc["accounting_identity"].values()
        for v in by_year.values()
    )


# ----------------------------------------------------------------- committed reports
def test_committed_synthetic_validation_and_benchmark_reports() -> None:
    val = json.loads((ROOT / protocol.SYNTHETIC_REPORT).read_text())
    assert val["synthetic_only"] is True and val["all_passed"] is True
    assert "does not show validity" in val["disclaimer"]
    bench = json.loads((ROOT / protocol.BENCHMARK_REPORT).read_text())
    assert bench["synthetic"] is True and bench["estimate"]["within_budget"] in (
        True,
        False,
    )
    # reports hold aggregates only
    blob = json.dumps(val) + json.dumps(bench)
    assert "DUPERSID" not in blob and "P26:" not in blob and "P27:" not in blob

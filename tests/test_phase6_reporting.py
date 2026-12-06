"""Phase 6 executor-layer tests: store integrity, guard, governance verifiers, rerun
comparison, report disclosure, deterministic rendering and report regeneration."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest

from healthcare_cost.analysis import disclosure
from healthcare_cost.financial_risk import (
    guard,
    protocol,
    render,
    report,
    rerun_check,
    spec,
)
from healthcare_cost.financial_risk.store import (
    FinancialRiskStore,
    UnitExistsError,
    safe_name,
    to_plain,
)
from healthcare_cost.governance import current_state
from healthcare_cost.modeling.artifacts import StaleArtifactError

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / report.REPORT_JSON
CONTEXT = {"unit_schema": spec.UNIT_SCHEMA, "dataset_digest": "d" * 64}


def _doc() -> dict:
    if not REPORT.is_file():
        pytest.skip("reports/financial_risk.json not generated")
    return json.loads(REPORT.read_text("ascii"))


# ---------------------------------------------------------------------------- store
def test_store_round_trip_and_never_overwrites(tmp_path: Path) -> None:
    store = FinancialRiskStore(tmp_path, CONTEXT)
    arrays = {"S_base": np.arange(10.0)}
    store.write_unit("sim|X|indep|N10", {"kind": "sim", "value": 1.5}, arrays)
    rec, got = store.load_unit("sim|X|indep|N10")
    assert rec["value"] == 1.5 and rec["unit"] == "sim|X|indep|N10"
    assert np.array_equal(got["S_base"], arrays["S_base"])
    with pytest.raises(UnitExistsError):
        store.write_unit("sim|X|indep|N10", {"kind": "sim"})
    assert "|" not in safe_name("sim|X|indep|N10")


def test_store_detects_tampering_missing_receipt_and_stale_context(
    tmp_path: Path,
) -> None:
    store = FinancialRiskStore(tmp_path, CONTEXT)
    store.write_unit("u", {"a": 1}, {"S": np.ones(4)})
    d = store.unit_dir("u")
    # a different run context (e.g. other protocol or dataset digest) is stale
    other = FinancialRiskStore(tmp_path, {**CONTEXT, "dataset_digest": "e" * 64})
    with pytest.raises(StaleArtifactError):
        other.verify_unit("u")
    # altered series
    np.savez(d / "series.npz", S=np.zeros(4))
    with pytest.raises(StaleArtifactError):
        store.verify_unit("u")
    # no receipt means incomplete
    store2 = FinancialRiskStore(tmp_path / "b", CONTEXT)
    store2.write_unit("v", {"a": 1})
    (store2.unit_dir("v") / "receipt.json").unlink()
    assert not store2.has_receipt("v")
    with pytest.raises(StaleArtifactError):
        store2.verify_unit("v")


def test_to_plain_is_json_safe() -> None:
    out = to_plain({"a": np.float64(1.5), "b": np.arange(3), "c": (1, 2), 3: "x"})
    json.dumps(out)
    assert out["b"] == [0, 1, 2]


# ---------------------------------------------------------------------------- guard
def test_guard_accepts_current_authorization_and_scope() -> None:
    auth = guard.require_authorization(ROOT)
    assert auth["opens_holdout"] is False
    assert "HC-257" in auth["prohibited_sources"]
    assert "HC-257" not in auth["authorized_sources"]
    for analysis in auth["authorized_analyses"]:
        guard.require_analysis(auth, analysis=analysis)
    with pytest.raises(guard.UnauthorizedScopeError):
        guard.require_analysis(auth, analysis="final_holdout_evaluation")


def test_guard_refuses_a_repository_without_the_frozen_chain(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    # a repository without the protocol cannot be authorized
    with pytest.raises(Exception):  # noqa: B017 - any refusal is acceptable here
        guard.require_authorization(root)


# --------------------------------------------------------------- governance verifiers
def test_protocol_verifies_and_is_frozen() -> None:
    assert protocol.verify_protocol(ROOT, check_git=False) == []
    doc = json.loads((ROOT / spec.PROTOCOL_PATH).read_text("utf-8"))
    assert doc["status"] == "FROZEN"
    assert doc["integrity"]["protocol_digest_sha256"]


def test_protocol_digest_detects_edit(tmp_path: Path) -> None:
    doc = json.loads((ROOT / spec.PROTOCOL_PATH).read_text("utf-8"))
    from healthcare_cost.data import specification as spec_mod

    assert spec_mod.canonical_digest(doc) == doc["integrity"]["protocol_digest_sha256"]
    edited = copy.deepcopy(doc)
    edited["monte_carlo"]["min_replications"] = 1
    assert (
        spec_mod.canonical_digest(edited) != doc["integrity"]["protocol_digest_sha256"]
    )


def test_current_state_verifier_passes_and_names_the_authorized_tag() -> None:
    rep = current_state.verify_current_state(ROOT)
    assert rep.ok, [c.name for c in rep.failures()]
    registry = json.loads((ROOT / current_state.REGISTRY_PATH).read_text("utf-8"))
    assert spec.TAG in json.dumps(registry)


def test_holdout_access_is_denied_by_default() -> None:
    from healthcare_cost.data.access import PURPOSES, AccessPolicy, SealedHoldoutError

    cfg = json.loads((ROOT / "configs/data_sources.json").read_text("utf-8"))
    with pytest.raises(SealedHoldoutError):
        AccessPolicy.from_sources_config(cfg, authorized=["HC-257"])
    policy = AccessPolicy.from_sources_config(cfg, authorized=["HC-244", "HC-252"])
    for purpose in PURPOSES:
        with pytest.raises(SealedHoldoutError):
            policy.grant("HC-257", purpose)


# ------------------------------------------------------------------ rerun comparison
def test_compare_ignores_timing_and_flags_numeric_differences() -> None:
    a = {"seconds": 1.0, "x": [1.0, 2.0, {"y": 3.0}], "z": "s", "b": True, "n": None}
    b = {"seconds": 99.0, "x": [1.0, 2.0, {"y": 3.0}], "z": "s", "b": True, "n": None}
    assert rerun_check.compare(a, b, 1e-12) == (0.0, [])
    b["x"][2]["y"] = 3.0 * (1 + 1e-9)
    worst, bad = rerun_check.compare(a, b, 1e-12)
    assert 5e-10 < worst < 2e-9 and bad and "/x[2]/y" in bad[0]
    assert rerun_check.compare(a, b, 1e-6)[1] == []


def test_compare_flags_structure_and_type_differences() -> None:
    assert rerun_check.compare({"a": 1}, {"a": 1, "b": 2}, 1e-12)[1]
    assert rerun_check.compare([1.0], [1.0, 2.0], 1e-12)[0] == math.inf
    assert rerun_check.compare({"a": True}, {"a": False}, 1e-12)[0] == math.inf
    assert rerun_check.compare({"a": "x"}, {"a": "y"}, 1e-12)[0] == math.inf


def test_compare_arrays_detects_one_changed_element() -> None:
    x = {"S": np.linspace(1.0, 2.0, 1000)}
    y = {"S": x["S"].copy()}
    assert rerun_check.compare_arrays(x, y, 1e-12) == (0.0, [])
    y["S"][500] *= 1 + 1e-6
    worst, bad = rerun_check.compare_arrays(x, y, 1e-12)
    assert worst > 1e-7 and bad
    assert rerun_check.compare_arrays(x, {"T": y["S"]}, 1e-12)[0] == math.inf
    assert rerun_check.compare_arrays(x, {"S": y["S"][:10]}, 1e-12)[0] == math.inf


def test_rerun_subset_is_predeclared_and_valid() -> None:
    ids = {u["id"] for u in spec.unit_matrix()}
    for item in rerun_check.SUBSET:
        if item.startswith("sim|"):
            assert item[4:] in ids
    assert len(set(rerun_check.SUBSET)) == len(rerun_check.SUBSET)
    assert rerun_check.TOLERANCE_SAME_MACHINE < rerun_check.TOLERANCE_CROSS_PLATFORM


def test_stored_rerun_report_passed_with_strict_tolerance() -> None:
    path = ROOT / report.RERUN_JSON
    if not path.is_file():
        pytest.skip("independent rerun not generated")
    rr = json.loads(path.read_text("ascii"))
    assert rr["passed"] and rr["tolerance_relative"] <= 1e-12
    assert set(rr["subset"]) == set(rerun_check.SUBSET)
    assert not rr["failed_units_in_rerun"]


# ---------------------------------------------------------------- report primitives
def test_sd_mc_se_matches_theory_for_normal_data() -> None:
    rng = np.random.default_rng(3)
    s = rng.normal(100.0, 5.0, 20_000)
    se = report._sd_mc_se(s)
    # theoretical SE of the SD for a normal sample: sd / sqrt(2 n)
    assert se == pytest.approx(5.0 / math.sqrt(2 * s.size), rel=0.35)


def test_curves_are_monotone_and_bounded() -> None:
    rng = np.random.default_rng(1)
    s = rng.lognormal(0.0, 0.5, 5000)
    c = report._curves(s, float(s.mean()))
    assert all(a <= b for a, b in zip(c["quantiles"], c["quantiles"][1:], strict=False))
    assert all(
        a >= b for a, b in zip(c["exceedance"], c["exceedance"][1:], strict=False)
    )
    assert 0.0 <= min(c["exceedance"]) and max(c["exceedance"]) <= 1.0
    assert max(c["quantile_levels"]) <= 0.99  # never above the 99th percentile


def test_write_json_refuses_a_report_that_fails_disclosure(tmp_path: Path) -> None:
    bad = {"a": {"person_level_record": 1, "n_cases": 3}}
    assert disclosure.audit_report(bad)
    with pytest.raises(report.DisclosureError):
        report.write_json(tmp_path, bad)
    assert not (tmp_path / report.REPORT_JSON).exists()


# ------------------------------------------------------ committed report properties
def test_committed_report_is_disclosure_clean_and_complete() -> None:
    doc = _doc()
    assert disclosure.audit_report(doc) == []
    ex = doc["execution"]
    assert ex["core_units_completed"] == ex["core_units"] == 30
    assert not ex["failed_units"] and ex["manifest_chain"]["ok"]
    assert all(p["convergence_met"] for p in doc["monte_carlo_precision"])
    assert all(p["replications"] >= spec.MIN_REPS for p in doc["monte_carlo_precision"])
    assert all(
        abs(p["mean_z_vs_analytic"]) < spec.ANALYTIC_MEAN_Z
        for p in doc["monte_carlo_precision"]
    )
    # HC-257 is only ever named as sealed or prohibited
    text = json.dumps(doc)
    assert "HC-257" not in text or "sealed" in doc["status"]


def test_committed_report_core_matrix_and_roles() -> None:
    doc = _doc()
    for u in spec.core_units():
        assert u["id"] in doc["units"], u["id"]
    assert set(doc["model_roles"]["excluded"]) == set(spec.EXCLUDED_FROM_AGGREGATION)
    assert "D3_tweedie_cpg" in doc["model_roles"]["excluded"]
    # anchored constructions were not promoted
    for fam in ("D1", "D2"):
        for tgt in ("ols", "ridge"):
            a = doc["anchoring"]["families"][fam]["anchored"][tgt]["assessment"]
            assert a["all_passed"] is False


def test_aggregate_identity_and_ordering_in_committed_report() -> None:
    doc = _doc()
    for uid, r in doc["units"].items():
        assert r["var"]["0.99"] >= r["var"]["0.95"], uid
        assert r["es"]["0.99"] >= r["var"]["0.99"], uid
        assert r["es"]["0.95"] >= r["var"]["0.95"], uid
        att = r["individual_attachments"]
        assert (
            att["25000"]["per_person"]
            >= att["50000"]["per_person"]
            >= att["100000"]["per_person"]
            >= att["250000"]["per_person"]
        ), uid
    for uid, b in doc["budgets"].items():
        p = [b["model_implied"][k]["p_exceed"] for k in sorted(b["model_implied"])]
        assert p == sorted(p, reverse=True), uid  # larger margin, lower exceedance


def test_diversification_is_decreasing_in_relative_dispersion() -> None:
    doc = _doc()
    for key, seq in doc["diversification"].items():
        cv = [r["cv"] for r in seq]
        assert cv == sorted(cv, reverse=True), key


# -------------------------------------------------------------------- rendering
def test_markdown_is_deterministic_and_escapes_table_pipes() -> None:
    doc = _doc()
    a, b = render.render_markdown(doc), render.render_markdown(doc)
    assert a == b
    for line in a.splitlines():
        if line.startswith("| analysis"):
            assert "analysis\\|" in line
    assert render.md_table(["x"], [["a|b"]]).splitlines()[-1] == "| a\\|b |"
    assert "HC-257 is sealed" in a


def test_figures_are_twelve_deterministic_pngs(tmp_path: Path) -> None:
    doc = _doc()
    first = render.render_figures(doc, tmp_path / "one")
    second = render.render_figures(doc, tmp_path / "two")
    assert len(first) == len(render.FIGURES) == 12
    for f1, f2 in zip(first, second, strict=True):
        assert f1.name == f2.name
        h1 = hashlib.sha256(f1.read_bytes()).hexdigest()
        assert h1 == hashlib.sha256(f2.read_bytes()).hexdigest()
    committed = ROOT / report.FIGURE_DIR
    for f in first:
        assert (committed / f.name).is_file()


def test_notebook_is_a_clean_presentation_layer() -> None:
    nb = render.build_notebook()
    assert nb["nbformat"] == 4
    ids = [c["id"] for c in nb["cells"]]
    assert len(ids) == len(set(ids))
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            assert c["outputs"] == [] and c["execution_count"] is None
    src = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "financial_risk.json" in src and "np.random" not in src
    committed = ROOT / report.NOTEBOOK
    if committed.is_file():
        assert json.loads(committed.read_text("utf-8")) == nb


def test_render_all_matches_committed_markdown(tmp_path: Path) -> None:
    doc = _doc()
    work = tmp_path / "w"
    (work / "reports").mkdir(parents=True)
    shutil.copy(REPORT, work / report.REPORT_JSON)
    render.render_all(work, write=True)
    committed = ROOT / report.REPORT_MD
    if committed.is_file():
        assert (work / report.REPORT_MD).read_text("utf-8") == committed.read_text(
            "utf-8"
        )
    assert len(list((work / report.FIGURE_DIR).glob("fig14_*.png"))) == 12
    assert doc  # keep the fixture used


def test_interpretation_covers_required_topics() -> None:
    topics = set(render.interpretation(_doc()))
    for needed in (
        "diversification",
        "household_dependence",
        "budgets",
        "attachments",
        "tail_and_model_risk",
        "uncertainty_sources",
        "not_concluded",
    ):
        assert needed in topics


# ------------------------------------------------------------ regeneration from artifacts
def test_report_regenerates_identically_from_artifacts() -> None:
    base = ROOT / spec.RUNS_DIR / spec.DEFAULT_RUN_ID
    if not (base / "units").is_dir():
        pytest.skip("run artifacts are git-ignored and not present")
    fresh = report.compute(ROOT)
    assert json.dumps(fresh, sort_keys=True) == json.dumps(_doc(), sort_keys=True)

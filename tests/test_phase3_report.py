"""Phase 3: report assembly, determinism, disclosure, figures, markdown, protocol.

Everything here runs on synthetic panels; the committed real-data report is only
audited (never recomputed) when it exists.
"""

from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import synthetic_panels as sp
from healthcare_cost.analysis import disclosure as dz
from healthcare_cost.analysis import figures, markdown, protocol, report, run
from healthcare_cost.data import cohorts_amendment as ca
from healthcare_cost.data import dev_frame
from healthcare_cost.governance import amendment_approval as aa
from healthcare_cost.governance import spec_integrity as si

ROOT = Path(__file__).resolve().parents[1]
PROV = {"authorized_sources": ["HC-244", "HC-252"], "sealed_holdout_opened": False}


@pytest.fixture(scope="module")
def panels() -> dict[str, dev_frame.PanelFrame]:
    return sp.make_panels()


@pytest.fixture(scope="module")
def built(panels: dict[str, dev_frame.PanelFrame]) -> dict[str, Any]:
    return report.build_report(panels, sp.load_registry(), PROV)


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, allow_nan=False)


# ------------------------------------------------------------ determinism, audit
def test_report_is_deterministic(
    built: dict[str, Any], panels: dict[str, dev_frame.PanelFrame]
) -> None:
    again = report.build_report(panels, sp.load_registry(), PROV)
    assert canonical(built) == canonical(again)


def test_report_is_independent_of_row_order(
    built: dict[str, Any], panels: dict[str, dev_frame.PanelFrame]
) -> None:
    # a different compute order must give the same summaries up to float summation
    # order; ranking ties break by index, so only tie-free statistics are compared
    first, second = "HC-244", "HC-252"
    mean_a = built["sections"]["expenditure"]["year2_constant_2024"][first][
        "all_persons"
    ]["mean"]
    m = panels[first].mask(ca.COHORT_A)
    y2 = panels[first].outcomes["y2"].to_numpy()[m]
    assert mean_a == pytest.approx(float(y2[::-1].mean()), rel=1e-12)
    assert second in built["sections"]["expenditure"]["year2_constant_2024"]


def test_report_passes_the_disclosure_audit_and_is_json_clean(
    built: dict[str, Any],
) -> None:
    assert dz.audit_report(built) == []
    json.dumps(built, allow_nan=False)
    text = canonical(built).lower()
    for token in ("dupersid", '"duid', "maximum", "minimum", "person_level"):
        assert token not in text
    assert built["provenance"]["sealed_holdout_opened"] is False
    assert "H1-H4 untested" in built["status"]


def test_report_contains_no_raw_vector_of_person_values(
    built: dict[str, Any], panels: dict[str, dev_frame.PanelFrame]
) -> None:
    def longest_list(node: Any) -> int:
        if isinstance(node, list):
            return max([len(node), *(longest_list(v) for v in node)])
        if isinstance(node, dict):
            return max([0, *(longest_list(v) for v in node.values())])
        return 0

    biggest = min(len(p.ids) for p in panels.values())
    assert longest_list(built) < biggest // 5
    y2 = panels["HC-244"].outcomes["y2"].to_numpy()
    persons = {repr(float(v)) for v in y2[np.isfinite(y2)] if v >= 1000}
    tokens = set(re.findall(r"\d+\.\d+", canonical(built)))
    # exact person-level dollar amounts must not appear wholesale
    assert len(persons & tokens) < 0.05 * len(persons)


# ------------------------------------------------------ values vs recomputation
def test_sample_counts_equal_cohort_masks(
    built: dict[str, Any], panels: dict[str, dev_frame.PanelFrame]
) -> None:
    for sid, panel in panels.items():
        counts = built["sections"]["sample"]["panels"][sid]["cohort_counts"]
        assert counts["A"] == int(panel.mask(ca.COHORT_A).sum())
        assert counts["primary_BC"] == int(panel.mask(ca.COHORT_BC_PRIMARY).sum())
        assert counts["R7_sensitivity"] == int(
            panel.mask(ca.COHORT_BC_R7_SENSITIVITY).sum()
        )
        assert counts["A_not_BC"] == counts["A"] - counts["primary_BC"]


def test_expenditure_and_concentration_equal_independent_recomputation(
    built: dict[str, Any], panels: dict[str, dev_frame.PanelFrame]
) -> None:
    exp = built["sections"]["expenditure"]["year2_constant_2024"]
    conc = built["sections"]["concentration"]["year2"]
    arrays = {}
    for sid, panel in panels.items():
        m = panel.mask(ca.COHORT_A)
        arrays[sid] = panel.outcomes["y2"].to_numpy()[m]
        y = arrays[sid]
        assert exp[sid]["all_persons"]["mean"] == pytest.approx(float(y.mean()))
        assert exp[sid]["all_persons"]["n_zero"] == int((y == 0).sum())
        pos = y[y > 0]
        assert exp[sid]["positive_only"]["median"] == pytest.approx(
            float(np.median(pos))
        )
        diff = np.abs(y[:, None] - y[None, :]).sum()
        assert conc[sid]["gini"] == pytest.approx(
            float(diff / (2 * y.size**2 * y.mean()))
        )
        top = np.sort(y)[::-1][: int(np.ceil(0.05 * y.size))].sum() / y.sum()
        assert conc[sid]["top_share"]["top_5pct"] == pytest.approx(float(top))
    pooled = np.concatenate(list(arrays.values()))
    assert exp[report.POOLED]["all_persons"]["mean"] == pytest.approx(
        float(pooled.mean())
    )
    assert exp[report.POOLED]["all_persons"]["n"] == pooled.size


def test_high_cost_and_transition_counts_equal_independent_recomputation(
    built: dict[str, Any], panels: dict[str, dev_frame.PanelFrame]
) -> None:
    hc = built["sections"]["high_cost"]["unweighted_cohort_A"]["year2"]
    tr = built["sections"]["dynamics"]["transitions"]
    for sid, panel in panels.items():
        m = panel.mask(ca.COHORT_A)
        y1, y2 = panel.outcomes["y1"].to_numpy()[m], panel.outcomes["y2"].to_numpy()[m]
        for t in (25000, 50000, 100000):
            assert hc[sid][f"ge_{t}"]["n_high_cost"] in (int((y2 >= t).sum()), None)
        a, b = y1 >= 50000, y2 >= 50000
        counts = tr[sid]["fixed_50000"]["counts"]
        for key, expected in (
            ("hc_y1_hc_y2", int((a & b).sum())),
            ("not_hc_y1_hc_y2", int((~a & b).sum())),
            ("hc_y1_not_hc_y2", int((a & ~b).sum())),
            ("not_hc_y1_not_hc_y2", int((~a & ~b).sum())),
        ):
            assert counts[key] in (expected, None)
        rate = tr[sid]["fixed_50000"]["rates"]["persistence_p_hc_y2_given_hc_y1"]
        if rate is not None:
            assert rate == pytest.approx((a & b).sum() / a.sum())


def test_financial_risk_aggregate_equals_the_sum(
    built: dict[str, Any], panels: dict[str, dev_frame.PanelFrame]
) -> None:
    risk = built["sections"]["financial_risk"]["year2"]
    for sid, panel in panels.items():
        y = panel.outcomes["y2"].to_numpy()[panel.mask(ca.COHORT_A)]
        assert risk[sid]["aggregate"] == pytest.approx(float(y.sum()))
        assert risk[sid]["mean"] == pytest.approx(float(y.mean()))
        assert risk[sid]["es_individual"]["90"] >= risk[sid]["var_individual"]["90"]


def test_weighted_primary_block_matches_pooling(
    built: dict[str, Any], panels: dict[str, dev_frame.PanelFrame]
) -> None:
    block = built["sections"]["survey_weighted"]["primary_BC"]
    for sid, panel in panels.items():
        m = panel.mask(ca.COHORT_BC_PRIMARY)
        y = panel.outcomes["y2"].to_numpy()[m]
        w = panel.design["longwt"].to_numpy()[m]
        got = block["panels"][sid]["year2"]["weighted_mean"]
        assert got == pytest.approx(float(np.dot(w, y) / w.sum()))


def test_secondary_payer_cohort_is_the_prior_private_insurance_subset(
    built: dict[str, Any], panels: dict[str, dev_frame.PanelFrame]
) -> None:
    for sid, panel in panels.items():
        counts = built["sections"]["sample"]["panels"][sid]["cohort_counts"]
        assert counts["secondary_payer_A"] == int(panel.mask(report.SECONDARY_A).sum())
        assert counts["secondary_payer_A"] <= counts["A"]


def test_fairness_variables_are_reported_as_audit_only(built: dict[str, Any]) -> None:
    fa = built["sections"]["fairness_audit"]
    assert "audit" in fa["use"].lower()
    assert "no causal" in fa["claims"].lower()


def test_no_inference_or_model_claims_in_the_report(built: dict[str, Any]) -> None:
    text = canonical(built).lower()
    for phrase in (
        '"p_value',
        '"pvalue',
        "confirmed",
        "outperform",
        "superior",
        "hyperparameter",
    ):
        assert phrase not in text
    assert built["sections"]["associations"]["no_hypothesis_tests"] is True
    assert built["sections"]["panel_differences"]["panel_28_not_inspected"] is True


# ----------------------------------------------------------------------- figures
def test_all_eleven_figures_render(built: dict[str, Any], tmp_path: Path) -> None:
    paths = figures.render_all(built, tmp_path)
    assert [p.stem for p in paths] == list(report.FIGURE_NAMES)
    assert len(paths) == 11
    for p in paths:
        assert p.suffix == ".png" and p.stat().st_size > 5_000
        assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_figures_are_rendered_from_the_report_alone(tmp_path: Path) -> None:
    # figures take only the JSON-ready report: a round trip through JSON must suffice
    assert figures.render_all.__code__.co_argcount == 2


# --------------------------------------------------------------------- markdown
def test_markdown_is_deterministic_and_complete(built: dict[str, Any]) -> None:
    a = markdown.render_markdown(built, None)
    b = markdown.render_markdown(copy.deepcopy(built), None)
    assert a == b
    for title, _fn in markdown.SECTIONS:
        assert f"## {title}" in a
    for name in report.FIGURE_NAMES:
        assert f"figures/{name}.png" in a
    assert "H1-H4 untested" in a
    assert "nan" not in re.sub(r"[A-Za-z]nan|nan[a-z]", "", a.lower()).split()


def test_template_placeholders_resolve_with_formats_and_fail_loudly(
    built: dict[str, Any],
) -> None:
    n = built["sections"]["sample"]["panels"]["HC-244"]["cohort_counts"]["A"]
    text = markdown.resolve_template(
        "A={{sections.sample.panels.HC-244.cohort_counts.A|count}}", built
    )
    assert text == f"A={n:,}"
    assert markdown.pct(0.123) == "12.3%" and markdown.pct(None) == "n/a"
    assert markdown.money(None) == "suppressed" and markdown.money(1234.5) == "$1,234"
    with pytest.raises(KeyError):
        markdown.resolve_template("{{sections.nope.value}}", built)


def test_interpretation_is_appended_under_its_own_heading(
    built: dict[str, Any],
) -> None:
    out = markdown.render_markdown(built, "Finding {{status}}.")
    assert "## 20. Interpretation and Phase 4A recommendations" in out
    assert "Finding EXPLORATORY" in out


# ------------------------------------------------------------------ run helpers
def test_compare_reports_applies_a_numeric_tolerance_and_ignores_environment() -> None:
    a = {"x": 1.0, "y": [1, 2, 3], "environment": {"python": "3.12"}, "z": None}
    b = {"x": 1.0 + 1e-12, "y": [1, 2, 3], "environment": {"python": "9.9"}, "z": None}
    assert run.compare_reports(a, b) == []
    assert run.compare_reports(a, {**b, "x": 1.001})
    assert run.compare_reports(a, {**b, "y": [1, 2]})
    assert run.compare_reports(a, {**b, "z": 0})
    assert run.compare_reports(a, {"x": 1.0})


def test_runner_refuses_the_holdout_and_unknown_sources(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(protocol, "verify_protocol", lambda *a, **k: [])
    for source in ("HC-257", "HC-225", "BOGUS"):
        assert run.main(["--root", str(ROOT), "--authorize", source]) == 2
        assert "refused" in capsys.readouterr().err
    # Phase 7B performed the single authorized extraction; nothing else may exist
    found = {str(p.relative_to(ROOT)) for p in (ROOT / "data").rglob("h257*.dat")}
    assert found <= {"data/processed/meps_holdout/h257/h257.dat"}


def test_written_outputs_pass_the_audit_and_are_stable(
    built: dict[str, Any], tmp_path: Path
) -> None:
    (tmp_path / "configs").mkdir()
    paths = run.write_outputs(tmp_path, built)
    first = (tmp_path / run.REPORT_JSON).read_bytes()
    md = (tmp_path / run.REPORT_MD).read_bytes()
    run.write_outputs(tmp_path, built)
    assert first == (tmp_path / run.REPORT_JSON).read_bytes()
    assert md == (tmp_path / run.REPORT_MD).read_bytes()
    assert len(paths) == 2 + 11
    assert not run.compare_reports(json.loads(first), json.loads(canonical(built)))


# -------------------------------------------------------------------- protocol
def locked_doc(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    real = protocol._git

    def fake(root: Path, *args: str) -> str:
        return "" if args[:1] == ("status",) else real(root, *args)

    monkeypatch.setattr(protocol, "_git", fake)
    return protocol.build_protocol(ROOT)


def test_protocol_specifies_every_required_element(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc = locked_doc(monkeypatch)
    for key in (
        "authorized_development_panels",
        "cohorts",
        "monetary_units",
        "statistics",
        "feature_policies",
        "missingness_conventions",
        "plotting_conventions",
        "survey_weighting",
        "random_seeds",
        "output_locations",
        "disclosure_restrictions",
        "prohibited_activities",
        "reserved_code_convention",
    ):
        assert key in doc
    assert sorted(doc["authorized_development_panels"]) == ["HC-244", "HC-252"]
    assert doc["sealed_holdout"]["source"] == "HC-257"
    assert "sealed" in doc["sealed_holdout"]["status"]
    assert doc["random_seeds"]["random_number_generators_used"] is False
    assert doc["statistics"]["fixed_high_cost_thresholds_constant_2024"] == [
        25000,
        50000,
        100000,
    ]
    assert (
        doc["governing_records"]["specification_digest_sha256"] == si.FROZEN_V1_DIGEST
    )
    assert protocol.verify_protocol(ROOT, check_code=True, doc=doc) == []


def test_protocol_detects_tampering(monkeypatch: pytest.MonkeyPatch) -> None:
    doc = locked_doc(monkeypatch)
    cases: list[tuple[str, Any]] = [
        ("authorized_development_panels", {"HC-244": {}, "HC-252": {}, "HC-257": {}}),
        ("random_seeds", {"random_number_generators_used": True}),
        ("disclosure_restrictions", {"min_cell": 3}),
        ("prohibited_activities", ["fitting any predictive model"]),
    ]
    for key, value in cases:
        bad = copy.deepcopy(doc)
        bad[key] = value
        problems = protocol.verify_protocol(ROOT, check_code=False, doc=bad)
        assert any("digest" in p for p in problems), key
        assert len(problems) >= 2, key  # digest mismatch and the substantive check
    bad = copy.deepcopy(doc)
    bad["statistics"]["fixed_high_cost_thresholds_constant_2024"] = [1, 2, 3]
    bad["integrity"]["protocol_digest_sha256"] = protocol.spec_mod.canonical_digest(
        {k: v for k, v in bad.items() if k != "integrity"}
    )
    assert any(
        "thresholds" in p
        for p in protocol.verify_protocol(ROOT, check_code=False, doc=bad)
    )


def test_protocol_code_digest_changes_when_analysis_code_changes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    doc = locked_doc(monkeypatch)
    for rel in doc["code_reference"]["files"]:
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / rel).read_bytes())
    digest, _ = protocol.analysis_code_digest(tmp_path)
    assert digest == doc["code_reference"]["analysis_code_digest_sha256"]
    victim = tmp_path / next(iter(doc["code_reference"]["files"]))
    victim.write_text(victim.read_text() + "\n# edit\n")
    assert protocol.analysis_code_digest(tmp_path)[0] != digest


def test_a_locked_protocol_is_never_overwritten(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / protocol.PROTOCOL_PATH).write_text("{}")
    with pytest.raises(SystemExit):
        protocol.main(["build", "--root", str(tmp_path)])


def test_runner_requires_a_verifying_protocol(tmp_path: Path) -> None:
    with pytest.raises((SystemExit, protocol.ProtocolError)):
        run.generate(tmp_path, ["HC-244", "HC-252"])


# --------------------------------------------------- governance stays untouched
def test_original_specification_and_amendment_integrity_still_verify() -> None:
    assert si.verify_specification(ROOT).ok
    assert aa.verify_approved_amendment(ROOT, check_git=False).ok


def test_dependency_lock_of_phase_one_is_unchanged() -> None:
    import hashlib

    digest = hashlib.sha256((ROOT / "requirements.lock").read_bytes()).hexdigest()
    assert digest == "829237ec3d726dad66191cb6c8db26f1a1d412c5c78fad809a6d2aec49790424"


# ------------------------------------------------- committed real-data artifacts
def test_committed_real_report_if_present_is_clean_and_dev_only() -> None:
    path = ROOT / run.REPORT_JSON
    if not path.exists():
        pytest.skip("real-data report not generated yet")
    doc = json.loads(path.read_text())
    assert dz.audit_report(doc) == []
    assert doc["provenance"]["sealed_holdout_opened"] is False
    assert doc["provenance"]["authorized_sources"] == ["HC-244", "HC-252"]
    assert doc["provenance"]["analysis_code_matches_protocol"] is True


def test_committed_protocol_if_present_verifies() -> None:
    if not (ROOT / protocol.PROTOCOL_PATH).exists():
        pytest.skip("protocol not locked yet")
    assert protocol.verify_protocol(ROOT, check_code=True) == []


# ------------------------------------------------ audit false positives, addendum
def test_audit_accepts_hex_digests_but_still_flags_long_digit_runs() -> None:
    digest_with_digits = "829237" + "ec3d" + "1" * 9 + "a" * 45
    assert len(digest_with_digits) == 64
    sha1 = "12345678901234567890abcdef1234567890abcd"
    assert dz.audit_report({"a": digest_with_digits, "b": sha1}) == []
    assert dz.audit_report({"id": "2600123456789"})
    assert dz.audit_report({"id": "x" + digest_with_digits})  # not a whole digest


def addendum_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path
    files = {
        rel: (ROOT / rel).read_bytes()
        for rel in [str(f.relative_to(ROOT)) for f in protocol.code_files(ROOT)]
    }
    for rel, data in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)
    (root / "configs").mkdir(exist_ok=True)
    doc = locked_doc(monkeypatch)
    (root / protocol.PROTOCOL_PATH).write_text(json.dumps(doc))
    return root


def test_addendum_chains_to_the_protocol_and_covers_only_declared_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = addendum_fixture(tmp_path, monkeypatch)
    assert protocol.code_lock_status(root)["locked_by"] == "protocol"
    victim = root / "src/healthcare_cost/analysis/disclosure.py"
    victim.write_text(victim.read_text() + "\n# audit fix\n")
    assert protocol.code_lock_status(root)["matches"] is False  # no addendum yet
    add = protocol.build_addendum(root, "audit false positive", ["disclosure.py"])
    (root / protocol.ADDENDUM_PATH).write_text(json.dumps(add))
    status = protocol.code_lock_status(root)
    assert status == {"matches": True, "locked_by": "addendum_001", "problems": []}
    assert add["no_empirical_result_computed_before_addendum"] is True
    # any further code change breaks the lock again
    victim.write_text(victim.read_text() + "\n# another\n")
    assert protocol.code_lock_status(root)["matches"] is False
    # tampering with the addendum is detected
    victim.write_text(victim.read_text().replace("\n# another\n", ""))
    forged = dict(add, reason="edited")
    (root / protocol.ADDENDUM_PATH).write_text(json.dumps(forged))
    status = protocol.code_lock_status(root)
    assert not status["matches"] and status["problems"]

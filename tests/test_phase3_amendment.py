"""Phase 3: approved amendment 001 integrity and prespecified inferential conditions."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from healthcare_cost.governance import amendment_approval as aa
from healthcare_cost.governance import spec_integrity as si
from healthcare_cost.inference import amendment_methods as am
from healthcare_cost.inference import conditions as cond

ROOT = Path(__file__).resolve().parents[1]


def _design(
    n_strata: int, psus_per_stratum: int, persons: int = 6
) -> tuple[np.ndarray, np.ndarray]:
    stratum, psu = [], []
    for h in range(n_strata):
        for j in range(psus_per_stratum):
            stratum += [h] * persons
            psu += [j] * persons
    return np.array(stratum), np.array(psu)


def _assess(
    effect: float, seed: int = 0, strata: int = 40, per: int = 4, noise: float = 1.0
) -> cond.ConditionReport:
    rng = np.random.default_rng(seed)
    stratum, psu = _design(strata, per)
    s = am.build_structure(stratum, psu)
    d = rng.standard_normal(stratum.size) * noise + effect
    return cond.assess_conditions(
        am.psu_totals(s, d), am.psu_totals(s, np.ones(d.size)), s
    )


# ------------------------------------------------------------------ the record
def test_approved_record_verifies() -> None:
    report = aa.verify_approved_amendment(ROOT)
    assert report.ok, report.render()


def test_record_is_linked_not_rewritten() -> None:
    doc = json.loads((ROOT / aa.APPROVED_PATH).read_text())
    assert doc["status"] == "APPROVED"
    assert doc["parent"]["digest_sha256"] == si.FROZEN_V1_DIGEST
    assert doc["proposal"]["amendment_digest_sha256"] == aa.PROPOSAL_DIGEST
    assert doc["signature"]["cryptographically_signed"] is False
    assert doc["opens_holdout"] is False
    spec = si.verify_specification(ROOT)
    assert spec.ok
    orig = json.loads((ROOT / si.MANIFEST_PATH).read_text())
    assert orig["amendments"] == []


def test_restrictions_cover_the_required_provisions() -> None:
    doc = json.loads((ROOT / aa.APPROVED_PATH).read_text())
    text = " ".join(r["provision"] for r in doc["final_restrictions"]).lower()
    for phrase in (
        "all5rds",
        "descriptive",
        "placeholder",
        "minimum design df 100",
        "alternative inference method",
        "nominal 95% coverage",
        "psu-grouped",
    ):
        assert phrase in text
    assert doc["multiplicity"]["family"] == ["H1", "H2", "H3", "H4"]


@pytest.fixture
def scratch(tmp_path: Path) -> Path:
    for rel in (
        aa.APPROVED_PATH,
        aa.MANIFEST_PATH,
        aa.proposal.AMENDMENT_001_PATH,
        si.SPEC_PATH,
        si.MANIFEST_PATH,
        *aa.CODE_FILES,
    ):
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, dst)
    return tmp_path


def test_digest_tampering_is_detected(scratch: Path) -> None:
    path = scratch / aa.APPROVED_PATH
    doc = json.loads(path.read_text())
    doc["multiplicity"]["h4_placeholder_p_value"] = 0.0
    path.write_text(json.dumps(doc, indent=2, sort_keys=True))
    report = aa.verify_approved_amendment(scratch)
    failed = {c.name for c in report.failures()}
    assert not report.ok
    assert "approved_digest_recomputes" in failed


def test_unapproved_status_and_signing_claims_are_rejected(scratch: Path) -> None:
    path = scratch / aa.APPROVED_PATH
    doc = json.loads(path.read_text())
    doc["status"] = "PROPOSED"
    doc["signature"]["cryptographically_signed"] = True
    doc["integrity"]["amendment_digest_sha256"] = aa.canonical_digest(doc)
    path.write_text(json.dumps(doc, indent=2, sort_keys=True))
    failed = {c.name for c in aa.verify_approved_amendment(scratch).failures()}
    assert {"status_is_approved", "no_cryptographic_signature_claimed"} <= failed


def test_modified_proposal_is_detected(scratch: Path) -> None:
    path = scratch / aa.proposal.AMENDMENT_001_PATH
    path.write_text(path.read_text() + " ")
    failed = {c.name for c in aa.verify_approved_amendment(scratch).failures()}
    assert "proposal_file_hash_recorded" in failed


def test_modified_code_is_detected(scratch: Path) -> None:
    path = scratch / aa.CODE_FILES[0]
    path.write_text(path.read_text() + "\n# edit\n")
    failed = {c.name for c in aa.verify_approved_amendment(scratch).failures()}
    assert f"code:{aa.CODE_FILES[0]}" in failed


def test_manifest_mismatch_is_detected(scratch: Path) -> None:
    path = scratch / aa.MANIFEST_PATH
    manifest = json.loads(path.read_text())
    manifest["amendments"][0]["digest_sha256"] = "0" * 64
    path.write_text(json.dumps(manifest))
    failed = {c.name for c in aa.verify_approved_amendment(scratch).failures()}
    assert "manifest_digest" in failed


def test_git_checks_pass_when_the_tag_exists() -> None:
    import subprocess

    tag = subprocess.run(
        ["git", "tag", "--list", aa.AMENDMENT_TAG],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    if not tag:
        pytest.skip("amendment tag not created in this checkout")
    report = aa.verify_approved_amendment(ROOT, check_git=True)
    assert report.ok, report.render()


# ------------------------------------------------------------- the conditions
def test_conditions_match_the_recorded_policy() -> None:
    assert cond.MIN_DESIGN_DF == 100
    doc = json.loads((ROOT / aa.APPROVED_PATH).read_text())
    assert doc["inferential_conditions"] == cond.POLICY_RECORD


def test_well_behaved_design_passes_every_condition() -> None:
    report = _assess(0.8)
    assert report.passed, report.failed
    assert report.formal_inference_allowed
    assert report.p_value is not None
    assert report.p_value < 0.05
    assert report.measures["design_df"] == 120


def test_low_design_df_alone_fails_the_threshold() -> None:
    report = _assess(0.8, strata=10, per=4)  # df = 30
    assert "C4_design_df_at_least_minimum" in report.failed
    assert not report.passed


def test_df_threshold_is_not_sufficient() -> None:
    # df = 120 but one extreme PSU carries the variance and the estimate
    rng = np.random.default_rng(3)
    stratum, psu = _design(40, 4)
    s = am.build_structure(stratum, psu)
    d = rng.standard_normal(stratum.size) * 0.1 + 0.05
    d[:6] += 400.0
    report = cond.assess_conditions(
        am.psu_totals(s, d), am.psu_totals(s, np.ones(d.size)), s
    )
    assert report.measures["design_df"] >= cond.MIN_DESIGN_DF
    assert "C4_design_df_at_least_minimum" not in report.failed
    assert "C8_max_psu_variance_share_within_range" in report.failed
    assert "C7_max_leave_one_psu_out_shift_within_range" in report.failed
    assert not report.formal_inference_allowed


def test_degenerate_variance_fails_without_raising() -> None:
    stratum, psu = _design(40, 4)
    s = am.build_structure(stratum, psu)
    d = np.full(stratum.size, 2.0)
    report = cond.assess_conditions(
        am.psu_totals(s, d), am.psu_totals(s, np.ones(d.size)), s
    )
    assert "C3_variance_finite_and_positive" in report.failed
    assert report.p_value is None


def test_nonfinite_or_empty_denominator_fails_without_raising() -> None:
    stratum, psu = _design(40, 4)
    s = am.build_structure(stratum, psu)
    ones = am.psu_totals(s, np.ones(stratum.size))
    bad = cond.assess_conditions(np.full(s.n_psus, np.nan), ones, s)
    assert "C2_statistic_finite" in bad.failed
    zero = cond.assess_conditions(ones * 0, ones * 0, s)
    assert "C1_denominator_positive_and_finite" in zero.failed


def test_lonely_psu_burden_fails() -> None:
    rng = np.random.default_rng(9)
    stratum, psu = _design(40, 4)
    # 12 additional singleton strata: lonely fraction > 15%
    extra_s = np.repeat(np.arange(100, 112), 6)
    extra_p = np.zeros(extra_s.size, dtype=int)
    s = am.build_structure(
        np.r_[stratum, extra_s],
        np.r_[psu, extra_p],
    )
    d = rng.standard_normal(stratum.size + extra_s.size) + 0.5
    report = cond.assess_conditions(
        am.psu_totals(s, d), am.psu_totals(s, np.ones(d.size)), s
    )
    assert "C5_single_psu_strata_fraction_within_range" in report.failed
    assert "C6_lonely_psu_scale_within_range" in report.failed


# ------------------------------------------------------------- the family rule
def _pass(p: float) -> cond.ConditionReport:
    return cond.ConditionReport(True, (), {}, p)


def _fail() -> cond.ConditionReport:
    return cond.ConditionReport(False, ("C4_design_df_at_least_minimum",), {}, 0.001)


def test_h4_always_uses_the_placeholder_and_the_family_keeps_four_members() -> None:
    reports = {
        "H1": _pass(0.001),
        "H2": _pass(0.004),
        "H3": _pass(0.01),
        "H4": _pass(1e-9),
    }
    inputs = cond.family_p_values(reports)
    assert inputs["H4"] == 1.0
    assert set(inputs) == {"H1", "H2", "H3", "H4"}
    decided = cond.decide_family(reports)
    assert decided["H4"]["mode"] == "descriptive"
    assert decided["H4"]["p_value"] is None
    assert decided["H4"]["reject"] is False
    assert decided["H4"]["holm_adjusted"] is None


def test_holm_uses_m_equals_four_even_with_a_placeholder() -> None:
    reports = {"H1": _pass(0.0125), "H2": _pass(0.9), "H3": _pass(0.9), "H4": None}
    decided = cond.decide_family(reports)
    # Holm with m = 4: 0.0125 * 4 = 0.05 -> rejected at the boundary
    assert decided["H1"]["holm_adjusted"] == pytest.approx(0.05)
    assert decided["H1"]["reject"] is True
    reports["H1"] = _pass(0.0126)
    assert cond.decide_family(reports)["H1"]["reject"] is False


def test_failed_comparison_is_placeholder_and_cannot_reject() -> None:
    reports = {"H1": _fail(), "H2": _pass(0.001), "H3": _pass(0.001), "H4": None}
    decided = cond.decide_family(reports)
    assert decided["H1"]["multiplicity_input"] == 1.0
    assert decided["H1"]["placeholder"] is True
    assert decided["H1"]["reject"] is False
    assert decided["H1"]["failed_conditions"] == ["C4_design_df_at_least_minimum"]
    # the multiplicity burden is not reduced: m stays four
    assert decided["H2"]["holm_adjusted"] == pytest.approx(0.004)


def test_missing_reports_are_treated_as_placeholders() -> None:
    inputs = cond.family_p_values({})
    assert inputs == {"H1": 1.0, "H2": 1.0, "H3": 1.0, "H4": 1.0}

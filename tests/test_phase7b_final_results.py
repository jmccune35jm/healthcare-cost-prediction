"""Phase 7B-R4: completed final holdout evaluation, receipts, reports and refusals.

Reads only committed aggregate files and receipt metadata; no HC-257 record is opened.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from ci_support import is_reference_environment
from figure_compare import assert_matches_committed_figure
from healthcare_cost.analysis import disclosure
from healthcare_cost.final_holdout import (
    r3_executor,
    r3_protocol,
    receipts,
    render,
    spec,
)

ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / spec.RUNS_DIR / "final_run"
needs_run = pytest.mark.skipif(
    not (RUN_DIR / "receipts").is_dir(), reason="the local run receipts are not present"
)


def _json(rel):
    return json.loads((ROOT / rel).read_text("utf-8"))


def test_the_committed_results_pass_the_frozen_disclosure_audit():
    doc = _json(render.RESULTS_PATH)
    assert disclosure.audit_report(doc) == []
    md = (ROOT / render.MARKDOWN_PATH).read_text("utf-8")
    assert render.disclosure_problems(doc, md) == []


def test_the_execution_evidence_records_one_consumption_one_invocation_no_interruption():
    ev = _json(render.EVIDENCE_PATH)
    assert ev["chain_verifies"] is True and ev["lifecycle_state"] == "REPORTED"
    assert ev["n_receipts"] == 14
    assert ev["authorization_consumption_count"] == 1
    assert ev["invocation_count"] == 1 and ev["invocation_ended_count"] == 1
    assert ev["interruptions"] == [] and ev["bound_resumes"] == 0
    assert ev["original_six_receipts_unchanged"] is True
    assert ev["durable_execution_id_sha256"] == (
        "7391bf6249c7bfdacb742a3e798946f0239350500e504b25e13370593143f07f"
    )
    assert ev["r3_authorization_digest_sha256"] == (
        "932afb0789a09b0fd6a7dd72c3753ab15bcae35af81cf0d636acddc93d86a2e2"
    )
    ps = ev["prediction_sealing"]
    assert ps["sealed_before_outcomes"] is True
    assert ps["predictions_sealed_sequence"] < ps["outcomes_read_sequence"]
    assert [r["state"] for r in ev["receipts"]][6:] == [
        "NOTE", "NOTE", "NOTE", "PREDICTIONS_SEALED", "OUTCOMES_READ",
        "EVALUATED", "REPORTED", "NOTE",
    ]  # fmt: skip


def test_the_committed_result_file_is_the_receipted_result():
    ev = _json(render.EVIDENCE_PATH)
    data = (ROOT / render.RESULTS_PATH).read_bytes()
    assert render.sha256_bytes(data) == ev["result_file_sha256"]
    assert ev["result_file_sha256"] == ev["evaluated_receipt_result_sha256"]


def test_the_structural_acceptance_used_the_clarified_mode_and_reconciles():
    s = _json(render.RESULTS_PATH)["structural_acceptance"]
    assert s["assertion"] == r3_executor.STRUCTURAL_CLARIFIED and s["ok"] is True
    raw = s["raw_population_observed"]
    assert (raw["total_in_file"], raw["all5rds_1_in_file"], raw["all5rds_0_in_file"]) == (
        8872, 8389, 483,
    )  # fmt: skip
    assert round(raw["all5rds_1_weighted_population"]) == 321_415_177
    ac = s["analytic_cohort"]
    assert ac["primary_bc_cases"] == 8389
    assert ac["shortfall_from_documented_all5rds_cases"] == 0
    assert all(v == 0 for v in ac["shortfall_decomposition_sequential"].values())


def test_h1_h3_follow_the_frozen_decision_rule_and_are_descriptive_only():
    inf = _json(render.RESULTS_PATH)["inference"]
    for h in ("H1", "H2", "H3"):
        x = inf["hypotheses"][h]
        assert x["conditions_passed"] is False and x["mode"] == "descriptive_only"
        assert x["failed_conditions"] == [
            "C7_max_leave_one_psu_out_shift_within_range",
            "C8_max_psu_variance_share_within_range",
        ]
    for slot in inf["holm_family"].values():
        assert slot["placeholder"] is True and slot["reject"] is False
        assert slot["holm_adjusted"] is None


def test_the_sealed_predictions_precede_the_outcome_receipt_in_the_real_chain():
    if not (RUN_DIR / "receipts").is_dir():
        pytest.skip("local receipts absent")
    led = receipts.Ledger(RUN_DIR)
    assert led.verify() == [] and led.sealed_before_outcomes()
    assert led.state() == "REPORTED"


@needs_run
def test_a_completed_execution_and_a_second_start_are_refused(tmp_path):
    led = receipts.Ledger(RUN_DIR)
    with pytest.raises(receipts.LifecycleError):
        led.append("AUTHORIZED", {})
    with pytest.raises(receipts.LifecycleError):
        led.append("PREDICTORS_READ", {}, kind="resume")
    assert len(led._files()) == 14


def test_reports_figures_and_notebook_regenerate_deterministically(tmp_path):
    root = tmp_path / "root"
    for rel in (render.RESULTS_PATH, render.EVIDENCE_PATH):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, root / rel)
    for sub in (render.FIGURE_DIR, "notebooks"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    out = render.render_all(root)
    for rel, digest in out.items():
        if rel.endswith(".png") and not is_reference_environment():
            # decoded-pixel identity off the reference environment (the PNG byte stream
            # depends on the platform's zlib); byte identity stays required on macOS arm64
            assert_matches_committed_figure(ROOT / rel, root / rel)
            continue
        assert render.sha256_bytes((ROOT / rel).read_bytes()) == digest, rel
    assert out == render.render_all(root)  # same-platform regeneration is always exact
    assert len([k for k in out if k.startswith(render.FIGURE_DIR)]) == len(
        render.FIGURES
    )


def test_the_notebook_has_no_data_loading_or_outputs():
    nb = _json(render.NOTEBOOK_PATH)
    src = "".join("".join(c["source"]) for c in nb["cells"])
    assert "h257.dat" not in src and "read_fwf" not in src
    assert all(
        c.get("outputs", []) == [] for c in nb["cells"] if c["cell_type"] == "code"
    )
    assert r3_protocol.R2_CHECKPOINT  # the recovery lineage module stays importable

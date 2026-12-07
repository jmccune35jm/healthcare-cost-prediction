"""Phase 5D reports: the committed JSON passes the disclosure audit and the markdown,
figures and notebook regenerate deterministically from it (no fitting, no data)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

from figure_compare import assert_matches_committed_figure
from healthcare_cost.analysis import disclosure
from healthcare_cost.uncertainty import render, spec

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / render.REPORT_JSON

pytestmark = pytest.mark.skipif(
    not JSON_PATH.is_file(), reason="Phase 5D report JSON not generated yet"
)


@pytest.fixture(scope="module")
def doc() -> dict:  # type: ignore[type-arg]
    return json.loads(JSON_PATH.read_text("ascii"))  # type: ignore[no-any-return]


def test_report_passes_the_disclosure_audit(doc) -> None:  # type: ignore[no-untyped-def]
    assert disclosure.audit_report(doc) == []


def test_report_has_no_identifiers_paths_or_person_level_arrays(doc) -> None:  # type: ignore[no-untyped-def]
    text = JSON_PATH.read_text("ascii")
    assert "/Users/" not in text and "DUPERSID" not in text
    assert not re.search(
        r"(?<![\d.eE+-])\d{9,}(?![\d.])",
        text.replace("2026120505", "").replace("2026120506", ""),
    )

    def longest(node) -> int:  # type: ignore[no-untyped-def]
        if isinstance(node, dict):
            return max((longest(v) for v in node.values()), default=0)
        if isinstance(node, list):
            return max([len(node), *(longest(v) for v in node)])
        return 0

    assert longest(doc) < 100  # no person-length array anywhere


def test_all_scenarios_completed_without_failed_units(doc) -> None:  # type: ignore[no-untyped-def]
    for name in spec.SCENARIO_ORDER:
        assert doc["scenarios"][name]["units"]["units_failed"] == 0
    for name in ("primary", "psu_grouped", "panel26_to_panel27"):
        for cand in spec.DIST_CANDIDATES:
            assert doc["scenarios"][name]["candidate_status"][cand]["complete"]


def test_provenance_names_the_frozen_protocol_and_a_valid_chain(doc) -> None:  # type: ignore[no-untyped-def]
    p = doc["provenance"]
    proto = json.loads((ROOT / spec.PROTOCOL_PATH).read_text("utf-8"))
    assert p["protocol_digest_sha256"] == proto["integrity"]["protocol_digest_sha256"]
    assert p["manifest_chain"]["ok"]


def test_markdown_regenerates_identically(doc, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    committed = ROOT / render.REPORT_MD
    if committed.is_file():
        assert committed.read_text("utf-8") == render.render_markdown(doc)
    assert render.render_markdown(doc) == render.render_markdown(doc)


def test_markdown_states_the_scope_and_prohibited_claims(doc) -> None:  # type: ignore[no-untyped-def]
    text = render.render_markdown(doc)
    assert "HC-257 is sealed" in text
    assert "not insurer-paid claims" in text
    assert "not a confidence interval" in text
    assert "/Users/" not in text


def test_figures_are_regenerated_byte_identically(doc, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    a = render.render_figures(doc, tmp_path / "a")
    b = render.render_figures(doc, tmp_path / "b")
    assert [f.name for f in a] == [f"{n}.png" for n, _ in render.FIGURES]
    assert len(a) == 11
    for fa, fb in zip(a, b, strict=True):
        assert (
            hashlib.sha256(fa.read_bytes()).digest()
            == hashlib.sha256(fb.read_bytes()).digest()
        )
    # Same-platform regeneration above is exact everywhere.  Against the committed files:
    # byte-for-byte on the macOS arm64 reference environment, identical decoded pixels
    # elsewhere (tests/figure_compare.py states and justifies the policy).
    for n, _ in render.FIGURES:
        committed = ROOT / render.FIGURE_DIR / f"{n}.png"
        if committed.is_file():
            assert_matches_committed_figure(committed, tmp_path / "a" / f"{n}.png")


def test_notebook_is_a_presentation_layer_without_outputs() -> None:
    nb = render.build_notebook()
    assert nb["nbformat"] == 4
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert code and all(c["outputs"] == [] for c in code)
    joined = "".join("".join(c["source"]) for c in code)
    for forbidden in ("fit(", "load_verified", "read_csv", "HC-257", "DUPERSID"):
        assert forbidden not in joined
    committed = ROOT / render.NOTEBOOK
    if committed.is_file():
        assert json.loads(committed.read_text("utf-8")) == nb


def test_interpretation_covers_every_required_topic(doc) -> None:  # type: ignore[no-untyped-def]
    topics = set(render.interpretation(doc))
    assert topics >= {
        "ols_stability_adequacy",
        "ridge_stabilization",
        "calibration_value",
        "best_proper_score",
        "mean_accuracy_sacrifice",
        "zero_probability_calibration",
        "interval_coverage",
        "tail_reliability",
        "improvement_over_baselines",
        "stability_across_panels_and_psu",
        "implications_for_aggregate_risk",
    }
    text = " ".join(" ".join(v) for v in render.interpretation(doc).values()).lower()
    for banned in ("will save", "guarantee", "employer will", "premium"):
        assert banned not in text

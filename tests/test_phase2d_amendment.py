"""Phase 2D: amendment integrity, original-spec preservation, holdout denial."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest

from healthcare_cost.data import amendment_001 as builder
from healthcare_cost.data.access import AccessPolicy, SealedHoldoutError
from healthcare_cost.data.specification import canonical_digest
from healthcare_cost.governance import amendment_integrity as ai
from healthcare_cost.governance import spec_integrity as si

ROOT = Path(__file__).resolve().parents[1]
SPEC_FILE_SHA_PREFIX = "aaca3d97"


@pytest.fixture(scope="module")
def tree(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A private copy of everything the verifiers read (no data, no git)."""
    dest = tmp_path_factory.mktemp("repo")
    for rel in ("configs", "reports", "src", "requirements.lock", "pyproject.toml"):
        src = ROOT / rel
        if src.is_dir():
            shutil.copytree(
                src, dest / rel, ignore=shutil.ignore_patterns("__pycache__")
            )
        elif src.exists():
            shutil.copy(src, dest / rel)
    return dest


@pytest.fixture
def work(tree: Path, tmp_path: Path) -> Path:
    """A fresh per-test copy so a test may tamper freely."""
    dest = tmp_path / "repo"
    shutil.copytree(tree, dest)
    return dest


def _load(root: Path) -> dict:
    return json.loads((root / ai.AMENDMENT_001_PATH).read_text(encoding="utf-8"))


def _write(root: Path, doc: dict, *, redigest: bool = True) -> None:
    if redigest:
        doc["integrity"]["amendment_digest_sha256"] = canonical_digest(doc)
    (root / ai.AMENDMENT_001_PATH).write_text(json.dumps(doc, indent=2, sort_keys=True))


def _failures(root: Path) -> set[str]:
    return {c.name for c in ai.verify_proposed_amendment(root).failures()}


# -------------------------------------------------------------------- the real files
def test_the_committed_amendment_verifies() -> None:
    report = ai.verify_proposed_amendment(ROOT)
    assert report.ok, report.render()
    names = {c.name for c in report.checks}
    assert {
        "amendment_digest_recomputes",
        "status_is_proposed",
        "not_approved",
        "does_not_open_holdout",
        "parent_digest_is_frozen_v1",
        "original_specification_intact",
        "holdout_stays_sealed",
        "holdout_denied_by_access_policy",
    } <= names


def test_the_amendment_is_proposed_not_frozen_or_approved() -> None:
    doc = _load(ROOT)
    assert doc["status"] == "PROPOSED"
    assert doc["approved_by"] is None
    assert doc["approved_at"] is None
    assert doc["freeze_tag"] is None
    assert doc["opens_holdout"] is False
    assert doc["integrity"]["is_freeze_digest"] is False
    assert doc["governance"]["freeze_tag_created"] is False
    assert doc["governance"]["holdout_access_changed"] is False


def test_the_original_specification_is_preserved() -> None:
    spec_path = ROOT / si.SPEC_PATH
    assert si.file_sha256(spec_path).startswith(SPEC_FILE_SHA_PREFIX)
    spec = json.loads(spec_path.read_text())
    assert spec["integrity"]["spec_digest_sha256"] == si.FROZEN_V1_DIGEST
    assert canonical_digest(spec) == si.FROZEN_V1_DIGEST
    assert spec["status"] == "FROZEN"
    assert si.verify_specification(ROOT).ok
    doc = _load(ROOT)
    assert doc["parent"]["digest_sha256"] == si.FROZEN_V1_DIGEST
    assert doc["parent"]["file_sha256"] == si.file_sha256(spec_path)
    manifest = json.loads((ROOT / si.MANIFEST_PATH).read_text())
    assert manifest["amendments"] == []  # only approved amendments are registered


def test_every_frozen_module_hash_is_recorded_and_unchanged() -> None:
    from healthcare_cost.data.specification_v1 import FROZEN_CODE_MODULES

    doc = _load(ROOT)
    recorded = doc["file_hashes"]["unchanged_artifacts"]
    spec = json.loads((ROOT / si.SPEC_PATH).read_text())
    assert set(FROZEN_CODE_MODULES) <= set(recorded)
    for rel in FROZEN_CODE_MODULES:
        assert (
            recorded[rel] == spec["code_provenance"][rel] == si.file_sha256(ROOT / rel)
        )


def test_the_phase_2c_report_and_price_index_are_unchanged() -> None:
    doc = _load(ROOT)
    recorded = doc["file_hashes"]["unchanged_artifacts"]
    for rel in (builder.PHASE2C_VALIDATION_PATH, builder.PRICE_INDEX_PATH):
        assert recorded[rel] == si.file_sha256(ROOT / rel)
    spec = json.loads((ROOT / si.SPEC_PATH).read_text())
    assert (
        spec["provenance"]["price_index_config"] == recorded[builder.PRICE_INDEX_PATH]
    )
    price = json.loads((ROOT / builder.PRICE_INDEX_PATH).read_text())
    note = doc["price_index_status"]
    assert note["label_in_file"] == price["status"] == "verified_retrieved_not_frozen"
    assert note["file_modified"] is False
    assert "hash pinned in research-spec-v1" in note["effective_status"]


def test_the_checked_in_amendment_matches_a_fresh_build() -> None:
    assert builder.build_amendment(ROOT) == _load(ROOT)


def test_the_builder_refuses_to_overwrite(work: Path) -> None:
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        builder.main(["--root", str(work)])


# --------------------------------------------------------------------------- tampering
def test_a_missing_amendment_is_reported(work: Path) -> None:
    (work / ai.AMENDMENT_001_PATH).unlink()
    assert _failures(work) == {"amendment_file_present"}


def test_content_changed_without_redigest_is_detected(work: Path) -> None:
    doc = _load(work)
    doc["limitations"].append("quietly added")
    _write(work, doc, redigest=False)
    assert "amendment_digest_recomputes" in _failures(work)


@pytest.mark.parametrize(
    ("mutation", "failed"),
    [
        (lambda d: d.update(status="FROZEN"), "status_is_proposed"),
        (lambda d: d.update(approved_by="someone"), "not_approved"),
        (lambda d: d.update(approved_at="2026-12-03"), "not_approved"),
        (lambda d: d.update(opens_holdout=True), "does_not_open_holdout"),
        (
            lambda d: d.update(freeze_tag="research-spec-v1-amendment-001"),
            "no_freeze_tag_recorded",
        ),
        (
            lambda d: d["integrity"].update(is_freeze_digest=True),
            "amendment_is_not_a_freeze_digest",
        ),
        (
            lambda d: d["parent"].update(digest_sha256="0" * 64),
            "parent_digest_is_frozen_v1",
        ),
        (
            lambda d: d["parent"].update(file_sha256="0" * 64),
            "parent_file_hash_recorded",
        ),
        (
            lambda d: d["governance"].update(holdout_state="open"),
            "holdout_stays_sealed",
        ),
        (
            lambda d: d["governance"].update(holdout_access_changed=True),
            "holdout_stays_sealed",
        ),
        (lambda d: d.update(amends_version="v2"), "amends_v1"),
    ],
)
def test_governance_violations_are_each_detected(
    work: Path, mutation, failed: str
) -> None:
    doc = _load(work)
    mutation(doc)
    _write(work, doc)  # re-digested: only the governance check may fail
    failures = _failures(work)
    assert failed in failures
    assert "amendment_digest_recomputes" not in failures


def test_a_changed_evidence_file_is_detected(work: Path) -> None:
    target = work / builder.VALIDATION_PATH
    target.write_text(target.read_text() + " ")
    assert f"evidence:{builder.VALIDATION_PATH}" in _failures(work)


def test_a_changed_new_module_is_detected(work: Path) -> None:
    target = work / "src/healthcare_cost/inference/amendment_methods.py"
    target.write_text(target.read_text() + "\n# tamper\n")
    assert "new_code:src/healthcare_cost/inference/amendment_methods.py" in _failures(
        work
    )


def test_a_changed_original_specification_breaks_both_verifiers(work: Path) -> None:
    spec = work / si.SPEC_PATH
    spec.write_text(spec.read_text().replace('"FROZEN"', '"FROZEN "', 1))
    failures = _failures(work)
    assert "original_specification_intact" in failures
    assert "parent_file_hash_recorded" in failures
    assert not si.verify_specification(work).ok


def test_a_changed_frozen_module_is_detected(work: Path) -> None:
    module = work / "src/healthcare_cost/inference/bootstrap.py"
    module.write_text(module.read_text() + "\n# tamper\n")
    failures = _failures(work)
    assert "original_specification_intact" in failures
    assert "unchanged_artifacts:src/healthcare_cost/inference/bootstrap.py" in failures


def test_a_changed_price_index_is_detected(work: Path) -> None:
    path = work / builder.PRICE_INDEX_PATH
    path.write_text(path.read_text().replace("verified_retrieved_not_frozen", "frozen"))
    failures = _failures(work)
    assert f"unchanged_artifacts:{builder.PRICE_INDEX_PATH}" in failures
    assert "original_specification_intact" in failures


def test_unrecorded_group_is_not_accepted(work: Path) -> None:
    doc = _load(work)
    doc["file_hashes"]["evidence"] = {}
    _write(work, doc)
    assert "evidence_recorded" in _failures(work)


def test_git_checks_use_the_runner() -> None:
    def runner(tags: str, code: int = 0):
        def run(args, cwd):
            if args[:2] == ["tag", "--list"]:
                return 0, tags.encode()
            return code, b"4e392b4" + b"0" * 33

        return run

    ok = ai.verify_proposed_amendment(
        ROOT, check_git=True, git_runner=runner("research-spec-v1\n")
    )
    assert ok.ok, ok.render()
    extra = ai.verify_proposed_amendment(
        ROOT, check_git=True, git_runner=runner("research-spec-v1\nresearch-spec-v2\n")
    )
    assert {c.name for c in extra.failures()} == {"no_additional_freeze_tag"}


# ------------------------------------------------------------------------ holdout seal
def test_holdout_access_is_still_denied() -> None:
    policy = AccessPolicy({"HC-257": "holdout"})
    for action in ("parse", "extract"):
        with pytest.raises(SealedHoldoutError):
            policy.grant("HC-257", action)


def test_no_holdout_records_are_extracted() -> None:
    # Phase 7B performed the single authorized extraction; nothing else may exist
    found = {str(p.relative_to(ROOT)) for p in (ROOT / "data").rglob("h257*.dat")}
    assert found <= {"data/processed/meps_holdout/h257/h257.dat"}
    assert not list((ROOT / "data").rglob("h257*.ssp"))
    spec = json.loads((ROOT / si.SPEC_PATH).read_text())
    holdout = spec["governance"]["holdout"]
    assert holdout["state"] == "sealed"
    assert holdout["parsing_authorized"] is False


# ------------------------------------------------------------------ evidence summaries
def _fake_validation() -> dict:
    def raw(rate: float) -> dict:
        return {
            "rate": rate,
            "mc_se": 0.01,
            "wilson_high": rate + 0.02,
            "wilson_low": rate - 0.02,
            "n": 100,
        }

    def method(t0: float, t1: float, f: float) -> dict:
        return {
            "raw": {h: raw(t0) for h in ("H1", "H2", "H3", "H4")},
            "fwer": raw(f),
            "holm": {h: raw(t1) for h in ("H1", "H2", "H3", "H4")},
        }

    methods = ("lin_t", "wild", "wild_t", "rw_obs", "rw_mean", "hh_full", "rw_full")
    scenario = {
        "T0_global_null": {m: method(0.05, 0.0, 0.04) for m in methods},
        "T1_all_alternative": {m: method(0.6, 0.0, 0.0) for m in methods},
        "T2_partial_null": {m: method(0.05, 0.0, 0.03) for m in methods},
    }
    for truth in scenario.values():
        truth["robust_both"] = {
            "fwer": raw(0.01),
            "holm": {h: raw(0.3) for h in ("H1", "H2", "H3", "H4")},
        }
    cells = {
        "T0_global_null": {"fwer": raw(0.03)},
        "T2_partial_null": {"fwer": raw(0.02)},
    }
    return {
        "final": {
            "scenarios": {"s1": scenario, "s2": copy.deepcopy(scenario)},
            "selected_family": {
                "chosen": {"H1_H3": "lin_t", "H4": "lin_t"},
                "cells": {"s1": cells, "s2": cells},
                "fwer_cells": 4,
                "fwer_cells_passing": 4,
                "fwer_hard_fail_cells": 0,
                "familywise_calibrated": True,
            },
            "verdict": {},
        }
    }


def test_inference_evidence_summaries() -> None:
    evidence = builder.inference_evidence(_fake_validation())
    assert evidence["type_I_error"]["lin_t"]["H1_H3_T0"]["max"] == 0.05
    assert evidence["type_I_error"]["lin_t"]["H1_H3_T0"]["n_cells"] == 6
    assert evidence["power"]["hh_full"]["H4"]["mean"] == 0.6
    assert evidence["familywise_error"]["rw_full"]["T2_partial_null"]["max"] == 0.03
    joint = evidence["joint_rejection_household_and_rao_wu"]
    assert joint["familywise_T0"]["max"] == 0.01
    assert joint["holm_power_T1"]["H1"]["mean"] == 0.3
    assert evidence["selected_family"]["T0"]["max"] == 0.03
    assert evidence["selected_family"]["familywise_calibrated"] is True

"""Amendment 002: record integrity, links and tamper detection."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from healthcare_cost.data.specification import canonical_digest
from healthcare_cost.governance import amendment_002 as a2
from healthcare_cost.governance import amendment_approval as aa
from healthcare_cost.governance import spec_integrity as si

ROOT = Path(__file__).resolve().parents[1]


def _tag_exists() -> bool:
    out = subprocess.run(
        ["git", "cat-file", "-t", f"refs/tags/{a2.AMENDMENT_TAG}"],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    return out.returncode == 0


def test_approved_record_verifies() -> None:
    rep = a2.verify_amendment(ROOT)
    assert rep.ok, rep.render()


def test_record_links_and_decisions() -> None:
    doc = json.loads((ROOT / a2.APPROVED_PATH).read_text())
    assert doc["status"] == "APPROVED" and doc["opens_holdout"] is False
    assert doc["signature"]["cryptographically_signed"] is False
    assert doc["parent"]["digest_sha256"] == si.FROZEN_V1_DIGEST
    a1 = json.loads((ROOT / aa.APPROVED_PATH).read_text())
    assert (
        doc["prior_amendment"]["amendment_digest_sha256"]
        == a1["integrity"]["amendment_digest_sha256"]
    )
    assert doc["proposal"]["proposed_protocol_digest_sha256"] == (
        "97ce6be5afbdfa51a7dc6d0d037669bb4ccb103430fb442398f6f26b1aaee6a1"
    )
    assert [r["id"] for r in doc["resolutions"]] == ["U1", "U2", "U3", "U4"]
    assert doc["confirmatory_family"]["expanded"] is False
    assert doc["integrity"]["amendment_digest_sha256"] == canonical_digest(doc)
    assert doc["governance"]["final_holdout_protocol_frozen"] is False


def test_original_records_are_not_edited_by_amendment_002() -> None:
    assert si.verify_specification(ROOT).ok
    assert aa.verify_approved_amendment(ROOT).ok
    manifest = json.loads((ROOT / aa.MANIFEST_PATH).read_text())
    assert [e["amendment_id"] for e in manifest["amendments"]] == ["v1-amendment-001"]


def test_tampering_is_detected(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    skip = {".venv", ".git", "data", "artifacts", "notebooks"}

    def ignore(directory: str, names: list[str]) -> list[str]:
        top = Path(directory).resolve() == ROOT.resolve()
        return [n for n in names if n == "__pycache__" or (top and n in skip)]

    shutil.copytree(ROOT, root, ignore=ignore)
    (root / "data").mkdir()
    path = root / a2.APPROVED_PATH
    doc = json.loads(path.read_text())
    doc["resolutions"][0]["decision"] = "REJECTED"
    path.write_text(json.dumps(doc))
    names = {c.name for c in a2.verify_amendment(root).failures()}
    assert "approved_digest_recomputes" in names and "resolutions_complete" in names
    doc = json.loads((ROOT / a2.APPROVED_PATH).read_text())
    (root / a2.PROPOSAL_PATH).write_text("edited")
    path.write_text(json.dumps(doc))
    names = {c.name for c in a2.verify_amendment(root).failures()}
    assert "proposal_unchanged" in names
    assert not a2.verify_amendment(root).ok


@pytest.mark.skipif(not _tag_exists(), reason="local tag not present in this clone")
def test_tag_matches_record() -> None:
    rep = a2.verify_amendment(ROOT, check_git=True)
    assert rep.ok, rep.render()

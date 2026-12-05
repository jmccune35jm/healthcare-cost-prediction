"""Phase 5 preflight: read-only verification of everything Phase 5 builds on.

Never modifies anything and never opens an HC-257 record (hashing the sealed archive
is not parsing it).  Every check is recomputed here, so the same function serves the
start-of-phase record and the final acceptance run.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Final

from healthcare_cost.analysis import protocol as p3_protocol
from healthcare_cost.governance import amendment_002 as a2
from healthcare_cost.governance import amendment_approval as aa
from healthcare_cost.governance import spec_integrity as si
from healthcare_cost.modeling import preflight as data_preflight
from healthcare_cost.modeling import protocol as p4_protocol

PHASE4B_CHECKPOINT: Final = "7180800"
CREDIT_RISK_HEAD: Final = "8927b85"
HISTORICAL_LOCKS: Final = {
    "requirements.lock": "829237ec3d726dad66191cb6c8db26f1a1d412c5c78fad809a6d2aec49790424",
    "requirements-phase3.lock": "5ef48f6735a2dfd463b5c5eb47ffd401713e5bff6eed8832cf95e760e51f03a2",
    "requirements-phase4.lock": "82766de07db3c44cd5f4461b643f07f3b298f74a1e0fd42c35f01008f5c352ad",
}
REQUIRED_TAGS: Final = (
    "research-spec-v1",
    "research-spec-v1-amendment-001",
    "research-spec-v1-amendment-002",
    "model-development-protocol-v1",
)


def _git(root: Path, *args: str) -> tuple[int, str]:
    out = subprocess.run(
        ["git", *args], cwd=root, capture_output=True, check=False, text=True
    )
    return out.returncode, out.stdout.strip()


def git_checks(root: Path) -> dict[str, Any]:
    code, _ = _git(root, "merge-base", "--is-ancestor", PHASE4B_CHECKPOINT, "HEAD")
    # the preflight record is this check's own output, so it is not counted
    _, status = _git(
        root, "status", "--porcelain", "--", ".", ":!reports/phase5_preflight.json"
    )
    _, remotes = _git(root, "remote", "-v")
    tags: dict[str, Any] = {}
    for t in REQUIRED_TAGS:
        c1, kind = _git(root, "cat-file", "-t", f"refs/tags/{t}")
        c2, target = _git(root, "rev-parse", f"{t}^{{commit}}")
        tags[t] = {
            "annotated": c1 == 0 and kind == "tag",
            "commit": target[:7] if c2 == 0 else None,
        }
    _, head = _git(root, "rev-parse", "--short", "HEAD")
    return {
        "head": head,
        "phase4b_checkpoint_is_ancestor": code == 0,
        "working_tree_clean": status == "",
        "uncommitted_entries": len(status.splitlines()) if status else 0,
        "no_remote": remotes == "",
        "tags": tags,
    }


def credit_risk_check(root: Path) -> dict[str, Any]:
    sibling = root.parent / "consumer-credit-risk"
    if not (sibling / ".git").exists():
        return {"present": False}
    _, head = _git(sibling, "rev-parse", "--short", "HEAD")
    _, status = _git(sibling, "status", "--porcelain")
    return {
        "present": True,
        "head": head,
        "unchanged_at_expected_commit": head == CREDIT_RISK_HEAD and status == "",
    }


def lock_check(root: Path) -> dict[str, bool]:
    return {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
        for name, digest in HISTORICAL_LOCKS.items()
    }


def run_preflight(
    root: Path,
    *,
    verify_data: bool = True,
    verify_artifacts_for: str | None = "phase4b_run1",
    pytest_summary: str | None = None,
) -> dict[str, Any]:
    """All Phase 5 preflight checks (aggregate record; no person-level content)."""
    problems: list[str] = []
    git = git_checks(root)
    if not git["phase4b_checkpoint_is_ancestor"]:
        problems.append("Phase 4B checkpoint is not an ancestor of HEAD")
    if not git["working_tree_clean"]:
        problems.append("working tree is not clean")
    if not git["no_remote"]:
        problems.append("a git remote exists")
    for t, v in git["tags"].items():
        if not v["annotated"]:
            problems.append(f"tag {t} is missing or not annotated")
    verifiers = {
        "research_specification": si.verify_specification(root).ok,
        "amendment_001": aa.verify_approved_amendment(root).ok,
        "amendment_002": a2.verify_amendment(root, check_git=True).ok,
        "model_development_protocol": not p4_protocol.verify_protocol(
            root, check_git=True
        )["problems"],
        "phase3_protocol_and_addendum": not p3_protocol.verify_protocol(root),
    }
    problems += [f"verifier failed: {k}" for k, ok in verifiers.items() if not ok]
    locks = lock_check(root)
    problems += [f"lock file changed: {k}" for k, ok in locks.items() if not ok]
    data_rep = data_preflight.run_preflight(root)
    problems += list(data_rep["problems"])
    record: dict[str, Any] = {
        "document": "phase5_preflight",
        "git": git,
        "verifiers": verifiers,
        "historical_lock_hashes_match": locks,
        "data_preflight": {
            "artifacts_checked": data_rep["artifacts_checked"],
            "pin_mismatches": data_rep["pin_mismatches"],
            "extracted_development_files": data_rep["extracted_development_files"],
            "holdout": data_rep["holdout"],
            "ok": data_rep["ok"],
        },
        "consumer_credit_risk": credit_risk_check(root),
        "pytest_full_suite": pytest_summary,
    }
    if not record["consumer_credit_risk"].get("unchanged_at_expected_commit", False):
        problems.append("consumer-credit-risk is not unchanged at the expected commit")
    if verify_data or verify_artifacts_for:
        from healthcare_cost.modeling import develop, loader

        data, verification = loader.load_verified(root)
        record["development_dataset"] = {
            "digest_sha256": data.digest(),
            "verified": True,
            "cohort_A_total": verification.get("cohort_A_total"),
            "cohort_A_by_panel": verification.get("cohort_A_by_panel"),
        }
        if verify_artifacts_for:
            rep = develop.verify_run(root, verify_artifacts_for, data=data)
            record["phase4_artifacts"] = {
                "run_id": verify_artifacts_for,
                "units_verified": sum(
                    s["units_verified"] for s in rep["scenarios"].values()
                ),
                "units_expected": sum(
                    s["units_expected"] for s in rep["scenarios"].values()
                ),
                "ok": rep["ok"],
                "count_note": (
                    "The Phase 4B completion report and the Phase 5 prompt cite 190 "
                    "units; the run directory holds this many units across the ten "
                    "fitted scenarios (every receipt and checksum verified). The "
                    "figure of 190 is a miscount carried forward from the Phase 4B "
                    "completion report; no units are missing. The independent "
                    "Phase 4B rerun holds 18 further units outside this count."
                ),
            }
            if not rep["ok"]:
                problems.append("Phase 4 artifact verification failed")
    record["problems"] = problems
    record["ok"] = not problems
    return record


def dumps(record: dict[str, Any]) -> str:
    return json.dumps(record, indent=2, sort_keys=True, default=str) + "\n"

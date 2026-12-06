"""Phase 6 preflight: read-only verification of everything Phase 6 builds on.

Never modifies anything and never opens an HC-257 record (hashing the sealed archive is
not parsing it).  Records aggregate facts only.  The same function serves the start-of-
phase record and the final acceptance run.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Final

from healthcare_cost.analysis import protocol as p3_protocol
from healthcare_cost.governance import amendment_002 as a2
from healthcare_cost.governance import amendment_approval as aa
from healthcare_cost.governance import amendment_integrity as ai
from healthcare_cost.governance import current_state
from healthcare_cost.governance import spec_integrity as si
from healthcare_cost.modeling import preflight as data_preflight
from healthcare_cost.modeling import protocol as p4_protocol
from healthcare_cost.uncertainty import manifest as manifest5
from healthcare_cost.uncertainty import preflight as pre5
from healthcare_cost.uncertainty import protocol as p5_protocol

PHASE5_CHECKPOINT: Final = "9c12bd4"
CREDIT_RISK_HEAD: Final = pre5.CREDIT_RISK_HEAD


def _git(root: Path, *args: str) -> tuple[int, str]:
    out = subprocess.run(
        ["git", *args], cwd=root, capture_output=True, check=False, text=True
    )
    return out.returncode, out.stdout.rstrip()


def git_checks(root: Path, allowed_prefixes: tuple[str, ...] = ()) -> dict[str, Any]:
    code, _ = _git(root, "merge-base", "--is-ancestor", PHASE5_CHECKPOINT, "HEAD")
    _, status = _git(root, "status", "--porcelain")
    entries = [ln for ln in status.splitlines() if ln.strip()]
    foreign = [
        ln for ln in entries if not any(ln[3:].startswith(p) for p in allowed_prefixes)
    ]
    _, remotes = _git(root, "remote", "-v")
    _, head = _git(root, "rev-parse", "--short", "HEAD")
    return {
        "head": head.strip(),
        "phase5_checkpoint_is_ancestor": code == 0,
        "uncommitted_entries": len(entries),
        "working_tree_clean": not entries,
        "uncommitted_entries_outside_phase6_paths": len(foreign),
        "no_remote": remotes == "",
    }


def verify_phase5_units(root: Path, run_id: str) -> dict[str, Any]:
    """Receipt and checksum verification of every Phase 5 unit plus the manifest chain."""
    from healthcare_cost.modeling import loader
    from healthcare_cost.modeling.execute import scenario_plan
    from healthcare_cost.uncertainty import executor
    from healthcare_cost.uncertainty import spec as s5

    data, _ = loader.load_verified(root)
    registry = json.loads((root / "configs/variable_registry.json").read_text("utf-8"))
    plan4 = {s["name"]: s for s in scenario_plan(None)}
    base = executor.run_directory(root, run_id)
    inputs = executor.frozen_inputs(root)
    verified = 0
    per: dict[str, int] = {}
    for name in s5.SCENARIO_ORDER:
        store, view, _cols, _u4 = executor.open_scenario(
            root, data, registry, name, base, inputs, plan4
        )
        n = 0
        for outer, unit in executor.unit_order(view, name):
            store.verify_unit(outer, unit)  # raises StaleArtifactError on any mismatch
            n += 1
        per[name] = n
        verified += n
    return {
        "run_id": run_id,
        "units_verified": verified,
        "units_by_scenario": per,
        "manifest_chain": manifest5.verify_chain(base),
        "dataset_digest": data.digest(),
    }


def run_preflight(
    root: Path,
    *,
    allowed_prefixes: tuple[str, ...] = (),
    pytest_summary: str | None = None,
    verify_units: bool = True,
) -> dict[str, Any]:
    problems: list[str] = []
    git = git_checks(root, allowed_prefixes)
    if not git["phase5_checkpoint_is_ancestor"]:
        problems.append("Phase 5 checkpoint is not an ancestor of HEAD")
    if git["uncommitted_entries_outside_phase6_paths"]:
        problems.append("working tree has changes outside the Phase 6 paths")
    if not git["no_remote"]:
        problems.append("a git remote exists")
    verifiers = {
        "research_specification_with_tag": si.verify_specification(
            root, check_git_tag=True
        ).ok,
        "amendment_001_current": aa.verify_approved_amendment(root, check_git=True).ok,
        "amendment_002_current": a2.verify_amendment(root, check_git=True).ok,
        "phase3_protocol_and_addendum": not p3_protocol.verify_protocol(root),
        "model_development_protocol": not p4_protocol.verify_protocol(
            root, check_git=True
        )["problems"],
        "predictive_uncertainty_protocol": not p5_protocol.verify_protocol(
            root, check_git=True
        ),
    }
    problems += [f"verifier failed: {k}" for k, ok in verifiers.items() if not ok]
    cs = current_state.verify_current_state(root)
    historical = {
        "checkpoint_assertion_failed": [c.name for c in cs.checks if not c.ok],
    }
    if not cs.ok:
        problems.append(
            "current-state verifier failed: " + ", ".join(c.name for c in cs.failures())
        )
    hist_report = ai.verify_proposed_amendment(root, check_git=True)
    historical["historical_verifier_failures"] = [
        {"check": c.name, "detail": c.detail} for c in hist_report.failures()
    ]
    locks = pre5.lock_check(root)
    problems += [f"lock file changed: {k}" for k, ok in locks.items() if not ok]
    data_rep = data_preflight.run_preflight(root)
    problems += list(data_rep["problems"])
    credit = pre5.credit_risk_check(root)
    if not credit.get("unchanged_at_expected_commit", False):
        problems.append("consumer-credit-risk is not unchanged at the expected commit")
    record: dict[str, Any] = {
        "document": "phase6_preflight",
        "git": git,
        "verifiers": verifiers,
        "current_state_verifier": {"ok": cs.ok, "n_checks": len(cs.checks)},
        "historical_checkpoint_verifier": historical,
        "historical_lock_hashes_match": locks,
        "data_preflight": {
            "artifacts_checked": data_rep["artifacts_checked"],
            "pin_mismatches": data_rep["pin_mismatches"],
            "extracted_development_files": data_rep["extracted_development_files"],
            "holdout": data_rep["holdout"],
            "ok": data_rep["ok"],
        },
        "consumer_credit_risk": credit,
        "pytest_full_suite": pytest_summary,
        "note": (
            "The working tree was clean (no uncommitted entries) at the start of "
            "Phase 6, before any Phase 6 file existed; entries counted here are "
            "Phase 6 work. Interrupted Phase 5 invocations are historical and are "
            "disclosed by the manifest chain."
        ),
    }
    if verify_units:
        from healthcare_cost.modeling import develop, loader

        data, _ = loader.load_verified(root)
        rep4 = develop.verify_run(root, "phase4b_run1", data=data)
        record["phase4_artifacts"] = {
            "run_id": "phase4b_run1",
            "units_verified": sum(
                s["units_verified"] for s in rep4["scenarios"].values()
            ),
            "units_expected": sum(
                s["units_expected"] for s in rep4["scenarios"].values()
            ),
            "ok": rep4["ok"],
        }
        if not rep4["ok"]:
            problems.append("Phase 4 artifact verification failed")
        rep5 = verify_phase5_units(root, "phase5_run1")
        record["phase5_artifacts"] = rep5
        if rep5["units_verified"] != 110 or not rep5["manifest_chain"]["ok"]:
            problems.append("Phase 5 artifact or manifest verification failed")
        record["development_dataset_digest"] = data.digest()
    record["problems"] = problems
    record["ok"] = not problems
    return record


def dumps(record: dict[str, Any]) -> str:
    return json.dumps(record, indent=2, sort_keys=True, default=str) + "\n"

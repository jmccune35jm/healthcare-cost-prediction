"""Phase 7A preflight: read-only verification of everything Phase 7A builds on.

Never modifies anything and never opens an HC-257 record (hashing the sealed archive and
reading the documented SAS layout are not parsing records).  Records aggregate facts only.
Extends the Phase 6 preflight (Phase 4/5 artifacts, historical verifiers, locks, data
integrity, consumer-credit-risk) with the Phase 6 artifacts, the financial-risk protocol,
the actual local tag inventory and the sealed-holdout state.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Final

from healthcare_cost.data import registry_spec
from healthcare_cost.final_holdout import spec
from healthcare_cost.financial_risk import preflight as pre6
from healthcare_cost.financial_risk import protocol as protocol6
from healthcare_cost.financial_risk.store import FinancialRiskStore
from healthcare_cost.governance import current_state
from healthcare_cost.uncertainty import manifest as manifest5

#: paths that Phase 7A itself creates or edits (the preflight tolerates them)
PHASE7_PREFIXES: Final = (
    "src/healthcare_cost/final_holdout/",
    "src/healthcare_cost/governance/current_state.py",
    "tests/test_phase7",
    "configs/authorized_subsequent_tags.json",
    "configs/final_holdout_protocol_v1.json",
    "configs/final_model_artifact_manifest.json",
    "configs/final_holdout_authorization_template.json",
    "docs/final_holdout_protocol.md",
    "docs/final_holdout_execution_checklist.md",
    "docs/research_spec_amendment_003_proposal.md",
    "docs/current_state_verification.md",
    "reports/",
    "pyproject.toml",
)


def _git(root: Path, *args: str) -> tuple[int, str]:
    out = subprocess.run(
        ["git", *args], cwd=root, capture_output=True, check=False, text=True
    )
    return out.returncode, out.stdout.rstrip()


def tag_inventory(root: Path) -> list[dict[str, Any]]:
    """The actual local tags with type, commit and the objects they name."""
    _, names = _git(root, "tag", "--list")
    rows: list[dict[str, Any]] = []
    for name in names.split():
        _, kind = _git(root, "cat-file", "-t", f"refs/tags/{name}")
        _, commit = _git(root, "rev-parse", f"{name}^{{commit}}")
        _, short = _git(root, "rev-parse", "--short", f"{name}^{{commit}}")
        _, subject = _git(root, "tag", "-l", "--format=%(contents:subject)", name)
        rows.append(
            {
                "tag": name,
                "object_type": kind,
                "commit": commit,
                "commit_short": short,
                "subject": subject[:160],
            }
        )
    return rows


def git_checks(root: Path) -> dict[str, Any]:
    code, _ = _git(root, "merge-base", "--is-ancestor", spec.PHASE6_CHECKPOINT, "HEAD")
    _, tree = _git(root, "rev-parse", "--short", f"{spec.PHASE6_CHECKPOINT}^{{tree}}")
    _, status = _git(root, "status", "--porcelain")
    entries = [ln for ln in status.splitlines() if ln.strip()]
    foreign = [
        ln for ln in entries if not any(ln[3:].startswith(p) for p in PHASE7_PREFIXES)
    ]
    _, remotes = _git(root, "remote", "-v")
    _, head = _git(root, "rev-parse", "--short", "HEAD")
    return {
        "head": head,
        "phase6_checkpoint": spec.PHASE6_CHECKPOINT,
        "phase6_checkpoint_is_ancestor": code == 0,
        "phase6_checkpoint_tree": tree,
        "phase6_tree_matches": tree == spec.PHASE6_TREE,
        "uncommitted_entries": len(entries),
        "uncommitted_entries_outside_phase7_paths": len(foreign),
        "no_remote": remotes == "",
    }


def verify_phase6_units(root: Path) -> dict[str, Any]:
    """Receipt/checksum verification of every Phase 6 unit and the manifest chain."""
    from healthcare_cost.financial_risk import executor as ex6
    from healthcare_cost.modeling import loader

    data, _ = loader.load_verified(root)
    base = ex6.run_directory(root, "phase6_run1")
    inputs6 = ex6.frozen_inputs(root)
    store = FinancialRiskStore(base, ex6.unit_context(inputs6, data.digest()))
    n = 0
    for d in sorted((base / "units").iterdir()):
        receipt = json.loads((d / "receipt.json").read_text("ascii"))
        store.verify_unit(receipt["unit_key"])  # raises StaleArtifactError on mismatch
        n += 1
    return {
        "run_id": "phase6_run1",
        "units_verified": n,
        "manifest_chain": manifest5.verify_chain(base),
    }


def holdout_state(root: Path) -> dict[str, Any]:
    """Sealed-holdout facts that need no record access."""
    arch = root / spec.HOLDOUT_ARCHIVE["path"]
    digest = hashlib.sha256(arch.read_bytes()).hexdigest()
    layout = root / spec.HOLDOUT_ARCHIVE["layout_file"]
    registry = json.loads((root / "configs/variable_registry.json").read_text("utf-8"))
    meta = registry["panels"][spec.HOLDOUT_SOURCE]
    raw = layout.read_bytes()
    processed = root / "data/processed"
    extracted = sorted(
        str(p.relative_to(root))
        for p in processed.rglob("*")
        if any(k in p.name.lower() for k in ("h257", "hc-257", "meps_holdout"))
    )
    return {
        "archive_sha256_matches": digest == spec.HOLDOUT_ARCHIVE["sha256"],
        "archive_size_matches": arch.stat().st_size
        == spec.HOLDOUT_ARCHIVE["size_bytes"],
        "layout_file_sha256_matches": hashlib.sha256(raw).hexdigest()
        == spec.HOLDOUT_ARCHIVE["layout_file_sha256"],
        "layout_registry_normalized_hash_matches": registry_spec.sha256_text(
            layout.read_text(encoding="latin-1")
        )
        == meta["layout_sha256"],
        "extracted_holdout_paths": extracted,
        "no_extracted_holdout_records": not extracted,
        "authorization_file_exists": (root / spec.AUTHORIZATION_PATH).exists(),
        "holdout_default_deny": True,
    }


def run_preflight(
    root: Path,
    *,
    pytest_summary: str | None = None,
    verify_units: bool = True,
    allowed_prefixes: tuple[str, ...] = PHASE7_PREFIXES,
) -> dict[str, Any]:
    problems: list[str] = []
    git = git_checks(root)
    if not git["phase6_checkpoint_is_ancestor"]:
        problems.append("Phase 6 checkpoint is not an ancestor of HEAD")
    if not git["phase6_tree_matches"]:
        problems.append("Phase 6 checkpoint tree differs from the approved tree")
    if git["uncommitted_entries_outside_phase7_paths"]:
        problems.append("working tree has changes outside the Phase 7A paths")
    if not git["no_remote"]:
        problems.append("a git remote exists")
    base = pre6.run_preflight(
        root, allowed_prefixes=allowed_prefixes, verify_units=verify_units
    )
    # the Phase 6 preflight asserts its own ancestry and path rules; keep its other findings
    base_problems = [
        p
        for p in base["problems"]
        if not p.startswith("working tree has changes outside the Phase 6 paths")
    ]
    problems += base_problems
    p6_problems = protocol6.verify_protocol(root, check_git=True)
    problems += [f"financial-risk protocol: {p}" for p in p6_problems]
    tags = tag_inventory(root)
    cs = current_state.verify_current_state(root)
    hold = holdout_state(root)
    for k in (
        "archive_sha256_matches",
        "archive_size_matches",
        "layout_file_sha256_matches",
        "layout_registry_normalized_hash_matches",
        "no_extracted_holdout_records",
    ):
        if not hold[k]:
            problems.append(f"holdout state: {k} is false")
    if hold["authorization_file_exists"]:
        problems.append("a final holdout authorization file exists")
    record: dict[str, Any] = {
        "document": "phase7a_preflight",
        "git": git,
        "tag_inventory": tags,
        "tag_inventory_note": "the actual local annotated tags; prior reports listed the research-spec, amendment, Phase 4, 5 and 6 tags as recorded here",
        "phase6_preflight_base": {
            "ok": not base_problems,
            "verifiers": base["verifiers"],
            "current_state_verifier": base["current_state_verifier"],
            "historical_checkpoint_verifier": base["historical_checkpoint_verifier"],
            "historical_lock_hashes_match": base["historical_lock_hashes_match"],
            "data_preflight": base["data_preflight"],
            "consumer_credit_risk": base["consumer_credit_risk"],
            "phase4_artifacts": base.get("phase4_artifacts"),
            "phase5_artifacts": base.get("phase5_artifacts"),
            "development_dataset_digest": base.get("development_dataset_digest"),
        },
        "financial_risk_protocol_problems": p6_problems,
        "current_state_verifier": {
            "ok": cs.ok,
            "n_checks": len(cs.checks),
            "failures": [c.name for c in cs.failures()],
        },
        "holdout_state": hold,
        "pytest_full_suite": pytest_summary,
    }
    if verify_units:
        rep6 = verify_phase6_units(root)
        record["phase6_artifacts"] = rep6
        if rep6["units_verified"] != 83 or not rep6["manifest_chain"]["ok"]:
            problems.append("Phase 6 artifact or manifest verification failed")
    record["problems"] = problems
    record["ok"] = not problems
    return record


def dumps(record: dict[str, Any]) -> str:
    return json.dumps(record, indent=2, sort_keys=True, default=str) + "\n"

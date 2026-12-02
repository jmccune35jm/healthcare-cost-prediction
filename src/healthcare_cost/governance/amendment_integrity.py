"""Integrity verification of a *proposed* (not yet approved) specification amendment.

A proposed amendment is a separate, hash-recorded document.  It never edits the
frozen specification and is not registered in the specification manifest: the
manifest records only approved amendments.  This verifier checks that the
proposal

* points at the frozen parent digest and that the parent is itself intact,
* recomputes its own digest,
* is not marked frozen or approved and does not open the holdout,
* records content hashes of the evidence and code it relies on, and
* leaves every pinned original artefact byte-identical.

No existing integrity check is weakened: the original verifier is run unchanged
and must pass.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from healthcare_cost.data.access import AccessPolicy, SealedHoldoutError
from healthcare_cost.data.specification import canonical_digest
from healthcare_cost.data.specification_v1 import FROZEN_CODE_MODULES
from healthcare_cost.governance import spec_integrity as si

AMENDMENT_001_PATH: Final = (
    "configs/amendments/research_spec_v1_amendment_001_proposed.json"
)
AMENDMENT_ID: Final = "v1-amendment-001"
PROPOSED_STATUS: Final = "PROPOSED"
_SHA256: Final = re.compile(r"[0-9a-f]{64}")


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_proposed_amendment(
    root: Path,
    *,
    path: str = AMENDMENT_001_PATH,
    git_runner: si.GitRunner | None = None,
    check_git: bool = False,
) -> si.VerificationReport:
    """Verify the proposed amendment at ``root / path``; never raises on tampering."""
    report = si.VerificationReport()
    file = root / path
    if not file.is_file():
        report.add("amendment_file_present", False, path)
        return report
    report.add("amendment_file_present", True)
    try:
        doc = _read(file)
    except ValueError as exc:
        report.add("amendment_parses", False, str(exc))
        return report
    report.add("amendment_parses", True)

    integrity = doc.get("integrity", {})
    recomputed = canonical_digest(doc)
    report.add(
        "amendment_digest_recomputes",
        integrity.get("amendment_digest_sha256") == recomputed,
        f"stored {integrity.get('amendment_digest_sha256')} recomputed {recomputed}",
    )
    report.add(
        "amendment_is_not_a_freeze_digest", integrity.get("is_freeze_digest") is False
    )
    report.add("amendment_id", doc.get("amendment_id") == AMENDMENT_ID)
    report.add("amends_v1", doc.get("amends_version") == "v1")
    report.add(
        "status_is_proposed",
        doc.get("status") == PROPOSED_STATUS,
        str(doc.get("status")),
    )
    report.add(
        "not_approved",
        doc.get("approved_by") is None and doc.get("approved_at") is None,
    )
    report.add("does_not_open_holdout", doc.get("opens_holdout") is False)
    report.add("no_freeze_tag_recorded", doc.get("freeze_tag") is None)

    _verify_parent(root, doc, report)
    _verify_recorded_files(root, doc, report)
    _verify_holdout(doc, report)
    if check_git:
        _verify_git(root, report, git_runner or si._git_runner)
    return report


def _verify_parent(
    root: Path, doc: Mapping[str, Any], report: si.VerificationReport
) -> None:
    parent = doc.get("parent", {})
    report.add(
        "parent_digest_is_frozen_v1",
        parent.get("digest_sha256") == si.FROZEN_V1_DIGEST
        and doc.get("integrity", {}).get("amends_spec_digest_sha256")
        == si.FROZEN_V1_DIGEST,
    )
    report.add("parent_tag_recorded", parent.get("freeze_tag") == si.FREEZE_TAG)
    spec_path = root / si.SPEC_PATH
    if spec_path.is_file():
        report.add(
            "parent_file_hash_recorded",
            parent.get("file_sha256") == si.file_sha256(spec_path),
        )
    else:  # pragma: no cover - the original verifier reports this too
        report.add("parent_file_hash_recorded", False, si.SPEC_PATH)
    original = si.verify_specification(root)
    report.add(
        "original_specification_intact",
        original.ok,
        "; ".join(f"{c.name}: {c.detail}" for c in original.failures()),
    )


def _verify_recorded_files(
    root: Path, doc: Mapping[str, Any], report: si.VerificationReport
) -> None:
    for group in ("unchanged_artifacts", "new_code", "evidence"):
        recorded = doc.get("file_hashes", {}).get(group, {})
        report.add(f"{group}_recorded", bool(recorded))
        for rel, expected in sorted(recorded.items()):
            file = root / rel
            actual = si.file_sha256(file) if file.is_file() else None
            ok = actual == expected and _SHA256.fullmatch(str(expected)) is not None
            report.add(f"{group}:{rel}", ok, f"expected {expected} actual {actual}")
    # the original pinned modules must still equal the hashes in the frozen spec
    frozen_modules = doc.get("file_hashes", {}).get("unchanged_artifacts", {})
    report.add(
        "frozen_modules_listed",
        all(rel in frozen_modules for rel in FROZEN_CODE_MODULES),
    )


def _verify_holdout(doc: Mapping[str, Any], report: si.VerificationReport) -> None:
    governance = doc.get("governance", {})
    report.add(
        "holdout_stays_sealed",
        governance.get("holdout_state") == "sealed"
        and governance.get("holdout_access_changed") is False,
    )
    policy = AccessPolicy({"HC-257": "holdout"})
    try:
        policy.grant("HC-257", "parse")
    except SealedHoldoutError:
        report.add("holdout_denied_by_access_policy", True)
    else:  # pragma: no cover
        report.add("holdout_denied_by_access_policy", False)


def _verify_git(
    root: Path, report: si.VerificationReport, runner: si.GitRunner
) -> None:
    code, out = runner(["tag", "--list"], root)
    tags = out.decode().split() if code == 0 else []
    extra = [t for t in tags if t != si.FREEZE_TAG]
    report.add("no_additional_freeze_tag", not extra, ", ".join(extra))
    code, target = runner(["rev-parse", f"refs/tags/{si.FREEZE_TAG}^{{commit}}"], root)
    report.add("freeze_tag_resolves", code == 0 and len(target.decode().strip()) == 40)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--check-git", action="store_true")
    args = parser.parse_args(argv)
    report = verify_proposed_amendment(args.root, check_git=args.check_git)
    print(report.render())
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

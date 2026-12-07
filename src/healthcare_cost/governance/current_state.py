"""Current-state governance verifier (Phase 6A).

Two different things were conflated before this module existed:

* a *historical checkpoint assertion* -- ``amendment_integrity`` (the Phase 2D verifier
  of the amendment-001 **proposal**) asserts ``no_additional_freeze_tag``.  That was true
  at the proposal checkpoint, when ``research-spec-v1`` was the only tag.  It cannot hold
  once the approval itself created ``research-spec-v1-amendment-001``, and it has not
  held since.  The verifier is a faithful record of that checkpoint and is **not**
  modified, disabled or bypassed; its output stays reproducible;
* *current integrity* -- is the repository's tag set exactly the set of explicitly
  authorized tags, unmoved, annotated, and bound to their governing records?

This module answers the second question.  It (1) runs the historical verifier unchanged
and requires that its only failure is exactly that checkpoint assertion, with the extra
tags it names equal to the authorized subsequent tags; (2) checks the tag set against
``configs/authorized_subsequent_tags.json`` (names, annotated, pinned commits unmoved,
ancestry, governing records and digests); (3) verifies the current approved-amendment
and frozen-protocol verifiers.  It never creates, moves or deletes a tag.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

from healthcare_cost.data.specification import canonical_digest
from healthcare_cost.governance import amendment_002 as a2
from healthcare_cost.governance import amendment_approval as aa
from healthcare_cost.governance import amendment_integrity as ai
from healthcare_cost.governance import spec_integrity as si

REGISTRY_PATH: Final = "configs/authorized_subsequent_tags.json"
DOC_PATH: Final = "docs/current_state_verification.md"
HISTORICAL_CHECK: Final = "no_additional_freeze_tag"
#: tag whose own commit contains the registry that lists it: pinned by its governing
#: protocol verifier (tag content equals file) instead of by a recorded commit
SELF_REFERENTIAL_TAGS: Final = frozenset(
    {"financial-risk-protocol-v1", "final-holdout-protocol-v1"}
)
#: self-referential tag -> protocol file whose FROZEN status makes the tag mandatory
SELF_REFERENTIAL_PROTOCOLS: Final = {
    "financial-risk-protocol-v1": "configs/financial_risk_protocol_v1.json",
    "final-holdout-protocol-v1": "configs/final_holdout_protocol_v1.json",
}


def _git(root: Path, *args: str) -> tuple[int, str]:
    out = subprocess.run(
        ["git", *args], cwd=root, capture_output=True, check=False, text=True
    )
    return out.returncode, out.stdout.strip()


def load_registry(root: Path) -> dict[str, Any]:
    return json.loads((root / REGISTRY_PATH).read_text("utf-8"))  # type: ignore[no-any-return]


def registry_digest(doc: dict[str, Any]) -> str:
    return canonical_digest({k: v for k, v in doc.items() if k != "integrity"})


def verify_current_state(root: Path) -> si.VerificationReport:
    """Current-state tag/governance integrity (never modifies anything)."""
    report = si.VerificationReport()
    path = root / REGISTRY_PATH
    if not path.is_file():
        report.add("registry_present", False, REGISTRY_PATH)
        return report
    reg = load_registry(root)
    report.add(
        "registry_digest_recomputes",
        reg.get("integrity", {}).get("registry_digest_sha256") == registry_digest(reg),
    )
    tags = reg["tags"]
    names = {t["tag"] for t in tags}
    # 1. the historical verifier is run unchanged; only the checkpoint assertion may fail
    hist = ai.verify_proposed_amendment(root, check_git=True)
    failed = [c for c in hist.checks if not c.ok]
    only_checkpoint = [c.name for c in failed] == [HISTORICAL_CHECK]
    report.add(
        "historical_verifier_fails_only_its_checkpoint_assertion",
        only_checkpoint or not failed,
        "failures: " + ", ".join(c.name for c in failed),
    )
    if failed:
        named = set(failed[0].detail.replace(" ", "").split(",")) - {""}
        report.add(
            "tags_named_by_historical_assertion_are_authorized",
            named <= names,
            f"unauthorized: {sorted(named - names)}",
        )
    # 2. actual tags vs the authorized registry
    code, out = _git(root, "tag", "--list")
    actual = set(out.split()) if code == 0 else set()
    allowed = names | {si.FREEZE_TAG}
    report.add(
        "no_unauthorized_tag",
        actual <= allowed,
        f"unauthorized: {sorted(actual - allowed)}",
    )
    pending_ok: set[str] = set()
    for tag_name, rel in SELF_REFERENTIAL_PROTOCOLS.items():
        pf = root / rel
        frozen = (
            pf.is_file() and json.loads(pf.read_text("utf-8")).get("status") == "FROZEN"
        )
        if not frozen:
            pending_ok.add(tag_name)
    missing = sorted(t for t in names - actual - pending_ok)
    report.add("all_authorized_tags_present", not missing, f"missing: {missing}")
    _, head = _git(root, "rev-parse", "HEAD")
    for t in tags:
        name = t["tag"]
        if name not in actual:
            continue
        c1, kind = _git(root, "cat-file", "-t", f"refs/tags/{name}")
        report.add(f"{name}:annotated", c1 == 0 and kind == "tag")
        c2, commit = _git(root, "rev-parse", f"{name}^{{commit}}")
        pinned = t.get("commit")
        if pinned is not None:
            report.add(
                f"{name}:commit_unmoved",
                c2 == 0 and commit == pinned,
                f"actual {commit} pinned {pinned}",
            )
        elif name not in SELF_REFERENTIAL_TAGS:
            report.add(f"{name}:commit_pinned", False, "no pinned commit recorded")
        c3, _ = _git(root, "merge-base", "--is-ancestor", f"{name}^{{commit}}", head)
        report.add(f"{name}:ancestor_of_head", c3 == 0)
        record = t.get("governing_record")
        if record:
            rpath = root / record["path"]
            digest = si.file_sha256(rpath) if rpath.is_file() else None
            if record.get("kind") == "file_sha256":
                report.add(
                    f"{name}:governing_record_hash",
                    digest == record["sha256"],
                    f"{record['path']}",
                )
            else:
                ok = rpath.is_file()
                if ok:
                    doc = json.loads(rpath.read_text("utf-8"))
                    cur = doc
                    for part in record["digest_field"].split("."):
                        cur = cur.get(part) if isinstance(cur, dict) else None
                    ok = cur == record["digest_sha256"]
                report.add(f"{name}:governing_record_digest", ok, record["path"])
    # 3. the current-state verifiers of the governing records
    report.add(
        "research_specification_verifies",
        si.verify_specification(root, check_git_tag=True).ok,
    )
    report.add(
        "amendment_001_current_verifier",
        aa.verify_approved_amendment(root, check_git=True).ok,
    )
    report.add(
        "amendment_002_current_verifier", a2.verify_amendment(root, check_git=True).ok
    )
    final_path = root / SELF_REFERENTIAL_PROTOCOLS["final-holdout-protocol-v1"]
    if (
        final_path.is_file()
        and json.loads(final_path.read_text("utf-8")).get("status") == "FROZEN"
    ):
        from healthcare_cost.final_holdout import protocol as final_protocol

        problems = final_protocol.verify_protocol(root, check_git=True)
        report.add(
            "final_holdout_protocol_current_verifier",
            not problems,
            "; ".join(problems[:3]),
        )
    return report


#: (tag, phase, purpose, governing record path or None)
_AUTHORIZED: Final = (
    (
        "research-spec-v1-amendment-001",
        "2E",
        "approval of specification amendment 001",
        aa.APPROVED_PATH,
    ),
    (
        "research-spec-v1-amendment-002",
        "4A",
        "approval of specification amendment 002",
        a2.APPROVED_PATH,
    ),
    (
        "model-development-protocol-v1",
        "4A",
        "freeze of the Phase 4 model-development protocol",
        "configs/model_development_protocol_v1.json",
    ),
    (
        "predictive-uncertainty-protocol-v1",
        "5B",
        "freeze of the Phase 5 predictive-uncertainty protocol",
        "configs/predictive_uncertainty_protocol_v1.json",
    ),
    (
        "financial-risk-protocol-v1",
        "6A/6B",
        "freeze of the Phase 6 financial-risk protocol (self-referential: pinned by its protocol verifier)",
        None,
    ),
    (
        "final-holdout-protocol-v1",
        "7A",
        "freeze of the Phase 7A final holdout protocol (self-referential: pinned by its protocol verifier)",
        None,
    ),
)


def build_registry(root: Path) -> dict[str, Any]:
    """Registry of the explicitly authorized subsequent tags (current repository state)."""
    entries: list[dict[str, Any]] = []
    _, freeze_commit = _git(root, "rev-parse", f"{si.FREEZE_TAG}^{{commit}}")
    for tag, phase, purpose, record in _AUTHORIZED:
        code, commit = _git(root, "rev-parse", f"{tag}^{{commit}}")
        pinned = commit if code == 0 and tag not in SELF_REFERENTIAL_TAGS else None
        entry: dict[str, Any] = {
            "tag": tag,
            "phase": phase,
            "purpose": purpose,
            "commit": pinned,
            "governing_record": None,
        }
        if record is not None:
            entry["governing_record"] = {
                "kind": "file_sha256",
                "path": record,
                "sha256": si.file_sha256(root / record),
            }
        entries.append(entry)
    doc: dict[str, Any] = {
        "document": "authorized_subsequent_tags",
        "schema_version": 1,
        "original_freeze_tag": si.FREEZE_TAG,
        "original_freeze_commit": freeze_commit,
        "purpose": "records which tags other than the original freeze tag are authorized, so that the repository's current tag set can be verified without altering the historical Phase 2D checkpoint assertion",
        "tags": entries,
        "rules": [
            "a tag absent from this list is unauthorized",
            "a pinned commit must still be the tag's commit (tags are never moved)",
            "a tag must be annotated and an ancestor of HEAD",
            "creating, moving or deleting a tag requires a new human-reviewed authorization and a new registry record",
        ],
        "signature": "none (tags are ordinary unsigned annotated local tags; no signing is claimed)",
    }
    doc["integrity"] = {
        "registry_digest_sha256": registry_digest(doc),
        "digest_convention": "sha256 of canonical JSON of every top-level field except 'integrity'",
    }
    return doc


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    sub = parser.add_subparsers(dest="command")
    b = sub.add_parser("build", help="write the registry from the current repository")
    b.add_argument("--write", action="store_true")
    sub.add_parser("verify", help="verify the current state (default)")
    args = parser.parse_args(argv)
    if args.command == "build":
        doc = build_registry(args.root)
        text = json.dumps(doc, indent=2, sort_keys=True) + "\n"
        if args.write:
            (args.root / REGISTRY_PATH).write_text(text, encoding="utf-8")
        print(doc["integrity"]["registry_digest_sha256"])
        return 0
    rep = verify_current_state(args.root)
    print(rep.render())
    return 0 if rep.ok else 1


if __name__ == "__main__":
    sys.exit(_main())

"""Finalization of specification amendment 001 and its integrity verifier.

The approved amendment is a **separate, immutable record** linked to the original
proposal (``..._amendment_001_proposed.json``, never edited) and to the original
frozen specification (``research_specification_v1.json``, never edited).  An
amendment manifest lists approved amendments; the original specification manifest
is left untouched.

No cryptographic signature is claimed: no signing key is configured, so the
annotated git tag is an ordinary unsigned annotated tag.

Build::

    python -m healthcare_cost.governance.amendment_approval build
    python -m healthcare_cost.governance.amendment_approval verify [--check-git]
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from healthcare_cost.data.specification import canonical_digest
from healthcare_cost.governance import amendment_integrity as proposal
from healthcare_cost.governance import spec_integrity as si
from healthcare_cost.inference import conditions

APPROVED_PATH: Final = "configs/amendments/research_spec_v1_amendment_001.json"
MANIFEST_PATH: Final = "configs/amendments/amendment_manifest.json"
TAG_RECORD_PATH: Final = "configs/amendments/amendment_001_tag_record.json"
AMENDMENT_TAG: Final = "research-spec-v1-amendment-001"
PROPOSAL_DIGEST: Final = (
    "fa46f2df08020514954e6269648c077dd8f63b30b840520cd6a3911705cb79d8"
)
PROPOSAL_COMMIT: Final = "fcac2fa"
APPROVED_ON: Final = "2026-12-02"
CODE_FILES: Final = (
    "src/healthcare_cost/inference/conditions.py",
    "src/healthcare_cost/governance/amendment_approval.py",
)

FINAL_RESTRICTIONS: Final[list[dict[str, str]]] = [
    {
        "id": "R1",
        "topic": "survey eligibility",
        "provision": "Estimand A is unchanged. Primary estimands B and C use A AND ALL5RDS == 1. The expanded R7 cohort is retained as a sensitivity. The approved equal-panel composite weighting formulas are preserved and composite totals stay distinct from equal-panel means.",
    },
    {
        "id": "R2",
        "topic": "H1-H3 inference",
        "provision": "Approved: PSU-clustered stratified linearized t procedure on paired squared-error differences, one-sided, Student t with design df (#PSU - #strata), minimum design df 100, conditional on the fitted models, with the synthetic-validation limitations disclosed. The primary effect size is the RMSE improvement in dollars. A finite, strictly positive variance estimate is required. The influential-PSU diagnostics and numerical failure conditions are predefined (see inferential_conditions). The design-df threshold alone is not evidence of inferential validity. If any required condition fails, the affected comparison is reported descriptively without a formal rejection claim. No alternative inference method may be chosen after holdout results are inspected.",
    },
    {
        "id": "R3",
        "topic": "H4",
        "provision": "H4 is retained as a prespecified DESCRIPTIVE expenditure-capture research question. No formal confirmatory rejection claim is made with the fixed-top-k linearized t procedure, because the fixed-set procedure does not fully account for uncertainty in the sample-dependent ranking cutoff. Retained: top-5% capacity as the primary descriptive comparison; top-1% and top-10% sensitivities; full-rank-recomputation Rao-Wu uncertainty diagnostics; household-bootstrap diagnostics; the perfect-hindsight upper bound. These uncertainty diagnostics are labelled as diagnostics with limitations; nominal 95% coverage and nominal 5% error control are not claimed unless independently justified.",
    },
    {
        "id": "R4",
        "topic": "multiplicity",
        "provision": "The original four-comparison Holm family is preserved. H4 receives a non-rejecting placeholder p-value of 1 solely for the multiplicity calculation; the placeholder is never reported as an estimated H4 p-value. The same conservative placeholder is applied to any H1-H3 comparison that fails its prespecified inferential requirements. The multiplicity burden is never reduced after observing results.",
    },
    {
        "id": "R5",
        "topic": "other decisions",
        "provision": "The PSU-grouped cross-validation sensitivity is approved. Weighted B/C and secondary-payer inference remain descriptive. The post hoc synthetic scenarios and their explicit deviation labels are preserved. No further synthetic inference method search is conducted in Phase 3.",
    },
    {
        "id": "R6",
        "topic": "finality",
        "provision": "This record is a separate immutable record linked to the proposal and to the original specification; research-spec-v1 and its tag remain unchanged. No signature is claimed. No remote or push is authorized.",
    },
]

SUPERSEDED_PROPOSAL_PROVISIONS: Final[list[dict[str, str]]] = [
    {
        "proposal_provision": "H4: formal inference retained conditionally with the fixed-top-k linearized t",
        "final": "H4 is descriptive only; the fixed-set procedure is not used for a rejection claim",
    },
    {
        "proposal_provision": "Holm over H1-H4 using each procedure's p-values",
        "final": "Holm over H1-H4 with the placeholder p = 1 for H4 and for any failed H1-H3 comparison",
    },
    {
        "proposal_provision": "fallback to descriptive reporting when design df < 100",
        "final": "design df >= 100 is necessary, not sufficient; the full set of inferential conditions applies",
    },
]


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def build_approved(root: Path) -> dict[str, Any]:
    """The approved amendment record (digest in ``integrity``)."""
    proposal_file = root / proposal.AMENDMENT_001_PATH
    proposed = _read(proposal_file)
    if proposed["integrity"]["amendment_digest_sha256"] != PROPOSAL_DIGEST:
        raise ValueError("proposal digest differs from the approved checkpoint")
    spec_path = root / si.SPEC_PATH
    doc: dict[str, Any] = {
        "document": "research_spec_amendment",
        "schema_version": 1,
        "amends_version": "v1",
        "amendment_id": proposal.AMENDMENT_ID,
        "sequence": 1,
        "status": "APPROVED",
        "approved_by": "project owner (human review); identity not cryptographically verified",
        "approved_at": APPROVED_ON,
        "approval_basis": "written instruction opening Phase 3 (approving checkpoint fcac2fa with the final restrictions recorded below)",
        "approval_scope": "specification amendment 001 only: survey eligibility, inference restrictions, multiplicity treatment and the PSU-grouped CV sensitivity; authorizes development-only exploratory analysis in Phase 3",
        "opens_holdout": False,
        "freeze_tag": AMENDMENT_TAG,
        "signature": {
            "cryptographically_signed": False,
            "note": "no signing key is configured; the annotated git tag is unsigned and no cryptographic signing is claimed",
        },
        "parent": {
            "digest_sha256": si.FROZEN_V1_DIGEST,
            "file_sha256": si.file_sha256(spec_path),
            "freeze_tag": si.FREEZE_TAG,
            "treatment": "preserved byte-for-byte; never edited",
        },
        "proposal": {
            "path": proposal.AMENDMENT_001_PATH,
            "file_sha256": si.file_sha256(proposal_file),
            "amendment_digest_sha256": PROPOSAL_DIGEST,
            "approved_checkpoint_commit": PROPOSAL_COMMIT,
            "treatment": "preserved byte-for-byte; superseded only where this record says so",
        },
        "final_restrictions": FINAL_RESTRICTIONS,
        "superseded_proposal_provisions": SUPERSEDED_PROPOSAL_PROVISIONS,
        "inferential_conditions": conditions.POLICY_RECORD,
        "inferential_conditions_note": "predefined before any holdout access; prespecified conventions, not simulation-calibrated; applied only at confirmation; Phase 3 evaluates them on synthetic input only",
        "multiplicity": {
            "family": ["H1", "H2", "H3", "H4"],
            "method": "Holm step-down at alpha = 0.05, m = 4 (unchanged)",
            "h4_placeholder_p_value": conditions.PLACEHOLDER_P_VALUE,
            "placeholder_is_not_an_estimate": True,
        },
        "h4_descriptive_programme": {
            "primary_capacity": "top 5% (k = ceil(0.05 n))",
            "sensitivities": ["top 1%", "top 10%"],
            "diagnostics": [
                "full-rank-recomputation Rao-Wu",
                "household bootstrap",
                "perfect-hindsight upper bound",
            ],
            "limitations": "diagnostics only; they ignore weights and any dependence beyond the resampling unit; nominal coverage is not claimed",
        },
        "governance": {
            "holdout_state": "sealed",
            "holdout_access_changed": False,
            "remote": None,
            "push_authorized": False,
        },
        "file_hashes": {
            "code": {rel: si.file_sha256(root / rel) for rel in CODE_FILES},
        },
    }
    doc["integrity"] = {
        "amends_spec_digest_sha256": si.FROZEN_V1_DIGEST,
        "amendment_digest_sha256": canonical_digest(doc),
        "is_freeze_digest": False,
        "digest_convention": "sha256 of canonical JSON (sorted keys, compact separators, ascii) of every top-level field except 'integrity'",
    }
    return doc


def build_manifest(root: Path) -> dict[str, Any]:
    approved = _read(root / APPROVED_PATH)
    return {
        "schema_version": 1,
        "document": "amendment_manifest",
        "rule": "approved amendments only; the original specification manifest is not modified",
        "parent_specification_digest_sha256": si.FROZEN_V1_DIGEST,
        "amendments": [
            {
                "amendment_id": approved["amendment_id"],
                "path": APPROVED_PATH,
                "file_sha256": si.file_sha256(root / APPROVED_PATH),
                "digest_sha256": approved["integrity"]["amendment_digest_sha256"],
                "status": approved["status"],
                "tag": AMENDMENT_TAG,
                "proposal_digest_sha256": PROPOSAL_DIGEST,
                "approval_scope": approved["approval_scope"],
                "tag_target": "recorded in amendment_001_tag_record.json (the commit that introduces this manifest's record)",
                "signed": False,
            }
        ],
    }


# --------------------------------------------------------------------- verification
def verify_approved_amendment(
    root: Path,
    *,
    check_git: bool = False,
    git_runner: si.GitRunner | None = None,
) -> si.VerificationReport:
    """Verify the approved record, its manifest, the proposal and the original spec."""
    report = si.VerificationReport()
    path = root / APPROVED_PATH
    if not path.is_file():
        report.add("approved_record_present", False, APPROVED_PATH)
        return report
    report.add("approved_record_present", True)
    doc = _read(path)
    integrity = doc.get("integrity", {})
    report.add(
        "approved_digest_recomputes",
        integrity.get("amendment_digest_sha256") == canonical_digest(doc),
    )
    report.add("status_is_approved", doc.get("status") == "APPROVED")
    report.add(
        "approval_recorded",
        bool(doc.get("approved_by")) and bool(doc.get("approved_at")),
    )
    report.add("does_not_open_holdout", doc.get("opens_holdout") is False)
    report.add(
        "no_cryptographic_signature_claimed",
        doc.get("signature", {}).get("cryptographically_signed") is False,
    )
    report.add("tag_name_recorded", doc.get("freeze_tag") == AMENDMENT_TAG)
    report.add(
        "parent_digest_is_frozen_v1",
        doc.get("parent", {}).get("digest_sha256") == si.FROZEN_V1_DIGEST
        and integrity.get("amends_spec_digest_sha256") == si.FROZEN_V1_DIGEST,
    )
    spec_file = root / si.SPEC_PATH
    report.add(
        "parent_file_hash_recorded",
        spec_file.is_file()
        and doc.get("parent", {}).get("file_sha256") == si.file_sha256(spec_file),
    )
    original = si.verify_specification(root)
    report.add(
        "original_specification_intact",
        original.ok,
        "; ".join(c.name for c in original.failures()),
    )
    _verify_proposal_link(root, doc, report)
    report.add(
        "inferential_conditions_match_code",
        doc.get("inferential_conditions") == conditions.POLICY_RECORD,
    )
    report.add(
        "h4_placeholder_is_one",
        doc.get("multiplicity", {}).get("h4_placeholder_p_value") == 1.0,
    )
    for rel, expected in sorted(doc.get("file_hashes", {}).get("code", {}).items()):
        file = root / rel
        actual = si.file_sha256(file) if file.is_file() else None
        report.add(f"code:{rel}", actual == expected, f"expected {expected}")
    report.add(
        "holdout_stays_sealed",
        doc.get("governance", {}).get("holdout_state") == "sealed"
        and doc.get("governance", {}).get("holdout_access_changed") is False,
    )
    _verify_manifest(root, doc, report)
    if check_git:
        _verify_git(root, doc, report, git_runner or si._git_runner)
    return report


def _verify_proposal_link(
    root: Path, doc: Mapping[str, Any], report: si.VerificationReport
) -> None:
    link = doc.get("proposal", {})
    file = root / proposal.AMENDMENT_001_PATH
    report.add(
        "proposal_file_hash_recorded",
        file.is_file() and link.get("file_sha256") == si.file_sha256(file),
    )
    report.add(
        "proposal_digest_recorded",
        link.get("amendment_digest_sha256") == PROPOSAL_DIGEST,
    )
    verdict = proposal.verify_proposed_amendment(root)
    report.add(
        "proposal_intact",
        verdict.ok,
        "; ".join(c.name for c in verdict.failures()),
    )


def _verify_manifest(
    root: Path, doc: Mapping[str, Any], report: si.VerificationReport
) -> None:
    path = root / MANIFEST_PATH
    if not path.is_file():
        report.add("amendment_manifest_present", False, MANIFEST_PATH)
        return
    manifest = _read(path)
    entries = manifest.get("amendments", [])
    entry = entries[0] if len(entries) == 1 else {}
    report.add("amendment_manifest_single_entry", len(entries) == 1)
    report.add(
        "manifest_file_hash",
        entry.get("file_sha256") == si.file_sha256(root / APPROVED_PATH),
    )
    report.add(
        "manifest_digest",
        entry.get("digest_sha256") == doc["integrity"]["amendment_digest_sha256"],
    )
    report.add("manifest_status_approved", entry.get("status") == "APPROVED")
    report.add("manifest_signed_false", entry.get("signed") is False)
    original = _read(root / si.MANIFEST_PATH)
    report.add("original_manifest_has_no_amendments", original.get("amendments") == [])


def _verify_git(
    root: Path,
    doc: Mapping[str, Any],
    report: si.VerificationReport,
    runner: si.GitRunner,
) -> None:
    code, kind = runner(["cat-file", "-t", f"refs/tags/{AMENDMENT_TAG}"], root)
    report.add("amendment_tag_is_annotated", code == 0 and kind.strip() == b"tag")
    if code != 0:
        return
    code, target = runner(["rev-parse", f"refs/tags/{AMENDMENT_TAG}^{{commit}}"], root)
    commit = target.decode().strip()
    report.add("amendment_tag_resolves", code == 0 and len(commit) == 40)
    code, content = runner(["show", f"{AMENDMENT_TAG}:{APPROVED_PATH}"], root)
    report.add(
        "record_equals_tag_content",
        code == 0 and content == (root / APPROVED_PATH).read_bytes(),
    )
    code, message = runner(["tag", "-n99", "--list", AMENDMENT_TAG], root)
    report.add(
        "tag_message_records_digest",
        doc["integrity"]["amendment_digest_sha256"] in message.decode(),
    )
    code, original = runner(
        ["rev-parse", f"refs/tags/{si.FREEZE_TAG}^{{commit}}"], root
    )
    report.add(
        "original_tag_unchanged",
        code == 0 and original.decode().strip() == proposal_original_commit(),
    )
    record = root / TAG_RECORD_PATH
    if record.is_file():
        data = _read(record)
        report.add("tag_record_target_matches", data.get("tag_target_commit") == commit)
        report.add(
            "tag_record_digest_matches",
            data.get("amendment_digest_sha256")
            == doc["integrity"]["amendment_digest_sha256"],
        )


def proposal_original_commit() -> str:
    """Commit the original ``research-spec-v1`` tag points at (approved in Phase 2C)."""
    return "7c0f3eb3188be33224992a7d5b60c6b1728d52ee"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="write the approved record and manifest")
    build.add_argument("--root", type=Path, default=Path("."))
    verify = sub.add_parser("verify", help="verify the approved amendment")
    verify.add_argument("--root", type=Path, default=Path("."))
    verify.add_argument("--check-git", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "build":
        for rel in (APPROVED_PATH, MANIFEST_PATH):
            if (args.root / rel).exists():
                raise SystemExit(f"refusing to overwrite {rel}")
        record = build_approved(args.root)
        (args.root / APPROVED_PATH).write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        manifest = build_manifest(args.root)
        (args.root / MANIFEST_PATH).write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"digest {record['integrity']['amendment_digest_sha256']}")
        return 0
    result = verify_approved_amendment(args.root, check_git=args.check_git)
    print(result.render())
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

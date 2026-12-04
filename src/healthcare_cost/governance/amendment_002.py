"""Finalization of specification amendment 002 and its integrity verifier.

Amendment 002 records the human-review decision (Option C, mixed approval) on the four
protocol departures proposed in Phase 4A (U1-U4) and the additional revisions to the
model-development protocol made at the same review.  Like amendment 001 it is a
**separate immutable record**: ``research-spec-v1``, approved amendment 001 and the Phase
4A proposal document are never edited.  The original amendment manifest (which lists
amendment 001 only) is likewise left untouched; amendment 002 has its own record, tag
record and this verifier.

No cryptographic signature is claimed: no signing key is configured, so the annotated
git tag is an ordinary unsigned annotated tag.

    python -m healthcare_cost.governance.amendment_002 build
    python -m healthcare_cost.governance.amendment_002 verify [--check-git]
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

from healthcare_cost.data.specification import canonical_digest
from healthcare_cost.governance import amendment_approval as aa
from healthcare_cost.governance import spec_integrity as si

APPROVED_PATH: Final = "configs/amendments/research_spec_v1_amendment_002.json"
TAG_RECORD_PATH: Final = "configs/amendments/amendment_002_tag_record.json"
AMENDMENT_ID: Final = "v1-amendment-002"
AMENDMENT_TAG: Final = "research-spec-v1-amendment-002"
PROPOSAL_PATH: Final = "docs/research_spec_amendment_002_proposal.md"
PROPOSAL_FILE_SHA256: Final = (
    "d6682b8d831f1aa6e9242fdd80fb3a85f6f27b07a78692ddfda8d9226c2b2855"
)
PROPOSAL_COMMIT: Final = "361c8c7"
PROPOSED_PROTOCOL_DIGEST: Final = (
    "97ce6be5afbdfa51a7dc6d0d037669bb4ccb103430fb442398f6f26b1aaee6a1"
)
APPROVED_ON: Final = "2026-12-04"

RESOLUTIONS: Final[list[dict[str, Any]]] = [
    {
        "id": "U1",
        "topic": "H3 candidate and comparator",
        "decision": "APPROVED",
        "provision": "The confirmatory H3 compares the nested-selected NONLINEAR procedure (random forest, histogram gradient boosting) with the nested-selected ACTUARIAL procedure (two-part logistic x Gamma, Tweedie GLM). Hyperparameter selection and family selection both occur inside the relevant training partition. The original frozen comparison (one gradient-boosting family against the traditional winner) is retained as a descriptive sensitivity. The confirmatory family stays H1-H4 (m = 4); it is not expanded.",
        "supersedes": "research-spec-v1 H3 (candidate M4, comparator the traditional winner) for confirmatory purposes",
    },
    {
        "id": "U2",
        "topic": "Tweedie power",
        "decision": "APPROVED",
        "provision": "Tweedie power and regularization are selected jointly on inner-validation MSE over the approved 12-configuration grid (power 1.1/1.5/1.9 x alpha 0/0.01/0.1/1). Deviance uses the common evaluation power 1.5 and the prespecified $1 prediction floor in deviance calculations only; the floor is never applied to RMSE or any other primary prediction calculation. The selected fitting power is not interpreted as an independently validated distributional parameter.",
        "supersedes": "research-spec-v1 tweedie_power rule (chosen on development CV deviance; one common power)",
    },
    {
        "id": "U3",
        "topic": "additional model families",
        "decision": "APPROVED",
        "provision": "Random forest and ridge regression are approved. Random forest is eligible for the nonlinear and overall selection rosters. Ridge is a descriptive linear benchmark outside every selection roster. OLS remains the predefined H2 comparator.",
        "supersedes": "research-spec-v1 candidate_families (M0-M4 only)",
    },
    {
        "id": "U4",
        "topic": "H1 operationalization",
        "decision": "APPROVED",
        "provision": "The same predefined traditional selection procedure (roster: OLS, Tweedie GLM, two-part model; hyperparameters and family selected inside each training partition) is run independently under the 54-variable primary policy and the 35-variable no-prior-year-expenditure policy, on identical evaluation observations and household folds. H1 estimates the incremental predictive value of access to expenditure information under that procedure; it is not a fixed-model coefficient or causal feature-effect analysis. The same-model-class comparison is retained as a descriptive sensitivity (hyperparameters independently selected within the class, training data only).",
        "supersedes": "research-spec-v1 H1 comparator wording ('the same model class')",
    },
]

REVISIONS: Final[list[dict[str, Any]]] = [
    {
        "id": "R1",
        "topic": "primary selection objective and primary development metric",
        "provision": "Primary inner-validation selection uses PERSON-POOLED MSE: squared prediction errors are pooled over all inner-validation observations and divided by their total count. This aligns selection with estimand A and with the primary pooled RMSE (square root of the person-pooled MSE). Equal-panel MSE and its square root are retained as secondary metrics; an average of panel RMSEs is never reported as a pooled RMSE. The relative tie tolerance of 1e-6 and the deterministic simplicity preference are preserved: with best score s*, every candidate with score <= s* (1 + 1e-6) is tied and the simplest tied candidate wins (a best score of exactly 0 admits only exact ties).",
        "supersedes": "research-spec-v1 selection.metric_for_selection (equal-panel pooled RMSE) for development selection and the primary development metric",
    },
    {
        "id": "R2",
        "topic": "accounting reconciliation",
        "provision": "The reconciliation of the eight-source and ten-source expenditure residuals is accepted (the identities are the same residual). Rounding is described only as a possible explanation; the cause of the residual is unresolved unless supported by documentary evidence or a demonstrated accounting mechanism. Official expenditure values are retained unchanged. The original Phase 3 report and the Phase 4A correction document are preserved (the correction document is revised only to withdraw the stronger causal wording).",
    },
    {
        "id": "R3",
        "topic": "failure policy",
        "provision": "A configuration that fails in an inner fold is excluded from selection within that training partition. A failed outer-training refit may fall back to the next-ranked valid configuration selected using only that partition. If an entire family fails within a training partition, a predefined multi-family selection procedure may use the remaining valid families within that partition; failures in one outer fold never retroactively change the roster in another fold. Failed predictions are never silently replaced by historical means. A standalone family without valid predictions for every eligible evaluation observation has its full out-of-fold evaluation labelled INCOMPLETE and no apparently comparable primary score is computed on a subset. If an entire required hypothesis-comparison procedure fails, the comparison is stopped or reported as incomplete. All failures and fallback selections are recorded.",
        "supersedes": "Phase 4A proposed global family-removal rule",
    },
    {
        "id": "R4",
        "topic": "sensitivity rosters",
        "provision": "Restricted-roster sensitivity runs that exclude random forest are approved where computationally justified and must be labelled as restricted; their results are not full-roster comparisons. The honest Panel 26 training to Panel 27 evaluation retains the complete applicable primary selection roster including random forest, and every preprocessing, tuning and family-selection decision for it uses Panel 26 only.",
    },
    {
        "id": "R5",
        "topic": "scope",
        "provision": "This amendment authorizes the finalization and freezing of the model-development protocol and, after that freeze, development-only modeling on HC-244 and HC-252. It does not open HC-257, authorize final holdout evaluation, predictive-distribution fitting, formal calibration development or portfolio simulation, and it does not freeze the final holdout protocol.",
    },
    {
        "id": "R6",
        "topic": "unchanged",
        "provision": "Unchanged: the specification's cohorts, outcome, estimand A, fold seeds and rules, the three fixed high-cost thresholds and the training-fold 95th-percentile rule, the tuning budget (at most 12 configurations per family, two workers, planning budget about two hours), amendment 001 (PSU-clustered inference, Holm m = 4 with the H4 placeholder, H4 descriptive) and the frozen inference modules.",
    },
]


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def build_approved(root: Path) -> dict[str, Any]:
    proposal_file = root / PROPOSAL_PATH
    if si.file_sha256(proposal_file) != PROPOSAL_FILE_SHA256:
        raise ValueError("the Phase 4A proposal document differs from the reviewed one")
    a1 = _read(root / aa.APPROVED_PATH)
    doc: dict[str, Any] = {
        "document": "research_spec_amendment",
        "schema_version": 1,
        "amends_version": "v1",
        "amendment_id": AMENDMENT_ID,
        "sequence": 2,
        "status": "APPROVED",
        "approved_by": "project owner (human review); identity not cryptographically verified",
        "approved_at": APPROVED_ON,
        "approval_basis": "written human-review decision opening Phase 4B (Option C, mixed approval of the Phase 4A proposal) with the additional protocol revisions recorded below",
        "approval_scope": "specification amendment 002 only: U1-U4 resolutions and revisions R1-R6; authorizes finalization of the model-development protocol and, after its freeze, development-only modeling on HC-244 and HC-252",
        "opens_holdout": False,
        "freeze_tag": AMENDMENT_TAG,
        "signature": {
            "cryptographically_signed": False,
            "note": "no signing key is configured; the annotated git tag is unsigned and no cryptographic signing is claimed",
        },
        "parent": {
            "digest_sha256": si.FROZEN_V1_DIGEST,
            "file_sha256": si.file_sha256(root / si.SPEC_PATH),
            "freeze_tag": si.FREEZE_TAG,
            "treatment": "preserved byte-for-byte; never edited",
        },
        "prior_amendment": {
            "amendment_id": a1["amendment_id"],
            "path": aa.APPROVED_PATH,
            "file_sha256": si.file_sha256(root / aa.APPROVED_PATH),
            "amendment_digest_sha256": a1["integrity"]["amendment_digest_sha256"],
            "tag": aa.AMENDMENT_TAG,
            "treatment": "preserved byte-for-byte; its inference provisions (R2-R4) remain in force",
        },
        "proposal": {
            "path": PROPOSAL_PATH,
            "file_sha256": PROPOSAL_FILE_SHA256,
            "phase4a_checkpoint_commit": PROPOSAL_COMMIT,
            "proposed_protocol_digest_sha256": PROPOSED_PROTOCOL_DIGEST,
            "treatment": "preserved byte-for-byte; superseded only where this record says so",
        },
        "resolutions": RESOLUTIONS,
        "revisions": REVISIONS,
        "confirmatory_family": {
            "hypotheses": ["H1", "H2", "H3", "H4"],
            "expanded": False,
            "multiplicity": "Holm m = 4 with the H4 placeholder p = 1 (amendment 001, unchanged)",
        },
        "governance": {
            "holdout_state": "sealed",
            "holdout_access_changed": False,
            "remote": None,
            "push_authorized": False,
            "final_holdout_protocol_frozen": False,
        },
    }
    doc["integrity"] = {
        "amends_spec_digest_sha256": si.FROZEN_V1_DIGEST,
        "amendment_digest_sha256": canonical_digest(doc),
        "is_freeze_digest": False,
        "digest_convention": "sha256 of canonical JSON (sorted keys, compact separators, ascii) of every top-level field except 'integrity'",
    }
    return doc


def verify_amendment(
    root: Path,
    *,
    check_git: bool = False,
    git_runner: si.GitRunner | None = None,
) -> si.VerificationReport:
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
    prior = aa.verify_approved_amendment(root)
    report.add(
        "amendment_001_intact",
        prior.ok,
        "; ".join(c.name for c in prior.failures()),
    )
    a1_file = root / aa.APPROVED_PATH
    link = doc.get("prior_amendment", {})
    report.add(
        "amendment_001_link_matches",
        a1_file.is_file()
        and link.get("file_sha256") == si.file_sha256(a1_file)
        and link.get("amendment_digest_sha256")
        == _read(a1_file)["integrity"]["amendment_digest_sha256"],
    )
    proposal_file = root / PROPOSAL_PATH
    report.add(
        "proposal_unchanged",
        proposal_file.is_file()
        and doc.get("proposal", {}).get("file_sha256") == si.file_sha256(proposal_file)
        and si.file_sha256(proposal_file) == PROPOSAL_FILE_SHA256,
    )
    report.add(
        "proposed_protocol_digest_recorded",
        doc.get("proposal", {}).get("proposed_protocol_digest_sha256")
        == PROPOSED_PROTOCOL_DIGEST,
    )
    report.add(
        "resolutions_complete",
        [r["id"] for r in doc.get("resolutions", [])] == ["U1", "U2", "U3", "U4"]
        and all(r.get("decision") == "APPROVED" for r in doc["resolutions"]),
    )
    report.add(
        "revisions_complete",
        [r["id"] for r in doc.get("revisions", [])]
        == ["R1", "R2", "R3", "R4", "R5", "R6"],
    )
    report.add(
        "confirmatory_family_not_expanded",
        doc.get("confirmatory_family", {}).get("hypotheses") == ["H1", "H2", "H3", "H4"]
        and doc["confirmatory_family"].get("expanded") is False,
    )
    report.add(
        "holdout_stays_sealed",
        doc.get("governance", {}).get("holdout_state") == "sealed"
        and doc.get("governance", {}).get("holdout_access_changed") is False
        and doc.get("governance", {}).get("final_holdout_protocol_frozen") is False,
    )
    if check_git:
        _verify_git(root, doc, report, git_runner or si._git_runner)
    return report


def _verify_git(
    root: Path, doc: dict[str, Any], report: si.VerificationReport, runner: si.GitRunner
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
    for tag, expected in ((si.FREEZE_TAG, aa.proposal_original_commit()),):
        code, out = runner(["rev-parse", f"refs/tags/{tag}^{{commit}}"], root)
        report.add(
            f"tag_unchanged:{tag}", code == 0 and out.decode().strip() == expected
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="write the approved record")
    build.add_argument("--root", type=Path, default=Path("."))
    verify = sub.add_parser("verify", help="verify the approved amendment")
    verify.add_argument("--root", type=Path, default=Path("."))
    verify.add_argument("--check-git", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "build":
        target = args.root / APPROVED_PATH
        if target.exists():
            raise SystemExit(f"refusing to overwrite {APPROVED_PATH}")
        record = build_approved(args.root)
        target.write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"digest {record['integrity']['amendment_digest_sha256']}")
        return 0
    result = verify_amendment(args.root, check_git=args.check_git)
    print(result.render())
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

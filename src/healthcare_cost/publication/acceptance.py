"""Final scientific acceptance manifest (Phase 8A).

The manifest binds, by SHA-256, everything that defines the accepted scientific record:

* the accepted result and its execution evidence;
* every frozen scientific protocol, recovery protocol, authorization and manifest;
* the development reports that the holdout evaluation inherited;
* the executor identities (original, R1-corrected, R3) and the frozen dependency code;
* the receipt-chain head and the single-use consumption facts;
* the annotated tags (object and commit).

It carries its own canonical digest.  ``verify`` recomputes every binding from the
current files and git metadata and reports each discrepancy; it never rewrites a frozen
file.  It reads no HC-257 record: only committed files, git metadata and, when present,
the *receipt files* (metadata, never holdout content) of the completed local run.

Presentation artifacts (README, documentation prose, figures, the generated markdown and
notebooks) are deliberately not bound here: they are regenerable and are covered by
deterministic-regeneration tests instead.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from healthcare_cost.final_holdout import protocol, receipts, spec

MANIFEST_PATH: Final = "reports/final_scientific_acceptance_manifest.json"
DOCUMENT: Final = "final_scientific_acceptance_manifest"
ACCEPTED_CHECKPOINT: Final = "63fd02702bf833f18e0c5f4e0e39fb168bc19e60"
CONSUMER_CREDIT_RISK_HEAD: Final = "8927b85"

EXPECTED_TAGS: Final = (
    "final-holdout-protocol-v1",
    "financial-risk-protocol-v1",
    "model-development-protocol-v1",
    "predictive-uncertainty-protocol-v1",
    "research-spec-v1",
    "research-spec-v1-amendment-001",
    "research-spec-v1-amendment-002",
)

#: Accepted identities stated by the Phase 7B-R4 acceptance (cross-checked on build).
EXPECTED: Final = {
    "original_protocol_digest": (
        "0a9da030537c1df9d2748b49d6429fbccfc563bb9923230728117f1d327af3c0"
    ),
    "r1_recovery_protocol_digest": (
        "29241bdbdfc65ba588bb827809cfd8b1641660a1b57c830405c97d6c48ba1894"
    ),
    "r3_recovery_protocol_digest": (
        "2e99e763bb59e4bc50e5f261fdef98930aec485f00e41d3d22b98d4437cdc1fe"
    ),
    "original_authorization_digest": (
        "50323c5eb0f2d1cd6da65b2d3141fc76179ceafec5458749e6adc2f9321e32d8"
    ),
    "r1_authorization_digest": (
        "f6d17560ac66a5545110f870ac56c9bf089d5e5f7884f44623638f395e17f1d4"
    ),
    "r3_authorization_digest": (
        "932afb0789a09b0fd6a7dd72c3753ab15bcae35af81cf0d636acddc93d86a2e2"
    ),
    "original_executor_digest": (
        "1c3a3b8dd7b744914d05409dcbfad2f3c1fa5ac87a301458053eefba074274ce"
    ),
    "r1_executor_digest": (
        "231130120abec76475b6dc070bedc9fd81450dd75160071dfdaf8fd4e9d2a3de"
    ),
    "r3_executor_digest": (
        "5981d36710cb4ca0ed8e1de2a9fed65960f06f6f94118f1a254a16e739e3ba2f"
    ),
    "model_artifact_manifest_digest": (
        "e09e8bbcfad3fefe35e4ee9ef50a4a10fba34c1cd6810842c090a40dd40bd3fe"
    ),
    "durable_execution_id": (
        "7391bf6249c7bfdacb742a3e798946f0239350500e504b25e13370593143f07f"
    ),
    "original_six_receipt_head": (
        "0667a8c5f30b278b6b622797a205aaf0989ea80ed9788cbe44b9a3aed6cfb40c"
    ),
    "original_six_receipt_chain_digest": (
        "b92de0f498d6635ff14e654bdb2d40c43d46247c60c026c02cbd17679ac0df92"
    ),
    "final_chain_head": (
        "afc5ac695e0a388b885736763fb756a4550ed8de683e201f6b7a95b9f85af532"
    ),
    "result_file_sha256": (
        "41aae6cedfa51cd1ad43276b3b4a0463acc4e946b73d1039346d3da127565bf9"
    ),
}

PROTOCOL_FILES: Final = (
    "configs/research_specification_v1.json",
    "configs/model_development_protocol_v1.json",
    "configs/ols_stability_diagnostic_protocol_v1.json",
    "configs/predictive_uncertainty_protocol_v1.json",
    "configs/financial_risk_protocol_v1.json",
    "configs/final_holdout_protocol_v1.json",
    "configs/phase7b_r1_recovery_protocol.json",
    "configs/phase7b_r3_recovery_protocol.json",
    "configs/exploratory_analysis_protocol.json",
    "configs/exploratory_analysis_protocol_addendum_001.json",
    "configs/amendments/research_spec_v1_amendment_001.json",
    "configs/amendments/research_spec_v1_amendment_002.json",
    "configs/amendments/amendment_manifest.json",
    "configs/amendments/amendment_001_tag_record.json",
    "configs/amendments/amendment_002_tag_record.json",
)
AUTHORIZATION_FILES: Final = (
    "configs/phase4b_authorization.json",
    "configs/phase5_authorization.json",
    "configs/phase6_authorization.json",
    "configs/phase7_authorization.json",
    "configs/phase7b_r1_authorization.json",
    "configs/phase7b_r1_authorization_template.json",
    "configs/phase7b_r3_authorization.json",
    "configs/phase7b_r3_authorization_template.json",
    "configs/final_holdout_authorization_template.json",
)
MANIFEST_FILES: Final = (
    "configs/final_model_artifact_manifest.json",
    "configs/final_model_artifact_manifest_supplement_r1.json",
    "configs/authorized_subsequent_tags.json",
    "configs/specification_manifest.json",
    "configs/data_sources.json",
    "configs/data_manifest.json",
    "configs/documentation_checksums.json",
    "configs/price_index.json",
    "configs/variable_registry.json",
)
ACCEPTED_REPORT_FILES: Final = (
    "reports/final_holdout_results.json",
    "reports/phase7b_final_execution_evidence.json",
    "reports/phase7b_r3_execution_history.json",
    "reports/phase7b_r3_process_termination.json",
    "reports/phase7b_r3_structural_review.json",
    "reports/phase7b_r1_original_execution_evidence.json",
    "reports/model_development.json",
    "reports/predictive_uncertainty.json",
    "reports/financial_risk.json",
    "reports/exploratory_analysis.json",
    "reports/structural_verification.json",
)
LOCK_FILES: Final = (
    "requirements.lock",
    "requirements-phase3.lock",
    "requirements-phase4.lock",
)
FROZEN_CODE_DIRS: Final = (
    "src/healthcare_cost/financial_risk",
    "src/healthcare_cost/uncertainty",
    "src/healthcare_cost/modeling",
)


# ----------------------------------------------------------------------- helpers
def canonical(obj: Any) -> bytes:
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(root: Path, rel: str) -> Any:
    return json.loads((root / rel).read_text("utf-8"))


def manifest_digest(doc: Mapping[str, Any]) -> str:
    body = {k: v for k, v in doc.items() if k != "integrity"}
    return hashlib.sha256(canonical(body)).hexdigest()


def _git(root: Path, *args: str) -> str:
    out = subprocess.run(
        ["git", *args],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if out.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {out.stderr.strip()}")
    return out.stdout.strip()


def _internal_digests(doc: Mapping[str, Any]) -> dict[str, str]:
    """Digest values the file records about itself (``integrity`` block)."""
    integ = doc.get("integrity")
    if not isinstance(integ, Mapping):
        return {}
    return {k: v for k, v in sorted(integ.items()) if k.endswith("sha256") and v}


def _bind_files(root: Path, files: Sequence[str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for rel in files:
        entry: dict[str, Any] = {"file_sha256": sha256_file(root / rel)}
        if rel.endswith(".json"):
            internal = _internal_digests(_read(root, rel))
            if internal:
                entry["recorded_digests"] = internal
        out[rel] = entry
    return out


def _tree_hashes(root: Path, directory: str) -> dict[str, str]:
    return {
        str(p.relative_to(root)): sha256_file(p)
        for p in sorted((root / directory).glob("*.py"))
    }


def _tags(root: Path) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for name in sorted(_git(root, "tag", "--list").split()):
        out[name] = {
            "tag_object": _git(root, "rev-parse", f"refs/tags/{name}"),
            "commit": _git(root, "rev-parse", f"refs/tags/{name}^{{commit}}"),
        }
    return out


# ------------------------------------------------------------------------- build
def _executor_identities(root: Path) -> dict[str, Any]:
    original, ohash = protocol.executor_modules_digest(
        root, protocol.ORIGINAL_EXECUTOR_MODULES
    )
    r1, r1hash = protocol.executor_modules_digest(
        root, protocol.CORRECTED_EXECUTOR_MODULES
    )
    r3, r3hash = protocol.executor_modules_digest(
        root, protocol.R3_CORRECTED_EXECUTOR_MODULES
    )
    return {
        "original": {"digest_sha256": original, "modules": ohash},
        "r1_corrected": {"digest_sha256": r1, "modules": r1hash},
        "r3": {"digest_sha256": r3, "modules": r3hash},
    }


def _receipt_binding(root: Path) -> dict[str, Any]:
    ev = _read(root, "reports/phase7b_final_execution_evidence.json")
    recs = ev["receipts"]
    history = _read(root, "reports/phase7b_r3_execution_history.json")
    return {
        "n_receipts": ev["n_receipts"],
        "lifecycle_state": ev["lifecycle_state"],
        "chain_head_sha256": recs[-1]["file_sha256"],
        "chain_head_sequence": recs[-1]["sequence"],
        "receipt_file_sha256": {r["file"]: r["file_sha256"] for r in recs},
        "original_six_receipts": [r["file"] for r in recs[:6]],
        "original_six_head_sha256": recs[5]["file_sha256"],
        "original_six_chain_digest_sha256": history["identity"][
            "six_receipt_chain_digest_sha256"
        ],
        "durable_execution_id_sha256": ev["durable_execution_id_sha256"],
        "authorization_consumption_count": ev["authorization_consumption_count"],
        "invocation_count": ev["invocation_count"],
        "bound_resumes": ev["bound_resumes"],
        "prediction_sealing": ev["prediction_sealing"],
        "result_file_sha256": ev["result_file_sha256"],
        "evaluated_receipt_result_sha256": ev["evaluated_receipt_result_sha256"],
        "structural_assertion_mode": ev["structural_assertion_mode"],
    }


def build_manifest(root: Path, *, with_tags: bool = True) -> dict[str, Any]:
    """Assemble the manifest from committed files (no holdout access).

    ``with_tags`` reads the annotated tags from git; ``verify`` turns it off when it
    does not check git (the tags are compared only by the git checks).
    """
    ident = _executor_identities(root)
    binding = _receipt_binding(root)
    protocols = _bind_files(root, PROTOCOL_FILES)
    auths = _bind_files(root, AUTHORIZATION_FILES)
    manifests = _bind_files(root, MANIFEST_FILES)
    manifest_internal = manifests["configs/final_model_artifact_manifest.json"][
        "recorded_digests"
    ]
    checks = {
        "original_protocol_digest": protocols["configs/final_holdout_protocol_v1.json"][
            "recorded_digests"
        ]["protocol_digest_sha256"],
        "r1_recovery_protocol_digest": protocols[
            "configs/phase7b_r1_recovery_protocol.json"
        ]["recorded_digests"]["protocol_digest_sha256"],
        "r3_recovery_protocol_digest": protocols[
            "configs/phase7b_r3_recovery_protocol.json"
        ]["recorded_digests"]["protocol_digest_sha256"],
        "original_authorization_digest": auths["configs/phase7_authorization.json"][
            "recorded_digests"
        ]["authorization_digest_sha256"],
        "r1_authorization_digest": auths["configs/phase7b_r1_authorization.json"][
            "recorded_digests"
        ]["authorization_digest_sha256"],
        "r3_authorization_digest": auths["configs/phase7b_r3_authorization.json"][
            "recorded_digests"
        ]["authorization_digest_sha256"],
        "original_executor_digest": ident["original"]["digest_sha256"],
        "r1_executor_digest": ident["r1_corrected"]["digest_sha256"],
        "r3_executor_digest": ident["r3"]["digest_sha256"],
        "model_artifact_manifest_digest": manifest_internal["manifest_digest_sha256"],
        "durable_execution_id": binding["durable_execution_id_sha256"],
        "original_six_receipt_head": binding["original_six_head_sha256"],
        "original_six_receipt_chain_digest": binding[
            "original_six_chain_digest_sha256"
        ],
        "final_chain_head": binding["chain_head_sha256"],
        "result_file_sha256": binding["result_file_sha256"],
    }
    mismatches = sorted(k for k, v in checks.items() if EXPECTED[k] != v)
    if mismatches:
        raise ValueError(f"accepted identities differ from the record: {mismatches}")
    doc: dict[str, Any] = {
        "document": DOCUMENT,
        "schema_version": 1,
        "purpose": (
            "binds the accepted scientific record of the healthcare-cost-prediction "
            "study; it records no new analysis and no human signature"
        ),
        "accepted_checkpoint_commit": ACCEPTED_CHECKPOINT,
        "scientific_conclusion_bound": (
            "one completed final holdout evaluation (HC-257); H1-H3 failed frozen "
            "validity conditions C7 and C8 and are descriptive only; no confirmatory "
            "rejection is supported"
        ),
        "holdout_status": (
            "accessed (predictor access occurred during earlier attempts); never "
            "described as untouched or sealed"
        ),
        "tags": _tags(root) if with_tags else {},
        "accepted_identities": dict(sorted(EXPECTED.items())),
        "protocols": protocols,
        "authorizations": auths,
        "manifests": manifests,
        "accepted_reports": _bind_files(root, ACCEPTED_REPORT_FILES),
        "lock_files": _bind_files(root, LOCK_FILES),
        "executor_identities": ident,
        "frozen_dependency_code": {
            "final_holdout_dependency_dirs": protocol.dependency_hashes(root),
            "protocol_pinned_code_dirs": {
                d: _tree_hashes(root, d) for d in FROZEN_CODE_DIRS
            },
        },
        "receipt_chain": binding,
        "remote_policy": {"remotes_expected": 0, "publication": "not performed"},
        "limitations": [
            "SHA-256 digests detect change; they do not prove authorship or human "
            "identity, and no cryptographic signature is claimed",
            "tags are unsigned annotated local tags",
            "the receipt chain cannot reveal truncation of its tail by itself; the "
            "head is bound here and in the committed evidence",
            "receipt files are git-ignored local evidence; their metadata is committed "
            "in reports/phase7b_final_execution_evidence.json",
        ],
    }
    doc["integrity"] = {
        "digest_convention": "sha256 of canonical JSON of every top-level field "
        "except 'integrity'",
        "manifest_digest_sha256": manifest_digest(doc),
    }
    return doc


def write_manifest(root: Path) -> dict[str, Any]:
    doc = build_manifest(root)
    (root / MANIFEST_PATH).write_text(
        json.dumps(doc, indent=1, sort_keys=True) + "\n", "utf-8"
    )
    return doc


# ----------------------------------------------------------------------- verify
def _compare(
    name: str, recorded: Mapping[str, Any], current: Mapping[str, Any], out: list[str]
) -> None:
    if recorded != current:
        keys = sorted(set(recorded) | set(current))
        diff = [k for k in keys if recorded.get(k) != current.get(k)]
        out.append(f"{name} differs: {diff[:5]}")


def verify_manifest(
    root: Path,
    *,
    require_clean: bool = False,
    require_git: bool = True,
    check_local_run: bool = True,
    post_publication: bool = False,
) -> list[str]:
    """Return the list of problems (empty when the accepted record is intact).

    ``post_publication`` relaxes two Phase 8A invariants for use after the repository
    has been published: a git remote may exist (a hosted checkout always has one) and
    tags created later (for example a release tag) may exist; the seven authorized
    tags must still be present and unchanged.
    """
    problems: list[str] = []
    path = root / MANIFEST_PATH
    if not path.is_file():
        return [f"{MANIFEST_PATH} is missing"]
    rec = json.loads(path.read_text("utf-8"))
    if rec.get("integrity", {}).get("manifest_digest_sha256") != manifest_digest(rec):
        problems.append("manifest digest does not match its content")
    try:
        cur = build_manifest(root, with_tags=require_git)
    except (OSError, KeyError, ValueError) as exc:
        return [*problems, f"cannot rebuild the manifest: {exc}"]
    for key in (
        "accepted_identities",
        "protocols",
        "authorizations",
        "manifests",
        "accepted_reports",
        "lock_files",
        "executor_identities",
        "frozen_dependency_code",
        "receipt_chain",
    ):
        _compare(key, rec.get(key, {}), cur[key], problems)
    if require_git:
        problems += _git_problems(
            root, rec, require_clean=require_clean, post_publication=post_publication
        )
    if check_local_run:
        problems += _local_run_problems(root, rec)
    return problems


def _git_problems(
    root: Path, rec: Mapping[str, Any], *, require_clean: bool, post_publication: bool
) -> list[str]:
    out: list[str] = []
    try:
        head = _git(root, "rev-parse", "HEAD")
    except RuntimeError as exc:
        return [f"git unavailable: {exc}"]
    if head != rec["accepted_checkpoint_commit"]:
        ok = subprocess.run(
            [
                "git",
                "merge-base",
                "--is-ancestor",
                rec["accepted_checkpoint_commit"],
                "HEAD",
            ],
            cwd=root,
            capture_output=True,
            check=False,
        )
        if ok.returncode != 0:
            out.append("HEAD is not the accepted checkpoint or a descendant of it")
    tags = _tags(root)
    if post_publication:
        missing = sorted(set(EXPECTED_TAGS) - set(tags))
        if missing:
            out.append(f"authorized tags are missing: {missing}")
        tags = {k: v for k, v in tags.items() if k in EXPECTED_TAGS}
    elif sorted(tags) != sorted(EXPECTED_TAGS):
        out.append(f"tag set differs from the seven authorized tags: {sorted(tags)}")
    _compare("tags", rec["tags"], tags, out)
    if not post_publication and _git(root, "remote"):
        out.append("a git remote exists")
    if require_clean and _git(root, "status", "--porcelain"):
        out.append("working tree is not clean")
    return out


def _local_run_problems(root: Path, rec: Mapping[str, Any]) -> list[str]:
    run_dir = root / spec.RUNS_DIR / "final_run"
    if not (run_dir / "receipts").is_dir():
        return []
    ledger = receipts.Ledger(run_dir)
    out = [f"receipt chain: {p}" for p in ledger.verify()]
    binding = rec["receipt_chain"]
    files = ledger._files()
    if len(files) != binding["n_receipts"]:
        out.append("receipt count differs from the manifest")
        return out
    for f in files:
        if receipts.sha256_file(f) != binding["receipt_file_sha256"].get(f.name):
            out.append(f"receipt {f.name} differs from the manifest")
    if ledger.state() != "REPORTED":
        out.append(f"lifecycle state is {ledger.state()}, expected REPORTED")
    if not ledger.sealed_before_outcomes():
        out.append("predictions were not sealed before outcomes")
    results = run_dir / spec.OUTPUT_DIR_NAME / "final_holdout_results.json"
    if (
        results.is_file()
        and receipts.sha256_file(results) != binding["result_file_sha256"]
    ):
        out.append("local aggregate result differs from the accepted result hash")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build").add_argument("--write", action="store_true")
    v = sub.add_parser("verify")
    v.add_argument("--require-clean", action="store_true")
    v.add_argument("--no-git", action="store_true")
    v.add_argument("--post-publication", action="store_true")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[3]
    if args.cmd == "build":
        doc = write_manifest(root) if args.write else build_manifest(root)
        print(
            json.dumps(
                {"manifest_digest_sha256": doc["integrity"]["manifest_digest_sha256"]}
            )
        )
        return 0
    problems = verify_manifest(
        root,
        require_clean=args.require_clean,
        require_git=not args.no_git,
        post_publication=args.post_publication,
    )
    print(json.dumps({"problems": problems, "ok": not problems}, indent=1))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())

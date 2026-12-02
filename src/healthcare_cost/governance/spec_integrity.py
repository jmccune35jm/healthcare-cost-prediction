"""Integrity verification of the frozen research specification.

``verify_specification`` answers one question: *is the frozen specification, and
everything it pins, exactly as it was frozen?*  It checks, independently:

1. the recomputed canonical digest equals the digest stored in the file;
2. the stored digest equals the digest pinned in this source file;
3. the manifest's file hash and digest agree with the file on disk;
4. every provenance file and frozen statistical module still has its recorded
   SHA-256;
5. the original proposed specification is unmodified (digest and file hash);
6. every registered amendment is a separate approved file whose own digest and
   file hash verify, with consecutive sequence numbers, and none rewrites v1;
7. the holdout remains sealed in the specification and in the access policy;
8. optionally, the file equals its content in the local annotated git tag.

The pinned digest in step 2 is a second anchor: editing the specification *and*
its stored digest *and* the manifest is still detected unless this source file is
edited too, and that edit is visible in version control.

Amendments never modify ``research_specification_v1.json``.  An amendment is a
new JSON file (see :func:`amendment_digest` and :func:`validate_amendment`)
registered in ``configs/specification_manifest.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from healthcare_cost.data.access import AccessPolicy, SealedHoldoutError
from healthcare_cost.data.specification import canonical_digest

SPEC_PATH: Final = "configs/research_specification_v1.json"
PROPOSED_PATH: Final = "configs/research_specification_proposed.json"
MANIFEST_PATH: Final = "configs/specification_manifest.json"
AMENDMENT_DIR: Final = "configs/amendments"
FREEZE_TAG: Final = "research-spec-v1"

# Anchors recorded when the specification was frozen.
FROZEN_V1_DIGEST: Final = (
    "114f2a421ac0683a26de3322962b7c5978ca82485ec3d811aaa673cccc380846"
)
PROPOSED_DIGEST: Final = (
    "a45f36c4fdc4dbf85a71f651a188b1c8669f4ae67daf7e152f60903caa9536e4"
)

AMENDMENT_REQUIRED_FIELDS: Final = (
    "document",
    "amends_version",
    "amendment_id",
    "sequence",
    "clause",
    "change",
    "reason",
    "approved_by",
    "approved_at",
    "opens_holdout",
    "integrity",
)

GitRunner = Callable[[Sequence[str], Path], "tuple[int, bytes]"]


class SpecificationIntegrityError(Exception):
    """The frozen specification or something it pins has been altered."""


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str


@dataclass
class VerificationReport:
    checks: list[Check] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks)

    def add(self, name: str, ok: bool, detail: str = "") -> None:
        # Details explain failures; a passing check carries none.
        self.checks.append(Check(name, bool(ok), "" if ok else detail))

    def failures(self) -> list[Check]:
        return [c for c in self.checks if not c.ok]

    def raise_if_failed(self) -> None:
        if not self.ok:
            lines = "; ".join(f"{c.name}: {c.detail}" for c in self.failures())
            raise SpecificationIntegrityError(lines)

    def render(self) -> str:
        return "\n".join(
            f"[{'ok' if c.ok else 'FAIL'}] {c.name}"
            + (f" - {c.detail}" if c.detail else "")
            for c in self.checks
        )


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def amendment_digest(amendment: Mapping[str, Any]) -> str:
    """Canonical digest of an amendment (same convention as the specification)."""
    return canonical_digest(amendment)


def validate_amendment(
    amendment: Mapping[str, Any], *, spec_digest: str, expected_sequence: int
) -> list[str]:
    """Return the list of problems with an amendment document (empty when valid)."""
    problems: list[str] = []
    for name in AMENDMENT_REQUIRED_FIELDS:
        if name not in amendment:
            problems.append(f"missing field {name}")
    if problems:
        return problems
    if amendment["amends_version"] != "v1":
        problems.append("amends_version must be 'v1'")
    if amendment["sequence"] != expected_sequence:
        problems.append(f"sequence must be {expected_sequence}")
    if amendment["amendment_id"] != f"v1-amendment-{expected_sequence:03d}":
        problems.append("amendment_id does not match its sequence")
    for name in ("clause", "change", "reason", "approved_by", "approved_at"):
        value = amendment[name]
        if not isinstance(value, str) or not value.strip():
            problems.append(f"{name} must be a non-empty string")
    if amendment["opens_holdout"] is not False:
        problems.append("an amendment may not open the holdout")
    integrity = amendment["integrity"]
    if not isinstance(integrity, Mapping):
        return [*problems, "integrity must be a mapping"]
    if integrity.get("amends_spec_digest_sha256") != spec_digest:
        problems.append("amends_spec_digest_sha256 does not match the frozen digest")
    if integrity.get("digest_sha256") != amendment_digest(amendment):
        problems.append("amendment digest does not match its content")
    return problems


def _git_runner(args: Sequence[str], cwd: Path) -> tuple[int, bytes]:
    proc = subprocess.run(["git", *args], cwd=cwd, capture_output=True, check=False)
    return proc.returncode, proc.stdout


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_specification(
    root: Path,
    *,
    pinned_digest: str | None = None,
    check_git_tag: bool = False,
    git_runner: GitRunner | None = None,
) -> VerificationReport:
    """Verify the frozen specification under ``root``; never raises on tampering."""
    report = VerificationReport()
    pinned = FROZEN_V1_DIGEST if pinned_digest is None else pinned_digest
    spec_file = root / SPEC_PATH
    if not spec_file.is_file():
        report.add("spec_file_present", False, SPEC_PATH)
        return report
    report.add("spec_file_present", True)
    try:
        spec = _read_json(spec_file)
    except ValueError as exc:
        report.add("spec_parses", False, str(exc))
        return report
    report.add("spec_parses", True)

    stored = spec.get("integrity", {}).get("spec_digest_sha256")
    recomputed = canonical_digest(spec)
    report.add(
        "status_is_frozen", spec.get("status") == "FROZEN", str(spec.get("status"))
    )
    report.add(
        "is_freeze_digest",
        spec.get("integrity", {}).get("is_freeze_digest") is True,
    )
    report.add(
        "digest_recomputes",
        stored == recomputed,
        f"stored {stored} recomputed {recomputed}",
    )
    report.add(
        "digest_matches_pinned",
        recomputed == pinned,
        f"recomputed {recomputed} pinned {pinned}",
    )

    _verify_manifest(root, spec, recomputed, report)
    _verify_pins(root, spec, report)
    _verify_proposed(root, spec, report)
    _verify_holdout(spec, report)
    if check_git_tag:
        _verify_git_tag(root, spec_file, report, git_runner or _git_runner)
    return report


def _verify_manifest(
    root: Path, spec: Mapping[str, Any], digest: str, report: VerificationReport
) -> None:
    path = root / MANIFEST_PATH
    if not path.is_file():
        report.add("manifest_present", False, MANIFEST_PATH)
        return
    manifest = _read_json(path)
    report.add("manifest_present", True)
    entries = {e["version"]: e for e in manifest.get("specifications", [])}
    entry = entries.get("v1")
    if entry is None:
        report.add("manifest_lists_v1", False)
        return
    report.add("manifest_lists_v1", True)
    actual = file_sha256(root / SPEC_PATH)
    report.add(
        "manifest_file_hash",
        entry.get("file_sha256") == actual,
        f"manifest {entry.get('file_sha256')} file {actual}",
    )
    report.add("manifest_digest", entry.get("digest_sha256") == digest)
    report.add("manifest_status", entry.get("status") == "FROZEN")
    report.add("manifest_tag", entry.get("freeze_tag") == spec.get("freeze_tag"))
    _verify_amendments(root, manifest.get("amendments", []), digest, report)


def _verify_amendments(
    root: Path,
    entries: Sequence[Mapping[str, Any]],
    spec_digest: str,
    report: VerificationReport,
) -> None:
    for index, entry in enumerate(entries, start=1):
        label = f"amendment_{index:03d}"
        rel = entry.get("path", "")
        path = root / rel
        if rel == SPEC_PATH or Path(rel).name == Path(SPEC_PATH).name:
            report.add(f"{label}_separate_file", False, "amendment path is the spec")
            continue
        if not path.is_file():
            report.add(f"{label}_present", False, rel)
            continue
        report.add(f"{label}_file_hash", entry.get("file_sha256") == file_sha256(path))
        doc = _read_json(path)
        problems = validate_amendment(
            doc, spec_digest=spec_digest, expected_sequence=index
        )
        report.add(f"{label}_valid", not problems, "; ".join(problems))
        report.add(
            f"{label}_manifest_digest",
            entry.get("digest_sha256") == doc.get("integrity", {}).get("digest_sha256"),
        )


def _verify_pins(
    root: Path, spec: Mapping[str, Any], report: VerificationReport
) -> None:
    from healthcare_cost.data.specification_v1 import (
        FROZEN_CODE_MODULES,
        PROVENANCE_FILES,
    )

    for name, rel in PROVENANCE_FILES.items():
        recorded = spec.get("provenance", {}).get(name)
        path = root / rel
        actual = file_sha256(path) if path.is_file() else None
        report.add(
            f"provenance_{name}", recorded is not None and recorded == actual, rel
        )
    recorded_code = spec.get("code_provenance", {})
    for rel in FROZEN_CODE_MODULES:
        path = root / rel
        actual = file_sha256(path) if path.is_file() else None
        report.add(
            f"code_{Path(rel).name}",
            rel in recorded_code and recorded_code[rel] == actual,
            rel,
        )
    extra = sorted(set(recorded_code) - set(FROZEN_CODE_MODULES))
    report.add("code_set_matches_module_list", not extra, ", ".join(extra))


def _verify_proposed(
    root: Path, spec: Mapping[str, Any], report: VerificationReport
) -> None:
    path = root / PROPOSED_PATH
    if not path.is_file():
        report.add("proposed_spec_present", False, PROPOSED_PATH)
        return
    proposed = _read_json(path)
    report.add(
        "proposed_digest_preserved",
        canonical_digest(proposed) == PROPOSED_DIGEST
        and proposed.get("integrity", {}).get("spec_digest_sha256") == PROPOSED_DIGEST,
    )
    report.add(
        "proposed_digest_recorded_in_v1",
        spec.get("supersedes", {}).get("digest_sha256") == PROPOSED_DIGEST,
    )
    report.add("proposed_status_unchanged", proposed.get("status") == "PROPOSED")


def _verify_holdout(spec: Mapping[str, Any], report: VerificationReport) -> None:
    holdout = spec.get("governance", {}).get("holdout", {})
    report.add(
        "holdout_sealed_in_spec",
        holdout.get("state") == "sealed"
        and holdout.get("extraction_authorized") is False
        and holdout.get("parsing_authorized") is False
        and holdout.get("inspection_authorized") is False,
    )
    policy = AccessPolicy({"HC-257": "holdout"})
    try:
        policy.grant("HC-257", "parse")
    except SealedHoldoutError:
        report.add("holdout_denied_by_access_policy", True)
    else:  # pragma: no cover - would indicate a broken access policy
        report.add("holdout_denied_by_access_policy", False)


def _verify_git_tag(
    root: Path, spec_file: Path, report: VerificationReport, runner: GitRunner
) -> None:
    code, _ = runner(["rev-parse", "--verify", f"refs/tags/{FREEZE_TAG}"], root)
    if code != 0:
        report.add("git_tag_present", False, FREEZE_TAG)
        return
    report.add("git_tag_present", True)
    code, content = runner(["show", f"{FREEZE_TAG}:{SPEC_PATH}"], root)
    report.add(
        "file_equals_tag_content",
        code == 0 and content == spec_file.read_bytes(),
        "file differs from its content at the freeze tag",
    )


def manifest_for(root: Path) -> dict[str, Any]:
    """Build the manifest recording v1 and the preserved proposed specification."""
    spec = _read_json(root / SPEC_PATH)
    proposed_file = root / PROPOSED_PATH
    return {
        "schema_version": 1,
        "document": "specification_manifest",
        "rule": (
            "every specification version is immutable; a change is a new "
            "versioned, approved amendment file registered here"
        ),
        "specifications": [
            {
                "version": "v1-proposed",
                "path": PROPOSED_PATH,
                "file_sha256": file_sha256(proposed_file),
                "digest_sha256": PROPOSED_DIGEST,
                "status": "PROPOSED",
                "superseded_by": "v1",
            },
            {
                "version": "v1",
                "path": SPEC_PATH,
                "file_sha256": file_sha256(root / SPEC_PATH),
                "digest_sha256": spec["integrity"]["spec_digest_sha256"],
                "status": spec["status"],
                "freeze_tag": spec["freeze_tag"],
            },
        ],
        "amendments": [],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    verify = sub.add_parser("verify", help="verify the frozen specification")
    verify.add_argument("--root", type=Path, default=Path("."))
    verify.add_argument("--check-git-tag", action="store_true")
    write = sub.add_parser("write-manifest", help="write the specification manifest")
    write.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    if args.command == "write-manifest":
        target = args.root / MANIFEST_PATH
        if target.exists():
            raise SystemExit(f"refusing to overwrite {target}")
        from healthcare_cost.data.acquisition import write_json_atomic

        write_json_atomic(target, manifest_for(args.root))
        print(f"wrote {target}")
        return 0
    report = verify_specification(args.root, check_git_tag=args.check_git_tag)
    print(report.render())
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())

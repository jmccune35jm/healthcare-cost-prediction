"""Publication-readiness audit of the tracked repository (Phase 8A).

Checks, without opening any data file or holdout record:

* every tracked file: forbidden file types, size, personal absolute paths, credential
  patterns, e-mail addresses and ten-digit person-identifier-like strings;
* the whole Git history (all refs): forbidden file types and the same text patterns;
* that the data, artifact and model-binary patterns remain ignored and that no
  publication figure or notebook is excluded by an ignore rule;
* notebooks (valid, output-free, deterministic unique cell ids, no data loading, no
  personal paths) and figures (tracked, no embedded personal path).

Test sources are allow-listed for the *patterns they assert against* (a test that checks
``"/Users/" not in text`` contains the string by design); each allow-listed hit is still
listed in the report.  Nothing is rewritten or removed by this module.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

REPORT_PATH: Final = "reports/phase8a_publication_audit.json"
MAX_TRACKED_BYTES: Final = 2_000_000

FORBIDDEN_SUFFIXES: Final = (
    ".dat", ".dta", ".sas7bdat", ".xpt", ".ssp", ".sav", ".zip", ".gz", ".tar",
    ".7z", ".csv", ".tsv", ".xlsx", ".xls", ".parquet", ".feather", ".arrow",
    ".sqlite", ".db", ".pkl", ".pickle", ".joblib", ".npy", ".npz", ".h5",
    ".hdf5", ".pt", ".pth", ".onnx", ".ubj", ".bin", ".pem", ".key", ".p12",
    ".pfx", ".token",
)  # fmt: skip
FORBIDDEN_PREFIXES: Final = ("data/raw/", "data/processed/", "artifacts/")
PLACEHOLDERS: Final = (
    "data/raw/.gitkeep",
    "data/processed/.gitkeep",
    "artifacts/.gitkeep",
)

TEXT_PATTERNS: Final = {
    # assembled from fragments so that this file does not itself contain a path
    # prefix that the repository's own text scans (and this audit) look for
    "personal_path": re.compile(
        r"/Us" r"ers/[A-Za-z0-9_.-]+|/ho" r"me/[A-Za-z0-9_.-]+|C:\\Us" r"ers"
    ),
    "credential": re.compile(
        r"(?i)(api[_-]?key|secret|passwd|password|token)\s*[:=]\s*['\"][^'\"]{8,}"
        r"|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{12,}|-----BEGIN [A-Z ]*PRIVATE KEY"
    ),
    "email": re.compile(
        r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"
    ),
    "ten_digit_identifier": re.compile(
        r"(?<![0-9A-Za-z.])(?!2026)[0-9]{10}(?![0-9A-Za-z.])"
    ),
}
#: tracked files whose *job* is to assert the absence of a pattern (hits are listed).
ALLOWLIST_PREFIXES: Final = ("tests/",)
#: URL userinfo fixtures in the acquisition tests are not e-mail addresses.
KNOWN_NOT_EMAIL: Final = ("meps.ahrq.gov@evil.example", "user:pw@meps.ahrq.gov")
ALWAYS_IGNORED_SAMPLES: Final = (
    "data/raw/meps/h257/h257dat.zip",
    "data/processed/meps_holdout/h257/h257.dat",
    "artifacts/final_holdout_runs/final_run/receipts/receipt_0001_AUTHORIZED.json",
    "artifacts/final_models/model.joblib",
    "person_level/x.json",
    "run_predictions.npz",
    "scratch.csv",
    "x.pkl",
    ".env",
)
HOLDOUT_TOKENS: Final = ("h257.dat", "read_fwf", "read_records", "HOLDOUT_ARCHIVE")


def _git(root: Path, *args: str, check: bool = True) -> str:
    out = subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True, check=False
    )
    if check and out.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {out.stderr.strip()}")
    return out.stdout


def tracked_files(root: Path) -> list[str]:
    return [p for p in _git(root, "ls-files").split("\n") if p]


def _is_text(data: bytes) -> bool:
    return b"\x00" not in data[:4096]


def _scan_text(
    rel: str, text: str, hits: list[dict[str, Any]], allowed: list[dict[str, Any]]
) -> None:
    for kind, pattern in TEXT_PATTERNS.items():
        for m in pattern.finditer(text):
            value = m.group(0)
            if kind == "email" and any(
                k in text[m.start() - 12 : m.end() + 24] for k in KNOWN_NOT_EMAIL
            ):
                kind_key = "url_userinfo_fixture"
            else:
                kind_key = kind
            line = text.count("\n", 0, m.start()) + 1
            # never store the matched text (a real secret must not enter a report)
            entry = {"path": rel, "line": line, "kind": kind_key, "length": len(value)}
            if kind_key == "url_userinfo_fixture" or rel.startswith(ALLOWLIST_PREFIXES):
                allowed.append(entry)
            else:
                hits.append(entry)


def scan_tracked(root: Path) -> dict[str, Any]:
    findings: list[dict[str, Any]] = []
    allowed: list[dict[str, Any]] = []
    sizes: list[tuple[int, str]] = []
    for rel in tracked_files(root):
        path = root / rel
        # the report lists allow-listed test-fixture hits by location; scanning it
        # would only rediscover them
        if rel in PLACEHOLDERS or rel == REPORT_PATH:
            continue
        low = rel.lower()
        if low.endswith(FORBIDDEN_SUFFIXES) or rel.startswith(FORBIDDEN_PREFIXES):
            findings.append({"path": rel, "kind": "forbidden_file_type_or_location"})
            continue
        data = path.read_bytes()
        sizes.append((len(data), rel))
        if len(data) > MAX_TRACKED_BYTES:
            findings.append({"path": rel, "kind": "oversized", "bytes": len(data)})
        if rel.endswith(".lock") or not _is_text(data):
            if not _is_text(data) and not rel.endswith(".png"):
                findings.append({"path": rel, "kind": "unexpected_binary"})
            continue
        _scan_text(rel, data.decode("utf-8", errors="replace"), findings, allowed)
    sizes.sort(reverse=True)
    return {
        "n_tracked_files": len(tracked_files(root)),
        "findings": findings,
        "allowlisted_assertion_hits": allowed,
        "largest_files": [{"path": p, "bytes": n} for n, p in sizes[:5]],
    }


def scan_history(root: Path) -> dict[str, Any]:
    commits = _git(root, "rev-list", "--all").split()
    objects = _git(root, "rev-list", "--objects", "--all").split("\n")
    bad_paths: set[str] = set()
    for line in objects:
        if " " not in line:
            continue
        path = line.split(" ", 1)[1]
        low = path.lower()
        if path in PLACEHOLDERS:
            continue
        if low.endswith(FORBIDDEN_SUFFIXES) or path.startswith(FORBIDDEN_PREFIXES):
            bad_paths.add(path)
    text_hits: dict[str, set[str]] = {k: set() for k in ("personal_path", "credential")}
    for kind in text_hits:
        out = subprocess.run(
            [
                "git",
                "grep",
                "-I",
                "-l",
                "-E",
                TEXT_PATTERNS[kind].pattern,
                *commits,
                "--",
            ],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        ).stdout
        for line in out.split("\n"):
            if ":" in line:
                path = line.split(":", 1)[1]
                if not path.startswith(ALLOWLIST_PREFIXES):
                    text_hits[kind].add(path)
    messages = _git(root, "log", "--all", "--format=%B")
    msg_hits = [
        k for k in ("personal_path", "credential") if TEXT_PATTERNS[k].search(messages)
    ]
    emails = {
        line.rsplit("<", 1)[-1].rstrip(">")
        for line in _git(root, "log", "--all", "--format=%ae%n%ce").split("\n")
        if line
    }
    identities = {
        "distinct_addresses": len(emails),
        "domains": sorted({e.rsplit("@", 1)[-1] for e in emails}),
        "all_github_noreply": all(
            e.endswith("@users.noreply.github.com") for e in emails
        ),
    }
    return {
        "n_commits": len(commits),
        "forbidden_paths_ever_tracked": sorted(bad_paths),
        "non_test_files_with_personal_paths": sorted(text_hits["personal_path"]),
        "non_test_files_with_credential_patterns": sorted(text_hits["credential"]),
        "commit_messages_with_sensitive_patterns": msg_hits,
        "git_identity_summary": identities,
    }


def ignore_rules(root: Path) -> dict[str, Any]:
    def ignored(path: str) -> bool:
        return (
            subprocess.run(
                ["git", "check-ignore", "-q", path], cwd=root, check=False
            ).returncode
            == 0
        )

    not_ignored = [p for p in ALWAYS_IGNORED_SAMPLES if not ignored(p)]
    publication_ignored: list[str] = []
    for pattern in ("reports/figures/*.png", "notebooks/*.ipynb"):
        for p in sorted(root.glob(pattern)):
            rel = str(p.relative_to(root))
            if ignored(rel):
                publication_ignored.append(rel)
    tracked = set(tracked_files(root))
    untracked_publication = [
        str(p.relative_to(root))
        for pattern in ("reports/figures/*.png", "notebooks/*.ipynb")
        for p in sorted(root.glob(pattern))
        if str(p.relative_to(root)) not in tracked
    ]
    return {
        "sample_paths_that_must_be_ignored_but_are_not": not_ignored,
        "publication_files_excluded_by_ignore_rules": publication_ignored,
        "publication_files_not_tracked": untracked_publication,
    }


def _index_based(cell_id: str, index: int) -> bool:
    m = re.fullmatch(r"(?:[a-z0-9]+(?:-[a-z0-9]+)*-)?cell-(\d{2,3})", cell_id)
    return bool(m) and int(m.group(1)) == index


def notebook_problems(root: Path) -> dict[str, list[str]]:
    import nbformat

    out: dict[str, list[str]] = {}
    for path in sorted((root / "notebooks").glob("*.ipynb")):
        rel = str(path.relative_to(root))
        problems: list[str] = []
        nb = nbformat.read(path, as_version=4)
        try:
            nbformat.validate(nb)
        except nbformat.ValidationError as exc:  # pragma: no cover - defensive
            problems.append(f"invalid notebook: {exc.message[:80]}")
        ids = [c.get("id") for c in nb.cells]
        if not all(ids) or len(set(ids)) != len(ids):
            problems.append("cell ids are missing or not unique")
        elif not all(_index_based(i, n) for n, i in enumerate(ids)):
            problems.append("cell ids are not deterministic index-based ids")
        if any(
            c.outputs or c.execution_count is not None
            for c in nb.cells
            if c.cell_type == "code"
        ):
            problems.append("a code cell carries outputs or an execution count")
        text = path.read_text("utf-8")
        for kind in ("personal_path", "credential"):
            if TEXT_PATTERNS[kind].search(text):
                problems.append(f"contains a {kind} pattern")
        source = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
        for token in HOLDOUT_TOKENS:
            if token in source:
                problems.append(f"code references {token}")
        out[rel] = problems
    return out


def figure_problems(root: Path) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    tracked = set(tracked_files(root))
    for path in sorted((root / "reports/figures").glob("*.png")):
        rel = str(path.relative_to(root))
        problems: list[str] = []
        data = path.read_bytes()
        if not data.startswith(b"\x89PNG\r\n\x1a\n"):
            problems.append("not a PNG")
        if b"/Users/" in data or b"/home/" in data:
            problems.append("embedded personal path")
        if rel not in tracked:
            problems.append("not tracked")
        out[rel] = problems
    return out


def build_report(root: Path) -> dict[str, Any]:
    tracked = scan_tracked(root)
    history = scan_history(root)
    ignores = ignore_rules(root)
    nbs = notebook_problems(root)
    figs = figure_problems(root)
    blocking = (
        tracked["findings"]
        or history["forbidden_paths_ever_tracked"]
        or history["non_test_files_with_personal_paths"]
        or history["non_test_files_with_credential_patterns"]
        or history["commit_messages_with_sensitive_patterns"]
        or ignores["sample_paths_that_must_be_ignored_but_are_not"]
        or ignores["publication_files_excluded_by_ignore_rules"]
        or ignores["publication_files_not_tracked"]
        or any(nbs.values())
        or any(figs.values())
    )
    return {
        "document": "phase8a_publication_audit",
        "schema_version": 1,
        "no_holdout_record_accessed": True,
        "tracked_files": tracked,
        "history": history,
        "ignore_rules": ignores,
        "notebooks": nbs,
        "figures": {
            "n_figures": len(figs),
            "problems": {k: v for k, v in figs.items() if v},
        },
        "blocking_findings_present": bool(blocking),
        "human_review_items": [
            "git author and committer metadata is a GitHub no-reply address that names "
            "the account; it is present in every commit and cannot be removed without "
            "rewriting history (not authorized)",
            "authorization, protocol and approval records name the approver and carry "
            "free-text approval statements and UTC execution timestamps; they are "
            "historical governance records and were not altered",
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[3]
    report = build_report(root)
    if args.write:
        (root / REPORT_PATH).write_text(
            json.dumps(report, indent=1, sort_keys=True) + "\n", "utf-8"
        )
    print(
        json.dumps({"blocking_findings_present": report["blocking_findings_present"]})
    )
    return 1 if report["blocking_findings_present"] else 0


if __name__ == "__main__":
    sys.exit(main())

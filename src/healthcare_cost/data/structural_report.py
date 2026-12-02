"""Phase 2B structural-verification runner (development panels only).

Order of operations (stops at the first failure, before any extraction):

1. verify every pinned artifact checksum under ``data/raw``;
2. record documentation-copy checksums;
3. obtain explicit grants for the *authorized development* sources only (a sealed
   holdout can never be authorized);
4. extract the authorized archives safely into a git-ignored directory;
5. structurally verify each panel (counts only; see ``structural.py``);
6. write aggregate-only JSON and Markdown reports and verify that no identifier
   leaked into them.

The holdout archive is only ever *hashed*; no member is read, listed or
extracted by this runner.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from healthcare_cost.data import acquisition as acq
from healthcare_cost.data.access import (
    AccessDeniedError,
    AccessPolicy,
    SealedHoldoutError,
)
from healthcare_cost.data.ingest import Schema
from healthcare_cost.data.layout import (
    LayoutField,
    parse_reserved_codes,
    parse_sas_layout,
)
from healthcare_cost.data.structural import (
    PanelRun,
    collect_panel,
    cross_panel_structure,
    layout_harmonization,
    parse_digest,
    year_label_check,
)

REPORT_SCHEMA_VERSION = 1
PROHIBITED_STATISTICS = (
    "outcome mean or median",
    "expenditure quantiles",
    "outcome variance",
    "high-cost prevalence",
    "expenditure concentration",
    "outcome correlations",
    "predictor-outcome relationships",
    "outcome distribution plots",
    "model performance",
    "group-level expenditure comparisons",
    "zero-expenditure prevalence",
)


class VerificationAbortError(Exception):
    """A precondition failed; nothing was extracted."""


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def verify_pins(config: Mapping[str, Any], raw_root: Path) -> dict[str, Any]:
    """Recompute SHA-256/size for every pinned artifact; never modifies files."""
    results: list[dict[str, Any]] = []
    mismatches: list[str] = []
    for source in config["sources"]:
        for art in source.get("artifacts", []):
            path = raw_root / source["dest_subdir"] / art["filename"]
            if not path.is_file():
                mismatches.append(f"{source['source_id']}/{art['filename']}:missing")
                continue
            digest, size = acq.sha256_file(path)
            ok = digest == art["expected_sha256"] and size == art["expected_size_bytes"]
            if not ok:
                mismatches.append(f"{source['source_id']}/{art['filename']}:mismatch")
            results.append(
                {
                    "source_id": source["source_id"],
                    "filename": art["filename"],
                    "role": art["role"],
                    "sha256_matches_pin": digest == art["expected_sha256"],
                    "size_matches_pin": size == art["expected_size_bytes"],
                }
            )
    return {
        "artifacts_checked": len(results),
        "mismatches": mismatches,
        "all_match": not mismatches and bool(results),
        "details": results,
    }


def hash_tree(root: Path) -> dict[str, str]:
    """SHA-256 of every regular file below ``root`` (relative POSIX paths)."""
    out: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and not path.is_symlink():
            out[path.relative_to(root).as_posix()] = acq.sha256_file(path)[0]
    return out


def documentation_check(
    config: Mapping[str, Any], raw_root: Path, docs_dir: Path
) -> dict[str, Any]:
    """Checksums of documentation copies and agreement with pinned artifacts."""
    tree = hash_tree(docs_dir)
    agreement: dict[str, str] = {}
    for source in config["sources"]:
        for art in source.get("artifacts", []):
            if art["role"] == "data":
                continue
            copy = docs_dir / source["dest_subdir"] / art["filename"]
            key = f"{source['source_id']}/{art['filename']}"
            if not copy.is_file():
                agreement[key] = "no_copy_in_docs_directory"
            else:
                same = acq.sha256_file(copy)[0] == art["expected_sha256"]
                agreement[key] = "identical_to_pinned_artifact" if same else "differs"
    joined = "\n".join(f"{k}  {v}" for k, v in sorted(tree.items()))
    return {
        "documentation_copies": len(tree),
        "tree_digest_sha256": hashlib.sha256(joined.encode("utf-8")).hexdigest(),
        "agreement_with_pinned_artifacts": dict(sorted(agreement.items())),
        "note": (
            "Documentation copies were first checksummed in Phase 2B; Phase 2A "
            "pinned only the downloaded per-file artifacts, so no earlier digest "
            "exists for the other copies."
        ),
    }, tree


def holdout_seal_evidence(
    config: Mapping[str, Any],
    raw_root: Path,
    processed_root: Path,
    authorized_dev: Sequence[str],
) -> dict[str, Any]:
    """Evidence that sealed sources were neither extracted nor opened."""
    evidence: dict[str, Any] = {}
    for source in config["sources"]:
        if source.get("role") != "holdout":
            continue
        sid = source["source_id"]
        sub = source["dest_subdir"]
        data = next(a for a in source["artifacts"] if a["role"] == "data")
        archive = raw_root / sub / data["filename"]
        digest, size = acq.sha256_file(archive)
        stat = archive.stat()
        data_root = raw_root.parents[1]
        names = sorted(
            p.relative_to(data_root).as_posix()
            for p in data_root.rglob("*")
            if p.is_file() and sub in p.name.lower()
        )
        extracted = [n for n in names if n.lower().endswith(".dat")]
        extracted_dirs = sorted(
            p.relative_to(data_root).as_posix()
            for p in processed_root.rglob("*")
            if sub in p.name.lower()
        ) + (
            [processed_root.joinpath(sub).as_posix()]
            if processed_root.joinpath(sub).exists()
            else []
        )
        probes = {}
        try:
            AccessPolicy.from_sources_config(config, authorized=[sid])
            probes["authorize_holdout"] = "ALLOWED (unexpected)"
        except SealedHoldoutError:
            probes["authorize_holdout"] = "denied: SealedHoldoutError"
        policy = AccessPolicy.from_sources_config(config, authorized=authorized_dev)
        for purpose in ("extract", "parse"):
            try:
                policy.grant(sid, purpose)
                probes[f"grant_{purpose}"] = "ALLOWED (unexpected)"
            except SealedHoldoutError:
                probes[f"grant_{purpose}"] = "denied: SealedHoldoutError"
            except AccessDeniedError:
                probes[f"grant_{purpose}"] = "denied: AccessDeniedError"
        evidence[sid] = {
            "role": "holdout",
            "archive_sha256_matches_pin": digest == data["expected_sha256"],
            "archive_size_matches_pin": size == data["expected_size_bytes"],
            "archive_last_modified_utc": datetime.fromtimestamp(
                stat.st_mtime, UTC
            ).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "archive_first_retrieved_at_utc": data["first_retrieved_at_utc"],
            "files_under_data_matching_source_dir": names,
            "extracted_data_like_files": extracted,
            "extracted_directories": extracted_dirs,
            "access_probes": probes,
            "member_listing_performed_this_phase": False,
            "member_extraction_performed": False,
            "records_parsed": 0,
        }
    return evidence


def _load_layouts(
    config: Mapping[str, Any], raw_root: Path
) -> tuple[
    dict[str, dict[str, LayoutField]],
    dict[str, dict[str, tuple[int, ...]]],
]:
    layouts: dict[str, dict[str, LayoutField]] = {}
    reserved: dict[str, dict[str, tuple[int, ...]]] = {}
    for source in config["sources"]:
        if not source.get("artifacts"):
            continue
        sub = source["dest_subdir"]
        text = (raw_root / sub / f"{sub}su.txt").read_text(encoding="utf-8")
        layouts[source["source_id"]] = parse_sas_layout(text)
        reserved[source["source_id"]] = parse_reserved_codes(text)
    return layouts, reserved


_ID_TOKEN_RE = re.compile(r"(?<![0-9])[0-9]{7,}(?![0-9])")


def privacy_scan(report_text: str, id_sets: Sequence[set[str]]) -> int:
    """Count identifier-like tokens in report text that equal a real identifier."""
    hits = 0
    pool: set[str] = set().union(*id_sets) if id_sets else set()
    for token in _ID_TOKEN_RE.findall(report_text):
        if token in pool:
            hits += 1
    return hits


def run(
    *,
    config_path: Path,
    registry_path: Path,
    raw_root: Path,
    processed_root: Path,
    authorize: Sequence[str],
    out_json: Path,
    out_md: Path,
    docs_checksums_out: Path | None,
    clock=_utc_now,
) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    acq.validate_sources_config(config)

    # 0. policy first: a sealed holdout request fails before anything is read
    policy = AccessPolicy.from_sources_config(config, authorized=authorize)
    if not authorize:
        raise VerificationAbortError("no source authorized: default deny")

    # 1. checksums, before any extraction
    pins = verify_pins(config, raw_root)
    if not pins["all_match"]:
        raise VerificationAbortError(
            f"checksum verification failed: {pins['mismatches']}"
        )

    docs_dir = raw_root / "docs"
    docs_info, docs_tree = documentation_check(config, raw_root, docs_dir)
    if docs_checksums_out is not None:
        acq.write_json_atomic(
            docs_checksums_out,
            {
                "files": docs_tree,
                "generated_at_utc": clock(),
                "note": docs_info["note"],
                "schema_version": 1,
            },
        )

    layouts, reserved = _load_layouts(config, raw_root)
    panel_meta = registry["panels"]
    names_all = [
        v["harmonized_name"]
        for v in registry["variables"]
        if all(v["availability"].get(p, False) for p in panel_meta)
    ]
    harmonization = layout_harmonization(layouts, names_all, reserved)
    labels = {
        sid: year_label_check(layouts[sid], panel_meta[sid]["years"])
        for sid in sorted(layouts)
    }

    # 2-3. extraction with grants, then structural pass
    runs: dict[str, PanelRun] = {}
    digests: dict[str, dict[str, Any]] = {}
    extraction: dict[str, Any] = {}
    sources_by_id = {s["source_id"]: s for s in config["sources"]}
    for sid in sorted(authorize):
        extracted = acq.extract_authorized(
            config, policy, sid, raw_root, processed_root
        )
        member = next(p for p in extracted if p.suffix == ".dat")
        manifest_members = [
            m
            for e in json.loads(
                (config_path.parent / "data_manifest.json").read_text(encoding="utf-8")
            )["artifacts"]
            if e["source_id"] == sid and e["filename"].endswith(".zip")
            for m in e["archive_members"]
        ]
        declared = next(m for m in manifest_members if m["name"] == member.name)
        extraction[sid] = {
            "members_extracted": len(extracted),
            "extracted_size_matches_manifest": member.stat().st_size
            == declared["size_bytes"],
            "extracted_crc32_matches_manifest": f"{acq._crc32_of_file(member):08x}"
            == declared["crc32"],
        }
        os.chmod(member, 0o600)
        meta = panel_meta[sid]
        schema = Schema.from_layout(
            layouts[sid],
            documented_record_length=meta["documented_record_length"],
            documented_variable_count=meta["documented_variable_count"],
        )
        doc_text = (
            raw_root
            / "docs"
            / sources_by_id[sid]["dest_subdir"]
            / f"{sources_by_id[sid]['dest_subdir']}doc.txt"
        ).read_text(encoding="utf-8", errors="replace")
        grant = policy.grant(sid, "parse")
        runs[sid] = collect_panel(
            source_id=sid,
            path=member,
            schema=schema,
            reserved_codes=reserved[sid],
            panel=sources_by_id[sid]["panel"],
            years=tuple(sources_by_id[sid]["reference_years"]),  # type: ignore[arg-type]
            registry_names=names_all,
            grant=grant,
            doc_text=doc_text,
            expected_persons=None,
        )
        digest_names = [
            *names_all,
            "DUID",
            "PID",
            "DUPERSID",
            "PANEL",
            "LONGWT",
            "VARSTR",
            "VARPSU",
        ]
        first = parse_digest(
            source_id=sid, path=member, schema=schema, names=digest_names, grant=grant
        )
        second = parse_digest(
            source_id=sid, path=member, schema=schema, names=digest_names, grant=grant
        )
        digests[sid] = {
            "fields_digested": len(set(digest_names) & set(schema.names())),
            "pass_1_equals_pass_2": first == second,
            "parsed_value_digest_sha256": first,
        }

    cross = cross_panel_structure(runs)
    seal = holdout_seal_evidence(config, raw_root, processed_root, authorize)

    report: dict[str, Any] = {
        "report_type": "structural_verification",
        "schema_version": REPORT_SCHEMA_VERSION,
        "phase": "2B",
        "status": "STRUCTURAL AGGREGATE DIAGNOSTICS ONLY - NOT EXPLORATORY ANALYSIS",
        "generated_at_utc": clock(),
        "scope": {
            "authorized_sources": sorted(authorize),
            "sealed_sources": sorted(
                s["source_id"] for s in config["sources"] if s.get("role") == "holdout"
            ),
            "statistics_not_computed": list(PROHIBITED_STATISTICS),
            "person_level_content_in_report": False,
        },
        "preflight_checksums": {k: v for k, v in pins.items() if k != "details"},
        "documentation_copies": docs_info,
        "extraction": extraction,
        "panels": {sid: runs[sid].report for sid in sorted(runs)},
        "determinism": digests,
        "layout_checks": {
            "year_label_consistency": labels,
            "cross_panel_harmonization_of_registered_variables": harmonization,
        },
        "cross_panel": cross,
        "holdout_seal": seal,
    }
    text = json.dumps(report, indent=2, sort_keys=True)
    id_sets = [
        set(r.collector.dupersids) | set(r.collector.household_rows)
        for r in runs.values()
    ]
    leaked = privacy_scan(text, id_sets)
    if leaked:
        raise VerificationAbortError(f"{leaked} identifier-like values found in report")
    report["privacy_scan"] = {"identifier_values_found_in_report": 0}
    acq.write_json_atomic(out_json, report)
    from healthcare_cost.data.structural_markdown import render_markdown

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_markdown(report), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", type=Path, default=Path("configs/data_sources.json")
    )
    parser.add_argument(
        "--registry", type=Path, default=Path("configs/variable_registry.json")
    )
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw/meps"))
    parser.add_argument(
        "--processed-root", type=Path, default=Path("data/processed/meps_dev")
    )
    parser.add_argument("--authorize", action="append", default=[], metavar="SOURCE_ID")
    parser.add_argument(
        "--out-json", type=Path, default=Path("reports/structural_verification.json")
    )
    parser.add_argument(
        "--out-md", type=Path, default=Path("reports/structural_verification.md")
    )
    parser.add_argument(
        "--docs-checksums-out",
        type=Path,
        default=Path("configs/documentation_checksums.json"),
    )
    args = parser.parse_args(argv)
    try:
        run(
            config_path=args.config,
            registry_path=args.registry,
            raw_root=args.raw_root,
            processed_root=args.processed_root,
            authorize=args.authorize,
            out_json=args.out_json,
            out_md=args.out_md,
            docs_checksums_out=args.docs_checksums_out,
        )
    except AccessDeniedError as exc:
        print(f"access denied: {exc}", file=sys.stderr)
        return 2
    except (VerificationAbortError, acq.AcquisitionError, OSError) as exc:
        print(f"structural verification stopped: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {args.out_json} and {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

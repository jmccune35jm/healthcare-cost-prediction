"""Read-only data-integrity preflight for development-only modeling.

Checks (never modifies anything, never opens HC-257 records):

* every pinned artifact of every source (archives and documentation) against its
  SHA-256 and size pin, including the HC-257 *archive* (hashing a file is not parsing);
* the extracted development files (HC-244, HC-252) against the CRC-32 and size declared
  in ``configs/data_manifest.json``;
* the absence of any extracted HC-257 data file and processed directory;
* denial of holdout authorization, extraction and parsing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final

from healthcare_cost.data import acquisition as acq
from healthcare_cost.data import structural_report as sr
from healthcare_cost.data.access import (
    AccessDeniedError,
    AccessPolicy,
    SealedHoldoutError,
)

DEV_SOURCES: Final = ("HC-244", "HC-252")
HOLDOUT: Final = "HC-257"


def _manifest_members(root: Path, sid: str) -> dict[str, dict[str, Any]]:
    manifest = json.loads((root / "configs/data_manifest.json").read_text("utf-8"))
    out: dict[str, dict[str, Any]] = {}
    for e in manifest["artifacts"]:
        if e["source_id"] == sid and e["filename"].endswith(".zip"):
            for m in e["archive_members"]:
                out[m["name"]] = m
    return out


def run_preflight(root: Path) -> dict[str, Any]:
    config = json.loads((root / "configs/data_sources.json").read_text("utf-8"))
    raw_root = root / "data/raw/meps"
    processed_root = root / "data/processed/meps_dev"
    pins = sr.verify_pins(config, raw_root)
    problems: list[str] = list(pins["mismatches"])
    extracted: dict[str, Any] = {}
    sources = {s["source_id"]: s for s in config["sources"]}
    for sid in DEV_SOURCES:
        sub = sources[sid]["dest_subdir"]
        dat = processed_root / sub / f"{sub}.dat"
        if not dat.is_file():
            problems.append(f"{sid}: extracted file missing")
            continue
        declared = _manifest_members(root, sid).get(dat.name)
        if declared is None:
            problems.append(f"{sid}: extracted member not in manifest")
            continue
        size_ok = dat.stat().st_size == declared["size_bytes"]
        crc_ok = f"{acq._crc32_of_file(dat):08x}" == declared["crc32"]
        extracted[sid] = {"size_matches": size_ok, "crc32_matches": crc_ok}
        if not (size_ok and crc_ok):
            problems.append(f"{sid}: extracted file differs from the manifest")
    seal = sr.holdout_seal_evidence(config, raw_root, processed_root, DEV_SOURCES)
    ev = seal[HOLDOUT]
    if not (ev["archive_sha256_matches_pin"] and ev["archive_size_matches_pin"]):
        problems.append("HC-257 archive differs from its pin")
    if ev["extracted_data_like_files"] or ev["extracted_directories"]:
        problems.append("HC-257 records appear to be extracted")
    for name, probe in ev["access_probes"].items():
        if not str(probe).startswith("denied"):
            problems.append(f"holdout probe {name}: {probe}")
    try:
        AccessPolicy.from_sources_config(config, authorized=(HOLDOUT,))
        problems.append("holdout can be authorized")
    except SealedHoldoutError:
        pass
    except AccessDeniedError:
        pass
    return {
        "artifacts_checked": pins["artifacts_checked"],
        "pin_mismatches": pins["mismatches"],
        "extracted_development_files": extracted,
        "holdout": {
            "archive_sha256_matches_pin": ev["archive_sha256_matches_pin"],
            "extracted_data_like_files": ev["extracted_data_like_files"],
            "extracted_directories": ev["extracted_directories"],
            "access_probes": ev["access_probes"],
        },
        "problems": problems,
        "ok": not problems,
    }


def main() -> int:
    rep = run_preflight(Path.cwd())
    print(json.dumps(rep, indent=1, sort_keys=True))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

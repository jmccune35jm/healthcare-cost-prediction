"""Checkpointed, integrity-checked, git-ignored Phase 5 unit artifacts.

Layout (under a git-ignored base directory)::

    <base>/<scenario>/outer<k>/<unit>/unit.json      aggregate record (no person data)
    <base>/<scenario>/outer<k>/<unit>/arrays.npz     evaluation rows and parameters
    <base>/<scenario>/outer<k>/<unit>/receipt.json   checksums + context digest

Same discipline as the Phase 4 store: ``receipt.json`` is written last and atomically; a
unit is reusable only if its receipt verifies (file checksums, unit key and the run
*context digest*).  Phase 4 artifacts are read elsewhere and never written here.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import numpy as np

from healthcare_cost.modeling.artifacts import (
    ARRAY_FILE,
    RECEIPT_FILE,
    UNIT_FILE,
    StaleArtifactError,
    canonical_json,
    context_digest,
    file_sha256,
    write_bytes_atomic,
)
from healthcare_cost.uncertainty.nested import PUnit

SCHEMA_VERSION: Final = "uncertainty-unit-v1"


class UnitStore:
    def __init__(self, base: Path, scenario: str, context: Mapping[str, Any]) -> None:
        self.base = Path(base)
        self.scenario = scenario
        self.context = dict(context)
        self.digest = context_digest(self.context)

    def unit_dir(self, outer: int, name: str) -> Path:
        return self.base / self.scenario / f"outer{outer}" / name

    @staticmethod
    def unit_key(scenario: str, outer: int, name: str) -> str:
        return f"{scenario}|outer{outer}|{name}"

    def write_unit(self, unit: PUnit) -> Path:
        d = self.unit_dir(unit.outer, unit.name)
        d.mkdir(parents=True, exist_ok=True)
        arrays = {"evaluation_rows": unit.evaluation_rows.astype(np.int64)}
        if not unit.failed:
            arrays.update(unit.arrays)
        npz = d / ARRAY_FILE
        tmp = d / (ARRAY_FILE + ".tmp")
        with tmp.open("wb") as f:
            np.savez(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, npz)
        record = {
            "scenario": unit.scenario,
            "outer": unit.outer,
            "unit": unit.name,
            "failed": unit.failed,
            "failure_reason": unit.failure_reason,
            "n_model_fits": unit.n_model_fits,
            "n_preprocessor_fits": unit.n_preprocessor_fits,
            "seconds": unit.seconds,
            "summary": unit.summary,
        }
        up = d / UNIT_FILE
        write_bytes_atomic(up, canonical_json(record).encode("ascii"))
        receipt = {
            "schema": SCHEMA_VERSION,
            "unit_key": self.unit_key(unit.scenario, unit.outer, unit.name),
            "context_digest": self.digest,
            "files": {ARRAY_FILE: file_sha256(npz), UNIT_FILE: file_sha256(up)},
        }
        write_bytes_atomic(d / RECEIPT_FILE, canonical_json(receipt).encode("ascii"))
        return d

    def has_receipt(self, outer: int, name: str) -> bool:
        return (self.unit_dir(outer, name) / RECEIPT_FILE).is_file()

    def verify_unit(self, outer: int, name: str) -> dict[str, Any]:
        d = self.unit_dir(outer, name)
        rpath = d / RECEIPT_FILE
        if not rpath.is_file():
            raise StaleArtifactError(f"{d}: no receipt (incomplete or missing)")
        receipt = json.loads(rpath.read_text("ascii"))
        key = self.unit_key(self.scenario, outer, name)
        if receipt.get("schema") != SCHEMA_VERSION or receipt.get("unit_key") != key:
            raise StaleArtifactError(f"{d}: receipt does not describe {key}")
        if receipt.get("context_digest") != self.digest:
            raise StaleArtifactError(f"{d}: run context differs (stale artifact)")
        for fname, recorded in receipt["files"].items():
            f = d / fname
            if not f.is_file() or file_sha256(f) != recorded:
                raise StaleArtifactError(f"{d}: checksum mismatch for {fname}")
        return receipt  # type: ignore[no-any-return]

    def load_unit(self, outer: int, name: str) -> PUnit:
        self.verify_unit(outer, name)
        d = self.unit_dir(outer, name)
        rec = json.loads((d / UNIT_FILE).read_text("ascii"))
        with np.load(d / ARRAY_FILE, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        unit = PUnit(
            scenario=rec["scenario"],
            outer=int(rec["outer"]),
            name=rec["unit"],
            evaluation_rows=arrays.pop("evaluation_rows"),
            failed=bool(rec["failed"]),
            failure_reason=rec["failure_reason"],
            arrays=arrays,
            summary=rec["summary"],
            n_model_fits=int(rec["n_model_fits"]),
            n_preprocessor_fits=int(rec["n_preprocessor_fits"]),
            seconds=float(rec["seconds"]),
        )
        return unit

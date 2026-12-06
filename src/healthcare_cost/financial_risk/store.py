"""Checkpointed, integrity-checked, git-ignored Phase 6 unit artifacts.

Layout (under a git-ignored base directory)::

    <base>/units/<unit>/unit.json      aggregate record (no person data)
    <base>/units/<unit>/series.npz     aggregate series of the base scenario (optional)
    <base>/units/<unit>/receipt.json   checksums + context digest (written last)

Same discipline as the Phase 4/5 stores: ``receipt.json`` is written last and atomically;
a unit is reusable only if its receipt verifies (file checksums, unit key and the run
*context digest*).  Nothing is ever overwritten silently: writing a unit whose receipt
already exists raises.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import numpy as np

from healthcare_cost.financial_risk import spec
from healthcare_cost.modeling.artifacts import (
    RECEIPT_FILE,
    UNIT_FILE,
    StaleArtifactError,
    canonical_json,
    context_digest,
    file_sha256,
    write_bytes_atomic,
)

SERIES_FILE: Final = "series.npz"
_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")


def to_plain(obj: Any) -> Any:
    """JSON-safe copy: numpy scalars/arrays become Python values, non-finite floats ``None``."""
    if isinstance(obj, dict):
        return {str(k): to_plain(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [to_plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [to_plain(v) for v in obj.tolist()]
    if isinstance(obj, np.bool_ | bool):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, float | np.floating):
        x = float(obj)
        return x if x == x and x not in (float("inf"), float("-inf")) else None
    return obj


def safe_name(unit_id: str) -> str:
    return _SAFE.sub("_", unit_id)


class UnitExistsError(RuntimeError):
    """A completed unit already exists; artifacts are never overwritten."""


class FinancialRiskStore:
    def __init__(self, base: Path, context: Mapping[str, Any]) -> None:
        self.base = Path(base)
        self.context = dict(context)
        self.digest = context_digest(self.context)

    def unit_dir(self, unit_id: str) -> Path:
        return self.base / "units" / safe_name(unit_id)

    def write_unit(
        self,
        unit_id: str,
        record: Mapping[str, Any],
        arrays: Mapping[str, np.ndarray] | None = None,
    ) -> Path:
        d = self.unit_dir(unit_id)
        if (d / RECEIPT_FILE).is_file():
            raise UnitExistsError(
                f"{unit_id}: a completed unit exists; not overwritten"
            )
        d.mkdir(parents=True, exist_ok=True)
        files: dict[str, str] = {}
        if arrays:
            npz = d / SERIES_FILE
            tmp = d / (SERIES_FILE + ".tmp")
            with tmp.open("wb") as f:
                np.savez(f, **dict(arrays))
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, npz)
            files[SERIES_FILE] = file_sha256(npz)
        up = d / UNIT_FILE
        write_bytes_atomic(
            up,
            canonical_json(to_plain({"unit": unit_id, **dict(record)})).encode("ascii"),
        )
        files[UNIT_FILE] = file_sha256(up)
        receipt = {
            "schema": spec.UNIT_SCHEMA,
            "unit_key": unit_id,
            "context_digest": self.digest,
            "files": files,
        }
        write_bytes_atomic(d / RECEIPT_FILE, canonical_json(receipt).encode("ascii"))
        return d

    def has_receipt(self, unit_id: str) -> bool:
        return (self.unit_dir(unit_id) / RECEIPT_FILE).is_file()

    def verify_unit(self, unit_id: str) -> dict[str, Any]:
        d = self.unit_dir(unit_id)
        rpath = d / RECEIPT_FILE
        if not rpath.is_file():
            raise StaleArtifactError(f"{d}: no receipt (incomplete or missing)")
        receipt = json.loads(rpath.read_text("ascii"))
        if (
            receipt.get("schema") != spec.UNIT_SCHEMA
            or receipt.get("unit_key") != unit_id
        ):
            raise StaleArtifactError(f"{d}: receipt does not describe {unit_id}")
        if receipt.get("context_digest") != self.digest:
            raise StaleArtifactError(f"{d}: run context differs (stale artifact)")
        for fname, recorded in receipt["files"].items():
            f = d / fname
            if not f.is_file() or file_sha256(f) != recorded:
                raise StaleArtifactError(f"{d}: checksum mismatch for {fname}")
        return receipt  # type: ignore[no-any-return]

    def load_unit(self, unit_id: str) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        self.verify_unit(unit_id)
        d = self.unit_dir(unit_id)
        rec = json.loads((d / UNIT_FILE).read_text("ascii"))
        arrays: dict[str, np.ndarray] = {}
        if (d / SERIES_FILE).is_file():
            with np.load(d / SERIES_FILE, allow_pickle=False) as z:
                arrays = {k: z[k] for k in z.files}
        return rec, arrays

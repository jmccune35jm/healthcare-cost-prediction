"""Checkpointed, integrity-checked, git-ignored run artifacts.

Layout (under a base directory that must be git-ignored, normally ``artifacts/``)::

    <base>/<scenario>/outer<k>/<family>/unit.json      aggregate summary (no person data)
    <base>/<scenario>/outer<k>/<family>/arrays.npz     evaluation rows + predictions
    <base>/<scenario>/outer<k>/<family>/receipt.json   checksums + context digest

``receipt.json`` is written **last** and atomically, so an interrupted write leaves no
valid receipt and the unit is simply recomputed.  A unit is reusable only if its
receipt verifies: file checksums match, the unit key matches and the *context digest*
(protocol, specification and amendment digests, dataset hash, feature-policy digest,
fold digest, code digest, lock hash, seeds) equals the current run's.  Any mismatch
raises :class:`StaleArtifactError`; stale artifacts are never silently reused.

Person-level predictions, fold membership and arrays are written here only; nothing in
this module writes to a tracked location, and :func:`assert_git_ignored` refuses a base
directory that git would track.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import numpy as np

from healthcare_cost.modeling.cv import UnitResult

SCHEMA_VERSION: Final = "model-unit-v1"
UNIT_FILE: Final = "unit.json"
ARRAY_FILE: Final = "arrays.npz"
RECEIPT_FILE: Final = "receipt.json"


class StaleArtifactError(ValueError):
    """An artifact is missing integrity evidence or does not match the run context."""


class ArtifactLocationError(ValueError):
    """The artifact directory would be tracked by git."""


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def context_digest(context: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(dict(context)).encode("ascii")).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_bytes_atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def assert_git_ignored(path: Path, repo_root: Path) -> None:
    """Raise unless git ignores every file kind a unit directory contains.

    Probing only ``*.npz`` would pass anywhere (the extension is globally ignored), so
    the receipt and summary JSON files are probed as well.
    """
    for name in (ARRAY_FILE, UNIT_FILE, RECEIPT_FILE):
        out = subprocess.run(
            ["git", "check-ignore", "-q", str(path / "outer0" / "probe" / name)],
            cwd=repo_root,
            capture_output=True,
            check=False,
        )
        if out.returncode != 0:
            raise ArtifactLocationError(
                f"{path} is not git-ignored; refusing to write artifacts"
            )


class ArtifactStore:
    """Per-scenario store bound to one run context."""

    def __init__(self, base: Path, scenario: str, context: Mapping[str, Any]) -> None:
        self.base = Path(base)
        self.scenario = scenario
        self.context = dict(context)
        self.digest = context_digest(self.context)

    def unit_dir(self, outer: int, family: str) -> Path:
        return self.base / self.scenario / f"outer{outer}" / family

    @staticmethod
    def unit_key(scenario: str, outer: int, family: str) -> str:
        return f"{scenario}|outer{outer}|{family}"

    # ------------------------------------------------------------------ write
    def write_unit(self, result: UnitResult) -> Path:
        d = self.unit_dir(result.outer, result.family)
        arrays: dict[str, np.ndarray] = {
            "evaluation_rows": result.evaluation_rows.astype(np.int64)
        }
        if not result.failed:
            assert result.pred is not None and result.pred_raw is not None
            arrays["pred"] = result.pred
            arrays["pred_raw"] = result.pred_raw
            for name, arr in result.extras.items():
                arrays[f"extra_{name}"] = arr
        npz_path = d / ARRAY_FILE
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / (ARRAY_FILE + ".tmp")
        with tmp.open("wb") as f:
            np.savez(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, npz_path)
        unit_path = d / UNIT_FILE
        write_bytes_atomic(unit_path, canonical_json(result.summary()).encode("ascii"))
        receipt = {
            "schema": SCHEMA_VERSION,
            "unit_key": self.unit_key(result.scenario, result.outer, result.family),
            "context_digest": self.digest,
            "files": {
                ARRAY_FILE: file_sha256(npz_path),
                UNIT_FILE: file_sha256(unit_path),
            },
        }
        write_bytes_atomic(d / RECEIPT_FILE, canonical_json(receipt).encode("ascii"))
        return d

    # ------------------------------------------------------------------- read
    def has_receipt(self, outer: int, family: str) -> bool:
        return (self.unit_dir(outer, family) / RECEIPT_FILE).is_file()

    def verify_unit(self, outer: int, family: str) -> dict[str, Any]:
        """Return the verified receipt or raise :class:`StaleArtifactError`."""
        d = self.unit_dir(outer, family)
        rpath = d / RECEIPT_FILE
        if not rpath.is_file():
            raise StaleArtifactError(f"{d}: no receipt (incomplete or missing)")
        receipt = json.loads(rpath.read_text("ascii"))
        key = self.unit_key(self.scenario, outer, family)
        if receipt.get("schema") != SCHEMA_VERSION or receipt.get("unit_key") != key:
            raise StaleArtifactError(f"{d}: receipt does not describe {key}")
        if receipt.get("context_digest") != self.digest:
            raise StaleArtifactError(f"{d}: run context differs (stale artifact)")
        for name, recorded in receipt["files"].items():
            f = d / name
            if not f.is_file() or file_sha256(f) != recorded:
                raise StaleArtifactError(f"{d}: checksum mismatch for {name}")
        return receipt  # type: ignore[no-any-return]

    def load_unit(self, outer: int, family: str) -> UnitResult:
        self.verify_unit(outer, family)
        d = self.unit_dir(outer, family)
        summary = json.loads((d / UNIT_FILE).read_text("ascii"))
        with np.load(d / ARRAY_FILE, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        result = UnitResult(
            scenario=summary["scenario"],
            outer=int(summary["outer"]),
            family=summary["family"],
            evaluation_rows=arrays["evaluation_rows"],
            failed=bool(summary["failed"]),
            failure_reason=summary["failure_reason"],
            selected=summary["selected"],
            selected_score=summary["selected_score_pooled_inner_mse"],
            scores=summary["scores"],
            panel_scores=summary["panel_scores"],
            inner_failures=summary["inner_failures"],
            ranking=summary["ranking"],
            refit_attempts=summary["refit_attempts"],
            diagnostics=summary["diagnostics"],
            n_model_fits=int(summary["n_model_fits"]),
            n_preprocessor_fits=int(summary["n_preprocessor_fits"]),
            seconds=float(summary["seconds"]),
        )
        if not result.failed:
            result.pred = arrays["pred"]
            result.pred_raw = arrays["pred_raw"]
            result.extras = {
                k.removeprefix("extra_"): v
                for k, v in arrays.items()
                if k.startswith("extra_")
            }
        return result

    def valid_units(self, units: list[tuple[int, str]]) -> list[tuple[int, str]]:
        """Which of ``units`` have a verifying checkpoint (mismatch raises)."""
        return [
            (o, f)
            for o, f in units
            if self.has_receipt(o, f) and self.verify_unit(o, f)
        ]


def write_run_manifest(base: Path, manifest: Mapping[str, Any]) -> Path:
    """Aggregate run-level record (digests and settings; no person-level data)."""
    path = Path(base) / "run_manifest.json"
    write_bytes_atomic(path, canonical_json(dict(manifest)).encode("ascii"))
    return path

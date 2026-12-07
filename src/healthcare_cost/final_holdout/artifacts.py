"""Final model artifact manifest: build and verify (development data only).

The fitted procedures are not persisted as pickles (the frozen Phase 4/5 executors never
did).  The *final procedure* is the frozen development-only procedure with training set
equal to all development rows; it is reconstructed deterministically (frozen seeds,
accepted selected configurations).  The manifest binds that reconstruction to the
accepted Phase 4/5 full-development artifacts by SHA-256 of parameters, preprocessing and
development-part predictions, and records the exact feature policies, thresholds and
accepted-unit files.  At execution time the refit (development rows plus holdout
predictor rows whose outcome is poisoned) must reproduce every development-part digest
before any holdout prediction is released.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from importlib import metadata
from pathlib import Path
from typing import Any, Final

import numpy as np

from healthcare_cost.data import specification as spec_mod
from healthcare_cost.evaluation import high_cost as hc
from healthcare_cost.final_holdout import fit, spec
from healthcare_cost.modeling import protocol as protocol4
from healthcare_cost.modeling.data import ModelData

LIBRARIES: Final = ("numpy", "scipy", "pandas", "scikit-learn", "statsmodels")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def policy_columns_record(
    columns_by_policy: Mapping[str, tuple[str, ...]],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for policy, cols in sorted(columns_by_policy.items()):
        out[policy] = {
            "n_predictors": len(cols),
            "columns": list(cols),
            "columns_digest_sha256": fit.digest_json(list(cols)),
        }
    return out


def threshold_record(dev: ModelData) -> dict[str, Any]:
    y = np.asarray(dev.y, dtype=np.float64)
    lower = float(hc.final_threshold(y))
    srt = np.sort(y)
    return {
        "level": spec.PERCENTILE_LEVEL,
        "convention": spec.THRESHOLD_CONVENTION,
        "development_p95_lower_empirical_constant_2024_usd": lower,
        "linear_interpolation_p95_constant_2024_usd_phase5_convention": float(
            np.quantile(y, spec.PERCENTILE_LEVEL, method="linear")
        ),
        "n_development_persons": int(y.size),
        "n_at_or_above_lower_empirical": int(np.sum(y >= lower)),
        "order_statistic_rank": int(np.ceil(spec.PERCENTILE_LEVEL * y.size)),
        "order_statistic_value": float(
            srt[int(np.ceil(spec.PERCENTILE_LEVEL * y.size)) - 1]
        ),
        "estimated_on_holdout": False,
        "fixed_thresholds": list(spec.FIXED_THRESHOLDS),
        "exploratory_attachment": spec.EXPLORATORY_ATTACHMENT,
    }


def accepted_unit_files(root: Path) -> dict[str, str]:
    """SHA-256 of the accepted Phase 4/5 full-development arrays used as references."""
    p4 = root / "artifacts/model_runs" / spec.PHASE4_RUN_ID
    p5 = root / "artifacts/uncertainty_runs" / spec.PHASE5_RUN_ID / "full_development"
    outer = "outer5"
    files: dict[str, Path] = {}
    for role, (scen, fam) in spec.PHASE4_UNITS.items():
        files[f"phase4/{role}"] = p4 / scen / outer / fam / "arrays.npz"
    files["phase5/cal_ols"] = p5 / outer / "cal_ols" / "arrays.npz"
    for cand in (
        "D1_two_part_gamma",
        "D2_two_part_lognormal",
        "D3_tweedie_cpg",
        "D4_hgb_quantile",
    ):
        files[f"phase5/{cand}"] = p5 / outer / f"dist_{cand}" / "arrays.npz"
    return {k: _sha(v) for k, v in sorted(files.items())}


def build_manifest(
    root: Path,
    dev: ModelData,
    columns_by_policy: Mapping[str, tuple[str, ...]],
    preds: fit.FinalPredictions,
    verification: Mapping[str, Any],
) -> dict[str, Any]:
    """The manifest (development-only facts).  ``preds`` has an empty holdout part."""
    if preds.n_hold != 0:
        raise ValueError("the manifest is built from the zero-holdout reconstruction")
    if not verification.get("all_match"):
        raise ValueError("reconstruction does not reproduce the accepted artifacts")
    rec = fit.fit_records(preds)
    doc: dict[str, Any] = {
        "document": "final_model_artifact_manifest",
        "schema_version": 1,
        "protocol_id": spec.PROTOCOL_ID,
        "date": spec.LOCK_DATE,
        "construction": (
            "Final procedures are reconstructed deterministically as the frozen Phase 4 "
            "and Phase 5 development-only procedures with training set = all 14,688 "
            "development persons (cohort A of HC-244 and HC-252), frozen seeds "
            "(cv.model_seed(5, 3) for the mean families, the Phase 5 seeds for the "
            "distributions), preprocessing learned on training rows only, and the "
            "accepted selected hyperparameters.  Nothing is retrained on or tuned with "
            "holdout records; the evaluation set at execution is development rows plus "
            "holdout predictor rows whose outcome is poisoned (NaN), so any use of a "
            "holdout outcome is impossible and visible."
        ),
        "development_dataset": {
            "n_persons": dev.n,
            "digest_sha256": dev.digest(),
            "panels": list(dev.panels),
            "n_primary_bc": int(dev.in_bc.sum()),
        },
        "roles": {r: dict(p) for r, p in sorted(spec.PROCEDURES.items())},
        "distribution_carry_forward": dict(spec.DISTRIBUTION_CARRY),
        "feature_policies": policy_columns_record(columns_by_policy),
        "fitted_procedures": rec,
        "thresholds": threshold_record(dev),
        "accepted_unit_files_sha256": accepted_unit_files(root),
        "reconstruction_verification": {
            "all_match": bool(verification["all_match"]),
            "n_compared": int(verification["n_compared"]),
            "tolerance": verification["tolerance"],
            "max_abs_difference": max(
                (
                    c["max_abs_difference"] or 0.0
                    for c in verification["comparisons"].values()
                ),
                default=0.0,
            ),
        },
        "libraries": {lib: metadata.version(lib) for lib in LIBRARIES},
        "lock_files": {n: _sha(root / n) for n in protocol4.LOCK_FILES},
        "hgb_selection_instability": {
            "statement": "the full-development procedure selected hist-gradient-boosting "
            "(not random forest) although random forest was selected in all five outer "
            "folds; the instability is disclosed and the full-development selection is "
            "preserved; random forest is not substituted",
        },
    }
    doc["integrity"] = {
        "manifest_digest_sha256": spec_mod.canonical_digest(doc),
        "digest_convention": "sha256 of canonical JSON of every top-level field except "
        "'integrity'",
    }
    return doc


def verify_manifest(root: Path) -> list[str]:
    """Static checks of the committed manifest (no refit)."""
    path = root / spec.MANIFEST_PATH
    if not path.is_file():
        return ["manifest missing"]
    doc = json.loads(path.read_text("utf-8"))
    problems: list[str] = []
    body = {k: v for k, v in doc.items() if k != "integrity"}
    if spec_mod.canonical_digest(body) != doc["integrity"]["manifest_digest_sha256"]:
        problems.append("manifest digest does not recompute")
    if doc.get("accepted_unit_files_sha256") != accepted_unit_files(root):
        problems.append("accepted Phase 4/5 unit files differ from the manifest")
    for n, h in doc.get("lock_files", {}).items():
        if _sha(root / n) != h:
            problems.append(f"lock file {n} differs from the manifest")
    if set(doc.get("roles", {})) != set(spec.PROCEDURES):
        problems.append("manifest roles differ from the code")
    for policy, n in spec.FEATURE_POLICY_COUNTS.items():
        if doc["feature_policies"].get(policy, {}).get("n_predictors") != n:
            problems.append(f"feature policy {policy} does not have {n} predictors")
    if not doc.get("reconstruction_verification", {}).get("all_match"):
        problems.append(
            "reconstruction is not recorded as matching the accepted artifacts"
        )
    return problems

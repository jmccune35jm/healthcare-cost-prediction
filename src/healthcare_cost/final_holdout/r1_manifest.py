"""Phase 7B-R1: supplemental mechanical-correction manifest.

The original final model artifact manifest (digest ``ORIGINAL_MANIFEST_DIGEST``) is
immutable and is never rewritten.  This supplement references it, keeps every unaffected
fingerprint, and adds, per role, the corrected development-derived fingerprints:

* ``fitted_state_digest_sha256`` (every prediction-relevant fitted component);
* ``training_metadata_digest_sha256`` and the training-side metadata itself;
* the development-only value of the evaluation diagnostics, from which the *original*
  preprocessing fingerprint is reconstructed and checked against the original manifest.

Everything is derived from the authorized development data only (HC-244 and HC-252).
No holdout record, count or fingerprint participates.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from healthcare_cost.data import specification as spec_mod
from healthcare_cost.final_holdout import artifacts, fit, r1_fingerprint, spec
from healthcare_cost.modeling.data import ModelData

SUPPLEMENT_PATH: Final = "configs/final_model_artifact_manifest_supplement_r1.json"
ORIGINAL_MANIFEST_DIGEST: Final = (
    "e09e8bbcfad3fefe35e4ee9ef50a4a10fba34c1cd6810842c090a40dd40bd3fe"
)
ORIGINAL_EXECUTOR_DIGEST: Final = (
    "1c3a3b8dd7b744914d05409dcbfad2f3c1fa5ac87a301458053eefba074274ce"
)
CODE_DIR: Final = "src/healthcare_cost/final_holdout"
#: files whose bytes the correction is bound to (besides the original executor modules)
BOUND_FILES: Final = (
    f"{CODE_DIR}/r1_fingerprint.py",
    "src/healthcare_cost/modeling/preprocess.py",
    "src/healthcare_cost/modeling/cv.py",
)

EXPLANATION: Final = (
    "The original fingerprint was digest_json(FoldPreprocessor.metadata()).  The metadata "
    "contains unseen_level_rows_transformed, a counter incremented by every transform call "
    "(training rows and every evaluation row, counting levels not retained by the fit).  "
    "The manifest was built with an evaluation set equal to the development rows; the "
    "authorized run transforms development rows followed by candidate holdout rows, so any "
    "holdout row whose level is not retained changes the counter and hence the original "
    "fingerprint although the fitted state is identical.  The corrected check compares the "
    "fitted-state fingerprint and the training-side metadata digest, both independent of "
    "the evaluation rows, and keeps the counter as an audit diagnostic.  The original "
    "fingerprint is reconstructed as digest_json(training-side metadata + development-only "
    "diagnostic value) and equals the original manifest value."
)


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bound_file_hashes(root: Path) -> dict[str, str]:
    return {rel: _sha_file(root / rel) for rel in BOUND_FILES}


def build_roles(
    combined: ModelData,
    n_dev: int,
    columns_by_policy: Mapping[str, Sequence[str]],
    roles: Mapping[str, Mapping[str, str]],
    preds: fit.FinalPredictions,
    original_fitted: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Corrected role fingerprints of a zero-holdout reconstruction (development only)."""
    if preds.n_hold != 0:
        raise ValueError("the supplement is built from the zero-holdout reconstruction")
    observed = {r: f.preprocessing for r, f in preds.mean.items()}
    fps = r1_fingerprint.role_fingerprints(
        combined, n_dev, columns_by_policy, roles, observed
    )
    out: dict[str, dict[str, Any]] = {}
    for role, fp in fps.items():
        orig = original_fitted["mean"][role]["preprocessing_digest_sha256"]
        rebuilt = r1_fingerprint.reconstruct_legacy_digest(
            fp["training_metadata"], fp["evaluation_diagnostics"]
        )
        if rebuilt != orig or fp["legacy_preprocessing_digest_sha256"] != orig:
            raise r1_fingerprint.FingerprintError(
                f"{role}: the original preprocessing fingerprint is not reproduced"
            )
        out[role] = {
            "preprocessing_kind": fp["preprocessing_kind"],
            "original_preprocessing_digest_sha256": orig,
            "original_digest_reconstructed_exactly": True,
            "evaluation_diagnostic_reference_development_only": fp[
                "evaluation_diagnostics"
            ],
            "training_metadata": fp["training_metadata"],
            "training_metadata_digest_sha256": fp["training_metadata_digest_sha256"],
            "fitted_state_digest_sha256": fp["fitted_state_digest_sha256"],
        }
    return out


def build_supplement(
    root: Path,
    combined: ModelData,
    n_dev: int,
    columns_by_policy: Mapping[str, Sequence[str]],
    preds: fit.FinalPredictions,
) -> dict[str, Any]:
    original = json.loads((root / spec.MANIFEST_PATH).read_text("utf-8"))
    if original["integrity"]["manifest_digest_sha256"] != ORIGINAL_MANIFEST_DIGEST:
        raise ValueError("the original manifest is not the approved one")
    rec = fit.fit_records(preds)
    if json.dumps(rec, sort_keys=True, default=float) != json.dumps(
        original["fitted_procedures"], sort_keys=True, default=float
    ):
        raise ValueError(
            "the development-only reconstruction no longer reproduces the original "
            "manifest fingerprints (stop for human review)"
        )
    roles = build_roles(
        combined,
        n_dev,
        columns_by_policy,
        spec.PROCEDURES,
        preds,
        original["fitted_procedures"],
    )
    doc: dict[str, Any] = {
        "document": "final_model_artifact_manifest_supplement_r1",
        "schema_version": 1,
        "phase": "7B-R1",
        "date": spec.LOCK_DATE,
        "purpose": "mechanical correction of the preprocessing fingerprint check; "
        "integrity metadata only; no prediction behavior changes",
        "original_manifest": {
            "path": spec.MANIFEST_PATH,
            "file_sha256": _sha_file(root / spec.MANIFEST_PATH),
            "manifest_digest_sha256": ORIGINAL_MANIFEST_DIGEST,
            "immutable": True,
        },
        "explanation": EXPLANATION,
        "preprocessing_metadata_field_classes": dict(r1_fingerprint.FIELD_CLASSES),
        "class_legend": {
            "A": "prediction-relevant fitted preprocessing state",
            "B": "training-derived metadata",
            "C": "evaluation-dependent transformation diagnostic",
            "D": "other metadata (none present)",
        },
        "components_added_to_the_fitted_state_fingerprint": list(
            r1_fingerprint.ADDED_FITTED_COMPONENTS
        ),
        "unchanged_original_fingerprints": {
            "all_original_fitted_procedure_records_reproduced_exactly": True,
            "fitted_records_digest_sha256": fit.digest_json(
                original["fitted_procedures"]
            ),
            "covers": "parameter digests, development-prediction digests, "
            "configurations, calibration and distribution digests",
        },
        "roles": roles,
        "development_dataset_digest_sha256": original["development_dataset"][
            "digest_sha256"
        ],
        "code_identity": {
            "original_executor_modules_digest_sha256": ORIGINAL_EXECUTOR_DIGEST,
            "bound_files_sha256": bound_file_hashes(root),
        },
        "no_holdout_derived_value": True,
    }
    doc["integrity"] = {
        "supplement_digest_sha256": spec_mod.canonical_digest(doc),
        "digest_convention": "sha256 of canonical JSON of every top-level field except "
        "'integrity'",
    }
    return doc


def verify_supplement(root: Path) -> list[str]:
    """Static checks (no refit, no data access)."""
    path = root / SUPPLEMENT_PATH
    if not path.is_file():
        return ["supplement missing"]
    doc = json.loads(path.read_text("utf-8"))
    problems: list[str] = []
    if spec_mod.canonical_digest(doc) != doc.get("integrity", {}).get(
        "supplement_digest_sha256"
    ):
        problems.append("supplement digest does not recompute")
    problems += [f"original manifest: {p}" for p in artifacts.verify_manifest(root)]
    mpath = root / spec.MANIFEST_PATH
    original = json.loads(mpath.read_text("utf-8"))
    if original["integrity"]["manifest_digest_sha256"] != ORIGINAL_MANIFEST_DIGEST:
        problems.append("the original manifest digest is not the approved digest")
    if doc.get("original_manifest", {}).get("file_sha256") != _sha_file(mpath):
        problems.append("the original manifest file differs from the recorded bytes")
    if doc.get("original_manifest", {}).get("manifest_digest_sha256") != (
        ORIGINAL_MANIFEST_DIGEST
    ):
        problems.append("the supplement does not name the approved original manifest")
    if doc.get("preprocessing_metadata_field_classes") != r1_fingerprint.FIELD_CLASSES:
        problems.append("field classification differs from the code")
    if set(doc.get("roles", {})) != set(spec.PROCEDURES):
        problems.append("supplement roles differ from the locked roles")
    if doc.get("unchanged_original_fingerprints", {}).get(
        "fitted_records_digest_sha256"
    ) != fit.digest_json(original["fitted_procedures"]):
        problems.append("original fitted-procedure fingerprints differ")
    for role, r in doc.get("roles", {}).items():
        want = original["fitted_procedures"]["mean"].get(role, {})
        orig = want.get("preprocessing_digest_sha256")
        if r.get("original_preprocessing_digest_sha256") != orig:
            problems.append(f"{role}: original fingerprint differs from the manifest")
        rebuilt = r1_fingerprint.reconstruct_legacy_digest(
            r.get("training_metadata", {}),
            r.get("evaluation_diagnostic_reference_development_only", {}),
        )
        if rebuilt != orig:
            problems.append(f"{role}: the original fingerprint is not reconstructed")
        if fit.digest_json(r.get("training_metadata", {})) != r.get(
            "training_metadata_digest_sha256"
        ):
            problems.append(f"{role}: training metadata digest does not recompute")
    bound = doc.get("code_identity", {}).get("bound_files_sha256", {})
    if bound != bound_file_hashes(root):
        problems.append("bound source files differ from the recorded identities")
    return problems

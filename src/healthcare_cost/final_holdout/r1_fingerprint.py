"""Phase 7B-R1: fitted-state fingerprints separated from evaluation diagnostics.

The Phase 7A manifest stored ``preprocessing_digest_sha256 = digest_json(pre.metadata())``.
``FoldPreprocessor.metadata()`` contains ``unseen_level_rows_transformed``, a counter that
``transform`` increments for *every* transformed row, so the original fingerprint depends
on which rows are transformed (class C below), not only on what was fitted.  It also omits
prediction-relevant fitted components (medians, vocabularies, scaling, masks).

This module (mechanical correction, integrity metadata only):

* classifies every metadata field (A fitted state, B training-derived, C
  evaluation-dependent diagnostic, D other) and fails closed on an unclassified field;
* builds a **fitted-state fingerprint** from an independently refitted preprocessor
  (``FoldPreprocessor`` is the unchanged frozen class; its private fitted attributes are
  only read), covering every prediction-relevant component and the transformed training
  matrix, none of which depends on the evaluation rows;
* keeps the evaluation-dependent diagnostics available for auditing;
* reconstructs the original development-only fingerprint so the original manifest value
  remains reproducible.

No preprocessing transformation, model, parameter or prediction is changed.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any, Final

import numpy as np

from healthcare_cost.final_holdout import fit
from healthcare_cost.modeling import preprocess as pp
from healthcare_cost.modeling import spec as m4
from healthcare_cost.modeling.data import ModelData
from healthcare_cost.modeling.preprocess import FoldPreprocessor

#: classification of every key of ``FoldPreprocessor.metadata()``
#: A = prediction-relevant fitted state; B = training-derived metadata;
#: C = evaluation-dependent transformation diagnostic; D = other metadata
FIELD_CLASSES: Final[dict[str, str]] = {
    "kind": "A",
    "final_column_names": "A",
    "dropped_constant": "A",
    "dropped_redundant": "A",
    "reference_levels": "A",
    "rare_level_columns": "A",
    "n_input_columns": "B",
    "n_raw_columns": "B",
    "n_final_columns": "B",
    "n_train_rows": "B",
    "structural_state_counts": "B",
    "ordinary_missing_counts": "B",
    "negative_dollar_values": "B",
    "unseen_level_rows_transformed": "C",
}
EVALUATION_DIAGNOSTICS: Final = tuple(k for k, v in FIELD_CLASSES.items() if v == "C")

#: prediction-relevant fitted components that the original fingerprint did NOT cover and
#: that the corrected fitted-state fingerprint now covers
ADDED_FITTED_COMPONENTS: Final = (
    "imputation parameters (per-variable medians)",
    "category vocabularies (kept tokens, reference level, rare-level handling)",
    "structural and missing indicator rules; log transformations",
    "scaling parameters (means and scales)",
    "constant-column and redundancy masks",
    "raw and final feature ordering with column owners",
    "modeling kinds of the requested columns",
    "numerical conventions (minimum column count, redundancy tolerance, float64)",
    "digest of the transformed training matrix",
)


class FingerprintError(RuntimeError):
    """The fingerprint could not be established or does not represent the fit."""


def split_metadata(meta: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """(training-side metadata, evaluation-dependent diagnostics); fails closed."""
    unknown = sorted(set(meta) - set(FIELD_CLASSES))
    if unknown:
        raise FingerprintError(f"unclassified preprocessing metadata fields: {unknown}")
    train = {k: v for k, v in meta.items() if FIELD_CLASSES[k] != "C"}
    diag = {k: v for k, v in meta.items() if FIELD_CLASSES[k] == "C"}
    return train, diag


def legacy_digest(meta: Mapping[str, Any]) -> str:
    """The original (Phase 7A) preprocessing fingerprint semantics."""
    return fit.digest_json(dict(meta))


def reconstruct_legacy_digest(
    training_meta: Mapping[str, Any], diagnostic_reference: Mapping[str, Any]
) -> str:
    """Original fingerprint from the training-side metadata and the development-only
    value of the evaluation diagnostics."""
    return fit.digest_json({**training_meta, **diagnostic_reference})


def _arr(a: np.ndarray | None, dtype: Any) -> dict[str, Any] | None:
    if a is None:
        return None
    x = np.ascontiguousarray(a, dtype=dtype)
    return {
        "shape": list(x.shape),
        "dtype": str(x.dtype),
        "sha256": hashlib.sha256(x.tobytes()).hexdigest(),
    }


def fitted_state(pre: FoldPreprocessor, train_matrix: np.ndarray) -> dict[str, Any]:
    """Every prediction-relevant fitted component (no evaluation-dependent field)."""
    plans = [
        {
            "name": p.name,
            "kind": p.kind,
            "onehot": bool(p.onehot),
            "median": float(p.median),
            "struct_indicator": bool(p.struct_indicator),
            "missing_indicator": bool(p.missing_indicator),
            "log1p": bool(p.log1p),
            "log1p_only": bool(p.log1p_only),
            "kept_tokens": list(p.kept_tokens),
            "reference": p.reference,
            "has_rare": bool(p.has_rare),
            "n_valid": int(p.n_valid),
            "n_structural": int(p.n_structural),
            "n_missing": int(p.n_missing),
            "n_negative": int(p.n_negative),
        }
        for p in pre._plans
    ]
    return {
        "kind": pre.kind,
        "columns": list(pre.columns),
        "column_kinds": {c: pre.kinds[c] for c in pre.columns},
        "conventions": {
            "min_count": int(pre.min_count),
            "redundancy_tolerance": float(pre.redundancy_tolerance),
            "redundancy_last": sorted(pp.spec.REDUNDANCY_LAST),
            "float_dtype": "float64",
        },
        "plans": plans,
        "raw_names": list(pre._raw_names),
        "raw_owner": list(pre._raw_owner),
        "keep_constant": _arr(pre._keep_constant, np.uint8),
        "mean": _arr(pre._mean, np.float64),
        "scale": _arr(pre._scale, np.float64),
        "keep_final": _arr(pre._keep_final, np.uint8),
        "final_names": list(pre.names_),
        "dropped_constant": list(pre.dropped_constant_),
        "dropped_redundant": list(pre.dropped_redundant_),
        "n_train_rows": int(pre.n_train_),
        "train_matrix": _arr(train_matrix, np.float64),
    }


def fitted_state_digest(state: Mapping[str, Any]) -> str:
    return fit.digest_json(dict(state))


def independent_fit(
    data: ModelData,
    columns: Sequence[str],
    kind: str,
    train: np.ndarray,
    evaluation: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray]:
    """Refit the frozen preprocessor exactly as ``cv._prep`` does.

    Returns ``(metadata, fitted_state, train_matrix)``.  ``transform`` is applied to the
    training rows and then to the evaluation rows (in that order) so that the
    evaluation-dependent counter is reproduced exactly.
    """
    pre = FoldPreprocessor(kind, tuple(columns), data.kinds)
    pre.fit(data.features.iloc[train], data.codes.iloc[train])
    xtr = pre.transform(data.features.iloc[train], data.codes.iloc[train])
    pre.transform(data.features.iloc[evaluation], data.codes.iloc[evaluation])
    return pre.metadata(), fitted_state(pre, xtr), xtr


def role_fingerprint(
    data: ModelData,
    columns: Sequence[str],
    kind: str,
    train: np.ndarray,
    evaluation: np.ndarray,
    observed_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fingerprint record of one role; checks it represents the model's own fit."""
    meta, state, _ = independent_fit(data, columns, kind, train, evaluation)
    if observed_metadata is not None and dict(observed_metadata) != meta:
        raise FingerprintError(
            "the independent preprocessor does not reproduce the preprocessing "
            "metadata of the fitted model"
        )
    training_meta, diagnostics = split_metadata(meta)
    return {
        "preprocessing_kind": kind,
        "fitted_state_digest_sha256": fitted_state_digest(state),
        "training_metadata_digest_sha256": fit.digest_json(training_meta),
        "training_metadata": training_meta,
        "evaluation_diagnostics": diagnostics,
        "legacy_preprocessing_digest_sha256": legacy_digest(meta),
    }


def role_fingerprints(
    combined: ModelData,
    n_dev: int,
    columns_by_policy: Mapping[str, Sequence[str]],
    roles: Mapping[str, Mapping[str, str]],
    observed: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Fingerprints of every mean role for ``train = dev rows``, ``evaluation = all``."""
    train = np.arange(n_dev)
    evaluation = np.arange(combined.n)
    out: dict[str, dict[str, Any]] = {}
    for role, p in sorted(roles.items()):
        kind = m4.PREPROCESSING_KIND[p["family"]]
        out[role] = role_fingerprint(
            combined,
            columns_by_policy[p["policy"]],
            kind,
            train,
            evaluation,
            None if observed is None else observed.get(role),
        )
    return out

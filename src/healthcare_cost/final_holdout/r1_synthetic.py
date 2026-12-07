"""Phase 7B-R1: synthetic reproduction of the defect and recovery validation helpers.

Synthetic data only (the synthetic source key and generated records).  The synthetic
holdout of Phase 7A contained no nominal level outside the development support, so the
evaluation-dependent counter never moved and the defect was invisible.  The helpers here
create holdout-like records whose nominal levels are *not* in the development support,
with different row counts and orderings, to reproduce it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from healthcare_cost.data.ingest import Record, Schema
from healthcare_cost.final_holdout import (
    fit,
    frame,
    r1_fingerprint,
    spec,
    synthetic,
)
from healthcare_cost.modeling import spec as m4
from healthcare_cost.modeling.data import ModelData


def nominal_source_fields(
    world: synthetic.SyntheticWorld, columns: Sequence[str]
) -> list[tuple[str, str]]:
    """(harmonized name, synthetic source field) of the nominal predictors."""
    idx = {e["harmonized_name"]: e for e in _entries(world.registry)}
    out = []
    for c in columns:
        if world.dev.kinds[c] != "nominal":
            continue
        src = idx[c]["source_names"].get(synthetic.SYN_SOURCE)
        if src is not None and src in world.schema:
            out.append((c, src))
    return out


def _entries(registry: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    variables = registry["variables"]
    return list(variables.values()) if isinstance(variables, dict) else list(variables)


def with_nominal_level(
    records: Sequence[Record],
    schema: Schema,
    field: str,
    rows: Sequence[int],
    value: int,
) -> list[Record]:
    """Copy of the records with ``field`` set to ``value`` on ``rows`` (synthetic only)."""
    f = schema[field]
    rowset = set(rows)
    out: list[Record] = []
    for i, r in enumerate(records):
        if i not in rowset:
            out.append(r)
            continue
        text = r._text  # synthetic records only
        new = str(value).rjust(f.width)
        out.append(
            Record(text[: f.start - 1] + new + text[f.start - 1 + f.width :], schema)
        )
    return out


def combined_for(
    world: synthetic.SyntheticWorld, records: Sequence[Record]
) -> tuple[ModelData, int]:
    """Development rows + candidate holdout-like rows (outcome poisoned with NaN)."""
    s1 = frame.read_predictor_stage(
        records,
        schema=world.schema,
        registry=world.registry,
        source_key=synthetic.SYN_SOURCE,
        panel=synthetic.SYN_PANEL,
        years=synthetic.SYN_YEARS,
        reserved=world.reserved,
        prices=world.prices,
        allowed_source_keys=(synthetic.SYN_SOURCE,),
    )
    cand = np.flatnonzero(s1.candidate)
    return fit.build_combined(
        world.dev,
        s1.features.iloc[cand].reset_index(drop=True),
        s1.codes.iloc[cand].reset_index(drop=True),
        household=s1.household[cand],
        psu_cell=[f"S{s1.stratum[i]}|U{s1.psu[i]}" for i in cand],
        weight=s1.weight[cand],
        y_prev=s1.y1[cand],
        label=synthetic.SYN_SOURCE,
    )


def role_study(
    combined: ModelData,
    n_dev: int,
    columns_by_policy: Mapping[str, Sequence[str]],
    roles: Mapping[str, Mapping[str, str]] = spec.PROCEDURES,
) -> dict[str, dict[str, Any]]:
    """Original and corrected fingerprints per role (preprocessing refit only)."""
    return r1_fingerprint.role_fingerprints(combined, n_dev, columns_by_policy, roles)


def comparison(
    base: Mapping[str, Mapping[str, Any]], other: Mapping[str, Mapping[str, Any]]
) -> dict[str, dict[str, bool]]:
    """Per role: does each fingerprint differ between two evaluation populations?"""
    out = {}
    for role in sorted(base):
        a, b = base[role], other[role]
        out[role] = {
            "original_fingerprint_changed": a["legacy_preprocessing_digest_sha256"]
            != b["legacy_preprocessing_digest_sha256"],
            "fitted_state_fingerprint_changed": a["fitted_state_digest_sha256"]
            != b["fitted_state_digest_sha256"],
            "training_metadata_changed": a["training_metadata_digest_sha256"]
            != b["training_metadata_digest_sha256"],
            "diagnostic_counter_changed": a["evaluation_diagnostics"]
            != b["evaluation_diagnostics"],
        }
    return out


def kinds_for(role: str) -> str:
    return m4.PREPROCESSING_KIND[spec.PROCEDURES[role]["family"]]

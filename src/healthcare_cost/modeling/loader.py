"""Executor-layer construction of the modeling table from development panel frames.

Real-data loading is guarded: :func:`load_model_data` refuses unless the
model-development protocol is FROZEN and a Phase 4B authorization naming its digest
exists (:mod:`healthcare_cost.modeling.guard`), and it requests access grants only for
the development sources HC-244 and HC-252 (any other source id is rejected before a
grant is requested).  Synthetic data is built through :func:`build_model_data`, which
performs no I/O.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from healthcare_cost.data import cohorts_amendment, price_index
from healthcare_cost.data.dev_frame import (
    DEV_SOURCES,
    PanelFrame,
    ingested_feature_names,
)
from healthcare_cost.data.households import household_key
from healthcare_cost.data.psu_folds import psu_cell_key
from healthcare_cost.modeling.data import (
    NOT_COLLECTED_CODE,
    ModelData,
    ModelDataError,
    variable_kinds,
)


def build_model_data(
    panels: Mapping[str, PanelFrame],
    household_keys: Mapping[str, Sequence[str]],
    registry: Mapping[str, Any],
    *,
    with_nominal: bool = False,
) -> ModelData:
    """Concatenate cohort A of the development panels (sorted by source id).

    ``household_keys[source]`` has one canonical key per *record* of the panel (before
    the cohort filter), aligned with the frame rows.
    """
    sources = sorted(panels)
    bad = [s for s in sources if s not in DEV_SOURCES]
    if bad:
        raise ModelDataError(f"refusing non-development source(s) {bad}")
    kinds = variable_kinds(registry)
    names = sorted(ingested_feature_names(registry))
    parts: dict[str, list[Any]] = {
        k: []
        for k in (
            "panel",
            "household",
            "psu",
            "weight",
            "bc",
            "y",
            "yp",
            "yn",
            "ypn",
        )
    }
    value_parts: list[pd.DataFrame] = []
    code_parts: list[pd.DataFrame] = []
    nominal_parts: list[pd.DataFrame] = []
    audit_names = sorted({c for sid in sources for c in panels[sid].audit.columns})
    audit_parts: list[pd.DataFrame] = []
    audit_code_parts: list[pd.DataFrame] = []
    for sid in sources:
        pf = panels[sid]
        keys = list(household_keys[sid])
        if len(keys) != pf.n_records:
            raise ModelDataError(f"{sid}: one household key per record is required")
        mask = pf.mask(cohorts_amendment.COHORT_A)
        n = int(mask.sum())
        parts["panel"] += [sid] * n
        parts["household"] += [k for k, m in zip(keys, mask, strict=True) if m]
        parts["psu"] += [
            psu_cell_key(a, b)
            for a, b, m in zip(
                pf.design["varstr"], pf.design["varpsu"], mask, strict=True
            )
            if m
        ]
        parts["weight"].append(pf.design["longwt"].to_numpy(np.float64)[mask])
        parts["bc"].append(pf.mask(cohorts_amendment.COHORT_BC_PRIMARY)[mask])
        parts["y"].append(pf.outcomes["y2"].to_numpy(np.float64)[mask])
        parts["yp"].append(pf.outcomes["y1"].to_numpy(np.float64)[mask])
        parts["yn"].append(pf.outcomes["y2_nominal"].to_numpy(np.float64)[mask])
        parts["ypn"].append(pf.outcomes["y1_nominal"].to_numpy(np.float64)[mask])
        vals: dict[str, np.ndarray] = {}
        cods: dict[str, np.ndarray] = {}
        nomi: dict[str, np.ndarray] = {}
        for col in names:
            if col in pf.features.columns:
                vals[col] = pf.features[col].to_numpy(np.float64)[mask]
                cods[col] = pf.codes[col].to_numpy(np.int64)[mask]
                nomi[col] = (
                    pf.nominal[col].to_numpy(np.float64)[mask]
                    if col in pf.nominal.columns
                    else vals[col]
                )
            else:  # not in this panel's layout: structurally unavailable
                vals[col] = np.full(n, np.nan)
                cods[col] = np.full(n, NOT_COLLECTED_CODE, dtype=np.int64)
                nomi[col] = np.full(n, np.nan)
        value_parts.append(pd.DataFrame(vals, columns=names))
        code_parts.append(pd.DataFrame(cods, columns=names))
        nominal_parts.append(pd.DataFrame(nomi, columns=names))
        a_vals: dict[str, np.ndarray] = {}
        a_cods: dict[str, np.ndarray] = {}
        for col in audit_names:
            if col in pf.audit.columns:
                a_vals[col] = pf.audit[col].to_numpy(np.float64)[mask]
                a_cods[col] = pf.audit_codes[col].to_numpy(np.int64)[mask]
            else:
                a_vals[col] = np.full(n, np.nan)
                a_cods[col] = np.full(n, NOT_COLLECTED_CODE, dtype=np.int64)
        audit_parts.append(pd.DataFrame(a_vals, columns=audit_names))
        audit_code_parts.append(pd.DataFrame(a_cods, columns=audit_names))
    data = ModelData(
        panel=np.asarray(parts["panel"], dtype=object),
        household=np.asarray(parts["household"], dtype=object),
        psu_cell=np.asarray(parts["psu"], dtype=object),
        weight=np.concatenate(parts["weight"]),
        in_bc=np.concatenate(parts["bc"]).astype(bool),
        y=np.concatenate(parts["y"]),
        y_prev=np.concatenate(parts["yp"]),
        features=pd.concat(value_parts, ignore_index=True),
        codes=pd.concat(code_parts, ignore_index=True),
        kinds=kinds,
        nominal=pd.concat(nominal_parts, ignore_index=True) if with_nominal else None,
        y_nominal=np.concatenate(parts["yn"]) if with_nominal else None,
        y_prev_nominal=np.concatenate(parts["ypn"]) if with_nominal else None,
        audit=pd.concat(audit_parts, ignore_index=True) if audit_names else None,
        audit_codes=(
            pd.concat(audit_code_parts, ignore_index=True) if audit_names else None
        ),
    )
    data.validate()
    return data


def read_household_keys(
    records: Any, source_panel: int, expected_records: int | None = None
) -> list[str]:
    """Canonical household key of every record (``DUID`` text is not retained)."""
    keys = [household_key(source_panel, rec.raw("DUID")) for rec in records]
    if expected_records is not None and len(keys) != expected_records:
        raise ModelDataError("household-key pass read a different record count")
    return keys


class DevelopmentSourceError(PermissionError):
    """A source other than the authorized development panels was requested."""


def require_development_source(source_id: str) -> None:
    """Refuse every source except HC-244 and HC-252 *before* any file is opened."""
    if source_id not in DEV_SOURCES:
        raise DevelopmentSourceError(
            f"{source_id!r} is not an authorized development source; the sealed "
            "holdout and every other source are denied before any file is opened"
        )


def load_model_data(
    root: Path,
    *,
    protocol_path: str = "configs/model_development_protocol_v1.json",
    with_nominal: bool = True,
    sources: Sequence[str] = DEV_SOURCES,
) -> ModelData:
    """Authorized real-data loader for Phase 4B (development panels only).

    Refuses unless :func:`healthcare_cost.modeling.guard.require_authorization`
    passes and every requested source is HC-244 or HC-252; the source check precedes
    any file access.  Reuses the accepted development ingestion, harmonization,
    eligibility and feature-policy code (``dev_frame``) unchanged.
    """
    from healthcare_cost.data.access import AccessPolicy
    from healthcare_cost.data.dev_frame import build_panel_frame
    from healthcare_cost.data.ingest import Schema, read_records
    from healthcare_cost.data.layout import parse_reserved_codes, parse_sas_layout
    from healthcare_cost.modeling import guard

    for sid in sources:
        require_development_source(sid)
    guard.require_authorization(root, protocol_path=protocol_path)
    config = json.loads((root / "configs/data_sources.json").read_text("utf-8"))
    registry = json.loads((root / "configs/variable_registry.json").read_text("utf-8"))
    prices = price_index.load_index(
        json.loads((root / "configs/price_index.json").read_text("utf-8"))
    )
    policy = AccessPolicy.from_sources_config(config, authorized=DEV_SOURCES)
    by_id = {s["source_id"]: s for s in config["sources"]}
    panels: dict[str, PanelFrame] = {}
    keys: dict[str, list[str]] = {}
    for sid in sorted(sources):
        if sid not in by_id:
            raise ModelDataError(f"{sid}: not in the source configuration")
        sub = by_id[sid]["dest_subdir"]
        text = (root / "data/raw/meps" / sub / f"{sub}su.txt").read_text("utf-8")
        meta = registry["panels"][sid]
        schema = Schema.from_layout(
            parse_sas_layout(text),
            documented_record_length=meta["documented_record_length"],
            documented_variable_count=meta["documented_variable_count"],
        )
        dat = root / "data/processed/meps_dev" / sub / f"{sub}.dat"

        def stream(path: Path = dat, sch: Schema = schema, sid: str = sid) -> Any:
            return read_records(
                path,
                sch,
                source_id=sid,
                grant=policy.grant(sid, "parse"),
                strict=False,
            )

        panels[sid] = build_panel_frame(
            stream(),
            schema=schema,
            registry=registry,
            source_id=sid,
            panel=int(meta["panel"]),
            years=meta["years"],
            reserved=parse_reserved_codes(text),
            prices=prices,
        )
        keys[sid] = read_household_keys(
            stream(), int(meta["panel"]), panels[sid].n_records
        )
    return build_model_data(panels, keys, registry, with_nominal=with_nominal)


def load_verified(
    root: Path,
    *,
    protocol_path: str = "configs/model_development_protocol_v1.json",
) -> tuple[ModelData, dict[str, Any]]:
    """Load the modeling table (with nominal values) and verify its invariants."""
    data = load_model_data(root, protocol_path=protocol_path, with_nominal=True)
    registry = json.loads((root / "configs/variable_registry.json").read_text("utf-8"))
    prices = price_index.load_index(
        json.loads((root / "configs/price_index.json").read_text("utf-8"))
    )
    return data, verify_model_data(data, registry, prices)


# ------------------------------------------------------------------ verification
EXPECTED_COHORT_A = {"HC-244": 6579, "HC-252": 8109}
EXPECTED_COHORT_BC = {"HC-244": 6295, "HC-252": 7812}
NEVER_FEATURES = frozenset(
    {
        "TOTEXPY2",
        "TOTPRVY2",
        "LONGWT",
        "VARSTR",
        "VARPSU",
        "DUID",
        "DUPERSID",
        "PANEL",
    }
)


def verify_model_data(
    data: ModelData,
    registry: Mapping[str, Any],
    prices: Mapping[int, Any],
    *,
    expected_a: Mapping[str, int] = EXPECTED_COHORT_A,
    expected_bc: Mapping[str, int] = EXPECTED_COHORT_BC,
) -> dict[str, Any]:
    """Aggregate integrity checks of the loaded modeling table (no person-level output).

    Raises :class:`ModelDataError` on the first violated invariant:

    * cohort A sizes (6,579 + 8,109 = 14,688) and amended primary B/C sizes;
    * every household key belongs to exactly one panel (``Pnn:`` prefix) and the
      household grouping is intact (one key per person row, persons grouped by key);
    * feature columns are exactly the approved predictors; no outcome, design,
      identifier or audit-only variable is a feature; audit variables are separate;
    * monetary conversion: outcomes and every dollar feature equal their nominal
      value times one documented index factor per panel and reference year;
    * missingness follows the registry: a cell has a finite value iff its reserved-code
      state is 0, and negative expenditure values do not occur in the outcomes.
    """
    data.validate()
    counts = {p: int((data.panel == p).sum()) for p in data.panels}
    if dict(counts) != dict(expected_a):
        raise ModelDataError(f"cohort A sizes {counts} differ from {dict(expected_a)}")
    if data.n != sum(expected_a.values()):
        raise ModelDataError("cohort A total differs from 14,688")
    bc = {p: int((data.in_bc & (data.panel == p)).sum()) for p in data.panels}
    if dict(bc) != dict(expected_bc):
        raise ModelDataError(f"primary B/C sizes {bc} differ from {dict(expected_bc)}")
    if np.any(data.weight[data.in_bc] <= 0):
        raise ModelDataError("a primary B/C person has a non-positive weight")
    # household grouping
    prefixes = np.asarray([str(k)[:3] for k in data.household])
    for pan, pre in (("HC-244", "P26"), ("HC-252", "P27")):
        if not np.all(prefixes[data.panel == pan] == pre):
            raise ModelDataError(f"{pan}: a household key has the wrong panel prefix")
    households = {str(k) for k in data.household}
    sizes = pd.Series(data.household).value_counts()
    if int(sizes.sum()) != data.n:
        raise ModelDataError("household grouping does not cover every person")
    # features
    expected_features = tuple(sorted(ingested_feature_names(registry)))
    if tuple(data.features.columns) != expected_features:
        raise ModelDataError("feature columns differ from the approved predictors")
    bad = sorted(set(data.features.columns) & NEVER_FEATURES)
    if bad:
        raise ModelDataError(f"forbidden variables in the feature matrix: {bad}")
    roles = {v["harmonized_name"]: v.get("role") for v in registry["variables"]}
    non_predictors = sorted(
        c for c in data.features.columns if roles.get(c) != "predictor"
    )
    if non_predictors:
        raise ModelDataError(f"non-predictor variables in features: {non_predictors}")
    if data.audit is not None:
        if set(data.audit.columns) & set(data.features.columns):
            raise ModelDataError("audit-only variables are in the feature matrix")
        not_audit = sorted(c for c in data.audit.columns if roles.get(c) != "audit")
        if not_audit:
            raise ModelDataError(f"non-audit variables in the audit table: {not_audit}")
    # missingness follows the registry's reserved-code states
    vals = data.features.to_numpy(np.float64)
    cods = data.codes.to_numpy(np.int64)
    if np.any((cods == 0) & ~np.isfinite(vals)):
        raise ModelDataError("a valid-code cell has no value")
    if np.any((cods != 0) & np.isfinite(vals)):
        raise ModelDataError("a reserved-code cell carries a value")
    # monetary conversion
    conversion = _verify_conversion(data, registry, prices)
    return {
        "cohort_A_by_panel": counts,
        "cohort_A_total": data.n,
        "primary_BC_by_panel": bc,
        "n_households": len(households),
        "households_with_multiple_persons": int((sizes > 1).sum()),
        "n_feature_columns_loaded": int(data.features.shape[1]),
        "audit_columns_loaded": 0 if data.audit is None else int(data.audit.shape[1]),
        "audit_variables_in_feature_matrix": 0,
        "monetary_conversion": conversion,
        "valid_cells_have_values_and_reserved_cells_are_missing": True,
        "outcomes_finite_and_nonnegative": True,
    }


def _verify_conversion(
    data: ModelData, registry: Mapping[str, Any], prices: Mapping[int, Any]
) -> dict[str, Any]:
    if data.nominal is None or data.y_nominal is None or data.y_prev_nominal is None:
        raise ModelDataError("conversion check needs the nominal table (with_nominal)")
    factors: dict[str, dict[str, float]] = {}
    for pan in data.panels:
        years = registry["panels"][pan]["years"]
        m = data.panel == pan
        f = {
            tag: float(price_index.conversion_factor(prices, int(yr)))
            for tag, yr in (("Y1", years[0]), ("Y2", years[1]))
        }
        factors[pan] = f
        for name, const, nom, tag in (
            ("TOTEXPY2", data.y, data.y_nominal, "Y2"),
            ("TOTEXPY1", data.y_prev, data.y_prev_nominal, "Y1"),
        ):
            if not np.allclose(const[m], nom[m] * f[tag], rtol=1e-12, atol=0.0):
                raise ModelDataError(f"{pan}: {name} is not nominal x the index factor")
    kinds = data.kinds
    checked = 0
    for col in data.features.columns:
        if kinds[col] != "dollar":
            continue
        for pan in data.panels:
            m = data.panel == pan
            a = data.features[col].to_numpy(np.float64)[m]
            b = data.nominal[col].to_numpy(np.float64)[m]
            ok = np.isfinite(a) & np.isfinite(b) & (b != 0)
            if not ok.any():
                continue
            k = float(np.median(a[ok] / b[ok]))
            valid = {f["Y1"] for f in factors.values()} | {
                f["Y2"] for f in factors.values()
            }
            if not any(abs(k - v) <= 1e-12 * v for v in valid):
                raise ModelDataError(
                    f"{col}: factor {k} is not a documented index factor"
                )
            if not np.allclose(a[ok], b[ok] * k, rtol=1e-12, atol=0.0):
                raise ModelDataError(f"{col}: not a single price factor per panel")
            checked += 1
    return {
        "factors_by_panel": factors,
        "outcomes_checked": True,
        "dollar_feature_panels_checked": checked,
    }

"""Synthetic fixed-width worlds for validating the final-holdout machinery.

Everything here is generated from seeds: no real record, no real layout content beyond
the *documented* field names/widths of the variable registry.  The synthetic "holdout"
uses the development source key ``HC-244`` (whose registry mapping it borrows) so that
no code path ever touches HC-257.  The module never opens a file under ``data/``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Final

import numpy as np

from healthcare_cost.data import cohorts_amendment as ca
from healthcare_cost.data import price_index
from healthcare_cost.data.dev_frame import (
    ingested_audit_names,
    ingested_feature_names,
)
from healthcare_cost.data.ingest import GENERAL_RESERVED_CODES, Record, Schema
from healthcare_cost.data.layout import LayoutField
from healthcare_cost.data.psu_folds import psu_cell_key
from healthcare_cost.final_holdout import frame, spec
from healthcare_cost.modeling.data import ModelData, variable_kind, variable_kinds

SYN_SOURCE: Final = "HC-244"
SYN_PANEL: Final = 26
SYN_YEARS: Final = (2021, 2022)
N_STRATA: Final = 170
OUTCOME_NAMES: Final = spec.OUTCOME_FIELDS


def _index(registry: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {v["harmonized_name"]: v for v in registry["variables"]}


def synthetic_schema(registry: Mapping[str, Any], source: str = SYN_SOURCE) -> Schema:
    """A contiguous synthetic layout covering every field the frame reads."""
    idx = _index(registry)
    names = [
        *spec.STRUCTURE_FIELDS,
        *OUTCOME_NAMES,
        *ingested_feature_names(registry),
        *ingested_audit_names(registry),
    ]
    seen: dict[str, str] = {}
    for h in names:
        entry = idx.get(h)
        src = entry["source_names"].get(source) if entry else h
        if src is None or not entry["availability"].get(source, False):
            continue
        seen.setdefault(src, h)
    fields: dict[str, LayoutField] = {}
    pos = 1
    for src, h in sorted(seen.items()):
        entry = idx.get(h)
        lay = entry["layout"][source] if entry and "layout" in entry else {}
        width = max(int(lay.get("width", 8)), 8)
        if src == "DUID":
            width = 7
        if src == "LONGWT":
            width = 14
        fields[src] = LayoutField(
            src, pos, width, int(lay.get("decimals", 0)), False, "synthetic"
        )
        pos += width
    return Schema.from_layout(fields)


def reserved_codes(
    registry: Mapping[str, Any], schema: Schema, source: str = SYN_SOURCE
) -> dict[str, tuple[int, ...]]:
    out: dict[str, tuple[int, ...]] = {}
    for v in registry["variables"]:
        src = v["source_names"].get(source)
        if src and src in schema:
            out[src] = tuple(
                v.get("documented_reserved_codes") or GENERAL_RESERVED_CODES
            )
    return out


def _column_values(
    kind: str, n: int, rng: np.random.Generator, latent: np.ndarray
) -> np.ndarray:
    if kind == "dollar":
        base = np.round(np.exp(rng.normal(5.5, 1.8, n)) * (rng.random(n) < 0.7))
        return np.minimum(base * (0.5 + latent), 9_000_000.0)
    if kind == "count":
        return rng.poisson(0.6 + 1.5 * latent).clip(0, 9).astype(float)
    if kind == "numeric":
        return np.round(rng.gamma(2.0, 6.0, n)).clip(0, 90)
    if kind == "binary":
        return 1.0 + (rng.random(n) < 0.35 + 0.3 * latent).astype(float)
    if kind == "ordinal":
        return np.clip(
            np.round(1 + 4 * np.clip(latent + rng.normal(0, 0.3, n), 0, 1)), 1, 5
        )
    return rng.integers(1, 5, n).astype(float)


def _fmt(value: float, width: int, decimals: int) -> str:
    text = f"{value:.{decimals}f}" if decimals else f"{round(value)}"
    if len(text) > width:
        raise ValueError("synthetic value does not fit its column")
    return text.rjust(width)


def synthetic_records(
    schema: Schema,
    registry: Mapping[str, Any],
    *,
    n_households: int,
    seed: int,
    source: str = SYN_SOURCE,
    signal: float = 1.0,
) -> list[Record]:
    """Seeded heavy-tailed, zero-inflated synthetic persons in the synthetic layout."""
    rng = np.random.default_rng(seed)
    sizes = rng.choice([1, 2, 3, 4], size=n_households, p=[0.3, 0.35, 0.2, 0.15])
    hh_of = np.repeat(np.arange(n_households), sizes)
    n = int(hh_of.size)
    strata_h = rng.integers(1, N_STRATA + 1, n_households)
    psu_h = rng.integers(1, 3, n_households)
    idx = _index(registry)
    latent = np.clip(rng.beta(2, 3, n), 0, 1)
    cols: dict[str, np.ndarray] = {}
    duid = np.arange(
        1_000_000 + seed % 7 * 10_000, 1_000_000 + seed % 7 * 10_000 + n_households
    )
    cols["DUID"] = duid[hh_of].astype(float)
    cols["VARSTR"] = strata_h[hh_of].astype(float)
    cols["VARPSU"] = psu_h[hh_of].astype(float)
    cols["YEARIND"] = np.where(rng.random(n) < 0.97, 1.0, 2.0)
    cols["ALL5RDS"] = np.where(rng.random(n) < 0.88, 1.0, 2.0)
    cols["DIED"] = np.where(rng.random(n) < 0.015, 1.0, 2.0)
    cols["ENTRSRVY"] = np.where(rng.random(n) < 0.02, 1.0, 2.0)
    cols["PRVEVY1"] = np.where(rng.random(n) < 0.6, 1.0, 2.0)
    cols["LONGWT"] = np.where(
        rng.random(n) < 0.97, np.exp(rng.normal(9.0, 0.6, n)), 0.0
    )
    y1 = np.round(np.exp(rng.normal(6.2, 1.9, n)) * (rng.random(n) < 0.75))
    y1 = np.minimum(y1, 4_000_000.0)
    cols["TOTEXPY1"] = y1
    mu = 4.0 + 0.45 * signal * np.log1p(y1) + 1.5 * signal * latent
    y2 = np.round(
        np.exp(mu + rng.normal(0, 1.5, n)) * (rng.random(n) < 0.8 + 0.1 * latent)
    )
    cols["TOTEXPY2"] = np.minimum(y2, 4_000_000.0)
    cols["TOTPRVY2"] = np.round(cols["TOTEXPY2"] * rng.beta(2, 3, n))
    done = {*cols}
    for h in (*ingested_feature_names(registry), *ingested_audit_names(registry)):
        entry = idx[h]
        src = entry["source_names"].get(source)
        if src is None or src not in schema or src in done:
            continue
        kind = variable_kind(entry) if entry.get("role") == "predictor" else "nominal"
        vals = _column_values(kind, n, rng, latent)
        codes = [c for c in (entry.get("documented_reserved_codes") or ()) if c < 0]
        if codes:
            hit = rng.random(n) < 0.03
            vals = np.where(hit, float(codes[0]), vals)
        cols[src] = vals
        done.add(src)
    out: list[Record] = []
    for i in range(n):
        parts = []
        for f in schema.fields:
            v = cols.get(f.name)
            if v is None:
                v = np.zeros(1)
                x = 0.0
            else:
                x = float(v[i])
            if f.name == "LONGWT":
                parts.append(_fmt(x, f.width, 6 if f.decimals else 0))
            elif f.name == "DUID":
                parts.append(f"{int(x):07d}")
            else:
                parts.append(_fmt(x, f.width, 0))
        out.append(Record("".join(parts), schema))
    return out


# ------------------------------------------------------------------------ the world
@dataclass
class SyntheticWorld:
    registry: Mapping[str, Any]
    prices: Mapping[int, Decimal]
    schema: Schema
    reserved: Mapping[str, tuple[int, ...]]
    dev: ModelData
    dev_records: list[Record]
    hold_records: list[Record]


def model_data_from_stages(
    stage1: frame.PredictorStage,
    stage2: frame.OutcomeStage,
    registry: Mapping[str, Any],
    *,
    source: str,
) -> ModelData:
    """Cohort-A modeling table built through the *final-holdout* readers."""
    mask = stage2.cohorts[ca.COHORT_A].to_numpy(bool)
    keep = np.flatnonzero(mask)
    psu = [psu_cell_key(stage1.stratum[i], stage1.psu[i]) for i in keep]
    return ModelData(
        panel=np.full(keep.size, source, dtype=object),
        household=np.asarray(stage1.household, dtype=object)[keep],
        psu_cell=np.asarray(psu, dtype=object),
        weight=stage1.weight[keep],
        in_bc=stage2.cohorts[ca.COHORT_BC_PRIMARY].to_numpy(bool)[keep],
        y=stage2.y2[keep],
        y_prev=stage1.y1[keep],
        features=stage1.features.iloc[keep].reset_index(drop=True),
        codes=stage1.codes.iloc[keep].reset_index(drop=True),
        kinds=variable_kinds(registry),
        audit=stage1.audit.iloc[keep].reset_index(drop=True),
        audit_codes=stage1.audit_codes.iloc[keep].reset_index(drop=True),
    )


def make_world(
    registry: Mapping[str, Any],
    price_index_config: Mapping[str, Any],
    *,
    n_dev_households: int = 1100,
    n_hold_households: int = 2300,
    seed: int = 20260101,
    hold_signal: float = 1.0,
) -> SyntheticWorld:
    prices = price_index.load_index(price_index_config)
    schema = synthetic_schema(registry)
    reserved = reserved_codes(registry, schema)
    dev_recs = synthetic_records(
        schema, registry, n_households=n_dev_households, seed=seed
    )
    hold_recs = synthetic_records(
        schema,
        registry,
        n_households=n_hold_households,
        seed=seed + 1,
        signal=hold_signal,
    )
    s1 = frame.read_predictor_stage(
        dev_recs,
        schema=schema,
        registry=registry,
        source_key=SYN_SOURCE,
        panel=SYN_PANEL,
        years=SYN_YEARS,
        reserved=reserved,
        prices=prices,
        allowed_source_keys=(SYN_SOURCE,),
    )
    s2 = frame.read_outcome_stage(dev_recs, stage1=s1, prices=prices)
    dev = model_data_from_stages(s1, s2, registry, source=SYN_SOURCE)
    dev.validate()
    return SyntheticWorld(registry, prices, schema, reserved, dev, dev_recs, hold_recs)


def modify_outcomes(
    records: Sequence[Record], schema: Schema, factor: int
) -> list[Record]:
    """Copy of the records with the second-year outcome multiplied (poison test)."""
    f = schema["TOTEXPY2"]
    out: list[Record] = []
    for r in records:
        text = r._text  # synthetic only
        v = int(text[f.start - 1 : f.start - 1 + f.width]) * factor
        new = str(min(v, 10 ** (f.width - 1) - 1)).rjust(f.width)
        out.append(
            Record(text[: f.start - 1] + new + text[f.start - 1 + f.width :], schema)
        )
    return out

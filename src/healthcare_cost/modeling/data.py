"""In-memory modeling table (cohort A) assembled from development panel frames.

``ModelData`` holds person-level arrays and therefore lives **only in memory**; it is
never serialized, committed or printed.  It is built from the Phase 3
``PanelFrame`` objects (development panels HC-244 and HC-252 only) plus canonical
household keys.  The household key ``Pnn:DUID`` is needed to reproduce the frozen
fold assignment; the Phase 3 frame keeps only a household *index*, so the real
loader reads the ``DUID`` text in a separate pass (same file, same record order).

Real-data loading is guarded: :func:`load_model_data` refuses unless the
model-development protocol is FROZEN and a Phase 4B authorization naming its
digest exists (see :mod:`healthcare_cost.modeling.guard`).  Synthetic data is built
through :func:`build_model_data`, which performs no I/O.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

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

KINDS: Final = ("dollar", "count", "numeric", "binary", "ordinal", "nominal")
STRUCTURAL_STATE: Final = "structural"
MISSING_STATE: Final = "item_missing"
NOT_COLLECTED_CODE: Final = -2  # a column absent from a panel layout is structural


class ModelDataError(ValueError):
    """The modeling table is inconsistent or was requested without authority."""


def variable_kind(entry: Mapping[str, Any]) -> str:
    """Modeling kind of a registry variable (from its units and declared type)."""
    units = str(entry["units"])
    vtype = str(entry.get("type", ""))
    if price_index.is_monetary_unit(units):
        return "dollar"
    if units == "count":
        return "count"
    if units in ("years", "scale score"):
        return "numeric"
    if vtype == "binary":
        return "binary"
    if vtype == "ordinal":
        return "ordinal"
    if vtype == "categorical":
        return "nominal"
    if vtype in ("integer", "continuous"):
        return "numeric"
    raise ModelDataError(
        f"{entry['harmonized_name']}: cannot classify ({units}, {vtype})"
    )


def variable_kinds(registry: Mapping[str, Any]) -> dict[str, str]:
    return {
        v["harmonized_name"]: variable_kind(v)
        for v in registry["variables"]
        if v.get("role") == "predictor"
    }


@dataclass
class ModelData:
    """Cohort A as aligned arrays (one row per person, deterministic order)."""

    panel: np.ndarray  # source ids, e.g. "HC-244"
    household: np.ndarray  # canonical key "Pnn:ddddddd" (in memory only)
    psu_cell: np.ndarray  # shared "S<varstr>|U<varpsu>" cell
    weight: np.ndarray  # LONGWT (0 where not positive)
    in_bc: np.ndarray  # primary B/C membership
    y: np.ndarray  # TOTEXPY2, constant 2024 dollars
    y_prev: np.ndarray  # TOTEXPY1, constant 2024 dollars
    features: pd.DataFrame  # constant-2024-dollar values; NaN where reserved
    codes: pd.DataFrame  # reserved-code state per cell (0 = valid)
    kinds: dict[str, str]
    nominal: pd.DataFrame | None = None  # nominal dollar columns (sensitivity G)
    y_nominal: np.ndarray | None = None
    y_prev_nominal: np.ndarray | None = None

    @property
    def n(self) -> int:
        return int(self.y.size)

    @property
    def panels(self) -> tuple[str, ...]:
        return tuple(sorted({str(p) for p in self.panel}))

    def validate(self) -> None:
        n = self.n
        arrays = (
            self.panel,
            self.household,
            self.psu_cell,
            self.weight,
            self.in_bc,
            self.y,
            self.y_prev,
        )
        if any(a.shape != (n,) for a in arrays):
            raise ModelDataError("array lengths differ")
        if len(self.features) != n or len(self.codes) != n:
            raise ModelDataError("feature tables are misaligned")
        if list(self.features.columns) != list(self.codes.columns):
            raise ModelDataError("value and code columns differ")
        if not (np.all(np.isfinite(self.y)) and np.all(np.isfinite(self.y_prev))):
            raise ModelDataError("cohort A outcomes must be finite (applicable)")
        if np.any(self.y < 0) or np.any(self.y_prev < 0):
            raise ModelDataError("expenditure outcomes must be nonnegative")
        unknown = [c for c in self.features.columns if c not in self.kinds]
        if unknown:
            raise ModelDataError(f"columns without a modeling kind: {unknown}")

    def digest(self) -> str:
        """SHA-256 over every array (identifies the exact modeling table)."""
        h = hashlib.sha256()
        for name in ("panel", "household", "psu_cell"):
            h.update(name.encode())
            h.update("\n".join(map(str, getattr(self, name))).encode())
        for name in ("weight", "in_bc", "y", "y_prev"):
            h.update(name.encode())
            h.update(np.ascontiguousarray(getattr(self, name)).tobytes())
        h.update("|".join(self.features.columns).encode())
        h.update(np.ascontiguousarray(self.features.to_numpy(np.float64)).tobytes())
        h.update(np.ascontiguousarray(self.codes.to_numpy(np.int64)).tobytes())
        return h.hexdigest()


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


def load_model_data(
    root: Path,
    *,
    protocol_path: str = "configs/model_development_protocol_v1.json",
    with_nominal: bool = False,
) -> ModelData:
    """Authorized real-data loader for Phase 4B (development panels only).

    Refuses unless :func:`healthcare_cost.modeling.guard.require_authorization`
    passes.  Phase 4A never reaches the body of this function.
    """
    from healthcare_cost.data.access import AccessPolicy
    from healthcare_cost.data.dev_frame import build_panel_frame
    from healthcare_cost.data.ingest import Schema, read_records
    from healthcare_cost.data.layout import parse_reserved_codes, parse_sas_layout
    from healthcare_cost.modeling import guard

    guard.require_authorization(root, protocol_path=protocol_path)
    config = json.loads((root / "configs/data_sources.json").read_text("utf-8"))
    registry = json.loads((root / "configs/variable_registry.json").read_text("utf-8"))
    prices = price_index.load_index(
        json.loads((root / "configs/price_index.json").read_text("utf-8"))
    )
    policy = AccessPolicy.from_sources_config(config, authorized=DEV_SOURCES)
    panels: dict[str, PanelFrame] = {}
    keys: dict[str, list[str]] = {}
    for source in config["sources"]:
        sid = source["source_id"]
        if sid not in DEV_SOURCES:
            continue
        sub = source["dest_subdir"]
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

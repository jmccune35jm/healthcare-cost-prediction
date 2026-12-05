"""In-memory modeling table (cohort A) assembled from development panel frames.

``ModelData`` holds person-level arrays and therefore lives **only in memory**; it is
never serialized, committed or printed.  It is built from the Phase 3
``PanelFrame`` objects (development panels HC-244 and HC-252 only) plus canonical
household keys.  The household key ``Pnn:DUID`` is needed to reproduce the frozen
fold assignment; the Phase 3 frame keeps only a household *index*, so the real
loader reads the ``DUID`` text in a separate pass (same file, same record order).

This module only defines the table.  Building it from panel frames and the guarded
real-data loader live in :mod:`healthcare_cost.modeling.loader` (the executor layer).
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import pandas as pd

from healthcare_cost.data import price_index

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
    audit: pd.DataFrame | None = None  # audit-only variables (never a feature)
    audit_codes: pd.DataFrame | None = None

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
        if self.audit is not None:
            if len(self.audit) != n:
                raise ModelDataError("audit table is misaligned")
            overlap = set(self.audit.columns) & set(self.features.columns)
            if overlap:
                raise ModelDataError(
                    f"audit-only variables are in the feature matrix: {sorted(overlap)}"
                )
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
        if self.audit is not None:
            h.update("|".join(self.audit.columns).encode())
            h.update(np.ascontiguousarray(self.audit.to_numpy(np.float64)).tobytes())
        return h.hexdigest()

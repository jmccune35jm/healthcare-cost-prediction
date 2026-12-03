"""Synthetic development-panel frames for Phase 3 tests (no real data).

``make_panel`` builds a :class:`PanelFrame` from the real registry's variable names
with seeded, heavy-tailed, zero-inflated synthetic values, internally consistent
accounting identities, reserved-code states and cohort flags.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from healthcare_cost.data import cohorts_amendment as ca
from healthcare_cost.data.dev_frame import (
    COHORT_COLUMNS,
    PanelFrame,
    ingested_audit_names,
    ingested_feature_names,
)

ROOT = Path(__file__).resolve().parents[1]
FACTOR_Y1 = 1.12
FACTOR_Y2 = 1.07
SERVICES = (
    "RXEXPY1",
    "OBVEXPY1",
    "OPTEXPY1",
    "ERTEXPY1",
    "IPTEXPY1",
    "DVTEXPY1",
    "HHAEXPY1",
    "HHNEXPY1",
    "VISEXPY1",
    "OTHEXPY1",
)
SOURCES = (
    "TOTSLFY1",
    "TOTMCRY1",
    "TOTMCDY1",
    "TOTPRVY1",
    "TOTVAY1",
    "TOTTRIY1",
    "TOTWCPY1",
    "TOTOTHY1",
)


def load_registry() -> dict[str, Any]:
    return json.loads((ROOT / "configs/variable_registry.json").read_text())


def _expenditures(rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
    latent = rng.lognormal(6.0, 1.6, n) * (rng.random(n) > 0.18)
    shares = rng.dirichlet(np.ones(len(SERVICES)) * 0.4, n)
    comps = {name: np.round(latent * shares[:, i]) for i, name in enumerate(SERVICES)}
    total = np.sum(list(comps.values()), axis=0)
    comps["TOTEXPY1"] = total
    src = rng.dirichlet(np.ones(len(SOURCES)) * 0.5, n)
    for i, name in enumerate(SOURCES):
        comps[name] = np.round(total * src[:, i])
    return comps


def make_panel(
    sid: str = "HC-244",
    *,
    n: int = 1600,
    seed: int = 7,
    panel: int = 26,
    years: tuple[int, int] = (2021, 2022),
    registry: dict[str, Any] | None = None,
) -> PanelFrame:
    registry = registry or load_registry()
    rng = np.random.default_rng(seed)
    index = {v["harmonized_name"]: v for v in registry["variables"]}
    comps = _expenditures(rng, n)
    y1_nominal = comps["TOTEXPY1"]
    y2_nominal = np.round(
        np.where(
            rng.random(n) > 0.15,
            0.5 * y1_nominal + rng.lognormal(5.5, 1.5, n),
            0.0,
        )
    )
    features: dict[str, np.ndarray] = {}
    codes: dict[str, np.ndarray] = {}
    nominal: dict[str, np.ndarray] = {}
    age = np.clip(np.round(rng.gamma(4.0, 11.0, n)), 0, 85)

    def code_array(name: str, rate_item: float, rate_struct: float) -> np.ndarray:
        c = np.zeros(n, dtype=np.int16)
        u = rng.random(n)
        c[u < rate_item] = -9
        c[(u >= rate_item) & (u < rate_item + rate_struct)] = -1
        return c

    for name in ingested_feature_names(registry):
        entry = index[name]
        units, kind = entry["units"], entry.get("type")
        c = np.zeros(n, dtype=np.int16)
        if name in comps:
            v = comps[name].astype(float)
            nominal[name] = v.copy()
            v = v * (FACTOR_Y1 if entry["reference_period"] == "Y1" else FACTOR_Y2)
        elif name == "AGEY1X":
            v = age
        elif name == "SEX":
            v = rng.integers(1, 3, n).astype(float)
        elif name == "REGIONY1":
            v = rng.integers(1, 5, n).astype(float)
        elif units == "count":
            v = rng.poisson(np.log1p(y1_nominal) / 3.0).astype(float)
            c = code_array(name, 0.002, 0.0)
        elif kind == "binary":
            v = rng.integers(1, 3, n).astype(float)
            if name == "PRVEVY1":
                v = np.where(rng.random(n) > 0.45, 1.0, 2.0)
        elif kind in ("ordinal", "categorical"):
            v = rng.integers(1, 6, n).astype(float)
            c = code_array(name, 0.01, 0.15 if age.mean() > 0 else 0.0)
        else:
            v = rng.normal(5, 2, n)
            c = code_array(name, 0.02, 0.05)
        v = v.astype(np.float64)
        v[c != 0] = np.nan
        features[name] = v
        codes[name] = c
    audit_vals: dict[str, np.ndarray] = {}
    audit_codes: dict[str, np.ndarray] = {}
    for name in ingested_audit_names(registry):
        c = code_array(name, 0.01, 0.01)
        v = rng.integers(1, 6, n).astype(float)
        v[c != 0] = np.nan
        audit_vals[name] = v
        audit_codes[name] = c

    household = np.repeat(np.arange(n // 2 + 1), 2)[:n]
    in_a = np.ones(n, dtype=bool)
    in_a[rng.choice(n, size=n // 40, replace=False)] = False
    in_bc = in_a & (rng.random(n) > 0.04)
    in_r7 = in_a & (in_bc | (rng.random(n) > 0.9))
    prv = features["PRVEVY1"]
    secondary_a = in_a & (prv == 1)
    secondary_bc = in_bc & (prv == 1)
    secondary_r7 = in_r7 & (prv == 1)
    flags = pd.DataFrame(
        {
            "yearind": np.ones(n, dtype=int),
            "all5rds": in_bc.astype(int),
            "died": np.zeros(n, dtype=int),
            "entrsrvy": np.ones(n, dtype=int),
            "longwt_positive": np.ones(n, dtype=bool),
            "totexpy1_applicable": in_a,
            "totexpy2_applicable": in_a,
            "prvevy1": np.where(np.isfinite(prv), prv, -9).astype(int),
            "totprvy2_applicable": np.ones(n, dtype=bool),
        }
    )
    cohort_frame = pd.DataFrame(
        {
            ca.COHORT_A: in_a,
            ca.COHORT_BC_PRIMARY: in_bc,
            ca.COHORT_BC_R7_SENSITIVITY: in_r7,
            ca.COHORT_A_NOT_BC_PRIMARY: in_a & ~in_bc,
            f"secondary_payer|{ca.COHORT_A}": secondary_a,
            f"secondary_payer|{ca.COHORT_BC_PRIMARY}": secondary_bc,
            f"secondary_payer|{ca.COHORT_BC_R7_SENSITIVITY}": secondary_r7,
        }
    )[list(COHORT_COLUMNS)]
    strata = rng.integers(1, 41, n)
    psu = rng.integers(1, 5, n)
    prv_y2 = np.round(0.4 * comps["TOTPRVY1"] * rng.random(n))
    outcomes = pd.DataFrame(
        {
            "y1": y1_nominal * FACTOR_Y1,
            "y1_nominal": y1_nominal,
            "y2": y2_nominal * FACTOR_Y2,
            "y2_nominal": y2_nominal,
            "totprvy2": prv_y2 * FACTOR_Y2,
            "totprvy2_nominal": prv_y2,
        }
    )
    return PanelFrame(
        source_id=sid,
        panel=panel,
        years=years,
        ids=pd.DataFrame({"household": household}),
        design=pd.DataFrame(
            {
                "varstr": strata.astype(str),
                "varpsu": psu.astype(str),
                "longwt": rng.gamma(4.0, 8000.0, n),
            }
        ),
        flags=flags,
        cohorts=cohort_frame,
        outcomes=outcomes,
        features=pd.DataFrame(features),
        codes=pd.DataFrame(codes),
        nominal=pd.DataFrame(nominal),
        audit=pd.DataFrame(audit_vals),
        audit_codes=pd.DataFrame(audit_codes),
        units={k: str(index[k]["units"]) for k in features},
        undocumented_negative={},
        absent_variables=(),
    )


def make_panels(n: int = 1600) -> dict[str, PanelFrame]:
    reg = load_registry()
    return {
        "HC-244": make_panel("HC-244", n=n, seed=7, registry=reg),
        "HC-252": make_panel(
            "HC-252", n=n + 400, seed=11, panel=27, years=(2022, 2023), registry=reg
        ),
    }

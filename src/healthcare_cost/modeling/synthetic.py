"""Seeded synthetic modeling tables for validation and timing (no real data).

The generator mimics *structure*, not values: registry variable names and kinds,
zero-inflated heavy-tailed outcomes, exact service-type and near-exact payment-source
accounting identities, structural and ordinary missingness, a legitimately negative
income variable, unequal household sizes and PSU cells shared across the two
development panels.  It is deterministic in its seed and never touches MEPS records.

Synthetic results say nothing about the real MEPS population; they validate the
pipeline's mechanics and provide timing for the budget estimate.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from healthcare_cost.data.dev_frame import ingested_feature_names
from healthcare_cost.modeling.data import ModelData, variable_kinds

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
COUNTS = (
    "DVTOTY1",
    "ERTOTY1",
    "HHTOTDY1",
    "IPDISY1",
    "IPNGTDY1",
    "OBDRVY1",
    "OBTOTVY1",
    "OPDRVY1",
    "OPTOTVY1",
    "RXTOTY1",
)
PANELS = (("HC-244", 26), ("HC-252", 27))
NOMINAL_FACTOR = 1.07


def _households(rng: np.random.Generator, n: int, panel_no: int) -> np.ndarray:
    keys: list[str] = []
    h = 0
    while len(keys) < n:
        size = int(rng.choice([1, 2, 3, 4, 5, 6], p=[0.2, 0.3, 0.2, 0.15, 0.1, 0.05]))
        keys += [f"P{panel_no:02d}:{2_600_000 + h:07d}"] * size
        h += 1
    return np.asarray(keys[:n], dtype=object)


def make_synthetic_model_data(
    registry: Mapping[str, Any],
    *,
    n_per_panel: Sequence[int] = (1500, 1800),
    seed: int = 20260401,
    zero_share: float = 0.14,
    structural_share: float = 0.12,
    with_nominal: bool = False,
) -> ModelData:
    """Build a seeded synthetic :class:`ModelData` with the registry's columns."""
    rng = np.random.default_rng(seed)
    kinds = variable_kinds(registry)
    names = sorted(ingested_feature_names(registry))
    panel_parts: list[np.ndarray] = []
    rows: dict[str, list[np.ndarray]] = {k: [] for k in ("y", "yp", "w", "bc")}
    hh_parts: list[np.ndarray] = []
    psu_parts: list[np.ndarray] = []
    val_parts: list[pd.DataFrame] = []
    code_parts: list[pd.DataFrame] = []
    cells = [(s, u) for s in range(1, 41) for u in range(1, 4)]
    for (sid, panel_no), n in zip(PANELS, n_per_panel, strict=True):
        hh = _households(rng, n, panel_no)
        _uniq, inverse = np.unique(hh.astype(str), return_inverse=True)
        n_hh = int(inverse.max()) + 1
        frailty_h = rng.normal(0, 0.6, n_hh)
        cell_of_hh = rng.integers(0, len(cells), n_hh)
        psu = np.asarray(
            [f"S{cells[c][0]}|U{cells[c][1]}" for c in cell_of_hh[inverse]],
            dtype=object,
        )
        frailty = frailty_h[inverse] + rng.normal(0, 0.8, n)
        age = np.clip(rng.gamma(4.0, 11.0, n), 0, 85).round()
        latent = np.exp(
            5.8 + 1.1 * frailty + 0.012 * (age - 40) + rng.normal(0, 0.9, n)
        )
        latent *= rng.random(n) > zero_share
        shares = rng.dirichlet(np.ones(len(SERVICES)) * 0.4, n)
        comps = {nm: np.round(latent * shares[:, i]) for i, nm in enumerate(SERVICES)}
        total = np.sum(list(comps.values()), axis=0)
        src_sh = rng.dirichlet(np.ones(len(SOURCES)) * 0.5, n)
        values: dict[str, np.ndarray] = {nm: comps[nm] for nm in SERVICES}
        values["TOTEXPY1"] = total
        for i, nm in enumerate(SOURCES):
            values[nm] = np.round(total * src_sh[:, i]) + rng.integers(-1, 2, n) * (
                total > 0
            )
            values[nm] = np.maximum(values[nm], 0)
        for nm in COUNTS:
            values[nm] = rng.poisson(
                np.minimum(latent, 5e4) ** 0.35 / 4.0 + 0.05
            ).astype(float)
        codes = {nm: np.zeros(n, dtype=np.int64) for nm in names}
        hidden_signal = np.log1p(total)
        for nm in names:
            kind = kinds[nm]
            if nm in values:
                continue
            if nm == "AGEY1X":
                values[nm] = age
            elif nm == "FAMINCY1":
                values[nm] = np.round(
                    rng.normal(55_000, 60_000, n)
                )  # legitimately negative
            elif kind == "numeric":
                values[nm] = np.round(np.abs(rng.normal(10, 4, n)))
            elif kind in ("binary", "ordinal", "nominal"):
                k = 2 if kind == "binary" else (5 if kind == "ordinal" else 4)
                p = rng.dirichlet(np.ones(k) * 2.0)
                shift = (hidden_signal - hidden_signal.mean()) / (
                    hidden_signal.std() + 1e-9
                )
                logits = (
                    np.log(p)[None, :]
                    + 0.4 * shift[:, None] * np.linspace(-1, 1, k)[None, :]
                )
                prob = np.exp(logits)
                prob /= prob.sum(axis=1, keepdims=True)
                u = rng.random(n)[:, None]
                values[nm] = (prob.cumsum(axis=1) < u).sum(axis=1) + 1.0
        cols = {nm: values[nm].astype(np.float64).copy() for nm in names}
        for nm in names:
            kind = kinds[nm]
            if kind in ("binary", "ordinal", "nominal"):
                structural = rng.random(n) < structural_share * rng.uniform(0.0, 1.5)
                missing = (rng.random(n) < 0.004) & ~structural
                codes[nm][structural] = -1
                codes[nm][missing] = -9
                cols[nm][structural | missing] = np.nan
        val_parts.append(pd.DataFrame(cols, columns=names))
        code_parts.append(pd.DataFrame(codes, columns=names))
        # outcome: persistent, heavy tailed, zero inflated
        mean_y = 0.55 * total + 0.45 * latent + 150.0 * np.exp(0.4 * frailty)
        y = rng.gamma(0.9, 1.0, n) * mean_y / 0.9
        y *= rng.random(n) > np.clip(zero_share + 0.05 * (total == 0), 0, 0.9)
        rows["y"].append(np.round(y))
        rows["yp"].append(total)
        rows["w"].append(np.exp(rng.normal(9.0, 0.7, n)))
        rows["bc"].append(rng.random(n) > 0.04)
        panel_parts.append(np.asarray([sid] * n, dtype=object))
        hh_parts.append(hh)
        psu_parts.append(psu)
    features = pd.concat(val_parts, ignore_index=True)
    data = ModelData(
        panel=np.concatenate(panel_parts),
        household=np.concatenate(hh_parts),
        psu_cell=np.concatenate(psu_parts),
        weight=np.concatenate(rows["w"]),
        in_bc=np.concatenate(rows["bc"]),
        y=np.concatenate(rows["y"]),
        y_prev=np.concatenate(rows["yp"]),
        features=features,
        codes=pd.concat(code_parts, ignore_index=True),
        kinds=kinds,
    )
    if with_nominal:
        dollar = [c for c in names if kinds[c] == "dollar"]
        nominal = features.copy()
        nominal[dollar] = nominal[dollar] / NOMINAL_FACTOR
        data.nominal = nominal
        data.y_nominal = data.y / NOMINAL_FACTOR
        data.y_prev_nominal = data.y_prev / NOMINAL_FACTOR
    data.validate()
    return data

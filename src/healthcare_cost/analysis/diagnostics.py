"""Feature diagnostics for the primary policy (descriptive; no feature selection).

These diagnostics inform *model-specific handling* in Phase 4A (for example
regularization or a different parameterization for a linear model).  They do not
remove or add predictors, are not supervised, and never look at the outcome.
Standardization used here (listwise complete cases, development moments) exists
only inside the diagnostic and is not a preprocessing step handed to any model.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from healthcare_cost.analysis import disclosure as dz
from healthcare_cost.data.dev_frame import code_kind

FloatArray = NDArray[np.float64]

NEAR_CONSTANT_SHARE: Final = 0.99
LEVEL_LIMIT: Final = 25
IDENTITY_TOLERANCE: Final = 4.0
CORRELATION_FLAG: Final = 0.90
LOADING_FLAG: Final = 0.30
RANK_TOLERANCE_FACTOR: Final = 1e3  # multiples of machine epsilon * max(n, p)

SERVICE_COMPONENTS: Final = (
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
REGISTERED_SOURCES: Final = (
    "TOTSLFY1",
    "TOTMCRY1",
    "TOTMCDY1",
    "TOTPRVY1",
    "TOTVAY1",
    "TOTTRIY1",
    "TOTWCPY1",
    "TOTOTHY1",
)
NOMINAL_CATEGORICAL: Final = ("REGIONY1", "INSCOVY1", "INSURCY1", "MARRYY1X")


def _f(v: float | None) -> float | None:
    return None if v is None or not math.isfinite(v) else float(v)


# ----------------------------------------------------------------- variable profile
def variable_profile(values: ArrayLike, codes: ArrayLike) -> dict[str, Any]:
    """Per-variable state shares, level structure, scale and near-constancy."""
    x = np.asarray(values, dtype=np.float64)
    c = np.asarray(codes, dtype=np.int64)
    n = x.size
    kinds = np.asarray([code_kind(int(v)) for v in c], dtype=object)
    out: dict[str, Any] = {"n": dz.safe_count(n)}
    states = {
        k: int(np.count_nonzero(kinds == k))
        for k in ("valid", "structural", "item_missing", "parse_failure", "other")
    }
    shown = dz.suppress_vector(list(states.values()))
    out["state_share"] = {
        k: (None if s is None else v / n)
        for (k, v), s in zip(states.items(), shown, strict=True)
    }
    valid = x[np.isfinite(x)]
    out["n_valid"] = dz.safe_count(valid.size)
    if valid.size < dz.MIN_CELL:
        return out
    levels, counts = np.unique(valid, return_counts=True)
    out["n_distinct_valid_values"] = int(levels.size)
    top_share = float(counts.max() / valid.size)
    out["top_value_share"] = top_share
    out["is_constant"] = bool(levels.size == 1)
    out["is_near_constant"] = bool(top_share >= NEAR_CONSTANT_SHARE)
    out["share_zero"] = float(np.mean(valid == 0))
    if levels.size <= LEVEL_LIMIT:
        out["n_sparse_levels"] = int(np.sum(counts < dz.MIN_CELL))
    q = dz.safe_quantiles(valid, (0.01, 0.50, 0.99))
    out["scale_quantiles"] = q
    if q["p50"] and q["p99"] is not None and q["p50"] > 0:
        out["p99_over_median"] = q["p99"] / q["p50"]
    return out


def cross_panel_levels(
    values_by_panel: Mapping[str, ArrayLike], names: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """Levels present (with at least ``MIN_CELL`` persons) in only one panel."""
    del names
    panels = list(values_by_panel)
    sets: dict[str, set[float]] = {}
    for p in panels:
        x = np.asarray(values_by_panel[p], dtype=np.float64)
        x = x[np.isfinite(x)]
        levels, counts = np.unique(x, return_counts=True)
        if levels.size > LEVEL_LIMIT:
            return {"applicable": False, "reason": "more than 25 distinct values"}
        sets[p] = {
            float(v) for v, k in zip(levels, counts, strict=True) if k >= dz.MIN_CELL
        }
    union = set().union(*sets.values())
    return {
        "applicable": True,
        "n_levels_union": len(union),
        "levels_only_in": {
            p: sorted(sets[p] - set().union(*(sets[q] for q in panels if q != p)))
            for p in panels
        },
    }


# --------------------------------------------------------------- missing patterns
def missing_patterns(codes: pd.DataFrame, top: int = 10) -> dict[str, Any]:
    """Distinct missing-value patterns across predictors (patterns with n >= 11 only)."""
    nonvalid = codes.to_numpy() != 0
    n, p = nonvalid.shape
    complete = int(np.count_nonzero(~nonvalid.any(axis=1)))
    packed = np.packbits(nonvalid, axis=1)
    _, inverse, counts = np.unique(
        packed, axis=0, return_inverse=True, return_counts=True
    )
    order = np.argsort(-counts, kind="stable")
    names = np.asarray(codes.columns)
    rows: list[dict[str, Any]] = []
    for g in order[: max(top * 3, top)]:
        if counts[g] < dz.MIN_CELL:
            continue
        first = int(np.flatnonzero(inverse == g)[0])
        missing_names = names[nonvalid[first]].tolist()
        rows.append(
            {
                "n_missing_variables": len(missing_names),
                "missing_variables": missing_names if len(missing_names) <= 8 else None,
                "n": int(counts[g]),
                "share": float(counts[g] / n),
            }
        )
        if len(rows) == top:
            break
    small = int(np.sum(counts < dz.MIN_CELL))
    persons_small = int(counts[counts < dz.MIN_CELL].sum())
    return {
        "n": dz.safe_count(n),
        "n_variables": p,
        "share_with_no_missing_predictor": complete / n,
        "n_distinct_patterns": int(counts.size),
        "n_patterns_with_fewer_than_11_persons": small,
        "persons_in_rare_patterns": dz.safe_count(persons_small),
        "most_common_patterns": rows,
    }


# ------------------------------------------------------------ accounting identities
def accounting_identity(
    total: ArrayLike,
    components: Mapping[str, ArrayLike],
    tolerance: float = IDENTITY_TOLERANCE,
) -> dict[str, Any]:
    """Residual ``total - sum(components)`` over persons with every part valid.

    Evaluated on *nominal* dollars (a common positive factor leaves the identity
    unchanged).  The residual is reported by band; no individual residual is shown.
    """
    t = np.asarray(total, dtype=np.float64)
    parts = np.column_stack(
        [np.asarray(v, dtype=np.float64) for v in components.values()]
    )
    ok = np.isfinite(t) & np.all(np.isfinite(parts), axis=1)
    n = int(ok.sum())
    out: dict[str, Any] = {
        "n_complete": dz.safe_count(n),
        "components": list(components),
    }
    if n < dz.MIN_CELL:
        return out
    resid = t[ok] - parts[ok].sum(axis=1)
    bands = {
        "below_minus_tolerance": int(np.sum(resid < -tolerance)),
        "minus_tolerance_to_minus_1": int(np.sum((resid >= -tolerance) & (resid < 0))),
        "exactly_zero": int(np.sum(resid == 0)),
        "plus_1_to_tolerance": int(np.sum((resid > 0) & (resid <= tolerance))),
        "above_tolerance": int(np.sum(resid > tolerance)),
    }
    shown = dz.suppress_vector(list(bands.values()))
    out["tolerance_dollars"] = tolerance
    out["residual_band_counts"] = dict(zip(bands, shown, strict=True))
    out["share_exact"] = float(np.mean(resid == 0))
    out["share_within_tolerance"] = float(np.mean(np.abs(resid) <= tolerance))
    out["mean_residual"] = float(resid.mean())
    out["residual_quantiles"] = dz.safe_quantiles(resid, (0.01, 0.05, 0.50, 0.95, 0.99))
    return out


# ---------------------------------------------------------------- collinearity
def collinearity(
    frame: pd.DataFrame, *, variance_names: Sequence[str] | None = None
) -> dict[str, Any]:
    """Condition number, numerical rank, exact dependencies and VIF (listwise)."""
    cols = list(variance_names or frame.columns)
    data = frame[cols].to_numpy(dtype=np.float64)
    ok = np.all(np.isfinite(data), axis=1)
    data = data[ok]
    n = data.shape[0]
    out: dict[str, Any] = {
        "n_complete_cases": dz.safe_count(n),
        "n_variables_input": len(cols),
    }
    std = data.std(axis=0, ddof=1) if n > 1 else np.zeros(len(cols))
    keep = std > 0
    out["constant_variables_dropped"] = [
        c for c, k in zip(cols, keep, strict=True) if not k
    ]
    names = [c for c, k in zip(cols, keep, strict=True) if k]
    if n < max(dz.MIN_CELL, len(names) + 1) or len(names) < 2:
        return out
    z = (data[:, keep] - data[:, keep].mean(axis=0)) / std[keep]
    corr = (z.T @ z) / (n - 1)
    # singular values of z (not eigenvalues of the correlation matrix, which would
    # square the condition number and hide exact dependencies below sqrt(eps))
    _, s, vt = np.linalg.svd(z, full_matrices=False)
    eigval = (s[::-1] ** 2) / (n - 1)  # correlation eigenvalues, ascending
    eigvec = vt[::-1].T
    tol = (
        max(n, len(names))
        * np.finfo(np.float64).eps
        * float(s[0])
        * RANK_TOLERANCE_FACTOR
    )
    rank = int(np.sum(s > tol))
    out["n_variables_analysed"] = len(names)
    out["numerical_rank"] = rank
    out["rank_deficient"] = bool(rank < len(names))
    out["condition_number_standardized"] = (
        float(s[0] / s[-1]) if rank == len(names) and s[-1] > 0 else None
    )
    out["smallest_correlation_eigenvalues"] = [float(v) for v in eigval[:3]]
    # variables that dominate the smallest eigenvectors
    dominant: list[dict[str, Any]] = []
    for j in range(min(3, len(names))):
        vec = eigvec[:, j]
        members = [names[i] for i in np.flatnonzero(np.abs(vec) >= LOADING_FLAG)]
        dominant.append({"eigenvalue": float(eigval[j]), "dominant_variables": members})
    out["near_dependencies"] = dominant
    exact: list[str] = []
    if rank < len(names):
        null = eigvec[:, : len(names) - rank]
        exact = [names[i] for i in np.flatnonzero(np.max(np.abs(null), axis=1) > 0.1)]
    out["exact_dependency_variables"] = exact
    if rank == len(names) and eigval[0] > 1e-12:
        inv = np.linalg.inv(corr)
        out["vif"] = {nm: float(inv[i, i]) for i, nm in enumerate(names)}
    else:
        out["vif"] = None
        out["vif_note"] = "correlation matrix is numerically singular; VIF is unbounded"
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if abs(corr[i, j]) >= CORRELATION_FLAG:
                pairs.append(
                    {"a": names[i], "b": names[j], "pearson": float(corr[i, j])}
                )
    pairs.sort(key=lambda d: -abs(d["pearson"]))
    out["pairs_with_abs_correlation_at_least_0_90"] = pairs[:40]
    return out

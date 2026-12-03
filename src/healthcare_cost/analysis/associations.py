"""Unadjusted descriptive associations with the second-year outcome.

Group sizes, means, medians, standardized mean differences and rank correlations,
all unadjusted and descriptive.  **No hypothesis tests and no p-values are produced**
(no list of unadjusted significance tests), and nothing supports a causal reading.
A variable's information timing is a property of the feature registry, not of these
numbers: condition flags and socioeconomic variables are summarized separately and
flagged because their timing relative to a forecast origin is unresolved.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

from healthcare_cost.analysis import disclosure as dz
from healthcare_cost.analysis.dynamics import pearson, spearman
from healthcare_cost.data.dev_frame import code_kind

FloatArray = NDArray[np.float64]
HIGH_COST_THRESHOLD: Final = 25_000.0
MAX_CATEGORIES: Final = 25
AGE_BANDS: Final = ((0, 17), (18, 34), (35, 49), (50, 64), (65, 200))

TOPICS: Final[dict[str, tuple[str, ...]]] = {
    "hospitalization": ("IPDISY1", "IPNGTDY1", "IPTEXPY1"),
    "emergency_department": ("ERTOTY1", "ERTEXPY1"),
    "outpatient_and_office": (
        "OBTOTVY1",
        "OBDRVY1",
        "OPTOTVY1",
        "OPDRVY1",
        "OBVEXPY1",
        "OPTEXPY1",
    ),
    "prescription_drugs": ("RXTOTY1", "RXEXPY1"),
    "other_components": (
        "DVTOTY1",
        "DVTEXPY1",
        "HHTOTDY1",
        "HHAEXPY1",
        "HHNEXPY1",
        "VISEXPY1",
        "OTHEXPY1",
    ),
    "sources_of_payment": (
        "TOTEXPY1",
        "TOTSLFY1",
        "TOTMCRY1",
        "TOTMCDY1",
        "TOTPRVY1",
        "TOTVAY1",
        "TOTTRIY1",
        "TOTWCPY1",
        "TOTOTHY1",
    ),
}
HEALTH_STATUS: Final = (
    "RTHLTH1",
    "RTHLTH2",
    "MNHLTH1",
    "MNHLTH2",
    "ACTLIM1",
    "ADLHLP1",
    "IADLHP1",
    "WLKLIM1",
    "COGLIM1",
    "SOCLIM1",
    "WLKDIF1",
    "MILDIF1",
    "JTPAIN1_M18",
    "CHBRON1",
)
INSURANCE: Final = (
    "INSCOVY1",
    "UNINSY1",
    "INSURCY1",
    "PRVEVY1",
    "MCREVY1",
    "MCDEVY1",
    "TRIEVY1",
    "INSY1X",
)
DEMOGRAPHIC_CATEGORICAL: Final = ("SEX", "REGIONY1")
SOCIOECONOMIC_CONTINUOUS: Final = (
    "POVLEVY1",
    "FAMINCY1",
    "EDUCYR",
    "FAMSY1",
    "K6SUM2",
    "PHQ22",
)
SOCIOECONOMIC_CATEGORICAL: Final = (
    "POVCATY1",
    "HIDEG",
    "MARRYY1X",
    "EMPST1H",
    "EMPST2H",
)
CONDITION_FLAGS: Final = (
    "HIBPDXY1",
    "CHDDXY1",
    "ANGIDXY1",
    "MIDXY1",
    "OHRTDXY1",
    "STRKDXY1",
    "EMPHDXY1",
    "CHOLDXY1",
    "CANCERY1",
    "ARTHDXY1",
    "DIABDXY1_M18",
    "ASTHDXY1",
    "ADHDADY1",
    "BPMLDXY1",
)


def _f(v: float | None) -> float | None:
    return None if v is None or not math.isfinite(v) else float(v)


def standardized_difference(a: ArrayLike, b: ArrayLike) -> float | None:
    """``(mean_a - mean_b) / sqrt((var_a + var_b) / 2)`` (ddof 1); ``None`` if undefined."""
    x, z = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if x.size < 2 or z.size < 2:
        return None
    pooled = math.sqrt((x.var(ddof=1) + z.var(ddof=1)) / 2.0)
    return _f((x.mean() - z.mean()) / pooled) if pooled > 0 else None


def _outcome_cells(y: FloatArray) -> dict[str, Any]:
    n = y.size
    shown = dz.safe_count(n)
    out: dict[str, Any] = {"n": shown}
    if shown:
        out["mean_y2"] = float(y.mean())
        out["median_y2"] = float(np.median(y)) if dz.quantile_allowed(0.5, n) else None
        out["zero_prevalence_y2"] = float(np.mean(y == 0))
        hc_n = int(np.count_nonzero(y >= HIGH_COST_THRESHOLD))
        out["high_cost_25k_prevalence_y2"] = (
            float(hc_n / n) if dz.is_safe_count(hc_n) else None
        )
    return out


def group_summary(
    y2: ArrayLike,
    labels: Sequence[object] | NDArray[Any],
    valid: ArrayLike | None = None,
) -> list[dict[str, Any]]:
    """Per-category outcome summaries among persons with a valid category label.

    Category counts that sum to a displayed total get complementary suppression;
    the standardized difference compares a category with all other valid persons.
    """
    y = np.asarray(y2, dtype=np.float64)
    lab = np.asarray(labels)
    ok = np.ones(y.size, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    cats = sorted(set(lab[ok].tolist()))
    if len(cats) > MAX_CATEGORIES:
        return [{"category": "too_many_categories", "n": None}]
    counts = [int(np.count_nonzero(ok & (lab == c))) for c in cats]
    shown = dz.suppress_vector(counts)
    out: list[dict[str, Any]] = []
    for c, s in zip(cats, shown, strict=True):
        entry: dict[str, Any] = {
            "category": c if not isinstance(c, float) else _label(c)
        }
        if s is None:
            entry["n"] = None
        else:
            mask = ok & (lab == c)
            entry.update(_outcome_cells(y[mask]))
            rest = y[ok & ~mask]
            entry["standardized_difference_vs_rest"] = (
                standardized_difference(y[mask], rest)
                if dz.is_safe_count(rest.size) and rest.size
                else None
            )
        out.append(entry)
    return out


def _label(value: float) -> int | float:
    return int(value) if float(value).is_integer() else float(value)


def age_band_labels(age: ArrayLike) -> NDArray[Any]:
    a = np.asarray(age, dtype=np.float64)
    out = np.full(a.shape, "missing", dtype=object)
    for lo, hi in AGE_BANDS:
        label = f"{lo}-{hi}" if hi < 200 else f"{lo}+"
        out[(a >= lo) & (a <= hi)] = label
    return out


def continuous_association(
    x: ArrayLike, y2: ArrayLike, valid: ArrayLike | None = None
) -> dict[str, Any]:
    """Rank and linear correlation with the outcome among persons with valid ``x``."""
    xv, yv = np.asarray(x, dtype=np.float64), np.asarray(y2, dtype=np.float64)
    ok = (
        np.isfinite(xv)
        if valid is None
        else np.asarray(valid, dtype=bool) & np.isfinite(xv)
    )
    n = int(ok.sum())
    out: dict[str, Any] = {"n_valid": dz.safe_count(n)}
    if n < dz.MIN_CELL:
        return out
    a, b = xv[ok], yv[ok]
    out["share_zero_x"] = float(np.mean(a == 0))
    out["spearman_with_y2"] = spearman(a, b)
    out["pearson_with_y2"] = pearson(a, b)
    out["pearson_log1p_with_y2"] = (
        pearson(np.log1p(a), np.log1p(b)) if a.min() > -1 else None
    )
    return out


def missingness_stratified(y2: ArrayLike, codes: ArrayLike) -> dict[str, Any]:
    """Outcome summaries by item state: valid, structural, item missing, other."""
    y = np.asarray(y2, dtype=np.float64)
    c = np.asarray(codes, dtype=np.int64)
    kinds = np.asarray([code_kind(int(v)) for v in c], dtype=object)
    names = ("valid", "structural", "item_missing", "parse_failure", "other")
    counts = [int(np.count_nonzero(kinds == k)) for k in names]
    shown = dz.suppress_vector(counts)
    out: dict[str, Any] = {}
    for k, s in zip(names, shown, strict=True):
        if s is None:
            out[k] = {"n": None}
        elif s == 0:
            out[k] = {"n": 0}
        else:
            out[k] = _outcome_cells(y[kinds == k])
    return out


def topic_associations(
    features: Mapping[str, ArrayLike],
    y2: ArrayLike,
    topics: Mapping[str, Sequence[str]] = TOPICS,
) -> dict[str, Any]:
    """Correlations and any-use groups for each expenditure or utilization topic."""
    y = np.asarray(y2, dtype=np.float64)
    out: dict[str, Any] = {}
    for topic, names in topics.items():
        block: dict[str, Any] = {}
        for name in names:
            if name not in features:
                continue
            x = np.asarray(features[name], dtype=np.float64)
            ok = np.isfinite(x)
            entry = continuous_association(x, y, ok)
            use = np.where(x > 0, "any", "none").astype(object)
            entry["by_any_use"] = group_summary(y, use, ok)
            block[name] = entry
        out[topic] = block
    return out

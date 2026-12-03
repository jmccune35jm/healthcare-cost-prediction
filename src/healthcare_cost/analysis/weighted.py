"""Survey-weighted *descriptive* summaries (no standard errors, no inference).

Approved estimators only (specification decision D2, amendment 001):

* **Estimator A, composite total** ``T = sum_p (1/P) sum_i LONGWT_i x_i`` (not a
  single-calendar-year national estimate: panels refer to different year pairs);
* **Estimator B, equal-panel mean**: weights normalized within each panel, panel
  means averaged with equal weight;
* the composite-ratio mean and the proportional (person-pooled, unweighted) mean are
  descriptive comparators only.

Everything is a function of the amended primary B/C cohort (``A and ALL5RDS == 1``)
unless it says otherwise.  Composite totals are distinguished from equal-panel means
by name.  Weighted concentration is deliberately **not** implemented (no defensible,
independently tested weighted definition is part of the approved methods).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

from healthcare_cost.analysis import disclosure as dz
from healthcare_cost.evaluation import high_cost as hc
from healthcare_cost.evaluation import pooling
from healthcare_cost.inference import amendment_methods as am

FloatArray = NDArray[np.float64]
THRESHOLDS: Final = hc.FIXED_THRESHOLDS_CONSTANT_2024


def _vec(x: ArrayLike) -> FloatArray:
    return np.asarray(x, dtype=np.float64)


def weight_diagnostics(w: ArrayLike) -> dict[str, Any]:
    """Weight total, Kish effective n, weight-induced design effect, quantiles."""
    a = _vec(w)
    n = a.size
    if n < dz.MIN_CELL or a.sum() <= 0:
        return {"n": dz.safe_count(n)}
    total = float(a.sum())
    n_eff = total**2 / float(np.sum(a**2))
    q = dz.safe_quantiles(a, (0.05, 0.25, 0.50, 0.75, 0.95))
    return {
        "n": dz.safe_count(n),
        "weight_total_millions": total / 1e6,
        "kish_effective_n": n_eff,
        "weight_design_effect_kish": n / n_eff,
        "weight_cv": float(a.std() / a.mean()),
        "weight_quantiles": q,
    }


def weighted_year_block(y: ArrayLike, w: ArrayLike) -> dict[str, Any]:
    """Within-panel weighted mean, zero prevalence, high-cost prevalence and shares."""
    x, ww = _vec(y), _vec(w)
    norm = pooling.normalized_weights(ww)
    total = float(np.dot(ww, x))
    out: dict[str, Any] = {
        "weighted_mean": float(np.dot(norm, x)),
        "weighted_zero_prevalence": float(np.dot(norm, (x == 0).astype(np.float64))),
        "weighted_total": total,
        "high_cost": {},
    }
    for t in THRESHOLDS:
        flag = hc.high_cost_flags(x, float(t)).astype(np.float64)
        out["high_cost"][f"ge_{int(t)}"] = {
            "n_high_cost_unweighted": dz.safe_count(int(flag.sum())),
            "weighted_prevalence": (
                float(np.dot(norm, flag)) if dz.is_safe_count(int(flag.sum())) else None
            ),
            "weighted_expenditure_share": (
                float(np.dot(ww, x * flag) / total)
                if total > 0 and dz.is_safe_count(int(flag.sum()))
                else None
            ),
        }
    return out


def composite_block(
    y_by_panel: Mapping[str, ArrayLike], w_by_panel: Mapping[str, ArrayLike]
) -> dict[str, Any]:
    """Estimator A (composite total) and B (equal-panel mean), with comparators."""
    y = {p: _vec(v) for p, v in y_by_panel.items()}
    w = {p: _vec(v) for p, v in w_by_panel.items()}
    block: dict[str, Any] = {
        "estimator_A_composite_total": pooling.composite_total(y, w),
        "estimator_B_equal_panel_weighted_mean": pooling.equal_panel_weighted_mean(
            y, w
        ),
        "composite_ratio_mean_descriptive": pooling.composite_ratio_mean(y, w),
        "proportional_person_pooled_mean_unweighted": pooling.proportional_panel_mean(
            y
        ),
        "equal_panel_mean_unweighted": pooling.equal_panel_mean(y),
        "zero_prevalence_equal_panel": pooling.equal_panel_weighted_mean(
            {p: (v == 0).astype(np.float64) for p, v in y.items()}, w
        ),
        "high_cost": {},
        "note": (
            "A is a composite total over panels with different calendar-year pairs: "
            "it is not a single-calendar-year national estimate; B is an equal-panel "
            "weighted mean; both are descriptive"
        ),
    }
    for t in THRESHOLDS:
        flags = {
            p: hc.high_cost_flags(v, float(t)).astype(np.float64) for p, v in y.items()
        }
        total = pooling.composite_total(y, w)
        above = pooling.composite_total({p: y[p] * flags[p] for p in y}, w)
        block["high_cost"][f"ge_{int(t)}"] = {
            "equal_panel_weighted_prevalence": pooling.equal_panel_weighted_mean(
                flags, w
            ),
            "composite_expenditure_share": above / total if total > 0 else None,
        }
    return block


def effect_decomposition(
    y_a: ArrayLike, in_bc: ArrayLike, w: ArrayLike
) -> dict[str, Any]:
    """Separate the composition effect (A to B/C) from the weighting effect.

    ``y_a`` are cohort-A outcomes; ``in_bc`` marks the amended primary B/C members;
    ``w`` are the LONGWT weights of the A members (only B/C weights are used).
    Mean in A (unweighted) -> mean in B/C (unweighted): composition effect;
    -> mean in B/C (weighted): weighting effect.
    """
    y, mask, ww = _vec(y_a), np.asarray(in_bc, dtype=bool), _vec(w)
    mean_a = float(y.mean())
    mean_bc = float(y[mask].mean())
    mean_bcw = pooling.weighted_mean(y[mask], ww[mask])
    rest = y[~mask]
    return {
        "mean_A_unweighted": mean_a,
        "mean_BC_unweighted": mean_bc,
        "mean_BC_weighted": mean_bcw,
        "composition_effect_A_to_BC": mean_bc - mean_a,
        "weighting_effect_BC": mean_bcw - mean_bc,
        "total_difference_A_to_BC_weighted": mean_bcw - mean_a,
        "mean_A_not_BC_unweighted": (
            float(rest.mean()) if dz.is_safe_count(rest.size) and rest.size else None
        ),
        "n_A_not_BC": dz.safe_count(int(rest.size)),
    }


def design_description(
    strata_by_panel: Mapping[str, Sequence[object]],
    psu_by_panel: Mapping[str, Sequence[object]],
) -> dict[str, Any]:
    """Strata, PSUs, single-PSU strata and cells shared across panels (counts only)."""
    out: dict[str, Any] = {"panels": {}}
    labels: dict[str, set[tuple[str, str]]] = {}
    all_s: list[object] = []
    all_p: list[object] = []
    for panel, strata in strata_by_panel.items():
        psu = psu_by_panel[panel]
        cells = pooling.pooled_design_labels(strata, psu)
        labels[panel] = set(cells)
        struct = am.build_structure(list(strata), list(psu))
        out["panels"][panel] = _structure_summary(struct)
        all_s += list(strata)
        all_p += list(psu)
    pooled = am.build_structure(all_s, all_p)
    shared = set.intersection(*labels.values()) if labels else set()
    out["pooled_shared_cells"] = _structure_summary(pooled)
    out["n_cells_shared"] = len(shared)
    out["note"] = (
        "(VARSTR, VARPSU) labels recur across the two panels: pooled clustering treats "
        "equal labels as one PSU (shared cells). Counts only; no variance is estimated here."
    )
    persons = np.bincount(pooled.psu_of_person)
    out["persons_per_psu_quantiles"] = dz.safe_quantiles(persons, (0.10, 0.50, 0.90))
    return out


def _structure_summary(s: am.SurveyStructure) -> dict[str, Any]:
    return {
        "n_strata": s.n_strata,
        "n_psus": s.n_psus,
        "design_df": s.design_df,
        "single_psu_strata": s.n_lonely,
        "single_psu_stratum_fraction": s.n_lonely / s.n_strata,
        "lonely_scale": s.lonely_scale,
    }


def finite(value: float | None) -> bool:
    return value is not None and math.isfinite(value)

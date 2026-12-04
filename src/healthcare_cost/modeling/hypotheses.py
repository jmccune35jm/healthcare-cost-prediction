"""Descriptive development-CV comparisons for H1-H5 (never confirmatory).

Development cross-validation is exploratory: the out-of-fold estimates are
selection-biased, the folds do not respect shared PSUs and no survey-design variance
is estimated here.  This module therefore produces **descriptive differences only** -
no p-values, no naive t tests, no superiority claims.  Confirmatory H1-H3 inference
(PSU-clustered stratified linearized t, amendment 001, Holm m = 4) and the H4
descriptive programme are reserved for the sealed holdout and use the frozen
inference modules, which this module neither imports nor modifies.

Contrast convention: positive ``mse_difference`` favours the candidate
(``MSE(comparator) - MSE(candidate)``), as in the frozen hypotheses.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

import numpy as np

from healthcare_cost.modeling import metrics
from healthcare_cost.modeling.assemble import PredictionSet
from healthcare_cost.modeling.data import ModelData

DESCRIPTIVE_STATUS: Final = (
    "descriptive development cross-validation; selection-biased; no inferential claim"
)


def _panel_mse(ps: PredictionSet, data: ModelData) -> dict[str, float]:
    m = ps.evaluated
    return metrics.mse_by_panel(data.y[m], ps.pred[m], data.panel[m])


def _contrast(
    data: ModelData, comparator: PredictionSet, candidate: PredictionSet
) -> dict[str, Any]:
    if not np.array_equal(comparator.evaluated, candidate.evaluated):
        raise ValueError("comparison needs identical evaluated rows")
    pc, pk = _panel_mse(comparator, data), _panel_mse(candidate, data)
    mse_c, mse_k = metrics.pooled_mse(pc), metrics.pooled_mse(pk)
    return {
        "comparator": comparator.name,
        "candidate": candidate.name,
        "comparator_pooled_rmse": float(np.sqrt(mse_c)),
        "candidate_pooled_rmse": float(np.sqrt(mse_k)),
        "mse_difference_comparator_minus_candidate": mse_c - mse_k,
        "rmse_difference_comparator_minus_candidate": float(
            np.sqrt(mse_c) - np.sqrt(mse_k)
        ),
        "panel_mse_difference": {p: pc[p] - pk[p] for p in pc},
        "n": int(comparator.evaluated.sum()),
        "status": DESCRIPTIVE_STATUS,
    }


def h1(
    data: ModelData,
    traditional_primary: PredictionSet,
    traditional_reduced: PredictionSet,
    fixed_class_reduced: PredictionSet | None = None,
) -> dict[str, Any]:
    """Same selection procedure under the reduced (no prior-year expenditure) policy."""
    out: dict[str, Any] = {
        "definition": "independent nested selection (family + hyperparameters) under "
        "the reduced policy vs the primary policy",
        "procedure_contrast": _contrast(data, traditional_reduced, traditional_primary),
    }
    if fixed_class_reduced is not None:
        out["fixed_class_contrast_frozen_text"] = _contrast(
            data, fixed_class_reduced, traditional_primary
        )
    return out


def h2(data: ModelData, ols: PredictionSet, actuarial: PredictionSet) -> dict[str, Any]:
    return {
        "definition": "nested-selected actuarial (Tweedie or two-part) vs the frozen "
        "OLS comparator",
        "contrast": _contrast(data, ols, actuarial),
    }


def h3(
    data: ModelData,
    actuarial: PredictionSet,
    nonlinear: PredictionSet,
    hgb_vs_traditional: tuple[PredictionSet, PredictionSet] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "definition": "nested-selected nonlinear (HGB or RF) vs nested-selected actuarial",
        "contrast": _contrast(data, actuarial, nonlinear),
    }
    if hgb_vs_traditional is not None:
        trad, hgb = hgb_vs_traditional
        out["frozen_text_variant"] = {
            "definition": "frozen wording: M4 (HGB) vs the traditional winner",
            "contrast": _contrast(data, trad, hgb),
        }
    return out


def h4(
    data: ModelData, overall: PredictionSet, persistence: PredictionSet
) -> dict[str, Any]:
    """Descriptive capture comparison (top 5% primary, 1% and 10% sensitivities)."""
    m = overall.evaluated
    y = data.y[m]
    cand, comp = overall.pred[m], persistence.pred[m]
    pooled = {
        k: {
            **v,
            "comparator_persistence": metrics.capture_share(
                y, comp, metrics.CAPTURE_FRACTIONS[k]
            ),
            "difference_candidate_minus_persistence": v["model"]
            - metrics.capture_share(y, comp, metrics.CAPTURE_FRACTIONS[k]),
        }
        for k, v in metrics.capture_block(y, cand).items()
    }
    by_panel: dict[str, Any] = {}
    for lab in metrics.panel_labels(data.panel[m]):
        pm = data.panel[m] == lab
        by_panel[lab] = {
            k: {
                **v,
                "comparator_persistence": metrics.capture_share(
                    y[pm], comp[pm], metrics.CAPTURE_FRACTIONS[k]
                ),
            }
            for k, v in metrics.capture_block(y[pm], cand[pm]).items()
        }
    return {
        "definition": "development-selected conditional-mean ranking vs ranking on "
        "prior-year expenditure; capacity ceil(f n); ties by ascending original index",
        "primary_fraction": "top_5pct",
        "person_pooled": pooled,
        "by_panel": by_panel,
        "status": "descriptive only; capture results never alter RMSE-based selection",
    }


def h5(data: ModelData, sets: Mapping[str, PredictionSet]) -> dict[str, Any]:
    """Descriptive aggregate forecasting: relative aggregate error per set and panel."""
    out: dict[str, Any] = {}
    for name, ps in sets.items():
        m = ps.evaluated
        y, p, pan = data.y[m], ps.pred[m], data.panel[m]
        entry: dict[str, Any] = {}
        for lab in metrics.panel_labels(pan):
            pm = pan == lab
            tot = float(y[pm].sum())
            entry[lab] = {
                "relative_aggregate_error": float((p[pm].sum() - tot) / tot)
                if tot > 0
                else None,
                "observed_over_expected": float(tot / p[pm].sum())
                if p[pm].sum() > 0
                else None,
            }
        out[name] = entry
    return {"definition": "descriptive aggregate relative error; no test", "sets": out}

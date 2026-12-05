"""Descriptive development-CV comparisons for H1-H5 (never confirmatory).

Development cross-validation is exploratory: the out-of-fold estimates are
selection-biased, the folds do not respect shared PSUs and no survey-design variance
is estimated here.  This module therefore produces **descriptive differences only** -
no p-values, no naive t tests, no superiority claims.  Confirmatory H1-H3 inference
(PSU-clustered stratified linearized t, amendment 001, Holm m = 4) and the H4
descriptive programme are reserved for the sealed holdout and use the frozen
inference modules, which this module neither imports nor modifies.

Contrast convention: positive ``mse_difference`` favours the candidate
(``MSE(comparator) - MSE(candidate)``), as in the frozen hypotheses.  The primary
development contrast uses the **person-pooled** RMSE (amendment 002, R1); the
equal-panel RMSE, MAE, signed bias, ranking and capture differences, panel-specific
differences and the per-outer-fold directions are reported alongside.  A prediction
set labelled incomplete (``assemble``) is refused: no contrast is computed on a subset.

Amendment 002 definitions: H1 compares the same predefined traditional *procedure*
selected independently under the 54-variable and 35-variable policies (the
same-class variant is descriptive); H3 compares the nested-selected nonlinear
procedure with the nested-selected actuarial procedure (the original frozen
comparison, HGB against the traditional winner, is descriptive).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any, Final

import numpy as np

from healthcare_cost.modeling import metrics
from healthcare_cost.modeling.assemble import PredictionSet
from healthcare_cost.modeling.cv import OuterSplit
from healthcare_cost.modeling.data import ModelData

DESCRIPTIVE_STATUS: Final = (
    "descriptive development cross-validation; selection-biased; no inferential claim"
)


def _rows(ps: PredictionSet) -> np.ndarray:
    return np.asarray(ps.evaluated, dtype=bool)


def _profile(ps: PredictionSet, data: ModelData) -> dict[str, Any]:
    m = _rows(ps)
    y, p, pan = data.y[m], ps.pred[m], data.panel[m]
    mse_p = metrics.mse_by_panel(y, p, pan)
    return {
        "rmse": metrics.person_pooled_rmse(y, p),
        "mse": metrics.person_pooled_mse(y, p),
        "mae": float(np.abs(p - y).mean()),
        "bias": float((p - y).mean()),
        "equal_panel_rmse": metrics.equal_panel_rmse(mse_p),
        "panel_rmse": {k: float(np.sqrt(v)) for k, v in mse_p.items()},
        "panel_mse": mse_p,
        "spearman": metrics.spearman(y, p),
        "capture_top_5pct": metrics.capture_share(y, p, 0.05),
        "aggregate_relative_error": float((p.sum() - y.sum()) / y.sum())
        if y.sum() > 0
        else None,
    }


def _fold_directions(
    data: ModelData,
    comparator: PredictionSet,
    candidate: PredictionSet,
    splits: Sequence[OuterSplit],
) -> dict[str, Any]:
    rows = []
    for s in splits:
        e = s.evaluation
        mse_c = metrics.person_pooled_mse(data.y[e], comparator.pred[e])
        mse_k = metrics.person_pooled_mse(data.y[e], candidate.pred[e])
        rows.append(
            {
                "outer_fold": s.outer,
                "n": int(e.size),
                "comparator_rmse": float(np.sqrt(mse_c)),
                "candidate_rmse": float(np.sqrt(mse_k)),
                "rmse_difference_comparator_minus_candidate": float(
                    np.sqrt(mse_c) - np.sqrt(mse_k)
                ),
                "favours_candidate": bool(mse_k < mse_c),
            }
        )
    return {
        "folds": rows,
        "n_folds_favouring_candidate": int(sum(r["favours_candidate"] for r in rows)),
        "n_folds": len(rows),
        "note": "folds share training data, so these are not independent replicates",
    }


def _contrast(
    data: ModelData,
    comparator: PredictionSet,
    candidate: PredictionSet,
    splits: Sequence[OuterSplit] | None = None,
) -> dict[str, Any]:
    for ps in (comparator, candidate):
        ps.require_complete()
    if not np.array_equal(comparator.evaluated, candidate.evaluated):
        raise ValueError("comparison needs identical evaluated rows")
    pc, pk = _profile(comparator, data), _profile(candidate, data)
    out: dict[str, Any] = {
        "comparator": comparator.name,
        "candidate": candidate.name,
        "n": int(comparator.evaluated.sum()),
        "comparator_pooled_rmse": pc["rmse"],
        "candidate_pooled_rmse": pk["rmse"],
        "mse_difference_comparator_minus_candidate": pc["mse"] - pk["mse"],
        "rmse_difference_comparator_minus_candidate": pc["rmse"] - pk["rmse"],
        "relative_rmse_improvement": (pc["rmse"] - pk["rmse"]) / pc["rmse"],
        "mae_difference_comparator_minus_candidate": pc["mae"] - pk["mae"],
        "absolute_bias_difference_comparator_minus_candidate": abs(pc["bias"])
        - abs(pk["bias"]),
        "spearman_difference_candidate_minus_comparator": None
        if pc["spearman"] is None or pk["spearman"] is None
        else pk["spearman"] - pc["spearman"],
        "capture_top_5pct_difference_candidate_minus_comparator": pk["capture_top_5pct"]
        - pc["capture_top_5pct"],
        "equal_panel_rmse_difference_comparator_minus_candidate": pc["equal_panel_rmse"]
        - pk["equal_panel_rmse"],
        "panel_rmse_difference_comparator_minus_candidate": {
            p: pc["panel_rmse"][p] - pk["panel_rmse"][p] for p in pc["panel_rmse"]
        },
        "panel_mse_difference": {
            p: pc["panel_mse"][p] - pk["panel_mse"][p] for p in pc["panel_mse"]
        },
        "comparator_profile": pc,
        "candidate_profile": pk,
        "status": DESCRIPTIVE_STATUS,
    }
    if splits is not None:
        out["outer_fold_directions"] = _fold_directions(
            data, comparator, candidate, splits
        )
    return out


def _frequencies(ps: PredictionSet) -> dict[str, int]:
    return dict(sorted(Counter(ps.selected_by_fold.values()).items()))


def h1(
    data: ModelData,
    traditional_primary: PredictionSet,
    traditional_reduced: PredictionSet,
    same_class_reduced: PredictionSet | None = None,
    splits: Sequence[OuterSplit] | None = None,
) -> dict[str, Any]:
    """Incremental predictive value of access to expenditure information (H1)."""
    out: dict[str, Any] = {
        "definition": "independent nested selection (family + hyperparameters, training "
        "partition only) of the same predefined traditional procedure under the "
        "54-variable primary policy (candidate) and the 35-variable policy without "
        "prior-year expenditure (comparator), on identical evaluation observations and "
        "folds",
        "interpretation": "predictive value of access to expenditure information under "
        "this procedure; not a causal feature effect",
        "procedure_contrast": _contrast(
            data, traditional_reduced, traditional_primary, splits
        ),
        "family_selection_frequency": {
            "primary_policy": _frequencies(traditional_primary),
            "reduced_policy": _frequencies(traditional_reduced),
        },
    }
    if same_class_reduced is not None:
        out["same_class_sensitivity"] = {
            "definition": "reduced policy refitted in the family selected under the "
            "primary policy in each fold; hyperparameters re-selected on training "
            "data only (descriptive)",
            "contrast": _contrast(
                data, same_class_reduced, traditional_primary, splits
            ),
        }
    return out


def h2(
    data: ModelData,
    ols: PredictionSet,
    actuarial: PredictionSet,
    standalone: Mapping[str, PredictionSet] | None = None,
    splits: Sequence[OuterSplit] | None = None,
) -> dict[str, Any]:
    """Nested actuarial procedure against the predefined OLS comparator (H2)."""
    out: dict[str, Any] = {
        "definition": "nested-selected actuarial procedure (Tweedie or two-part, both "
        "selection levels inside the training partition) vs the OLS comparator",
        "contrast": _contrast(data, ols, actuarial, splits),
        "family_selection_frequency": _frequencies(actuarial),
    }
    if standalone:
        out["standalone_families_vs_ols"] = {
            name: (
                _contrast(data, ols, ps, splits)
                if ps.complete
                else {"incomplete": ps.incomplete_reason}
            )
            for name, ps in standalone.items()
        }
    return out


def h3(
    data: ModelData,
    actuarial: PredictionSet,
    nonlinear: PredictionSet,
    frozen_variant: tuple[PredictionSet, PredictionSet] | None = None,
    splits: Sequence[OuterSplit] | None = None,
) -> dict[str, Any]:
    """Nested nonlinear procedure against the nested actuarial procedure (H3)."""
    out: dict[str, Any] = {
        "definition": "nested-selected nonlinear procedure (random forest, histogram "
        "gradient boosting) vs nested-selected actuarial procedure; both selection "
        "levels inside the training partition",
        "contrast": _contrast(data, actuarial, nonlinear, splits),
        "family_selection_frequency": {
            "nonlinear": _frequencies(nonlinear),
            "actuarial": _frequencies(actuarial),
        },
    }
    if frozen_variant is not None:
        trad, hgb = frozen_variant
        out["original_frozen_variant"] = {
            "definition": "original frozen wording: gradient boosting (M4) vs the "
            "traditional winner (descriptive sensitivity)",
            "contrast": _contrast(data, trad, hgb, splits),
        }
    return out


def _h4_block(
    y: np.ndarray, cand: np.ndarray, comp: np.ndarray
) -> dict[str, dict[str, float | None]]:
    out: dict[str, dict[str, float | None]] = {}
    total = float(y.sum())
    for label, f in metrics.CAPTURE_FRACTIONS.items():
        k = metrics.top_fraction_count(y.size, f, "ceil")
        model = metrics.capture_share(y, cand, f)
        hist = metrics.capture_share(y, comp, f)
        hind = metrics.capture_share(y, y, f)
        out[label] = {
            "capacity_k": float(k),
            "model_share": model,
            "model_captured_dollars": model * total,
            "historical_ranking_share": hist,
            "historical_captured_dollars": hist * total,
            "perfect_hindsight_share": hind,
            "random_expectation_share": k / y.size,
            "absolute_improvement_percentage_points": 100.0 * (model - hist),
            "relative_improvement": (model - hist) / hist if hist > 0 else None,
            "fraction_of_hindsight_model": model / hind if hind > 0 else None,
            "fraction_of_hindsight_historical": hist / hind if hind > 0 else None,
        }
    return out


def h4(
    data: ModelData, overall: PredictionSet, persistence: PredictionSet
) -> dict[str, Any]:
    """Descriptive capture comparison (top 5% primary, 1% and 10% sensitivities).

    The candidate ranking is the nested overall conditional-mean procedure, the
    comparator the prior-year expenditure ranking; capacity is ``ceil(f n)`` with ties
    broken by ascending original index (frozen convention).  Capacity is never
    optimized and the overall model is never selected on capture.
    """
    for ps in (overall, persistence):
        ps.require_complete()
    m = overall.evaluated
    y = data.y[m]
    cand, comp = overall.pred[m], persistence.pred[m]
    by_panel: dict[str, Any] = {}
    for lab in metrics.panel_labels(data.panel[m]):
        pm = data.panel[m] == lab
        by_panel[lab] = _h4_block(y[pm], cand[pm], comp[pm])
    return {
        "definition": "nested overall conditional-mean ranking vs ranking on prior-year "
        "expenditure; capacity ceil(f n); ties by ascending original index",
        "primary_fraction": "top_5pct",
        "n": int(m.sum()),
        "person_pooled": _h4_block(y, cand, comp),
        "by_panel": by_panel,
        "status": "descriptive only; capture results never alter RMSE-based selection; "
        "no savings interpretation",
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

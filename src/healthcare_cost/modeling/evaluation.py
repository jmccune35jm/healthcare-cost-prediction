"""Aggregate development evaluation of executed scenarios (Phase 4B executor layer).

Everything here consumes stored, verified checkpoints and produces **aggregates only**
(no person-level rows, identifiers, predictions, fold assignments or models).  No
statistic in this module is used to tune, select or modify anything: selection happened
inside the frozen procedure (``cv.run_unit``) on training partitions.  Descriptive
metrics are computed on pooled out-of-fold predictions (constant 2024 dollars); the
primary pooled RMSE is ``sqrt(sum e_i^2 / N)`` over persons, never a mean of fold or
panel RMSEs.

Small cells (< 11 persons) are suppressed; no maximum or order statistic and no
quantile above the 99th percentile is reported.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any, Final

import numpy as np

from healthcare_cost.analysis import disclosure
from healthcare_cost.modeling import assemble, cv, hypotheses, metrics, runner, spec
from healthcare_cost.modeling.assemble import PredictionSet
from healthcare_cost.modeling.data import ModelData

MIN_CELL: Final = disclosure.MIN_CELL
FAMILY_LABELS: Final = {
    "mean": "M0 historical mean",
    "persistence": "M1 prior-year persistence",
    "ols": "M2 OLS",
    "ridge": "M3 ridge",
    "two_part": "M4 two-part",
    "tweedie": "M5 Tweedie GLM",
    "rf": "M6 random forest",
    "hgb": "M7 gradient boosting",
}
PROCEDURE_LABELS: Final = {
    "traditional": "traditional procedure {OLS, Tweedie, two-part}",
    "actuarial": "actuarial procedure {Tweedie, two-part}",
    "nonlinear": "nonlinear procedure {HGB, RF}",
    "overall": "overall procedure {OLS, Tweedie, two-part, HGB, RF}",
}
#: fixed dollar thresholds (constant 2024 dollars) for the high-cost description
FIXED_THRESHOLDS: Final = (25_000.0, 50_000.0, 100_000.0)
#: expenditure ranges for error profiles (lower edges, constant 2024 dollars)
RANGE_EDGES: Final = (0.0, 1_000.0, 5_000.0, 25_000.0, 100_000.0)
PREDICTION_QUANTILES: Final = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
CALIBRATION_GROUPS: Final = 10
CALIBRATION_TOP: Final = {"top_5pct": 0.05, "top_1pct": 0.01}


def _cell(n: int) -> int | None:
    return n if n >= MIN_CELL else None


def named_sets(sp: runner.ScenarioPredictions) -> dict[str, PredictionSet]:
    """Every set of a scenario under a stable name (benchmarks, families, procedures)."""
    out: dict[str, PredictionSet] = {}
    out.update(sp.benchmarks)
    out.update(sp.families)
    out.update({f"procedure:{k}": v for k, v in sp.procedures.items()})
    return out


def label_of(name: str) -> str:
    if name.startswith("procedure:"):
        return PROCEDURE_LABELS[name.split(":", 1)[1]]
    return FAMILY_LABELS[name]


# ----------------------------------------------------------------- distributions
def distribution_summary(pred: np.ndarray, raw: np.ndarray) -> dict[str, Any]:
    q = disclosure.safe_quantiles(pred, PREDICTION_QUANTILES)
    return {
        "mean": float(pred.mean()),
        "sd": float(pred.std(ddof=0)),
        "share_exactly_zero": float((pred == 0).mean()),
        "quantiles": q,
        "negative_raw_prediction_prevalence": float((raw < 0).mean()),
        "negative_raw_mean_when_negative": float(raw[raw < 0].mean())
        if int((raw < 0).sum()) >= MIN_CELL
        else None,
    }


def aggregate_block(
    y: np.ndarray, pred: np.ndarray, panel: np.ndarray
) -> dict[str, Any]:
    """Aggregate observed and predicted expenditure (constant 2024 dollars)."""
    out: dict[str, Any] = {}
    for lab in metrics.panel_labels(panel):
        m = panel == lab
        out[lab] = {
            "observed_total": float(y[m].sum()),
            "predicted_total": float(pred[m].sum()),
            "observed_mean_per_person": float(y[m].mean()),
            "predicted_mean_per_person": float(pred[m].mean()),
            "observed_over_expected": float(y[m].sum() / pred[m].sum())
            if pred[m].sum() > 0
            else None,
        }
    out["pooled"] = {
        "observed_total": float(y.sum()),
        "predicted_total": float(pred.sum()),
        "observed_over_expected": float(y.sum() / pred.sum())
        if pred.sum() > 0
        else None,
    }
    return out


def outer_fold_block(
    data: ModelData, ps: PredictionSet, splits: Sequence[cv.OuterSplit]
) -> list[dict[str, Any]]:
    rows = []
    for s in splits:
        e = s.evaluation
        y, p = data.y[e], ps.pred[e]
        rows.append(
            {
                "outer_fold": s.outer,
                "n": int(e.size),
                "rmse": metrics.person_pooled_rmse(y, p),
                "mae": float(np.abs(p - y).mean()),
                "bias": float((p - y).mean()),
                "observed_over_expected": float(y.sum() / p.sum())
                if p.sum() > 0
                else None,
            }
        )
    return rows


def set_report(
    data: ModelData,
    ps: PredictionSet,
    splits: Sequence[cv.OuterSplit],
    *,
    weights: bool = False,
) -> dict[str, Any]:
    """Complete pooled and panel-specific report of one prediction set."""
    if not ps.complete:
        return {
            "complete": False,
            "reason": ps.incomplete_reason,
            "note": "no comparable primary score is computed on a subset of the "
            "eligible observations",
        }
    m = ps.evaluated
    y, p, raw, pan = data.y[m], ps.pred[m], ps.pred_raw[m], data.panel[m]
    out: dict[str, Any] = {
        "complete": True,
        "metrics": metrics.evaluate_predictions(y, p, pan, pred_raw=raw),
        "prediction_distribution": distribution_summary(p, raw),
        "aggregate_expenditure": aggregate_block(y, p, pan),
        "by_outer_fold": outer_fold_block(data, ps, splits),
        "selected_by_fold": {str(k): v for k, v in sorted(ps.selected_by_fold.items())},
    }
    if ps.roster_by_fold:
        out["roster_by_fold"] = {
            str(k): list(v) for k, v in sorted(ps.roster_by_fold.items())
        }
    if ps.failed_families_by_fold:
        out["failed_families_by_fold"] = {
            str(k): v for k, v in sorted(ps.failed_families_by_fold.items())
        }
    if ps.restricted_roster_excluding:
        out["restricted_roster_excluding"] = list(ps.restricted_roster_excluding)
    if weights:
        out["survey_weighted"] = metrics.weighted_bc_evaluation(
            data.y[m], p, pan, data.weight[m], data.in_bc[m]
        )
    return out


# ------------------------------------------------------------------- calibration
def _group_stats(y: np.ndarray, p: np.ndarray, idx: np.ndarray) -> dict[str, Any]:
    n = int(idx.size)
    if n < MIN_CELL:
        return {"n": None, "suppressed": True}
    return {
        "n": n,
        "mean_predicted": float(p[idx].mean()),
        "mean_observed": float(y[idx].mean()),
        "observed_over_expected": float(y[idx].sum() / p[idx].sum())
        if p[idx].sum() > 0
        else None,
        "mean_signed_error": float((p[idx] - y[idx]).mean()),
        "share_of_observed_total": float(y[idx].sum() / y.sum())
        if y.sum() > 0
        else None,
    }


def calibration_by_prediction(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    """Calibration by prespecified predicted-expenditure groups (descriptive)."""
    order = np.lexsort((np.arange(p.size), p))  # ascending predicted, ties by index
    groups = np.array_split(order, CALIBRATION_GROUPS)
    top = {}
    n = p.size
    desc = order[::-1]
    for label, f in CALIBRATION_TOP.items():
        k = metrics.top_fraction_count(n, f, "ceil")
        top[label] = _group_stats(y, p, desc[:k])
    return {
        "definition": "ten equal-count groups of predicted expenditure (ascending, "
        "ties by original index) plus the top 5% and top 1% of predictions; "
        "descriptive, no correction fitted, predictions unaltered",
        "deciles": [_group_stats(y, p, g) for g in groups],
        "top_groups": top,
        "overall": {
            "mean_predicted": float(p.mean()),
            "mean_observed": float(y.mean()),
            "observed_over_expected": float(y.sum() / p.sum()) if p.sum() > 0 else None,
            "aggregate_bias_per_person": float((p - y).mean()),
        },
    }


def error_by_range(
    y: np.ndarray, p: np.ndarray, reference: np.ndarray, label: str
) -> list[dict[str, Any]]:
    """Error profile by ranges of ``reference`` (observed or prior-year spending)."""
    bounds: list[tuple[float | None, float]] = [
        (None, 0.0),
        *itertools.pairwise((*RANGE_EDGES, math.inf)),
    ]
    out = []
    for lo, hi in bounds:
        if lo is None:
            idx = np.flatnonzero(reference <= 0.0)
            name = "zero"
        else:
            idx = np.flatnonzero((reference > lo) & (reference <= hi))
            name = f"({lo:g}, {hi:g}]" if np.isfinite(hi) else f"> {lo:g}"
        n = int(idx.size)
        entry: dict[str, Any] = {"range": name, "by": label}
        if n < MIN_CELL:
            entry.update({"n": None, "suppressed": True})
        else:
            err = p[idx] - y[idx]
            entry.update(
                {
                    "n": n,
                    "mean_observed": float(y[idx].mean()),
                    "mean_predicted": float(p[idx].mean()),
                    "mean_signed_error": float(err.mean()),
                    "mae": float(np.abs(err).mean()),
                    "rmse": float(np.sqrt((err**2).mean())),
                }
            )
        out.append(entry)
    return out


def calibration_block(
    data: ModelData, ps: PredictionSet
) -> dict[str, Any] | dict[str, bool]:
    if not ps.complete:
        return {"complete": False}
    m = ps.evaluated
    y, p = data.y[m], ps.pred[m]
    return {
        "complete": True,
        "by_predicted_group": calibration_by_prediction(y, p),
        "error_by_observed_range": error_by_range(y, p, y, "observed"),
        "error_by_prior_year_range": error_by_range(y, p, data.y_prev[m], "prior_year"),
        "note": "error by observed range reflects regression to the mean by "
        "construction and is distinct from calibration by predicted groups",
    }


CURVE_FRACTIONS: Final = (0.01, 0.02, 0.05, 0.10, 0.20)


def capture_curves(
    data: ModelData, sets: Mapping[str, PredictionSet]
) -> dict[str, Any]:
    """Share of realized spending captured at prespecified capacities (descriptive).

    Capacity is ``ceil(f n)`` with the frozen tie convention; the perfect-hindsight and
    random-expectation bounds use the same capacities.  Nothing is optimized or selected
    on capture.
    """
    out: dict[str, Any] = {"fractions": list(CURVE_FRACTIONS), "sets": {}}
    first = next(iter(sets.values()))
    y = data.y[first.evaluated]
    out["perfect_hindsight"] = [metrics.capture_share(y, y, f) for f in CURVE_FRACTIONS]
    out["random_expectation"] = [
        metrics.top_fraction_count(y.size, f, "ceil") / y.size for f in CURVE_FRACTIONS
    ]
    for name, ps in sets.items():
        if not ps.complete:
            continue
        p = ps.pred[ps.evaluated]
        out["sets"][name] = [metrics.capture_share(y, p, f) for f in CURVE_FRACTIONS]
    return out


# ------------------------------------------------------------------- high cost
def _hc_summary(res: dict[str, Any]) -> dict[str, Any]:
    n_events = int(res["n_events"])
    if n_events < MIN_CELL or n_events > res["n"] - MIN_CELL:
        return {
            "threshold": res["threshold"],
            "n_events": None,
            "prevalence": None,
            "suppressed": True,
            "reason": "fewer than 11 events or non-events",
        }
    return res


def high_cost_block(
    data: ModelData,
    sets: Mapping[str, PredictionSet],
    splits: Sequence[cv.OuterSplit],
) -> dict[str, Any]:
    """Ranking discrimination of conditional-mean scores for high-cost events.

    Conditional means are not probabilities and no classifier is fitted; only ranking
    metrics are reported.  Fixed dollar thresholds are pooled across folds; the
    training-fold 95th-percentile definition differs by outer fold (the event vector
    is built fold by fold from the *training* partition only).
    """
    any_set = next(iter(sets.values()))
    m = any_set.evaluated
    y = data.y[m]
    thresholds = assemble.fold_local_thresholds(data, splits)
    fold_event = np.zeros(data.n, dtype=bool)
    for s in splits:
        fold_event[s.evaluation] = data.y[s.evaluation] >= thresholds[s.outer]
    out: dict[str, Any] = {
        "fixed_thresholds_constant_2024_usd": list(FIXED_THRESHOLDS),
        "training_fold_p95_thresholds_by_outer_fold": {
            str(k): float(v) for k, v in sorted(thresholds.items())
        },
        "sets": {},
        "note": "scores are conditional means, not exceedance probabilities; "
        "fixed-threshold results are pooled over folds, the training-fold 95th "
        "percentile event definition is fold specific",
    }
    for name, ps in sets.items():
        if not ps.complete:
            out["sets"][name] = {"complete": False}
            continue
        score = ps.pred[m]
        entry: dict[str, Any] = {
            "complete": True,
            "fixed": {
                f"{int(t)}": _hc_summary(metrics.high_cost_discrimination(y, score, t))
                for t in FIXED_THRESHOLDS
            },
            "fold_specific_p95": _hc_summary(
                metrics.high_cost_discrimination(y, score, event=fold_event[m])
            ),
        }
        out["sets"][name] = entry
    return out


# --------------------------------------------------------------- two-part parts
def two_part_block(data: ModelData, ps: PredictionSet) -> dict[str, Any]:
    if not ps.complete:
        return {"complete": False, "reason": ps.incomplete_reason}
    m = ps.evaluated
    y = data.y[m]
    p, mu = ps.extras["p_positive"][m], ps.extras["mu_positive"][m]
    block = metrics.two_part_diagnostics(y, p, mu, ps.pred[m])
    block["complete"] = True
    block["gamma_part"] = (
        "fitted to positive outcomes only (verified in the estimator tests)"
    )
    block["by_panel"] = {}
    for lab in metrics.panel_labels(data.panel[m]):
        pm = data.panel[m] == lab
        sub = metrics.two_part_diagnostics(y[pm], p[pm], mu[pm], ps.pred[m][pm])
        block["by_panel"][lab] = {
            "brier_score": sub["brier_score"],
            "positive_prevalence_observed": sub["positive_prevalence_observed"],
            "mean_predicted_probability": sub["mean_predicted_probability"],
            "positive_severity_rmse": sub["positive_severity"]["rmse"],
            "positive_severity_mae": sub["positive_severity"]["mae"],
            "unconditional_rmse": sub["unconditional"]["rmse"],
            "unconditional_bias": sub["unconditional"]["bias"],
        }
    return block


# ------------------------------------------------------- selection and accounting
def _grid_boundary(family: str, selected: Sequence[str]) -> dict[str, Any]:
    """Number of outer folds in which each ordered hyperparameter sits at a grid edge.

    Categorical hyperparameters (e.g. the boosting loss) have no boundary and are only
    summarized by frequency; ``None`` (unlimited depth) is the highest ordered value.
    The grid is never expanded in response.
    """
    if not selected:
        return {}
    params = {c.id: c.params for c in spec.GRIDS[family]}
    keys = list(next(iter(params.values())))
    out: dict[str, Any] = {}
    for k in keys:
        values = [p[k] for p in params.values()]
        distinct = list(dict.fromkeys(values))
        if len(distinct) < 2:
            continue
        chosen = [params[c][k] for c in selected if c in params]
        if any(isinstance(v, str) for v in distinct):
            out[k] = {
                "grid_values": distinct,
                "categorical": True,
                "selection_frequency": dict(sorted(Counter(map(str, chosen)).items())),
            }
            continue

        def order(v: Any) -> float:
            return math.inf if v is None else float(v)

        ordered = sorted(distinct, key=order)
        out[k] = {
            "grid_values": ordered,
            "folds_at_lowest_grid_value": sum(1 for v in chosen if v == ordered[0]),
            "folds_at_highest_grid_value": sum(1 for v in chosen if v == ordered[-1]),
            "folds": len(chosen),
        }
    return out


def selection_report(
    units: Mapping[str, Mapping[int, cv.UnitResult]],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for fam, by_outer in units.items():
        selected = [u.selected for u in by_outer.values() if u.selected]
        entry: dict[str, Any] = {
            "by_fold": {},
            "selected_configuration_frequency": dict(sorted(Counter(selected).items())),
            "grid_boundary": _grid_boundary(fam, selected),
        }
        for outer, u in sorted(by_outer.items()):
            entry["by_fold"][str(outer)] = {
                "failed": u.failed,
                "failure_reason": u.failure_reason,
                "selected": u.selected,
                "inner_score_pooled_mse": u.selected_score,
                "inner_rmse_equivalent": None
                if u.selected_score is None
                else math.sqrt(u.selected_score),
                "configurations_valid_inner": len(u.scores),
                "configurations_failed_inner": len(u.inner_failures),
                "fallback_to_lower_ranked": bool(
                    u.selected is not None and u.ranking and u.selected != u.ranking[0]
                ),
                "refit_attempts": len(u.refit_attempts),
                "top3_ranking": list(u.ranking[:3]),
            }
        out[fam] = entry
    return out


def accounting_report(
    units: Mapping[str, Mapping[int, cv.UnitResult]],
) -> dict[str, Any]:
    fam: dict[str, Any] = {}
    tot_fits = tot_prep = 0
    tot_sec = 0.0
    failures: Counter[str] = Counter()
    fallbacks = 0
    failed_units = 0
    for f, by in units.items():
        fits = sum(u.n_model_fits for u in by.values())
        prep = sum(u.n_preprocessor_fits for u in by.values())
        sec = sum(u.seconds for u in by.values())
        fam[f] = {
            "estimator_fits": fits,
            "preprocessor_fits_attributed": prep,
            "seconds": round(sec, 1),
            "failed_units": sum(u.failed for u in by.values()),
        }
        tot_fits += fits
        tot_prep += prep
        tot_sec += sec
        for u in by.values():
            failed_units += int(u.failed)
            fallbacks += int(u.selected is not None and u.selected != u.ranking[0])
            for reason in u.inner_failures.values():
                failures[reason.split(":", 1)[-1]] += 1
    return {
        "by_family": fam,
        "total_estimator_fits": tot_fits,
        "total_preprocessor_fits_attributed": tot_prep,
        "total_seconds": round(tot_sec, 1),
        "failed_units": failed_units,
        "outer_refit_fallbacks_to_lower_ranked": fallbacks,
        "inner_configuration_failures_by_reason": dict(sorted(failures.items())),
        "note": "preprocessor fits are attributed to the first family that needed them; "
        "identical fits are reused across families",
    }


# --------------------------------------------------------------- hypotheses
def removed_by_policy(
    registry: Mapping[str, Any], kinds: Mapping[str, str]
) -> dict[str, Any]:
    prim = set(runner.policy_columns(registry, "primary"))
    red = set(runner.policy_columns(registry, "no_prior_year_expenditure"))
    removed = sorted(prim - red)
    kept = sorted(red)
    return {
        "n_primary": len(prim),
        "n_reduced": len(red),
        "added_in_reduced": sorted(red - prim),
        "removed_variables": removed,
        "removed_kinds": dict(Counter(kinds[v] for v in removed)),
        "retained_dollar_variables": [v for v in kept if kinds[v] == "dollar"],
        "retained_utilization_count_variables": [
            v for v in kept if kinds[v] == "count"
        ],
        "expenditure_derived_predictors_absent_from_reduced": all(
            kinds[v] == "dollar" for v in removed
        )
        and not any(v in red for v in removed),
        "utilization_counts_retained": any(kinds[v] == "count" for v in kept),
    }


#: keys of the frozen hypothesis module that the disclosure audit reads as person
#: counts although they count outer folds; renamed in the report tree only
KEY_RENAMES: Final = {
    "n_folds": "outer_folds_total",
    "n_folds_favouring_candidate": "outer_folds_favouring_candidate",
}


def rename_keys(node: Any) -> Any:
    if isinstance(node, dict):
        return {KEY_RENAMES.get(k, k): rename_keys(v) for k, v in node.items()}
    if isinstance(node, list):
        return [rename_keys(v) for v in node]
    return node


def hypothesis_block(
    data: ModelData,
    primary: runner.ScenarioPredictions,
    reduced: runner.ScenarioPredictions | None,
    registry: Mapping[str, Any],
) -> dict[str, Any]:
    splits = primary.splits
    prim = primary.procedures
    out: dict[str, Any] = {
        "status": hypotheses.DESCRIPTIVE_STATUS,
        "confirmatory": False,
    }
    # H2 ------------------------------------------------------------------
    ols = primary.families["ols"]
    standalone = {k: primary.families[k] for k in ("two_part", "tweedie")}
    out["H2"] = hypotheses.h2(data, ols, prim["actuarial"], standalone, splits)
    if primary.families["ridge"].complete:
        out["H2"]["ridge_descriptive_not_a_comparator"] = hypotheses._contrast(
            data, ols, primary.families["ridge"], splits
        )
    # H3 ------------------------------------------------------------------
    out["H3"] = hypotheses.h3(
        data,
        prim["actuarial"],
        prim["nonlinear"],
        (prim["traditional"], primary.families["hgb"]),
        splits,
    )
    # H4 ------------------------------------------------------------------
    out["H4"] = hypotheses.h4(data, prim["overall"], primary.benchmarks["persistence"])
    out["H5"] = hypotheses.h5(
        data,
        {k: v for k, v in named_sets(primary).items() if v.complete},
    )
    # H1 ------------------------------------------------------------------
    if reduced is not None:
        trad_red = reduced.procedures["traditional"]
        chosen = dict(prim["traditional"].selected_by_fold)
        same = assemble.forced_family_set(
            "same_class_reduced", chosen, reduced.families, splits, data.n
        )
        out["H1"] = hypotheses.h1(
            data,
            prim["traditional"],
            trad_red,
            same if same.complete else None,
            splits,
        )
        out["H1"]["policy_verification"] = removed_by_policy(registry, data.kinds)
        if not same.complete:
            out["H1"]["same_class_sensitivity_incomplete"] = same.incomplete_reason
    else:
        out["H1"] = {"status": "not run: reduced-policy scenario unavailable"}
    return rename_keys(out)  # type: ignore[no-any-return]


def restricted_roster_block(
    data: ModelData,
    primary_units: Mapping[str, Mapping[int, cv.UnitResult]],
    scenario: str = "primary",
) -> runner.ScenarioPredictions:
    """Matched restricted primary (no RF) built from stored primary units."""
    return runner.assemble_scenario(
        data,
        scenario=scenario,
        scheme="household",
        units=primary_units,
        roster_excluding=spec.RESTRICTED_ROSTER_EXCLUDES,
    )

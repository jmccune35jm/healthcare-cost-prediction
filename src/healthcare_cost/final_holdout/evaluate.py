"""Frozen final evaluation (executor layer): aggregate results only.

Everything here is applied to *sealed* predictions and the outcomes read afterwards.  No
function fits, tunes, recalibrates or selects anything; thresholds are the frozen fixed
dollars and the full-development lower-empirical 95th percentile (never estimated on
the holdout); all hypotheses, effects, metrics and capacities are those of the final
holdout protocol.  Person-level arrays exist in memory only; every returned structure
is an aggregate with cells below 11 persons or events suppressed.

The distribution evaluation reuses the unchanged Phase 5 scoring and summary functions
(``uncertainty.evaluate`` / ``uncertainty.scoring``) on a ``Collected`` table built for
the holdout, so the CRPS, mixed log score, pinball, interval, tail and exceedance
definitions are exactly the frozen ones.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Final

import numpy as np
from scipy import stats as sp_stats

from healthcare_cost.analysis import disclosure
from healthcare_cost.evaluation import high_cost as hc
from healthcare_cost.final_holdout import spec
from healthcare_cost.inference import amendment_methods as am
from healthcare_cost.inference import conditions
from healthcare_cost.inference.bootstrap import ranking_order
from healthcare_cost.inference.confirmatory import (
    FamilyInputs,
    PsuDesign,
    evaluate_confirmatory_family,
    evaluate_psu_robustness,
)
from healthcare_cost.modeling import metrics as m4m
from healthcare_cost.statistics.concentration import top_fraction_count
from healthcare_cost.uncertainty import evaluate as ev5
from healthcare_cost.uncertainty import scoring
from healthcare_cost.uncertainty import spec as s5

MIN_CELL: Final = spec.MIN_CELL
MIN_GROUP: Final = spec.MIN_GROUP
MEAN_MODELS: Final = (
    "primary_ols",
    "actuarial",
    "nonlinear",
    "traditional_reduced",
    "ridge",
    "calibrated_ols",
)
BASELINES: Final = ("historical_mean", "prior_year_persistence")


class EvaluationError(RuntimeError):
    """An evaluation precondition failed (stop for human review)."""


def _c(n: int | float) -> int | None:
    """Count gated by the small-cell rule."""
    k = int(n)
    return None if 0 < k < MIN_CELL else k


@dataclass
class EvalInputs:
    """Eligible holdout persons (cohort A), aligned arrays, memory only."""

    y: np.ndarray
    y_prev: np.ndarray
    household: np.ndarray
    stratum: np.ndarray
    psu: np.ndarray
    weight: np.ndarray
    in_bc: np.ndarray
    in_r7: np.ndarray
    mean: dict[str, np.ndarray]
    calibrated: dict[str, np.ndarray]
    distributions: dict[str, Any]
    dev_y: np.ndarray
    dev_y_prev: np.ndarray
    label: str = spec.HOLDOUT_SOURCE
    audit: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    nonneg_raw: dict[str, np.ndarray] = field(default_factory=dict)
    calibrator_choice: str = "selected"
    y_private: np.ndarray | None = None
    in_secondary: np.ndarray | None = None

    @property
    def n(self) -> int:
        return int(self.y.size)

    def validate(self) -> None:
        n = self.n
        arrays = [self.y_prev, self.household, self.stratum, self.psu, self.weight]
        if any(a.shape != (n,) for a in arrays):
            raise EvaluationError("evaluation arrays are misaligned")
        if not np.all(np.isfinite(self.y)) or np.any(self.y < 0):
            raise EvaluationError("outcomes must be finite and nonnegative")
        for name, p in {**self.mean, **self.calibrated}.items():
            if p.shape != (n,) or not np.all(np.isfinite(p)) or np.any(p < 0):
                raise EvaluationError(f"invalid prediction vector {name!r}")


def baselines(inp: EvalInputs) -> dict[str, np.ndarray]:
    """Mandatory baselines: development mean (constant) and prior-year persistence."""
    return {
        "historical_mean": np.full(inp.n, float(np.mean(inp.dev_y))),
        "prior_year_persistence": inp.y_prev.astype(np.float64),
    }


def thresholds(dev_y: np.ndarray) -> dict[str, float]:
    """Fixed dollars and the full-development lower-empirical 95th percentile."""
    out = {f"fixed_{int(t)}": float(t) for t in spec.FIXED_THRESHOLDS}
    out["development_p95"] = float(hc.final_threshold(dev_y))
    return out


# ------------------------------------------------------------------------- mean table
def _mean_row(
    inp: EvalInputs, pred: np.ndarray, raw: np.ndarray | None
) -> dict[str, Any]:
    panel = np.full(inp.n, inp.label, dtype=object)
    ev = m4m.evaluate_predictions(inp.y, pred, panel, pred_raw=raw)
    pooled = dict(ev["pooled"])
    pooled["observed_aggregate"] = float(inp.y.sum())
    pooled["predicted_aggregate"] = float(pred.sum())
    pooled["n_persons"] = pooled.pop("n")
    pooled["capture"] = {k: dict(v.items()) for k, v in pooled["capture"].items()}
    return pooled


def mean_metric_table(inp: EvalInputs) -> dict[str, Any]:
    models = (
        {**inp.mean, **{"calibrated_ols": inp.calibrated["selected"]}}
        if inp.calibrated
        else dict(inp.mean)
    )
    base = baselines(inp)
    rows: dict[str, Any] = {}
    for name, pred in {**models, **base}.items():
        rows[name] = _mean_row(inp, pred, inp.nonneg_raw.get(name))
    base_rmse = {b: rows[b]["rmse"] for b in BASELINES}
    for name in models:
        rows[name]["improvement_over_baselines"] = {
            b: {
                "absolute_rmse_reduction": base_rmse[b] - rows[name]["rmse"],
                "relative_rmse_reduction": (base_rmse[b] - rows[name]["rmse"])
                / base_rmse[b]
                if base_rmse[b] > 0
                else None,
            }
            for b in BASELINES
        }
    return {
        "models": rows,
        "roles": {
            "primary": "primary_ols (uncalibrated)",
            "descriptive": ["ridge", "calibrated_ols"],
            "note": "no model, calibrator or baseline is selected after holdout access",
        },
    }


# ------------------------------------------------------------------------ hypotheses
def _rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - p) ** 2)))


def hypothesis_inference(
    inp: EvalInputs,
    *,
    n_replicates: int,
    seed: int | None = None,
    robustness: bool = True,
) -> dict[str, Any]:
    """H1-H3 formal inference (amendment 001), H4/H5 descriptive, four-slot Holm."""
    from healthcare_cost.inference.bootstrap import BOOTSTRAP_SEED

    structure = am.build_structure(inp.stratum, inp.psu)
    pairs = {
        h: (
            inp.mean[spec.HYPOTHESES[h]["baseline"]],
            inp.mean[spec.HYPOTHESES[h]["candidate"]],
        )
        for h in ("H1", "H2", "H3")
    }
    reports: dict[str, conditions.ConditionReport | None] = {}
    blocks: dict[str, Any] = {}
    df = structure.design_df
    for h, (base, cand) in pairs.items():
        n_tot, d_tot = am.mse_difference_totals(structure, inp.y, base, cand)
        rep = conditions.assess_conditions(n_tot, d_tot, structure)
        reports[h] = rep
        eff = _rmse(inp.y, base) - _rmse(inp.y, cand)
        theta = float(n_tot.sum() / d_tot.sum())
        if (eff > 0) != (theta > 0) and eff != 0 and theta != 0:
            raise EvaluationError(f"{h}: effect and test-statistic directions disagree")
        v = float(
            am.stratified_sum_of_squares(
                am.ratio_scores(n_tot, d_tot, theta), structure
            )
        )
        se = math.sqrt(v) if v > 0 else None
        interval = None
        if se is not None:
            tq = float(sp_stats.t.ppf(0.975, df)) if df > 0 else None
            if tq is not None:
                interval = {
                    "scale": "squared-loss difference (MSE_baseline - MSE_candidate), "
                    "NOT a dollar-RMSE interval; two-sided 95 percent linearized "
                    "t; marginal, unadjusted for multiplicity; descriptive",
                    "lower": theta - tq * se,
                    "upper": theta + tq * se,
                }
        blocks[h] = {
            "baseline": spec.HYPOTHESES[h]["baseline"],
            "candidate": spec.HYPOTHESES[h]["candidate"],
            "rmse_baseline": _rmse(inp.y, base),
            "rmse_candidate": _rmse(inp.y, cand),
            "effect_rmse_baseline_minus_candidate": eff,
            "mse_difference_theta": theta,
            "standard_error_theta": se,
            "t_statistic": theta / se if se else None,
            "design_df": df,
            "p_value_one_sided": rep.p_value,
            "conditions_passed": rep.passed,
            "failed_conditions": list(rep.failed),
            "condition_measures": dict(rep.measures),
            "mode": "formal" if rep.passed else "descriptive_only",
            "squared_loss_interval": interval,
            "null": "theta <= 0 (candidate not better); alternative theta > 0",
        }
    decisions = conditions.decide_family(reports)
    # display: every slot keeps its place, unavailable comparisons stay visible
    family = {
        h: {
            **decisions[h],
            "slot_status": "tested"
            if decisions[h]["mode"] == "formal"
            else ("descriptive placeholder p = 1, not tested"),
        }
        for h in conditions.HYPOTHESES
    }
    out: dict[str, Any] = {
        "survey_structure": {
            "n_strata": structure.n_strata,
            "n_psus": structure.n_psus,
            "design_df": df,
            "single_psu_strata": structure.n_lonely,
            "lonely_scale": structure.lonely_scale,
        },
        "hypotheses": blocks,
        "holm_family": family,
        "alpha": conditions.ALPHA,
        "claims": "a formal rejection claim exists only where every condition C1-C9 holds; "
        "failure to reject is not evidence of equivalence or inferiority",
    }
    out["H4_capture"] = capture_block(inp)
    out["H5_aggregate"] = {
        "model": "primary_ols",
        "aggregate_relative_error": (
            float(inp.mean["primary_ols"].sum() - inp.y.sum()) / float(inp.y.sum())
            if inp.y.sum() > 0
            else None
        ),
        "observed_over_expected": (
            float(inp.y.sum() / inp.mean["primary_ols"].sum())
            if inp.mean["primary_ols"].sum() > 0
            else None
        ),
        "observed_aggregate": float(inp.y.sum()),
        "predicted_aggregate": float(inp.mean["primary_ols"].sum()),
        "note": "descriptive; O/E below 1 means the model overpredicts the aggregate",
    }
    if n_replicates > 0:
        fam_in = FamilyInputs(
            y=inp.y,
            household=list(inp.household),
            h1=pairs["H1"],
            h2=pairs["H2"],
            h3=pairs["H3"],
            h4=(inp.y_prev.astype(np.float64), inp.mean["primary_ols"]),
        )
        boot = evaluate_confirmatory_family(
            fam_in, n_replicates=n_replicates, seed=seed or BOOTSTRAP_SEED
        )
        out["household_bootstrap_diagnostic"] = {
            "label": "descriptive robustness only (spec D4); ignores stratification and "
            "PSU clustering; no nominal 5 percent error control is claimed",
            "replicates": n_replicates,
            "hypotheses": {
                h: {
                    "effect": r.effect,
                    "effect_label": r.effect_label,
                    "centered_p_value": r.p_value,
                    "percentile_interval_95_marginal_unadjusted": list(
                        r.interval_unadjusted_95
                    ),
                    "zero_total_replicates": r.zero_total_replicates,
                }
                for h, r in boot.items()
            },
        }
        if robustness:
            rw = evaluate_psu_robustness(
                fam_in,
                PsuDesign(stratum=list(inp.stratum), psu=list(inp.psu)),
                n_replicates=n_replicates,
                seed=seed or BOOTSTRAP_SEED,
            )
            out["rao_wu_diagnostic"] = {
                "label": "descriptive robustness only; full rank recomputation for H4; "
                "no nominal error control is claimed",
                "replicates": n_replicates,
                "hypotheses": {
                    h: {"centered_p_value": r.p_value, "sd_replicates": r.sd_replicates}
                    for h, r in rw.items()
                },
            }
    return out


# ------------------------------------------------------------------------- H4 capture
def capture_block(inp: EvalInputs) -> dict[str, Any]:
    y = inp.y
    n = y.size
    total = float(y.sum())
    model = inp.mean["primary_ols"]
    out: dict[str, Any] = {
        "status": "descriptive (no formal claim; ranking cutoff uncertainty is not modeled)",
        "principal_capacity": spec.PRINCIPAL_CAPACITY,
        "ties": "ascending original index (frozen)",
        "capacities": {},
        "not_savings": "capture of realized expenditure is not a savings estimate",
    }
    for label, f in spec.CAPTURE_FRACTIONS.items():
        k = top_fraction_count(n, f, "ceil")
        res: dict[str, Any] = {"capacity_k": int(k), "capacity_fraction_actual": k / n}
        shares = {}
        for name, score in (("model", model), ("prior_year", inp.y_prev.astype(float))):
            order = ranking_order(score)
            d = float(math.fsum(y[order[:k]].tolist()))
            shares[name] = (d, d / total if total > 0 else None)
        hind_order = ranking_order(y)
        hind = float(math.fsum(y[hind_order[:k]].tolist()))
        res.update(
            {
                "captured_dollars_model": shares["model"][0],
                "captured_dollars_prior_year": shares["prior_year"][0],
                "share_model": shares["model"][1],
                "share_prior_year": shares["prior_year"][1],
                "absolute_improvement_percentage_points": None
                if total <= 0
                else 100.0 * (shares["model"][1] - shares["prior_year"][1]),
                "relative_improvement": None
                if not shares["prior_year"][1]
                else shares["model"][1] / shares["prior_year"][1] - 1.0,
                "random_expectation_share": k / n,
                "perfect_hindsight_share": hind / total if total > 0 else None,
                "fraction_of_hindsight_model": None
                if hind <= 0
                else shares["model"][0] / hind,
                "fraction_of_hindsight_prior_year": None
                if hind <= 0
                else shares["prior_year"][0] / hind,
            }
        )
        out["capacities"][label] = res
    return out


# -------------------------------------------------------------------------- high cost
def high_cost_discrimination(
    inp: EvalInputs, thr: Mapping[str, float]
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "note": "mean predictions are ranking scores, not event probabilities; no "
        "dedicated classifier is fitted; undefined metrics are reported as None",
        "thresholds": {},
    }
    scores = {
        **{k: inp.mean[k] for k in ("primary_ols", "actuarial", "nonlinear")},
        "prior_year_persistence": inp.y_prev.astype(np.float64),
    }
    for lab, t in thr.items():
        event = inp.y >= t
        n_ev = int(event.sum())
        entry: dict[str, Any] = {
            "threshold_dollars": float(t),
            "n_events": _c(n_ev),
            "prevalence": None if 0 < n_ev < MIN_CELL else n_ev / inp.n,
            "models": {},
        }
        sparse = n_ev < MIN_CELL or inp.n - n_ev < MIN_CELL
        for name, s in scores.items():
            if sparse:
                entry["models"][name] = {
                    "status": "suppressed_or_undefined_sparse_events"
                }
                continue
            r = m4m.high_cost_discrimination(inp.y, s, float(t))
            cap = {
                k: {
                    "capacity_k": v["capacity_k"],
                    "precision": v["precision"],
                    "recall": v["recall"],
                    "events_in_top_k": _c(v["events_in_top_k"]),
                }
                for k, v in (r["at_capacity"] or {}).items()
            }
            entry["models"][name] = {
                "auc": r["auc"],
                "average_precision": r["average_precision"],
                "at_capacity": cap,
            }
        out["thresholds"][lab] = entry
    return out


# ------------------------------------------------------------------- distributions
def _collected(inp: EvalInputs, thr: Mapping[str, float]) -> ev5.Collected:
    n = inp.n
    rows = np.arange(n)
    labels = ev5._threshold_labels()
    t_arr = {f"fixed_{int(t)}": np.full(n, float(t)) for t in s5.HIGH_COST_THRESHOLDS}
    t_arr["training_p95"] = np.full(n, float(thr["development_p95"]))
    assert set(t_arr) == set(labels)
    col = ev5.Collected(
        scenario="final_holdout",
        rows=rows,
        y=inp.y,
        panel=np.full(n, inp.label, dtype=object),
        household=inp.household,
        y_prev=inp.y_prev,
        in_bc=inp.in_bc,
        weight=inp.weight,
        fold=np.zeros(n, dtype=np.int64),
        thresholds=t_arr,
        events={lab: inp.y >= v for lab, v in t_arr.items()},
    )
    if inp.calibrated:
        arr = {"base": inp.calibrated["base"], "selected": inp.calibrated["selected"]}
        for k in s5.CAL_CANDIDATES:
            arr[k] = inp.calibrated[f"cal_{k}"]
        col.cal["ols"] = arr
        col.cal_choice["ols"] = [inp.calibrator_choice]
    group = scoring.fixed_dollar_group(inp.y_prev, s5.PRIOR_YEAR_EDGES)
    for cand in s5.DIST_CANDIDATES:
        arr_c = ev5._empty_candidate(cand, n)
        ev5._fill_candidate(
            arr_c, cand, inp.distributions[cand], rows, inp.y, t_arr, group
        )
        col.cands[cand] = arr_c
        col.cand_status[cand] = {"failed_folds": [], "complete": True}
    dev = SimpleNamespace(y=inp.dev_y, y_prev=inp.dev_y_prev)
    split = SimpleNamespace(outer=0, train=np.arange(inp.dev_y.size))
    col.baselines = ev5._baselines(dev, [split], {0: rows}, col, group)  # type: ignore[arg-type]
    return col


def distribution_evaluation(
    inp: EvalInputs,
    thr: Mapping[str, float],
    *,
    draws: int,
    audit_groups: Callable[[str], dict[str, np.ndarray]] | None = None,
) -> dict[str, Any]:
    col = _collected(inp, thr)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = ev5.evaluate_scenario(
            col,
            None,  # type: ignore[arg-type]
            draws=draws,
            audit_groups=audit_groups,
            audit_variables=tuple(inp.audit) if audit_groups else (),
        )
    counts: dict[str, int] = {}
    for w in caught:
        counts[w.category.__name__] = counts.get(w.category.__name__, 0) + 1
    res["numerical_warnings"] = {
        "counts_by_category": counts,
        "note": "frozen Phase 5 scoring code emitted these numpy warnings (for example a "
        "poorly conditioned calibration-slope fit on dollar-scale predictions); results "
        "are reported unchanged and the warnings are disclosed rather than suppressed",
    }
    for k in ("units", "candidate_status", "outer_folds", "evaluated_by_panel"):
        res.pop(k, None)
    res["roles"] = {
        "primary": "D2_two_part_lognormal",
        "alternative": "D1_two_part_gamma",
        "mandatory_baseline": "B1_prior_year_group_empirical",
        "baseline": "B0_training_marginal",
        "diagnostic_only": "D3_tweedie_cpg",
        "quantile_only": "D4_hgb_quantile (no full-distribution scores, no invented 95% interval)",
    }
    res["anchoring"] = {
        "status": "excluded: frozen AC4 criterion failed in Phase 6; no anchored distribution "
        "is evaluated; OLS means are never combined with D2 variances or quantiles",
    }
    res["threshold_convention"] = dict(thr.items())
    res["n_persons"] = inp.n
    return res


# ------------------------------------------------------------------- financial risk
def _group_empirical_excess(
    y_dev: np.ndarray, grp_dev: np.ndarray, grp: np.ndarray, t: float
) -> np.ndarray:
    out = np.zeros(grp.size)
    for g in np.unique(grp):
        pool = y_dev[grp_dev == g]
        out[grp == g] = float(np.maximum(pool - t, 0.0).mean()) if pool.size else np.nan
    return out


def financial_risk(inp: EvalInputs) -> dict[str, Any]:
    """Observed-versus-expected aggregate and excess accounting (descriptive)."""
    y = inp.y
    n = y.size
    grp = scoring.fixed_dollar_group(inp.y_prev, s5.PRIOR_YEAR_EDGES)
    grp_dev = scoring.fixed_dollar_group(inp.dev_y_prev, s5.PRIOR_YEAR_EDGES)
    models: dict[str, dict[str, Any]] = {}
    for cand in (s5.D2, s5.D1):
        d = inp.distributions[cand]
        models[cand] = {
            "mean": d.mean(),
            "exceed": lambda t, d=d: d.exceed_prob(np.full(n, t)),
            "excess": lambda t, d=d: d.expected_excess(np.full(n, t)),
        }
    b1_pool = {int(g): inp.dev_y[grp_dev == g] for g in np.unique(grp_dev)}
    b1_mean = np.array([b1_pool[int(g)].mean() for g in grp])
    models["B1_prior_year_group_empirical"] = {
        "mean": b1_mean,
        "exceed": lambda t: np.array(
            [float((b1_pool[int(g)] > t).mean()) for g in grp]
        ),
        "excess": lambda t: _group_empirical_excess(inp.dev_y, grp_dev, grp, t),
    }
    models["ols_expected_expenditure"] = {"mean": inp.mean["primary_ols"]}
    out: dict[str, Any] = {
        "note": "descriptive; observed/expected below 1 means the model overpredicts; one "
        "aggregate realization does not validate a portfolio 95/99 percent quantile; "
        "overlapping hypothetical portfolios are not independent validation; no "
        "household dependence or shock parameter is refit on the holdout",
        "models": {},
    }
    y_tot = float(y.sum())
    for name, m in models.items():
        mean = np.asarray(m["mean"], dtype=np.float64)
        entry: dict[str, Any] = {
            "aggregate": {
                "observed": y_tot,
                "expected": float(mean.sum()),
                "observed_over_expected": y_tot / float(mean.sum())
                if mean.sum() > 0
                else None,
                "relative_error_expected_vs_observed": (float(mean.sum()) - y_tot)
                / y_tot
                if y_tot > 0
                else None,
            },
            "attachments": {},
        }
        if "excess" in m:
            for t in spec.ATTACHMENTS:
                obs_excess = float(np.maximum(y - t, 0.0).sum())
                obs_retained = float(np.minimum(y, t).sum())
                ident = abs(obs_excess + obs_retained - y_tot) <= 1e-9 * max(y_tot, 1.0)
                exp_excess = float(np.nansum(m["excess"](t)))
                exp_events = float(np.nansum(m["exceed"](t)))
                n_events = int((y >= t).sum())
                entry["attachments"][f"{int(t)}"] = {
                    "exploratory": t == spec.EXPLORATORY_ATTACHMENT,
                    "observed_excess": obs_excess,
                    "expected_excess": exp_excess,
                    "observed_over_expected_excess": (
                        obs_excess / exp_excess if exp_excess > 0 else None
                    ),
                    "excess_status": "defined"
                    if exp_excess > 0
                    else "undefined_zero_expected_excess",
                    "observed_retained": obs_retained,
                    "expected_retained": float(mean.sum()) - exp_excess,
                    "retained_plus_excess_identity_holds": bool(ident),
                    "observed_event_count": _c(n_events),
                    "expected_event_count": exp_events
                    if n_events >= MIN_CELL
                    else None,
                    "event_frequency_observed": None
                    if 0 < n_events < MIN_CELL
                    else n_events / n,
                    "event_frequency_expected": exp_events / n,
                }
        out["models"][name] = entry
    return out


# --------------------------------------------------------------- calibration/subgroups
def _suppress_complementary(masks: Mapping[str, np.ndarray]) -> set[str]:
    """Labels to suppress: small groups, plus the smallest other if exactly one."""
    sizes = {k: int(m.sum()) for k, m in masks.items()}
    hidden = {k for k, s in sizes.items() if s < MIN_GROUP}
    if len(hidden) == 1 and len(sizes) > 1:
        rest = {k: s for k, s in sizes.items() if k not in hidden}
        hidden.add(min(rest, key=lambda k: (rest[k], k)))
    return hidden


def _group_stats(inp: EvalInputs, mask: np.ndarray, model: str) -> dict[str, Any]:
    pred = inp.mean[model][mask]
    y = inp.y[mask]
    mse = float(np.mean((y - pred) ** 2))
    return {
        "n_persons": int(mask.sum()),
        "mean_predicted": float(pred.mean()),
        "mean_observed": float(y.mean()),
        "observed_over_expected": float(y.sum() / pred.sum())
        if pred.sum() > 0
        else None,
        "mse": mse,
        "rmse": math.sqrt(mse),
    }


MAX_AUDIT_LEVELS: Final = 12


def audit_masks(inp: EvalInputs, var: str) -> dict[str, np.ndarray]:
    """Evaluation-only audit groups (valid levels plus missing); empty if too many."""
    vals, codes = inp.audit[var]
    ok = codes == 0
    levels = np.unique(vals[ok])
    if levels.size == 0 or levels.size > MAX_AUDIT_LEVELS:
        return {}
    out = {f"{var}={v:g}": ok & (vals == v) for v in levels}
    out[f"{var}=missing_or_structural"] = ~ok
    return {k: m for k, m in out.items() if m.any()}


def calibration_and_subgroups(inp: EvalInputs) -> dict[str, Any]:
    """Decile calibration (boundaries from holdout predictions alone) and groups.

    Group boundaries never use outcomes: deciles and quintiles come from the frozen
    predictions of the holdout persons themselves, prior-year groups use the fixed
    dollar edges.  Audit variables are evaluation-only.
    """
    out: dict[str, Any] = {
        "boundary_rule": "predicted-mean groups are formed from the holdout predictions "
        "alone (ties by ascending index); prior-year groups use fixed dollar edges; "
        "no outcome is used to choose any boundary",
        "decile_calibration": {
            name: scoring.calibration_table(inp.y, inp.mean[name])
            for name in ("primary_ols", "actuarial", "nonlinear")
        },
        "groups": {},
    }
    group_defs: dict[str, dict[str, np.ndarray]] = {}
    g = scoring.fixed_dollar_group(inp.y_prev, s5.PRIOR_YEAR_EDGES)
    labs = ["zero", "(0,500]", "(500,2000]", "(2000,10000]", ">10000"]
    group_defs["prior_year_expenditure"] = {
        labs[k]: g == k for k in range(5) if (g == k).any()
    }
    group_defs["predicted_mean_quintile"] = ev5._predicted_quintiles(
        inp.mean["primary_ols"]
    )
    group_defs["bc_primary_membership"] = {
        "in_bc": inp.in_bc,
        "not_in_bc": ~inp.in_bc,
    }
    for var in sorted(inp.audit):
        masks = audit_masks(inp, var)
        if masks:
            group_defs[f"audit:{var}"] = masks
    for gname, masks in group_defs.items():
        hidden = _suppress_complementary(masks)
        rows: dict[str, Any] = {}
        for lab, m in masks.items():
            if lab in hidden:
                rows[lab] = {"suppressed": True}
                continue
            rows[lab] = {
                model: _group_stats(inp, m, model)
                for model in ("primary_ols", "actuarial", "nonlinear")
            }
        out["groups"][gname] = rows
    out["claims"] = "no causal discrimination or regulatory-compliance claim is made"
    return out


# -------------------------------------------------------------------- weighted (BC)
def weighted_descriptive(inp: EvalInputs) -> dict[str, Any]:
    """Single-panel LONGWT weighted B/C summary (descriptive; no variance)."""
    res: dict[str, Any] = {
        "convention": "single confirmation panel: weights are LONGWT; the two-panel "
        "equal-weight pooling factor is NOT applied; descriptive only, no complex-survey "
        "variance is estimated",
        "models": {},
    }
    panel = np.full(inp.n, inp.label, dtype=object)
    for name in ("primary_ols", "actuarial", "nonlinear"):
        res["models"][name] = m4m.weighted_bc_evaluation(
            inp.y, inp.mean[name], panel, inp.weight, inp.in_bc
        )
    res["r7_sensitivity"] = {
        "n_persons": _c(int(inp.in_r7.sum())),
        "rmse_primary_ols": _rmse(inp.y[inp.in_r7], inp.mean["primary_ols"][inp.in_r7])
        if inp.in_r7.sum() >= MIN_CELL
        else None,
    }
    return res


def secondary_private_payment(inp: EvalInputs) -> dict[str, Any]:
    """Exploratory, descriptive only (decision D3); no private-payment model exists.

    Population: cohort A with ``PRVEVY1 == 1`` and an applicable ``TOTPRVY2``; never
    conditioned on second-year coverage.  Only the observed mean and the observed
    share of total expenditure are reported; no test and no confirmatory claim.
    """
    if inp.y_private is None or inp.in_secondary is None:
        return {"status": "not_requested"}
    m = np.asarray(inp.in_secondary, dtype=bool)
    n = int(m.sum())
    out: dict[str, Any] = {
        "role": "exploratory descriptive; no model, no hypothesis, no test",
        "population": "A and PRVEVY1==1 and applicable TOTPRVY2; zeros retained; "
        "not conditioned on second-year coverage",
        "n_persons": _c(n),
    }
    if n < MIN_CELL:
        out["status"] = "suppressed_small_cell"
        return out
    yp = inp.y_private[m]
    if not np.all(np.isfinite(yp)) or np.any(yp < 0):
        raise EvaluationError("secondary private-payment outcomes must be finite")
    w = inp.weight[m]
    out.update(
        status="reported",
        observed_mean_private_payment=float(yp.mean()),
        observed_mean_total_expenditure=float(inp.y[m].mean()),
        observed_private_share_of_total=float(yp.sum() / inp.y[m].sum())
        if inp.y[m].sum() > 0
        else None,
        longwt_weighted_mean_private_payment=float(np.average(yp, weights=w))
        if w.sum() > 0
        else None,
    )
    return out


# ----------------------------------------------------------------------------- driver
def evaluate_all(
    inp: EvalInputs,
    *,
    n_replicates: int,
    draws: int,
    robustness: bool = True,
) -> dict[str, Any]:
    """Every frozen evaluation; the result is audited for disclosure by the caller."""
    inp.validate()
    thr = thresholds(inp.dev_y)
    res: dict[str, Any] = {
        "cohort": {
            "n_eligible_persons": inp.n,
            "n_primary_bc_persons": _c(int(inp.in_bc.sum())),
            "n_r7_sensitivity_persons": _c(int(inp.in_r7.sum())),
        },
        "thresholds": thr,
        "mean_metrics": mean_metric_table(inp),
        "inference": hypothesis_inference(
            inp, n_replicates=n_replicates, robustness=robustness
        ),
        "high_cost_discrimination": high_cost_discrimination(inp, thr),
        "distributions": distribution_evaluation(
            inp,
            thr,
            draws=draws,
            audit_groups=(lambda v: audit_masks(inp, v)) if inp.audit else None,
        ),
        "financial_risk": financial_risk(inp),
        "calibration_and_subgroups": calibration_and_subgroups(inp),
        "weighted_descriptive": weighted_descriptive(inp),
        "secondary_private_payment": secondary_private_payment(inp),
    }
    return res


def disclosure_review(result: Mapping[str, Any]) -> list[str]:
    """Problems found by the frozen disclosure audit (empty = clean)."""
    return disclosure.audit_report(result)

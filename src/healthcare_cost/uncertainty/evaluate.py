"""Aggregate evaluation of Phase 5 units (executor layer; reads verified artifacts).

Person-level arrays (scores, quantiles, probabilities) exist only in memory; every
returned structure is an aggregate (cells below 11 persons or events suppressed, no
maxima, no quantile above the 99th percentile).  Pooled out-of-fold evaluation: each
evaluated person has exactly one prediction per candidate, produced by a model that never
saw that person's household.  Everything in a *selected* row is selection-affected where
a candidate was chosen with these folds; nested rows (calibrators chosen inside each
training partition) are honest out-of-fold evidence.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np

from healthcare_cost.modeling import cv
from healthcare_cost.modeling.data import ModelData
from healthcare_cost.uncertainty import nested, scoring, spec
from healthcare_cost.uncertainty.nested import PUnit
from healthcare_cost.uncertainty.store import UnitStore

MIN_GROUP: Final = 100
PANELS: Final = ("HC-244", "HC-252")
INTERVAL_BOUNDS: Final = {
    level: scoring.central_levels(level) for level in spec.INTERVAL_LEVELS
}
QUANTILE_NEEDED: Final = tuple(
    sorted(
        {
            *spec.QUANTILE_LEVELS,
            *spec.TAIL_LEVELS,
            *(b for pair in INTERVAL_BOUNDS.values() for b in pair),
        }
    )
)


def _key(level: float) -> str:
    return f"{level:.3f}"


@dataclass
class Collected:
    """Per-person aligned arrays of one scenario (memory only)."""

    scenario: str
    rows: np.ndarray
    y: np.ndarray
    panel: np.ndarray
    household: np.ndarray
    y_prev: np.ndarray
    in_bc: np.ndarray
    weight: np.ndarray
    fold: np.ndarray
    thresholds: dict[str, np.ndarray]  # label -> threshold of each person's fold
    events: dict[str, np.ndarray]
    cal: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    cal_choice: dict[str, list[str]] = field(default_factory=dict)
    cands: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    cand_status: dict[str, dict[str, Any]] = field(default_factory=dict)
    baselines: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    unit_records: list[dict[str, Any]] = field(default_factory=list)


def load_units(
    store: UnitStore, data: ModelData, scenario: str
) -> dict[str, dict[int, PUnit]]:
    scheme = spec.SCENARIOS[scenario]["fold_scheme"]
    out: dict[str, dict[int, PUnit]] = {n: {} for n in spec.units_for(scenario)}
    for s in cv.outer_splits(data, scheme):
        for name in out:
            out[name][s.outer] = store.load_unit(s.outer, name)  # verifies receipts
    return out


def _threshold_labels() -> list[str]:
    return [f"fixed_{int(t)}" for t in spec.HIGH_COST_THRESHOLDS] + ["training_p95"]


def collect(
    data: ModelData,
    scenario: str,
    units: Mapping[str, Mapping[int, PUnit]],
    *,
    log: Callable[[str], None] | None = None,
) -> Collected:
    scheme = spec.SCENARIOS[scenario]["fold_scheme"]
    splits = cv.outer_splits(data, scheme)
    rows = np.unique(np.concatenate([s.evaluation for s in splits]))
    n = rows.size
    pos_of = {s.outer: np.searchsorted(rows, s.evaluation) for s in splits}
    fold = np.full(n, -1, dtype=np.int64)
    thr = {lab: np.full(n, np.nan) for lab in _threshold_labels()}
    for s in splits:
        fold[pos_of[s.outer]] = s.outer
        for t in spec.HIGH_COST_THRESHOLDS:
            thr[f"fixed_{int(t)}"][pos_of[s.outer]] = t
        thr["training_p95"][pos_of[s.outer]] = float(
            np.quantile(data.y[s.train], spec.HIGH_COST_TRAINING_PERCENTILE)
        )
    y = data.y[rows]
    col = Collected(
        scenario=scenario,
        rows=rows,
        y=y,
        panel=data.panel[rows],
        household=data.household[rows],
        y_prev=data.y_prev[rows],
        in_bc=data.in_bc[rows],
        weight=data.weight[rows],
        fold=fold,
        thresholds=thr,
        events={lab: y >= v for lab, v in thr.items()},
    )
    for by_outer in units.values():
        for u in by_outer.values():
            col.unit_records.append(u.record())
    # ------------------------------------------------------------ calibration
    for name in [n for n in units if n.startswith("cal_")]:
        family = name.removeprefix("cal_")
        arrays = {
            k: np.full(n, np.nan) for k in ("base", *spec.CAL_CANDIDATES, "selected")
        }
        arrays_key = {"base": "base", "selected": "selected"}
        choices: list[str] = []
        for outer, u in units[name].items():
            if u.failed:
                continue
            p = pos_of[outer]
            for k in arrays:
                src = arrays_key.get(k, f"cal_{k}")
                arrays[k][p] = u.arrays[src]
            choices.append(u.summary["selected_calibrator"])
        col.cal[family] = arrays
        col.cal_choice[family] = choices
    # --------------------------------------------------------- distributions
    group_all = scoring.fixed_dollar_group(col.y_prev, spec.PRIOR_YEAR_EDGES)
    for cand in spec.DIST_CANDIDATES:
        name = f"dist_{cand}"
        arr = _empty_candidate(cand, n)
        failed_folds: list[int] = []
        for outer, u in units[name].items():
            if u.failed:
                failed_folds.append(outer)
                continue
            p = pos_of[outer]
            d = nested.distribution_from_unit(cand, u.arrays, u.summary)
            _fill_candidate(arr, cand, d, p, y[p], thr, group_all[p])
            if log:
                log(f"{scenario}/{cand} fold {outer}")
        col.cands[cand] = arr
        col.cand_status[cand] = {
            "failed_folds": sorted(failed_folds),
            "complete": not failed_folds,
        }
    col.baselines = _baselines(data, splits, pos_of, col, group_all)
    return col


def _empty_candidate(cand: str, n: int) -> dict[str, np.ndarray]:
    names = [f"q_{_key(q)}" for q in QUANTILE_NEEDED]
    if cand != spec.D4:
        names += ["mean", "p0", "crps", "logscore"]
        names += [f"exceed_{lab}" for lab in _threshold_labels()]
        names += [f"es_{_key(a)}" for a in spec.EXPECTED_SHORTFALL_LEVELS]
    return {k: np.full(n, np.nan) for k in names}


def _fill_candidate(
    arr: dict[str, np.ndarray],
    cand: str,
    d: Any,
    p: np.ndarray,
    y: np.ndarray,
    thr: Mapping[str, np.ndarray],
    group: np.ndarray,
) -> None:
    if cand == spec.D4:
        for q in QUANTILE_NEEDED:
            if any(np.isclose(q, lv) for lv in spec.QUANTILE_LEVELS):
                arr[f"q_{_key(q)}"][p] = d.at_level(q)
        return
    arr["mean"][p] = d.mean()
    arr["p0"][p] = d.p0
    arr["crps"][p] = d.crps(y)
    arr["logscore"][p] = d.log_score(y)
    for q in QUANTILE_NEEDED:
        arr[f"q_{_key(q)}"][p] = d.quantile(np.full(d.n, q))
    for lab in _threshold_labels():
        arr[f"exceed_{lab}"][p] = d.exceed_prob(thr[lab][p])
    for a in spec.EXPECTED_SHORTFALL_LEVELS:
        arr[f"es_{_key(a)}"][p] = d.expected_shortfall(a)


def _baselines(
    data: ModelData,
    splits: Sequence[cv.OuterSplit],
    pos_of: Mapping[int, np.ndarray],
    col: Collected,
    group_all: np.ndarray,
) -> dict[str, dict[str, np.ndarray]]:
    n = col.rows.size
    out: dict[str, dict[str, np.ndarray]] = {}
    for b in spec.BASELINES:
        keys = ["crps", "mean", "p_positive"]
        keys += [f"q_{_key(q)}" for q in QUANTILE_NEEDED]
        keys += [f"exceed_{lab}" for lab in _threshold_labels()]
        out[b] = {k: np.full(n, np.nan) for k in keys}
    full_group = scoring.fixed_dollar_group(data.y_prev, spec.PRIOR_YEAR_EDGES)
    for s in splits:
        p = pos_of[s.outer]
        y_tr = data.y[s.train]
        b0 = scoring.EmpiricalDistribution(y_tr)
        b1 = scoring.GroupedEmpirical(y_tr, full_group[s.train])
        g_ev = group_all[p]
        y_ev = col.y[p]
        for b_name, crps, mean, quant, exceed in (
            (
                spec.BASELINES[0],
                b0.crps(y_ev),
                np.full(p.size, b0.mean()),
                lambda q, p=p, b0=b0: np.full(p.size, b0.quantile(q)),
                lambda t, p=p, b0=b0: np.full(p.size, b0.exceed_prob(float(t[0]))),
            ),
            (
                spec.BASELINES[1],
                b1.crps(y_ev, g_ev),
                b1.mean(g_ev),
                lambda q, b1=b1, g_ev=g_ev: b1.quantile(q, g_ev),
                lambda t, b1=b1, g_ev=g_ev: b1.exceed_prob(float(t[0]), g_ev),
            ),
        ):
            out[b_name]["crps"][p] = crps
            out[b_name]["p_positive"][p] = exceed(np.zeros(p.size))
            out[b_name]["mean"][p] = mean
            for q in QUANTILE_NEEDED:
                out[b_name][f"q_{_key(q)}"][p] = quant(q)
            for lab in _threshold_labels():
                out[b_name][f"exceed_{lab}"][p] = exceed(col.thresholds[lab][p])
    return out


# ------------------------------------------------------------------- summaries
def _mask_groups(col: Collected) -> dict[str, dict[str, np.ndarray]]:
    groups: dict[str, dict[str, np.ndarray]] = {}
    groups["panel"] = {str(p): col.panel == p for p in PANELS if (col.panel == p).any()}
    g = scoring.fixed_dollar_group(col.y_prev, spec.PRIOR_YEAR_EDGES)
    labels = ["zero", "(0,500]", "(500,2000]", "(2000,10000]", ">10000"]
    groups["prior_year_expenditure"] = {
        labels[k]: g == k for k in range(len(labels)) if (g == k).any()
    }
    return groups


def _predicted_quintiles(center: np.ndarray) -> dict[str, np.ndarray]:
    ok = np.isfinite(center)
    order = np.lexsort((np.arange(center.size), np.where(ok, center, np.inf)))
    out: dict[str, np.ndarray] = {}
    k = spec.COVERAGE_GROUP_QUANTILES
    n_ok = int(ok.sum())
    for j, idx in enumerate(np.array_split(order[:n_ok], k), start=1):
        m = np.zeros(center.size, dtype=bool)
        m[idx] = True
        out[f"predicted_quintile_{j}"] = m
    return out


def _complete(col: Collected, cands: Sequence[str]) -> np.ndarray:
    m = np.ones(col.rows.size, dtype=bool)
    for c in cands:
        a = col.cands[c]
        m &= np.isfinite(a["q_0.500"])
    return m


def _interval_levels(cand: str) -> tuple[float, ...]:
    return (
        spec.INTERVAL_LEVELS_QUANTILE_MODEL if cand == spec.D4 else spec.INTERVAL_LEVELS
    )


def _suppress_group(mask: np.ndarray, value: Any) -> Any:
    return value if int(mask.sum()) >= MIN_GROUP else {"suppressed": True}


def evaluate_scenario(
    col: Collected,
    data: ModelData,
    *,
    draws: int = spec.BOOTSTRAP_DRAWS,
    audit_groups: Callable[[str], dict[str, np.ndarray]] | None = None,
    audit_variables: Sequence[str] = (),
) -> dict[str, Any]:
    """Aggregate result tree of one scenario."""
    res: dict[str, Any] = {
        "scenario": col.scenario,
        "n_evaluated": int(col.rows.size),
        "evaluated_by_panel": {
            str(p): int((col.panel == p).sum())
            for p in PANELS
            if (col.panel == p).any()
        },
        "outer_folds": sorted({int(f) for f in col.fold}),
        "units": _unit_status(col),
        "candidate_status": col.cand_status,
        "mean_calibration": _mean_calibration(col),
        "distribution_scores": _distribution_scores(col, draws),
        "positive_probability": _positive_probability(col),
        "intervals": _intervals(col, audit_groups, audit_variables),
        "quantiles": _quantile_scores(col),
        "high_cost": _high_cost(col),
        "tail_risk": _tail_risk(col),
    }
    return res


def _unit_status(col: Collected) -> dict[str, Any]:
    failed = [
        {"unit": r["unit"], "outer": r["outer"], "reason": r["failure_reason"]}
        for r in col.unit_records
        if r["failed"]
    ]
    by_fold: dict[str, list[dict[str, Any]]] = {}
    for r in sorted(col.unit_records, key=lambda r: (r["unit"], r["outer"])):
        if r["unit"].startswith("dist_") and not r["failed"]:
            by_fold.setdefault(r["unit"].removeprefix("dist_"), []).append(
                {
                    "scalars": r.get("scalars", {}),
                    "configuration": r.get("carried_forward_configuration")
                    or r.get("selected"),
                }
            )
    return {
        "units_total": len(col.unit_records),
        "units_failed": len(failed),
        "failed": failed,
        "distribution_parameters_by_fold": by_fold,
        "model_fits": sum(r["n_model_fits"] for r in col.unit_records),
        "compute_seconds": round(sum(r["seconds"] for r in col.unit_records), 1),
    }


def _by_panel(
    col: Collected, fn: Callable[[np.ndarray], Any], ok: np.ndarray | None = None
) -> dict[str, Any]:
    """Pooled and per-panel values of ``fn(mask)``; ``mask`` already excludes ``~ok``."""
    base = np.ones(col.rows.size, dtype=bool) if ok is None else ok
    out: dict[str, Any] = {"pooled": fn(base) if base.any() else None}
    for p in PANELS:
        m = (col.panel == p) & base
        if m.any():
            out[p] = fn(m)
    return out


def _mean_calibration(col: Collected) -> dict[str, Any]:
    out: dict[str, Any] = {"families": {}}
    for family, arrays in col.cal.items():
        ok = np.isfinite(arrays["base"])
        if not ok.any():
            out["families"][family] = {"status": "no completed folds"}
            continue
        fam: dict[str, Any] = {
            "n_evaluated": int(ok.sum()),
            "selected_calibrator_by_fold": col.cal_choice[family],
            "candidates": {},
        }
        for k in ("base", *spec.CAL_CANDIDATES, "selected"):
            fam["candidates"][k] = _by_panel(
                col,
                lambda m, k=k, arrays=arrays: scoring.mean_metrics(
                    col.y[m], arrays[k][m]
                ),
                ok,
            )
        fam["decile_calibration_identity"] = scoring.calibration_table(
            col.y[ok], arrays["base"][ok]
        )
        fam["decile_calibration_selected"] = scoring.calibration_table(
            col.y[ok], arrays["selected"][ok]
        )
        out["families"][family] = fam
    if "ols" in col.cal and "ridge" in col.cal:
        a, b = col.cal["ols"]["base"], col.cal["ridge"]["base"]
        ok = np.isfinite(a) & np.isfinite(b)
        out["ols_versus_ridge"] = {
            "n": int(ok.sum()),
            "ols": scoring.mean_metrics(col.y[ok], a[ok]),
            "ridge": scoring.mean_metrics(col.y[ok], b[ok]),
            "rms_prediction_difference": float(np.sqrt(np.mean((a[ok] - b[ok]) ** 2))),
            "note": "ridge is an approved additional stabilized candidate; honest nested out-of-fold comparison of configurations chosen inside each training partition",
        }
    return out


def _paired(
    col: Collected, a: np.ndarray, b: np.ndarray, draws: int
) -> dict[str, float]:
    ok = np.isfinite(a) & np.isfinite(b)
    return scoring.household_bootstrap_difference(
        a[ok], b[ok], col.household[ok], draws=draws, seed=spec.BOOTSTRAP_SEED
    )


def _distribution_scores(col: Collected, draws: int) -> dict[str, Any]:
    out: dict[str, Any] = {
        "candidates": {},
        "baselines": {},
        "paired_crps_differences": {},
    }
    complete = [
        c for c in spec.COMPLETE_DISTRIBUTIONS if col.cand_status[c]["complete"]
    ]
    for c in spec.COMPLETE_DISTRIBUTIONS:
        a = col.cands[c]
        ok = np.isfinite(a["crps"])
        if not ok.any():
            out["candidates"][c] = {"status": "no completed folds"}
            continue
        out["candidates"][c] = {
            "n_evaluated": int(ok.sum()),
            "complete": col.cand_status[c]["complete"],
            "crps": _by_panel(col, lambda m, a=a: float(a["crps"][m].mean()), ok),
            "log_score": _by_panel(
                col, lambda m, a=a: float(a["logscore"][m].mean()), ok
            ),
            "mean_prediction_metrics": _by_panel(
                col, lambda m, a=a: scoring.mean_metrics(col.y[m], a["mean"][m]), ok
            ),
            "mean_p_zero": float(np.nanmean(a["p0"])),
        }
    for b in spec.BASELINES:
        out["baselines"][b] = {
            "crps": _by_panel(
                col, lambda m, b=b: float(col.baselines[b]["crps"][m].mean())
            ),
            "mean_prediction_metrics": scoring.mean_metrics(
                col.y, col.baselines[b]["mean"]
            ),
        }
    items: dict[str, np.ndarray] = {
        c: col.cands[c]["crps"] for c in spec.COMPLETE_DISTRIBUTIONS
    }
    items.update({b: col.baselines[b]["crps"] for b in spec.BASELINES})
    pairs: list[tuple[str, str]] = [
        (c, b) for c in complete for b in spec.BASELINES
    ] + [(x, y_) for i, x in enumerate(complete) for y_ in complete[i + 1 :]]
    for x, y_ in pairs:
        out["paired_crps_differences"][f"{x} minus {y_}"] = _paired(
            col, items[x], items[y_], draws
        )
    out["paired_crps_differences_note"] = (
        "negative = first has the lower (better) CRPS; paired household resampling, "
        "descriptive only; comparisons among candidates are selection-affected once one is chosen"
    )
    return out


def _positive_probability(col: Collected) -> dict[str, Any]:
    out: dict[str, Any] = {
        "definition": "P(Y>0|x) = 1 - P(Y=0|x); event is a positive outcome",
        "candidates": {},
    }
    event = col.y > 0
    sources: dict[str, np.ndarray] = {
        c: 1.0 - col.cands[c]["p0"] for c in spec.COMPLETE_DISTRIBUTIONS
    }
    sources.update({b: col.baselines[b]["p_positive"] for b in spec.BASELINES})
    for name, p in sources.items():
        ok = np.isfinite(p)
        if not ok.any():
            continue
        out["candidates"][name] = {
            "scores": _by_panel(
                col,
                lambda m, p=p, event=event: scoring.binary_scores(event[m], p[m]),
                ok,
            ),
            "reliability": scoring.reliability(event[ok], p[ok]),
        }
    return out


def _intervals(
    col: Collected,
    audit_groups: Callable[[str], dict[str, np.ndarray]] | None,
    audit_variables: Sequence[str],
) -> dict[str, Any]:
    groups = _mask_groups(col)
    out: dict[str, Any] = {"levels": list(spec.INTERVAL_LEVELS), "candidates": {}}
    sources: dict[str, dict[str, np.ndarray]] = {
        c: col.cands[c] for c in spec.DIST_CANDIDATES
    }
    sources.update({b: col.baselines[b] for b in spec.BASELINES})
    for name, a in sources.items():
        center = (
            a["mean"] if "mean" in a and np.isfinite(a["mean"]).any() else a["q_0.500"]
        )
        levels = (
            spec.INTERVAL_LEVELS_QUANTILE_MODEL
            if name == spec.D4
            else spec.INTERVAL_LEVELS
        )
        ok_all = np.isfinite(a["q_0.500"])
        if not ok_all.any():
            continue
        cand: dict[str, Any] = {"marginal": {}, "by_group": {}}
        for level in levels:
            lo_l, hi_l = INTERVAL_BOUNDS[level]
            lo, hi = a[f"q_{_key(lo_l)}"], a[f"q_{_key(hi_l)}"]
            ok = ok_all & np.isfinite(lo) & np.isfinite(hi)
            cand["marginal"][_key(level)] = _by_panel(
                col,
                lambda m, lo=lo, hi=hi, level=level: scoring.interval_summary(
                    col.y[m], lo[m], hi[m], 1.0 - level
                ),
                ok,
            )
            gout: dict[str, Any] = {}
            all_groups = dict(groups)
            if np.unique(center[np.isfinite(center)]).size > 1:
                all_groups["predicted_mean_quintile"] = _predicted_quintiles(center)
            if audit_groups is not None:
                for var in audit_variables:
                    all_groups[f"audit:{var}"] = audit_groups(var)
            for gname, gm in all_groups.items():
                rows: dict[str, Any] = {}
                for lab, mask in gm.items():
                    mk = mask & ok
                    if int(mk.sum()) < MIN_GROUP:
                        rows[lab] = {"suppressed": True}
                        continue
                    s = scoring.interval_summary(col.y[mk], lo[mk], hi[mk], 1.0 - level)
                    n_out = round((1.0 - s["coverage"]) * mk.sum())
                    hidden = bool(
                        n_out < scoring.MIN_CELL or mk.sum() - n_out < scoring.MIN_CELL
                    )
                    rows[lab] = {
                        "n": int(mk.sum()),
                        "coverage": None if hidden else s["coverage"],
                        "coverage_suppressed_small_miss_count": hidden,
                        "mean_width": s["mean_width"],
                    }
                gout[gname] = rows
            cand["by_group"][_key(level)] = gout
        out["candidates"][name] = cand
    return out


def _quantile_scores(col: Collected) -> dict[str, Any]:
    out: dict[str, Any] = {"levels": list(spec.QUANTILE_LEVELS), "candidates": {}}
    sources: dict[str, dict[str, np.ndarray]] = {
        c: col.cands[c] for c in spec.DIST_CANDIDATES
    }
    sources.update({b: col.baselines[b] for b in spec.BASELINES})
    for name, a in sources.items():
        rows: dict[str, Any] = {}
        for q in spec.QUANTILE_LEVELS:
            v = a[f"q_{_key(q)}"]
            ok = np.isfinite(v)
            if not ok.any():
                continue
            rows[_key(q)] = {
                "pinball": _by_panel(
                    col,
                    lambda m, v=v, q=q: float(
                        scoring.pinball(col.y[m], v[m], q).mean()
                    ),
                    ok,
                ),
                "exceedance_rate": float((col.y[ok] > v[ok]).mean()),
                "nominal_exceedance_rate": 1.0 - q,
            }
        if rows:
            out["candidates"][name] = rows
    return out


def _high_cost(col: Collected) -> dict[str, Any]:
    out: dict[str, Any] = {
        "thresholds": {},
        "note": "event Y >= t; per-fold training 95th percentile for 'training_p95'",
    }
    mean_rank: dict[str, np.ndarray] = {
        "ols_prediction": col.cal.get("ols", {}).get(
            "base", np.full(col.rows.size, np.nan)
        ),
        "prior_year_expenditure": col.y_prev.astype(np.float64),
    }
    for lab in _threshold_labels():
        event = col.events[lab]
        per: dict[str, Any] = {
            "threshold_dollars": float(np.nanmean(col.thresholds[lab])),
            "prevalence": float(event.mean())
            if int(event.sum()) >= scoring.MIN_CELL
            else None,
            "n_events": int(event.sum())
            if int(event.sum()) >= scoring.MIN_CELL
            else None,
            "ties_at_threshold": scoring.suppress(
                int((col.y == col.thresholds[lab]).sum()),
                int((col.y == col.thresholds[lab]).sum()),
            )
            if int((col.y == col.thresholds[lab]).sum()) != 0
            else 0,
            "candidates": {},
        }
        sources: dict[str, dict[str, np.ndarray]] = {
            c: col.cands[c] for c in spec.COMPLETE_DISTRIBUTIONS
        }
        sources.update({b: col.baselines[b] for b in spec.BASELINES})
        for name, a in sources.items():
            p = a[f"exceed_{lab}"]
            ok = np.isfinite(p)
            if not ok.any():
                continue
            per["candidates"][name] = {
                "scores": _by_panel(
                    col,
                    lambda m, p=p, event=event: scoring.binary_scores(event[m], p[m]),
                    ok,
                ),
                "reliability": scoring.reliability(event[ok], p[ok]),
                "capacity": scoring.capacity_metrics(
                    event[ok], p[ok], spec.CAPACITY_FRACTIONS
                ),
            }
        per["discrimination_baselines"] = {}
        for name, score in mean_rank.items():
            ok = np.isfinite(score)
            if ok.any() and 0 < int(event[ok].sum()) < ok.sum():
                bs = scoring.binary_scores(
                    event[ok], np.clip(score[ok] / (score[ok].max() + 1.0), 0, 1)
                )
                per["discrimination_baselines"][name] = {
                    "roc_auc": bs["roc_auc"],
                    "average_precision": bs["average_precision"],
                    "capacity": scoring.capacity_metrics(
                        event[ok], score[ok], spec.CAPACITY_FRACTIONS
                    ),
                }
        out["thresholds"][lab] = per
    return out


def _tail_risk(col: Collected) -> dict[str, Any]:
    out: dict[str, Any] = {
        "definition": "individual conditional ES (integrated-quantile); never summed to an aggregate",
        "candidates": {},
    }
    for c in spec.COMPLETE_DISTRIBUTIONS:
        a = col.cands[c]
        rows: dict[str, Any] = {}
        for lev in spec.EXPECTED_SHORTFALL_LEVELS:
            q, es = a[f"q_{_key(lev)}"], a[f"es_{_key(lev)}"]
            ok = np.isfinite(q) & np.isfinite(es)
            if not ok.any():
                continue
            rows[_key(lev)] = _by_panel(
                col,
                lambda m, q=q, es=es, lev=lev: scoring.excess_calibration(
                    col.y[m], q[m], es[m], lev
                ),
                ok,
            )
            # excess calibration by predicted-risk tercile (cells >= 100)
            order = np.argsort(np.where(ok, es, -np.inf))[::-1][: int(ok.sum())]
            thirds = np.array_split(order, 3)
            rows[_key(lev)]["by_predicted_es_tercile"] = [
                scoring.excess_calibration(col.y[t], q[t], es[t], lev)
                for t in thirds
                if t.size >= MIN_GROUP
            ]
        out["candidates"][c] = rows
    return out


# ------------------------------------------------------------- weighted (descriptive)
def weighted_descriptive(col: Collected) -> dict[str, Any]:
    """Survey-weighted descriptive summaries on the amended B/C population.

    Equal-panel weighting: weights are normalised within each panel, panel summaries
    averaged.  Evaluation only (no refit); not a complex-survey variance estimate.
    """
    m = col.in_bc & (col.weight > 0)
    out: dict[str, Any] = {
        "population": "amended B/C (cohort A with ALL5RDS == 1 and positive longitudinal weight)",
        "n": int(m.sum()),
        "weighting": "equal-panel; weights normalised within panel; descriptive only",
        "candidates": {},
    }

    def wmean(v: np.ndarray) -> float | None:
        vals = []
        for p in PANELS:
            mm = m & (col.panel == p) & np.isfinite(v)
            if mm.sum() == 0:
                continue
            w = col.weight[mm]
            vals.append(float(np.sum(w * v[mm]) / np.sum(w)))
        return float(np.mean(vals)) if vals else None

    for c in spec.COMPLETE_DISTRIBUTIONS:
        a = col.cands[c]
        out["candidates"][c] = {
            "weighted_crps": wmean(a["crps"]),
            "unweighted_crps_same_population": float(np.nanmean(a["crps"][m])),
            "weighted_coverage": {
                _key(level): wmean(
                    (
                        (col.y >= a[f"q_{_key(INTERVAL_BOUNDS[level][0])}"])
                        & (col.y <= a[f"q_{_key(INTERVAL_BOUNDS[level][1])}"])
                    ).astype(np.float64)
                )
                for level in spec.INTERVAL_LEVELS
            },
            "weighted_positive_probability_brier": wmean(
                ((1.0 - a["p0"]) - (col.y > 0)) ** 2
            ),
        }
    for b in spec.BASELINES:
        out["candidates"][b] = {"weighted_crps": wmean(col.baselines[b]["crps"])}
    return out


# -------------------------------------------------------------- full development
def full_development_summary(
    data: ModelData, units: Mapping[str, Mapping[int, PUnit]]
) -> dict[str, Any]:
    """Selected full-development candidates (in-sample refit; never evidence)."""
    outer = spec_outer()
    out: dict[str, Any] = {
        "status": "full-development refit on every development row; in-sample quantities describe fit, not prediction, and are not evidence of performance",
        "training_95th_percentile_dollars": float(
            np.quantile(data.y, spec.HIGH_COST_TRAINING_PERCENTILE)
        ),
        "n_development_rows": data.n,
        "mean_calibration": {},
        "distributions": {},
    }
    for name, by_outer in units.items():
        u = by_outer[outer]
        if u.failed:
            out[("mean_calibration" if name.startswith("cal_") else "distributions")][
                name
            ] = {"failed": u.failure_reason}
            continue
        if name.startswith("cal_"):
            out["mean_calibration"][name.removeprefix("cal_")] = {
                "phase4_selected_configuration": u.summary[
                    "phase4_selected_configuration"
                ],
                "selected_calibrator": u.summary["selected_calibrator"],
                "calibrator_parameters": u.summary["calibrator_parameters"][
                    u.summary["selected_calibrator"]
                ],
                "cv_scores": u.summary["cv_scores"],
                "cross_fit_reproduces_phase4_selection_score": u.summary[
                    "cross_fit_reproduces_phase4_selection_score"
                ],
            }
        else:
            cand = name.removeprefix("dist_")
            d = nested.distribution_from_unit(cand, u.arrays, u.summary)
            entry: dict[str, Any] = {
                k: v
                for k, v in u.summary.items()
                if k
                in (
                    "carried_forward_configuration",
                    "scalars",
                    "selected",
                    "selection_scores_mean_crps",
                    "selection_scores_mean_pinball",
                    "diagnostics",
                    "carried_forward_configuration_for_logistic_part",
                )
            }
            if cand != spec.D4:
                entry["in_sample_mean_crps"] = float(np.mean(d.crps(data.y)))
                entry["mean_p_zero"] = float(d.p0.mean())
                entry["in_sample_marked"] = "in-sample"
            out["distributions"][cand] = entry
    return out


def spec_outer() -> int:
    from healthcare_cost.modeling import spec as m4

    return m4.FULL_DEVELOPMENT_OUTER

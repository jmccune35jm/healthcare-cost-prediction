"""Orchestration of the aggregate development evaluation (Phase 4B executor layer).

``evaluate_run`` reads the verified checkpoints of a run (never refits, never changes a
grid, fold, roster or objective) and returns a JSON-ready, aggregate-only result tree:
primary results, hypotheses, diagnostics, sensitivities, fairness, interpretability and
the full-development selection record.  Checksums of every consumed unit are verified
on load (``ArtifactStore.verify_unit``).
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np

from healthcare_cost.analysis import disclosure
from healthcare_cost.modeling import (
    assemble,
    cv,
    evaluation,
    execute,
    guard,
    loader,
    metrics,
    runner,
    spec,
)
from healthcare_cost.modeling.artifacts import ArtifactStore
from healthcare_cost.modeling.assemble import PredictionSet
from healthcare_cost.modeling.data import ModelData

MIN_GROUP: Final = 100  # fairness groups smaller than this are suppressed
TOP_VARIABLES: Final = 10


# ------------------------------------------------------------------ loading
def scenario_available(
    root: Path, run_id: str, data: ModelData, sc: Mapping[str, Any], registry: Any
) -> bool:
    ctx, _cols, fams = execute.scenario_context(root, data, sc, registry)
    store = ArtifactStore(execute.run_directory(root, run_id), sc["name"], ctx)
    return all(
        store.has_receipt(o, f)
        for o, f in runner.unit_order(data, sc["fold_scheme"], fams)
    )


def load_scenario(
    root: Path,
    run_id: str,
    data: ModelData,
    sc: Mapping[str, Any],
    registry: Any,
    roster_excluding: Sequence[str] = (),
) -> tuple[runner.ScenarioPredictions, dict[str, dict[int, cv.UnitResult]], ModelData]:
    view = execute.nominal_view(data) if sc["name"] == "nominal_dollars" else data
    ctx, _cols, fams = execute.scenario_context(root, view, sc, registry)
    store = ArtifactStore(execute.run_directory(root, run_id), sc["name"], ctx)
    units = runner.load_units(store, view, sc["fold_scheme"], fams)
    execute.validate_units(units)
    sp = runner.assemble_scenario(
        view,
        scenario=sc["name"],
        scheme=sc["fold_scheme"],
        units=units,
        roster_excluding=roster_excluding,
    )
    return sp, units, view


# ----------------------------------------------------------------- fairness
def _audit_groups(data: ModelData, var: str) -> dict[str, np.ndarray]:
    vals = data.audit[var].to_numpy(np.float64)
    codes = data.audit_codes[var].to_numpy(np.int64)
    groups: dict[str, np.ndarray] = {}
    for v in sorted({float(x) for x in vals[np.isfinite(vals)]}):
        groups[f"value_{v:g}"] = (codes == 0) & (vals == v)
    for c in sorted({int(x) for x in codes if x != 0}):
        groups[f"reserved_code_{c}"] = codes == c
    return groups


def fairness_block(
    data: ModelData, sets: Mapping[str, PredictionSet]
) -> dict[str, Any]:
    """Aggregate group-level performance on audit-only variables (never model inputs)."""
    if data.audit is None or data.audit_codes is None:
        return {"status": "no audit table supplied"}
    out: dict[str, Any] = {
        "policy": "audit-only variables; aggregate evaluation of stored out-of-fold "
        f"predictions; groups below {MIN_GROUP} persons are suppressed; no claim of "
        "discrimination, causality or regulatory compliance",
        "variables": {},
    }
    for var in data.audit.columns:
        groups = _audit_groups(data, var)
        var_out: dict[str, Any] = {}
        for name, ps in sets.items():
            if not ps.complete:
                continue
            m = ps.evaluated
            y, p = data.y[m], ps.pred[m]
            k5 = metrics.top_fraction_count(p.size, 0.05, "ceil")
            flagged = np.zeros(p.size, dtype=bool)
            flagged[assemble_order(p)[:k5]] = True
            actual = np.zeros(p.size, dtype=bool)
            actual[assemble_order(y)[:k5]] = True
            rows: dict[str, Any] = {}
            for g, mask_all in groups.items():
                mask = mask_all[m]
                n = int(mask.sum())
                if n < MIN_GROUP:
                    rows[g] = {"n": None, "suppressed": True}
                    continue
                e = p[mask] - y[mask]
                rows[g] = {
                    "n": n,
                    "share_of_population": n / p.size,
                    "rmse": float(np.sqrt((e**2).mean())),
                    "mae": float(np.abs(e).mean()),
                    "mean_signed_error": float(e.mean()),
                    "observed_over_expected": float(y[mask].sum() / p[mask].sum())
                    if p[mask].sum() > 0
                    else None,
                    "mean_observed": float(y[mask].mean()),
                    "share_of_group_in_predicted_top_5pct": float(flagged[mask].mean()),
                    "share_of_group_in_observed_top_5pct": float(actual[mask].mean()),
                }
            var_out[name] = rows
        out["variables"][var] = var_out
    return out


def assemble_order(score: np.ndarray) -> np.ndarray:
    """Descending score, ties by ascending original index (the frozen convention)."""
    return np.lexsort((np.arange(score.size), -score))


# ----------------------------------------------------------- interpretability
def _base_variable(column: str) -> str:
    return column.split("__", 1)[0].split("=", 1)[0]


def _fold_vectors(
    units: Mapping[int, cv.UnitResult], key: str
) -> list[tuple[list[str], np.ndarray]]:
    out = []
    for _outer, u in sorted(units.items()):
        if u.failed:
            continue
        names = u.diagnostics["preprocessing_outer_refit"]["final_column_names"]
        vec = u.diagnostics["fit"].get(key)
        if vec is None or len(vec) != len(names):
            continue
        out.append((list(names), np.asarray(vec, dtype=np.float64)))
    return out


def _by_variable(
    names: Sequence[str], values: np.ndarray, absolute: bool
) -> dict[str, float]:
    acc: dict[str, float] = defaultdict(float)
    for n, v in zip(names, values, strict=True):
        acc[_base_variable(n)] += abs(float(v)) if absolute else float(v)
    return dict(acc)


def _rank_stability(per_fold: Sequence[Mapping[str, float]]) -> float | None:
    """Mean pairwise Spearman correlation of variable magnitudes across folds."""
    from scipy import stats

    if len(per_fold) < 2:
        return None
    keys = sorted(set().union(*[set(d) for d in per_fold]))
    mat = np.array([[d.get(k, 0.0) for k in keys] for d in per_fold])
    cors = []
    for i in range(len(per_fold)):
        for j in range(i + 1, len(per_fold)):
            if np.ptp(mat[i]) > 0 and np.ptp(mat[j]) > 0:
                cors.append(float(stats.spearmanr(mat[i], mat[j]).statistic))
    return float(np.mean(cors)) if cors else None


def _importance_summary(
    vectors: Sequence[tuple[list[str], np.ndarray]], *, absolute: bool
) -> dict[str, Any]:
    per_fold = [_by_variable(n, v, absolute) for n, v in vectors]
    if not per_fold:
        return {"available": False}
    keys = sorted(set().union(*[set(d) for d in per_fold]))
    mean = {k: float(np.mean([d.get(k, 0.0) for d in per_fold])) for k in keys}
    top = sorted(mean, key=lambda k: -mean[k])[:TOP_VARIABLES]
    top_sets = [set(sorted(d, key=lambda k: -d[k])[:TOP_VARIABLES]) for d in per_fold]
    share_in_all = len(set.intersection(*top_sets)) / TOP_VARIABLES
    return {
        "available": True,
        "folds_used": len(per_fold),
        "top_variables_mean_magnitude": [
            {"variable": k, "mean_magnitude": mean[k]} for k in top
        ],
        "mean_pairwise_rank_correlation_across_folds": _rank_stability(per_fold),
        "share_of_top10_present_in_every_fold": share_in_all,
    }


def interpretability_block(
    units: Mapping[str, Mapping[int, cv.UnitResult]],
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "policy": "descriptive model diagnostics; never used for feature selection; no "
        "causal interpretation; coefficients are on standardized inputs",
    }
    for fam in ("ols", "ridge", "tweedie"):
        if fam not in units:
            continue
        vecs = _fold_vectors(units[fam], "coef")
        entry = _importance_summary(vecs, absolute=True)
        if vecs:
            sign_consistent = []
            names0 = [set(n) for n, _ in vecs]
            common = sorted(set.intersection(*names0))
            index = [{n: i for i, n in enumerate(nm)} for nm, _ in vecs]
            for c in common:
                vals = np.array(
                    [v[idx[c]] for (_, v), idx in zip(vecs, index, strict=True)]
                )
                sign_consistent.append(bool(np.all(vals > 0) or np.all(vals < 0)))
            entry["share_of_common_columns_with_constant_sign_across_folds"] = (
                float(np.mean(sign_consistent)) if sign_consistent else None
            )
        out[fam] = entry
    if "ols" in units:
        ols_diag = [
            u.diagnostics["fit"]
            for _o, u in sorted(units["ols"].items())
            if not u.failed
        ]
        out["ols"]["design_rank_and_conditioning"] = {
            "rank_deficient_folds": int(sum(d["rank_deficient"] for d in ols_diag)),
            "design_columns_by_fold": [d["n_design_columns"] for d in ols_diag],
            "rank_by_fold": [d["rank"] for d in ols_diag],
            "condition_number_by_fold": [d["condition_number"] for d in ols_diag],
        }
    if "ridge" in units and "ols" in units:
        ratios = []
        for (_o, uo), (_r, ur) in zip(
            sorted(units["ols"].items()), sorted(units["ridge"].items()), strict=True
        ):
            if uo.failed or ur.failed:
                continue
            bo = np.asarray(uo.diagnostics["fit"]["coef"])
            br = np.asarray(ur.diagnostics["fit"]["coef"])
            if bo.shape == br.shape and np.linalg.norm(bo) > 0:
                ratios.append(float(np.linalg.norm(br) / np.linalg.norm(bo)))
        out["ridge"]["coefficient_norm_ratio_ridge_over_ols_by_fold"] = ratios
        out["ridge"]["selected_alpha_by_fold"] = {
            str(o): u.selected for o, u in sorted(units["ridge"].items())
        }
    if "tweedie" in units:
        out["tweedie"]["solver_iterations_by_fold"] = [
            u.diagnostics["fit"].get("n_iter")
            for _o, u in sorted(units["tweedie"].items())
            if not u.failed
        ]
        out["tweedie"]["selected_by_fold"] = {
            str(o): u.selected for o, u in sorted(units["tweedie"].items())
        }
    if "two_part" in units:
        out["two_part"] = {
            "logistic_part": _importance_summary(
                _fold_vectors(units["two_part"], "coef_logistic"), absolute=True
            ),
            "gamma_part": _importance_summary(
                _fold_vectors(units["two_part"], "coef_gamma"), absolute=True
            ),
            "selected_by_fold": {
                str(o): u.selected for o, u in sorted(units["two_part"].items())
            },
        }
    if "rf" in units:
        out["rf"] = _importance_summary(
            _fold_vectors(units["rf"], "impurity_importance"), absolute=False
        )
        out["rf"]["kind"] = (
            "impurity-based importance of the selected refit, aggregated over the "
            "columns of each original variable; biased toward continuous and "
            "high-cardinality inputs; not a measure of predictive contribution"
        )
    out["permutation_importance"] = {
        "status": "deferred",
        "reason": "optional and bounded by the planning budget; impurity importances "
        "and coefficient diagnostics are reported instead; no importance is used for "
        "feature selection",
    }
    return out


# --------------------------------------------------------------- sensitivities
SENSITIVITY_ROLES: Final = {
    "h1_no_prior_year": "H1 reduced-policy comparator (35 variables); traditional roster",
    "demographic_ablation": "demographic ablation (51 variables); restricted roster (no RF)",
    "psu_grouped": "PSU-grouped outer and inner folds; restricted roster (no RF)",
    "panel26_to_panel27": "Panel 26 -> Panel 27; full roster; all decisions on Panel 26",
    "demographic_sensitivity": "socioeconomic policy; restricted roster (no RF)",
    "condition_flag_sensitivity": "condition-flag policy; restricted roster (no RF); "
    "annual condition-flag information timing unresolved",
    "nominal_dollars": "nominal dollars; restricted roster (no RF); not comparable in level",
}


def _procedure_summary(
    data: ModelData, ps: PredictionSet, rows: np.ndarray | None = None
) -> dict[str, Any]:
    if not ps.complete:
        return {"complete": False, "reason": ps.incomplete_reason}
    m = ps.evaluated if rows is None else (ps.evaluated & rows)
    y, p, pan = data.y[m], ps.pred[m], data.panel[m]
    mse_p = metrics.mse_by_panel(y, p, pan)
    return {
        "complete": True,
        "n": int(m.sum()),
        "rmse": metrics.person_pooled_rmse(y, p),
        "mae": float(np.abs(p - y).mean()),
        "bias": float((p - y).mean()),
        "observed_over_expected": float(y.sum() / p.sum()) if p.sum() > 0 else None,
        "spearman": metrics.spearman(y, p),
        "capture_top_5pct": metrics.capture_share(y, p, 0.05),
        "equal_panel_rmse": metrics.equal_panel_rmse(mse_p),
        "panel_rmse": {k: math.sqrt(v) for k, v in mse_p.items()},
        "normalized_rmse_over_mean_observed": metrics.person_pooled_rmse(y, p)
        / float(y.mean())
        if y.mean() > 0
        else None,
    }


def sensitivity_block(
    name: str,
    data: ModelData,
    sp: runner.ScenarioPredictions,
    units: Mapping[str, Mapping[int, cv.UnitResult]],
    primary_full: runner.ScenarioPredictions,
    primary_restricted: runner.ScenarioPredictions,
) -> dict[str, Any]:
    restricted = name in spec.RESTRICTED_ROSTER_SCENARIOS
    comparator = primary_restricted if restricted else primary_full
    out: dict[str, Any] = {
        "scenario": name,
        "role": SENSITIVITY_ROLES.get(name, name),
        "roster": "restricted (no random forest); compared only with the primary "
        "result restricted alike (a full-roster comparison is invalid)"
        if restricted
        else "full primary roster (including random forest)",
        "families": {f: _procedure_summary(data, ps) for f, ps in sp.families.items()},
        "procedures": {
            n: {
                **_procedure_summary(data, ps),
                "selected_by_fold": {
                    str(k): v for k, v in sorted(ps.selected_by_fold.items())
                },
                "roster_by_fold": {
                    str(k): list(v) for k, v in sorted(ps.roster_by_fold.items())
                },
            }
            for n, ps in sp.procedures.items()
        },
        "benchmarks": {
            n: _procedure_summary(data, ps) for n, ps in sp.benchmarks.items()
        },
        "selection": evaluation.selection_report(units),
        "accounting": evaluation.accounting_report(units),
        "comparison_to_primary": {},
    }
    rows = None
    label = "primary household-grouped CV"
    if name == "panel26_to_panel27":
        rows = data.panel == data.panels[-1]
        label = (
            "primary household-grouped CV restricted to the same Panel 27 persons "
            "(different training sets; not a strictly non-overlapping calendar-period "
            "evaluation)"
        )
    out["comparator_label"] = label + (" (no RF in procedures)" if restricted else "")
    for pname, ps in sp.procedures.items():
        ref = comparator.procedures.get(pname)
        if ref is None or not ps.complete or not ref.complete:
            continue
        a = _procedure_summary(data, ref, rows)
        b = _procedure_summary(data, ps, rows)
        if name == "nominal_dollars":
            out["comparison_to_primary"][pname] = {
                "note": "levels are in nominal dollars; compared on scale-free "
                "metrics only",
                "primary_normalized_rmse": a["normalized_rmse_over_mean_observed"],
                "scenario_normalized_rmse": b["normalized_rmse_over_mean_observed"],
                "primary_spearman": a["spearman"],
                "scenario_spearman": b["spearman"],
                "primary_capture_top_5pct": a["capture_top_5pct"],
                "scenario_capture_top_5pct": b["capture_top_5pct"],
            }
            continue
        out["comparison_to_primary"][pname] = {
            "primary_rmse": a["rmse"],
            "scenario_rmse": b["rmse"],
            "rmse_change_scenario_minus_primary": b["rmse"] - a["rmse"],
            "relative_rmse_change": (b["rmse"] - a["rmse"]) / a["rmse"],
            "mae_change": b["mae"] - a["mae"],
            "bias_change": b["bias"] - a["bias"],
            "capture_top_5pct_change": b["capture_top_5pct"] - a["capture_top_5pct"],
            "primary_selected_frequency": dict(
                sorted(Counter(ref.selected_by_fold.values()).items())
            ),
            "scenario_selected_frequency": dict(
                sorted(Counter(ps.selected_by_fold.values()).items())
            ),
        }
    return out


# ------------------------------------------------------- full-development record
def full_development_block(
    data: ModelData,
    sp: runner.ScenarioPredictions,
    units: Mapping[str, Mapping[int, cv.UnitResult]],
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "status": "selection on all development rows with training-only internal folds; "
        "the refit predictions are in-sample for these rows and are never reported as "
        "out-of-sample performance; no final-holdout protocol is frozen here",
        "families": {},
        "procedures": {},
    }
    for fam, by in units.items():
        u = by[spec.FULL_DEVELOPMENT_OUTER]
        out["families"][fam] = {
            "failed": u.failed,
            "selected_configuration": u.selected,
            "inner_score_pooled_mse": u.selected_score,
            "configurations_failed_inner": len(u.inner_failures),
        }
    for pname, ps in sp.procedures.items():
        out["procedures"][pname] = {
            "complete": ps.complete,
            "selected_family": ps.selected_by_fold.get(spec.FULL_DEVELOPMENT_OUTER),
            "inner_score_pooled_mse": ps.inner_score_by_fold.get(
                spec.FULL_DEVELOPMENT_OUTER
            ),
            "selected_configuration": units[
                ps.selected_by_fold[spec.FULL_DEVELOPMENT_OUTER]
            ][spec.FULL_DEVELOPMENT_OUTER].selected
            if spec.FULL_DEVELOPMENT_OUTER in ps.selected_by_fold
            else None,
            "roster": list(ps.roster_by_fold.get(spec.FULL_DEVELOPMENT_OUTER, ())),
            "in_sample_refit_rmse_not_out_of_sample": metrics.person_pooled_rmse(
                data.y[ps.evaluated], ps.pred[ps.evaluated]
            )
            if ps.complete
            else None,
        }
    return out


# ------------------------------------------------------------------ orchestrator
def evaluate_run(
    root: Path,
    run_id: str,
    *,
    data: ModelData | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Aggregate result tree of every available scenario of a run."""
    auth = guard.require_authorization(root)
    registry = json.loads((root / "configs/variable_registry.json").read_text("utf-8"))
    if data is None:
        data, verification = loader.load_verified(root)
    else:
        verification = {"supplied_table": True}
    plan = {s["name"]: s for s in execute.scenario_plan(None)}
    available = {
        n: scenario_available(root, run_id, data, s, registry)
        for n, s in plan.items()
        if s["kind"] != "evaluation_only"
    }
    log("available scenarios: " + ", ".join(n for n, ok in available.items() if ok))
    results: dict[str, Any] = {
        "run_id": run_id,
        "protocol_digest_sha256": auth["protocol_digest_sha256"],
        "context": execute.frozen_context_inputs(root),
        "data_verification": verification,
        "scenarios_available": available,
    }
    if not available.get("primary"):
        results["status"] = "primary scenario incomplete"
        return results
    primary_sc = plan["primary"]
    primary, p_units, _ = load_scenario(root, run_id, data, primary_sc, registry)
    restricted_primary = evaluation.restricted_roster_block(data, p_units)
    sets = evaluation.named_sets(primary)
    splits = primary.splits
    prim: dict[str, Any] = {
        "n_evaluated": int(primary.expected_rows.sum()),
        "sets": {
            name: {
                "label": evaluation.label_of(name),
                **evaluation.set_report(data, ps, splits, weights=True),
            }
            for name, ps in sets.items()
        },
        "selection": evaluation.selection_report(p_units),
        "accounting": evaluation.accounting_report(p_units),
        "calibration": {
            n: evaluation.calibration_block(data, ps) for n, ps in sets.items()
        },
        "high_cost": evaluation.high_cost_block(
            data, {n: ps for n, ps in sets.items() if n != "mean"}, splits
        ),
        "two_part": evaluation.two_part_block(data, primary.families["two_part"]),
        "capture_curves": evaluation.capture_curves(data, sets),
        "completeness": {
            n: assemble.check_complete(ps, primary.expected_rows)
            if ps.complete
            else {"complete": False}
            for n, ps in sets.items()
        },
    }
    reduced = None
    if available.get("h1_no_prior_year"):
        reduced, _red_units, _ = load_scenario(
            root, run_id, data, plan["h1_no_prior_year"], registry
        )
    prim["hypotheses"] = evaluation.hypothesis_block(data, primary, reduced, registry)
    fair_sets = {
        n: sets[n] for n in ("procedure:overall", "ols", "persistence") if n in sets
    }
    prim["fairness"] = fairness_block(data, fair_sets)
    prim["interpretability"] = interpretability_block(p_units)
    results["primary"] = prim
    results["restricted_roster_primary"] = {
        "excluding": list(spec.RESTRICTED_ROSTER_EXCLUDES),
        "label": "matched primary restricted to the roster without random forest; "
        "never a full-roster result",
        "procedures": {
            n: {
                **evaluation.set_report(data, ps, splits),
                "label": evaluation.label_of(f"procedure:{n}"),
            }
            for n, ps in restricted_primary.procedures.items()
        },
    }
    if reduced is not None:
        results["h1_reduced_scenario"] = {
            "accounting": evaluation.accounting_report(_red_units),
            "selection": evaluation.selection_report(_red_units),
        }
    sens: dict[str, Any] = {}
    for name in (
        "demographic_ablation",
        "psu_grouped",
        "panel26_to_panel27",
        "demographic_sensitivity",
        "condition_flag_sensitivity",
        "nominal_dollars",
    ):
        if not available.get(name):
            sens[name] = {"status": "not run (deferred)"}
            continue
        sp, units, view = load_scenario(
            root,
            run_id,
            data,
            plan[name],
            registry,
            roster_excluding=spec.RESTRICTED_ROSTER_EXCLUDES
            if name in spec.RESTRICTED_ROSTER_SCENARIOS
            else (),
        )
        sens[name] = sensitivity_block(
            name, view, sp, units, primary, restricted_primary
        )
        log(f"evaluated {name}")
    results["sensitivities"] = sens
    for name in ("full_development_selection", "full_development_h1_reduced"):
        if available.get(name):
            sp, units, view = load_scenario(root, run_id, data, plan[name], registry)
            results.setdefault("full_development", {})[name] = full_development_block(
                view, sp, units
            )
    results["status"] = "complete"
    results["disclosure_problems"] = disclosure.audit_report(results)
    return results


# ------------------------------------------------------------ artifact verification
RERUN_RTOL: Final = 1e-9
RERUN_ATOL: Final = 1e-6


def verify_run(
    root: Path,
    run_id: str,
    *,
    compare_with: str | None = None,
    data: ModelData | None = None,
) -> dict[str, Any]:
    """Verify every receipt of a run (context digest and file checksums); optionally
    compare each unit with the same unit of an independent rerun.

    Report regeneration reads accepted artifacts without refitting; a *full independent
    rerun* refits and agrees only within ``RERUN_RTOL`` / ``RERUN_ATOL`` (threaded
    numerical libraries are not bitwise reproducible across runs).
    """
    guard.require_authorization(root)
    registry = json.loads((root / "configs/variable_registry.json").read_text("utf-8"))
    if data is None:
        data, _ = loader.load_verified(root)
    out: dict[str, Any] = {"run_id": run_id, "scenarios": {}, "problems": []}
    for sc in execute.scenario_plan(None):
        if sc["kind"] == "evaluation_only":
            continue
        view = execute.nominal_view(data) if sc["name"] == "nominal_dollars" else data
        ctx, _cols, fams = execute.scenario_context(root, view, sc, registry)
        store = ArtifactStore(execute.run_directory(root, run_id), sc["name"], ctx)
        units = runner.unit_order(view, sc["fold_scheme"], fams)
        have = [(o, f) for o, f in units if store.has_receipt(o, f)]
        entry: dict[str, Any] = {"units_expected": len(units), "units_verified": 0}
        for o, f in have:
            store.verify_unit(o, f)  # raises StaleArtifactError on any mismatch
            entry["units_verified"] += 1
        if compare_with is not None:
            other = ArtifactStore(
                execute.run_directory(root, compare_with), sc["name"], ctx
            )
            both = [(o, f) for o, f in have if other.has_receipt(o, f)]
            worst = 0.0
            same_selection = 0
            for o, f in both:
                a, b = store.load_unit(o, f), other.load_unit(o, f)
                if a.failed != b.failed:
                    out["problems"].append(
                        f"{sc['name']}|{o}|{f}: failure status differs"
                    )
                    continue
                if a.failed:
                    continue
                same_selection += int(a.selected == b.selected)
                if not np.allclose(a.pred, b.pred, rtol=RERUN_RTOL, atol=RERUN_ATOL):
                    out["problems"].append(f"{sc['name']}|{o}|{f}: predictions differ")
                worst = max(worst, float(np.max(np.abs(a.pred - b.pred))))
            entry["rerun_units_compared"] = len(both)
            entry["rerun_same_selected_configuration"] = same_selection
            entry["rerun_max_abs_prediction_difference"] = worst
        out["scenarios"][sc["name"]] = entry
    out["tolerances"] = {"rtol": RERUN_RTOL, "atol": RERUN_ATOL}
    out["ok"] = not out["problems"]
    return out

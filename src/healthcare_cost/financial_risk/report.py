"""Phase 6 report assembly: reads the verified unit artifacts and writes aggregate JSON.

Nothing is simulated or fitted here.  Every number is read from receipt-verified units
of the run directory (or recomputed from their stored aggregate series); the output
holds aggregates only and is audited by the Phase 3 disclosure rules before writing.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from importlib import metadata
from pathlib import Path
from typing import Any, Final

import numpy as np

from healthcare_cost.analysis import disclosure
from healthcare_cost.financial_risk import executor, guard, refit, spec
from healthcare_cost.financial_risk import protocol as protocol6
from healthcare_cost.financial_risk.store import FinancialRiskStore, to_plain
from healthcare_cost.modeling import loader
from healthcare_cost.modeling import protocol as protocol4
from healthcare_cost.uncertainty import executor as executor5
from healthcare_cost.uncertainty import manifest

REPORT_JSON: Final = "reports/financial_risk.json"
REPORT_MD: Final = "reports/financial_risk.md"
FIGURE_DIR: Final = "reports/figures"
NOTEBOOK: Final = "notebooks/04_financial_risk.ipynb"
CHECKLIST: Final = "docs/phase7_proposed_holdout_checklist.md"
RERUN_JSON: Final = "reports/phase6_independent_rerun.json"
SCHEMA: Final = 1
CURVE_FRACTIONS: Final = tuple(round(0.6 + 0.05 * k, 2) for k in range(0, 31))
QUANTILE_GRID: Final = tuple(round(0.01 * k, 2) for k in range(1, 100))
#: units whose full aggregate distribution feeds the figures
FIGURE_UNITS: Final = (
    "D2|indep|N1000",
    "D2|hh_hat|N1000",
    "D2|indep|N5000",
    "D1|indep|N1000",
    "B1|indep|N1000",
    "D2_ols|indep|N1000",
    "D2_ridge|indep|N1000",
    "D1_ols|indep|N1000",
)


def _read(root: Path, rel: str) -> Any:
    return json.loads((root / rel).read_text("utf-8"))


def _sd_mc_se(s: np.ndarray) -> float:
    """Standard error of the sample SD from the spread of independent 500-rep blocks.

    Blocks are independent replications of the simulator (distinct streams); the
    batch-means error accounts for heavy tails without a kurtosis plug-in, which
    would understate the error for a lognormal.
    """
    nb = s.size // spec.BLOCK_REPS
    blocks = s[: nb * spec.BLOCK_REPS].reshape(nb, spec.BLOCK_REPS)
    m1 = blocks.mean(axis=1)
    m2 = (blocks**2).mean(axis=1)
    mu = float(m1.mean())
    sd = math.sqrt(float(m2.mean()) - mu**2)
    dev2 = m2 - 2.0 * mu * m1 + mu**2  # block means of (S - mu)^2
    return float(dev2.std(ddof=1) / math.sqrt(nb) / (2.0 * sd))


def _base(rec: Mapping[str, Any]) -> Mapping[str, Any]:
    return rec["summary"]["scenarios"]["base"]  # type: ignore[no-any-return]


def _ratio(x: float, ref: Mapping[str, Any] | None) -> float | None:
    return x / ref["sd"] if ref and ref["sd"] else None


def _row(rec: Mapping[str, Any], sd_se: float | None = None) -> dict[str, Any]:
    """Compact base-scenario row of one simulated unit."""
    s = rec["summary"]
    b = s["scenarios"]["base"]
    a = b["aggregate"]
    ia = b["individual_attachments"]
    n = rec["population"]["realized_size"]
    ex = {
        att: {
            "expected_excess_total": v["expected_aggregate_excess"],
            "per_person": v["per_person_expected_excess"],
            "p_at_least_one": v["p_at_least_one"],
            "expected_persons_exceeding": v["expected_count_exceeding"],
            "excess_share_of_total": v["excess_share_of_total"],
            "expected_retained": v["expected_retained"],
            "analytic_expected_excess_total": v["analytic_expected_aggregate_excess"],
            "mc_se": v["expected_aggregate_excess_mc_se"],
        }
        for att, v in ia.items()
    }
    return {
        "unit": rec["unit"],
        "model": rec["definition"]["model"],
        "dependence": rec["definition"]["dependence"],
        "target_size": rec["population"]["target_size"],
        "realized_size": n,
        "households_in_population": rec["population"]["n_households"],
        "latent_household_correlation": s["latent_household_correlation"],
        "replications": s["reps"],
        "mean": a["mean"],
        "analytic_mean": a["analytic_mean"],
        "mean_mc_se": a["mc_se_mean"],
        "sd": a["sd"],
        "sd_mc_se": sd_se,
        "cv": a["cv"],
        "median": a["median"],
        "quantiles": a["quantiles"],
        "var": a["var"],
        "var_mc_se": a["var_mc_se"],
        "es": a["es"],
        "es_mc_se": a["es_mc_se"],
        "per_person_mean": a["per_person_mean"],
        "per_person_sd_of_average": a["per_person_sd_of_average"],
        "analytic_independent_sd": s["analytic_base"]["sd_S_independent"],
        "variance_inflation_vs_independent": a["variance_inflation_vs_independent"],
        "var99_over_mean": a["var"]["0.99"] / a["mean"] if a["mean"] else None,
        "es99_over_mean": a["es"]["0.99"] / a["mean"] if a["mean"] else None,
        "largest_expenditure_share": s["largest_expenditure_contribution"][
            "mean_share_of_total_from_largest_single_expenditure"
        ],
        "top_1_percent_share": s["largest_expenditure_contribution"][
            "mean_share_of_total_from_top_1_percent_of_persons"
        ],
        "individual_attachments": ex,
    }


def _exceed_clean(d: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "budget": d["budget"],
        "p_exceed": d["p_exceed"],
        "p_exceed_mc_se": d["p_exceed_mc_se"],
        "expected_excess": d["expected_excess"],
        "expected_excess_mc_se": d["expected_excess_mc_se"],
        "conditional_excess": d["conditional_excess"],
    }


def _budget_block(rec: Mapping[str, Any], sid: str = "base") -> dict[str, Any]:
    sc = rec["summary"]["scenarios"][sid]
    out: dict[str, Any] = {
        "model_implied": {
            k: _exceed_clean(v) for k, v in sc["budget_model_implied"].items()
        },
        "aggregate_attachments": {
            k: _exceed_clean(v) for k, v in sc["aggregate_attachments"].items()
        },
    }
    if "budget_external_observed_total" in sc:
        out["external_observed_total"] = {
            k: _exceed_clean(v) for k, v in sc["budget_external_observed_total"].items()
        }
    return out


def _shock_block(rec: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for sid, sc in rec["summary"]["scenarios"].items():
        a = sc["aggregate"]
        out[sid] = {
            "definition": sc["definition"],
            "mean": a["mean"],
            "analytic_mean": a["analytic_mean"],
            "cv": a["cv"],
            "sd": a["sd"],
            "var": a["var"],
            "es": a["es"],
            "es_mc_se": a["es_mc_se"],
            "budget_at_base_expectation": {
                k: _exceed_clean(v)
                for k, v in sc["budget_model_implied"].items()
                if k in ("0.00", "0.10")
            },
            "individual_attachments": {
                att: {
                    "expected_excess_total": v["expected_aggregate_excess"],
                    "analytic_expected_excess_total": v[
                        "analytic_expected_aggregate_excess"
                    ],
                    "mc_se": v["expected_aggregate_excess_mc_se"],
                }
                for att, v in sc["individual_attachments"].items()
            },
        }
    return out


def _precision(rec: Mapping[str, Any], series_n: int) -> dict[str, Any]:
    s = rec["summary"]
    final = rec["convergence_final"]
    cap = spec.max_reps(rec["population"]["target_size"])
    a = s["scenarios"]["base"]["aggregate"]
    z = (a["mean"] - a["analytic_mean"]) / a["mc_se_mean"] if a["mc_se_mean"] else 0.0
    return {
        "unit": rec["unit"],
        "replications": s["reps"],
        "cap": cap,
        "cap_reached": s["reps"] >= cap and not final["met"],
        "convergence_met": final["met"],
        "es99_relative_se": final["es99_relative_se"],
        "var99_relative_se": final["var99_relative_se"],
        "evaluations": len(s["convergence_history"]),
        "tail_effective_sample_size": s["tail_effective_sample_size"],
        "identity_max_relative_error": s["identity_max_relative_error"],
        "mean_z_vs_analytic": z,
        "history": [
            {
                "replications": h["reps"],
                "es99_relative_se": h["es99_relative_se"],
                "var99_relative_se": h["var99_relative_se"],
                "met": h["met"],
            }
            for h in s["convergence_history"]
        ],
        "stored_series_length": series_n,
    }


def _curves(series: np.ndarray, mean: float) -> dict[str, Any]:
    s = np.sort(series)
    r = s.size
    levels = np.array(QUANTILE_GRID)
    idx = np.clip(np.ceil(levels * r - 1e-12).astype(int) - 1, 0, r - 1)
    return {
        "quantile_levels": list(QUANTILE_GRID),
        "quantiles": s[idx].tolist(),
        "fractions_of_expected": list(CURVE_FRACTIONS),
        "exceedance": [
            float((r - np.searchsorted(s, f * mean, side="right")) / r)
            for f in CURVE_FRACTIONS
        ],
    }


def compute(root: Path, run_id: str = spec.DEFAULT_RUN_ID) -> dict[str, Any]:
    auth = guard.require_authorization(root)
    data, verification = loader.load_verified(root)
    base = executor.run_directory(root, run_id)
    inputs6 = executor.frozen_inputs(root)
    store = FinancialRiskStore(base, executor.unit_context(inputs6, data.digest()))
    sims: dict[str, dict[str, Any]] = {}
    series_len: dict[str, int] = {}
    series: dict[str, np.ndarray] = {}
    for u in spec.unit_matrix():
        uid = f"sim|{u['id']}"
        if not store.has_receipt(uid):
            continue
        rec, arrays = store.load_unit(uid)
        sims[u["id"]] = rec
        series_len[u["id"]] = int(arrays["S_base"].size)
        series[u["id"]] = arrays["S_base"]
    analyses = {a: store.load_unit(a)[0] for a in executor.ANALYSES}
    comp_units = [
        store.load_unit(f"composition|{n}")[0]
        for n in executor.COMPOSITION_SIZES
        if store.has_receipt(f"composition|{n}")
    ]
    refits = [
        store.load_unit(f"refit|{k:02d}")[0]
        for k in range(spec.PARAMETER_UNCERTAINTY["refits"])
        if store.has_receipt(f"refit|{k:02d}")
    ]
    failed = [
        {"unit": u["unit"], "reason": u.get("failure_reason")}
        for u in [*sims.values(), *comp_units, *refits]
        if u.get("failed")
    ]
    core_ids = [u["id"] for u in spec.core_units()]
    optional_ids = [u["id"] for u in spec.unit_matrix() if u["tier"] == "optional"]
    rows = {
        uid: _row(rec, _sd_mc_se(series[uid]))
        for uid, rec in sims.items()
        if not rec.get("failed")
    }
    # ----------------------------------------------------------------- diversification
    divers: dict[str, list[dict[str, Any]]] = {}
    for model, dep in (
        ("D2", "indep"),
        ("D2", "hh_hat"),
        ("D2", "hh_hyp"),
        ("D1", "indep"),
        ("B1", "indep"),
    ):
        seq = [
            rows[f"{model}|{dep}|N{n}"]
            for n in spec.SIZES
            if f"{model}|{dep}|N{n}" in rows
        ]
        if seq:
            divers[f"{model}|{dep}"] = [
                {
                    k: r[k]
                    for k in (
                        "target_size",
                        "realized_size",
                        "replications",
                        "mean",
                        "sd",
                        "sd_mc_se",
                        "cv",
                        "per_person_mean",
                        "per_person_sd_of_average",
                        "analytic_independent_sd",
                        "variance_inflation_vs_independent",
                        "var99_over_mean",
                        "es99_over_mean",
                        "largest_expenditure_share",
                        "top_1_percent_share",
                    )
                }
                | {
                    "sd_ratio_to_independent_run": _ratio(
                        r["sd"], rows.get(f"{model}|indep|N{r['target_size']}")
                    ),
                    "sd_ratio_note": "SD of this unit over SD of the independent unit of the same model and size (distinct seeds; compare with sd_mc_se)",
                }
                for r in seq
            ]
    # ---------------------------------------------------------------- comparisons
    comparison: dict[str, Any] = {}
    for n in (1000, 5000):
        for dep in ("indep", "hh_hat"):
            group = {
                r["model"]: r
                for uid, r in rows.items()
                if r["target_size"] == n and r["dependence"] == dep
            }
            if group:
                comparison[f"N{n}|{dep}"] = group
    shocks = {
        uid: _shock_block(rec)
        for uid, rec in sims.items()
        if rec["definition"]["shocks"] or rec["definition"]["tail"]
    }
    budgets = {uid: _budget_block(rec) for uid, rec in sims.items() if uid in core_ids}
    figure_data = {
        uid: {
            **_curves(series[uid], float(rows[uid]["analytic_mean"])),
            "analytic_mean": rows[uid]["analytic_mean"],
        }
        for uid in FIGURE_UNITS
        if uid in series
    }
    # ---------------------------------------------------------- tail / model risk
    tail: dict[str, Any] = {}
    for n in (1000, 5000):
        ref = rows.get(f"D2|indep|N{n}")
        if ref is None:
            continue
        per: dict[str, Any] = {}
        for model in ("D1", "B1", "B0", "D2_ols", "D2_ridge", "D1_ols", "D1_ridge"):
            r = rows.get(f"{model}|indep|N{n}")
            if r is None:
                continue
            per[model] = {
                "mean_over_D2": r["mean"] / ref["mean"],
                "cv_over_D2": r["cv"] / ref["cv"],
                "var99_over_D2": r["var"]["0.99"] / ref["var"]["0.99"],
                "es99_over_D2": r["es"]["0.99"] / ref["es"]["0.99"],
                "expected_excess_over_D2": {
                    a: (
                        r["individual_attachments"][a]["expected_excess_total"]
                        / ref["individual_attachments"][a]["expected_excess_total"]
                        if ref["individual_attachments"][a]["expected_excess_total"]
                        else None
                    )
                    for a in ref["individual_attachments"]
                },
            }
        tail[f"N{n}"] = {
            "reference": "D2 native (primary); ratios of each other construction to D2 on identical persons, independent dependence",
            "models": per,
            "note": "a model-risk range, not a confidence interval; no model is selected by the size of the risk it produces",
        }
    # ----------------------------------------------------- uncertainty summaries
    reference = analyses["analysis|reference"]["reference"]["D2"]
    param = refit.summarize_parameter_refits(refits, reference)
    comp_summary = {
        str(u["size"]): u["summary"]["sizes"][str(u["size"])] for u in comp_units
    }
    base5 = executor5.run_directory(root, spec.PHASE5_RUN_ID)
    chain6 = manifest.verify_chain(base)
    chain5 = manifest.verify_chain(base5)
    manifest_records = _manifest_summary(base)
    seconds = {uid: float(rec.get("seconds", 0.0)) for uid, rec in sims.items()}
    rerun = _read(root, RERUN_JSON) if (root / RERUN_JSON).exists() else None
    doc: dict[str, Any] = {
        "document": "financial_risk",
        "schema_version": SCHEMA,
        "status": "development-only aggregate simulations; HC-257 sealed; no holdout evaluation; hypothetical populations, not employer groups",
        "provenance": {
            "protocol_digest_sha256": inputs6["protocol6_digest"],
            "protocol_tag": spec.TAG,
            "protocol_commit": auth["protocol_commit"],
            "authorization_digest_sha256": auth["integrity"][
                "authorization_digest_sha256"
            ],
            "procedure_code_digest_sha256": inputs6["code6_digest"],
            "dataset_digest_sha256": data.digest(),
            "development_data_verification": verification,
            "phase5_run_id": spec.PHASE5_RUN_ID,
            "phase5_manifest_head_sha256": inputs6["phase5_manifest_head"],
            "run_id": run_id,
            "freeze_placement": json.loads(
                (root / spec.PROTOCOL_PATH).read_text("utf-8")
            )["freeze_placement"],
            "software_versions": {
                lib: metadata.version(lib) for lib in protocol4.LIBRARIES
            },
            "seeds": {
                "population": spec.POPULATION_SEED,
                "simulation": spec.SIM_SEED,
                "dependence": spec.DEPENDENCE_SEED,
                "parameter_refit": spec.PARAMETER_SEED,
                "composition": spec.COMPOSITION_SEED,
                "risk_bootstrap": spec.RISK_BOOTSTRAP_SEED,
                "anchor_bootstrap": spec.ANCHOR_BOOTSTRAP_SEED,
            },
        },
        "model_roles": {
            "native": {k: spec.MODEL_ROLES[k] for k in spec.NATIVE_MODELS},
            "anchored": {k: spec.MODEL_ROLES[k] for k in spec.ANCHORED_MODELS},
            "excluded": dict(spec.EXCLUDED_FROM_AGGREGATION),
        },
        "execution": {
            "core_units": len(core_ids),
            "core_units_completed": sum(
                1 for u in core_ids if u in sims and not sims[u].get("failed")
            ),
            "optional_units": len(optional_ids),
            "optional_units_completed": sum(
                1 for u in optional_ids if u in sims and not sims[u].get("failed")
            ),
            "composition_units": len(comp_units),
            "parameter_refits_completed": sum(1 for r in refits if not r.get("failed")),
            "failed_units": failed,
            "compute_seconds_simulation_units": round(sum(seconds.values()), 1),
            "compute_seconds_refits": round(
                sum(float(r.get("seconds", 0.0)) for r in refits), 1
            ),
            "compute_seconds_composition": round(
                sum(float(u.get("seconds", 0.0)) for u in comp_units), 1
            ),
            "compute_seconds_by_unit": {k: round(v, 1) for k, v in seconds.items()},
            "workers": spec.MAX_WORKERS,
            "threads_per_worker": 1,
            "wall_budget_minutes": spec.WALL_BUDGET_MINUTES,
            "invocations": manifest_records,
            "manifest_chain": {
                "chain_length": chain6["n_records"],
                **{k: v for k, v in chain6.items() if k != "n_records"},
            },
            "phase5_manifest_chain_ok": chain5["ok"],
        },
        "dependence": analyses["analysis|dependence"],
        "anchoring": analyses["analysis|anchoring"],
        "units": {uid: rows[uid] for uid in core_ids + optional_ids if uid in rows},
        "diversification": divers,
        "model_comparison": comparison,
        "tail_and_model_risk": tail,
        "budgets": budgets,
        "shocks_and_stress": shocks,
        "monte_carlo_precision": [
            _precision(sims[u], series_len[u])
            for u in core_ids + optional_ids
            if u in sims and not sims[u].get("failed")
        ],
        "parameter_uncertainty": param,
        "composition_uncertainty": {
            "status": "see per-size summaries; separate from within-population predictive uncertainty",
            "sizes_not_evaluated": {
                "10000": spec.COMPOSITION_UNCERTAINTY["pool_limit"],
            },
            "sizes": comp_summary,
        },
        "figure_data": figure_data,
        "synthetic_validation": _synthetic(root),
        "reproducibility": rerun,
        "limitations": limitations(),
    }
    return to_plain(doc)  # type: ignore[no-any-return]


def _manifest_summary(base: Path) -> list[dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    d = base / manifest.MANIFEST_DIR
    for p in sorted(d.glob("record_*.json")):
        body = json.loads(p.read_text("ascii"))
        inv = body["invocation_id"][:8]
        e = out.setdefault(
            inv, {"invocation": inv, "started": False, "finished": False}
        )
        e[body["kind"]] = True
        if body["kind"] == "finished":
            pl = body["payload"]
            e.update(
                completed=pl.get("completed"),
                resumed=pl.get("resumed"),
                timed_out=pl.get("timed_out"),
                wall_seconds=pl.get("wall_seconds"),
            )
    return list(out.values())


def _synthetic(root: Path) -> dict[str, Any]:
    rep = _read(root, protocol6.SYNTHETIC_REPORT)
    return {
        "passed": rep["passed"],
        "n_checks": rep["n_checks"],
        "statement": rep["statement"],
        "report": protocol6.SYNTHETIC_REPORT,
    }


def limitations() -> list[str]:
    return [
        "Populations are drawn from development persons; they are not employer groups, and survey weights, strata and PSUs are not used in the simulation (estimand F is not estimated).",
        "MEPS total expenditure is not insurer-paid or employer-paid claims; no benefit design, deductible, coinsurance, trend, taxes, loads or reinsurance is modelled; amounts are constant 2024 dollars.",
        "The predictive distributions are in-sample model-implied distributions of the full-development refit evaluated on development persons; the simulation describes the fitted models under the stated assumptions and is not observed out-of-sample performance.",
        "Household dependence is one latent Gaussian-copula factor per household estimated from two panels; it says nothing about employer-plan correlation, geographic or temporal common shocks, which are represented only by hypothetical stress scenarios.",
        "Shock scenarios are hypothetical stress levels, not forecasts or probabilities; no common-shock distribution is estimated from two years of data.",
        "Expected excess above fixed attachments is a mathematical exposure measure, not a stop-loss premium.",
        "Phase 5 showed that D1 and D2 overstate expected excess above fixed attachments out of fold; D2 additionally overstates the aggregate mean (retransformation); the mean-anchored sensitivities remove the mean bias but fail the frozen AC4 criterion, so no construction was promoted.",
        "Monte Carlo standard errors measure simulation noise only; they are not predictive uncertainty and no interval in this report is a confidence interval.",
        "The parameter refit sensitivity is a household bootstrap conditional on hyperparameters; it is not a design-based variance and ordinary household resampling ignores strata, PSUs and weights.",
        "The development pool holds fewer than 15 thousand persons, so large populations reuse most of the pool and composition spread is a lower bound.",
        "Synthetic validation does not prove validity for the MEPS population.",
    ]


class DisclosureError(RuntimeError):
    """The aggregate report failed the Phase 3 disclosure audit."""


def write_json(root: Path, doc: Mapping[str, Any]) -> Path:
    problems = disclosure.audit_report(doc)
    if problems:
        raise DisclosureError("; ".join(problems[:10]))
    path = root / REPORT_JSON
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(doc, indent=1, sort_keys=True) + "\n",
        encoding="ascii",
    )
    return path

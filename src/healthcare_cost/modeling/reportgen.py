"""Deterministic report generation for Phase 4B (aggregates only).

Two steps, both free of refitting and of person-level data:

* ``build_report`` turns the aggregate result tree produced by
  :mod:`healthcare_cost.modeling.develop` into ``reports/model_development.json``;
* ``render`` writes ``reports/model_development.md``, the twelve figures and
  ``notebooks/02_model_development.ipynb`` **from that JSON alone**, so everything a
  reader sees is bounded by what the JSON discloses (no raw records, identifiers,
  person-level scatter, predictions, fold assignments or serialized models).

Output is deterministic: sorted keys, fixed figure style, no timestamps.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from importlib import metadata
from pathlib import Path
from typing import Any, Final

os.environ.setdefault("MPLCONFIGDIR", str(Path("artifacts") / "mplconfig"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from healthcare_cost.analysis import disclosure

REPORT_JSON: Final = "reports/model_development.json"
REPORT_MD: Final = "reports/model_development.md"
NOTEBOOK: Final = "notebooks/02_model_development.ipynb"
FIGURE_DIR: Final = "reports/figures"
SET_ORDER: Final = (
    "mean",
    "persistence",
    "ols",
    "ridge",
    "two_part",
    "tweedie",
    "rf",
    "hgb",
    "procedure:traditional",
    "procedure:actuarial",
    "procedure:nonlinear",
    "procedure:overall",
)
SHORT: Final = {
    "mean": "M0 mean",
    "persistence": "M1 persistence",
    "ols": "M2 OLS",
    "ridge": "M3 ridge*",
    "two_part": "M4 two-part",
    "tweedie": "M5 Tweedie",
    "rf": "M6 RF",
    "hgb": "M7 HGB",
    "procedure:traditional": "traditional proc.",
    "procedure:actuarial": "actuarial proc.",
    "procedure:nonlinear": "nonlinear proc.",
    "procedure:overall": "overall proc.",
}
FIGURES: Final = (
    ("fig12_01_rmse_mae_comparison", "Pooled RMSE and MAE by model and procedure"),
    (
        "fig12_02_aggregate_observed_vs_predicted",
        "Aggregate observed vs predicted expenditure",
    ),
    (
        "fig12_03_calibration_by_prediction_group",
        "Calibration by predicted-expenditure group",
    ),
    ("fig12_04_h1_expenditure_information", "H1: access to expenditure information"),
    ("fig12_05_h2_actuarial_vs_ols", "H2: actuarial procedure vs OLS"),
    ("fig12_06_h3_nonlinear_vs_actuarial", "H3: nonlinear vs actuarial procedure"),
    ("fig12_07_capture_curves", "Top-fraction capture (H4)"),
    ("fig12_08_high_cost_discrimination", "High-cost ranking discrimination"),
    ("fig12_09_panel_specific_performance", "Panel-specific RMSE"),
    ("fig12_10_sensitivity_comparisons", "Sensitivity analyses vs matched primary"),
    ("fig12_11_two_part_components", "Two-part components"),
    ("fig12_12_outer_fold_rmse", "Outer-fold RMSE of the procedures"),
)
COLORS: Final = {
    "base": "#6b6b6b",
    "primary": "#0072B2",
    "alt": "#D55E00",
    "accent": "#E69F00",
    "light": "#56B4E9",
    "HC-244": "#0072B2",
    "HC-252": "#D55E00",
}
DPI: Final = 130
INTERPRETATION_ORDER: Final = (
    "best_procedures",
    "incremental_value_of_prior_year_expenditure",
    "actuarial_vs_linear",
    "nonlinear_vs_actuarial",
    "historical_vs_predictive_ranking",
    "aggregate_bias_and_calibration",
    "stability_across_panels",
    "heavy_tail_sensitivity",
    "feature_policy_sensitivity",
    "weighted_performance",
    "grid_boundary_selections",
    "interpretability_caveats",
    "computational_tradeoffs",
    "phase_5_implications",
)
WARNING: Final = (
    "Descriptive development cross-validation on HC-244 and HC-252 only. Estimates are "
    "selection-biased, the folds do not respect shared PSUs and no survey-design "
    "variance is estimated. H1-H3 are **not** confirmed and H4 is **not** confirmatory. "
    "Nothing here is evidence of intervention effectiveness or savings. MEPS total "
    "expenditure is not employer- or insurer-paid claims. The sealed holdout (HC-257) "
    "was not accessed."
)


# ------------------------------------------------------------------- JSON
def _versions() -> dict[str, str]:
    out = {}
    for name in ("numpy", "scipy", "scikit-learn", "pandas", "matplotlib"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "unknown"
    return out


def build_report(
    results: Mapping[str, Any], *, provenance: Mapping[str, Any]
) -> dict[str, Any]:
    """Report document: provenance, the aggregate results and the interpretation."""
    if results.get("status") != "complete":
        raise ValueError("results are not complete")
    doc: dict[str, Any] = {
        "document": "model_development_report",
        "schema_version": 1,
        "status_statement": WARNING,
        "provenance": {**provenance, "software_versions": _versions()},
        "results": json.loads(json.dumps(results, default=float)),
    }
    doc["interpretation"] = interpretation(doc["results"])
    problems = disclosure.audit_report(doc)
    if problems:
        raise ValueError("disclosure audit failed: " + "; ".join(problems[:8]))
    return doc


def write_json(path: Path, doc: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=True) + "\n", "ascii"
    )


# -------------------------------------------------------------- helpers
def _pooled(res: Mapping[str, Any], name: str) -> dict[str, Any] | None:
    s = res["primary"]["sets"].get(name)
    if not s or not s.get("complete"):
        return None
    return s["metrics"]["pooled"]  # type: ignore[no-any-return]


def _rmse(res: Mapping[str, Any], name: str) -> float | None:
    p = _pooled(res, name)
    return None if p is None else float(p["rmse"])


def usd(x: float | None) -> str:
    return "n/a" if x is None else f"{round(x) + 0:,.0f}"


def money(x: float | None) -> str:
    """Signed dollar amount, e.g. ``$1,234`` or ``-$663``."""
    if x is None:
        return "n/a"
    x = round(x) + 0
    return f"-${abs(x):,.0f}" if x < 0 else f"${x:,.0f}"


def pct(x: float | None, digits: int = 1) -> str:
    if x is None:
        return "n/a"
    text = f"{100 * x:.{digits}f}%"
    return text[1:] if text.startswith("-") and not text.strip("-0.%") else text


def num(x: float | None, digits: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def best_of(res: Mapping[str, Any], names: Sequence[str]) -> tuple[str, float]:
    vals = [(n, _rmse(res, n)) for n in names]
    ok = [(n, v) for n, v in vals if v is not None]
    n, v = min(ok, key=lambda t: t[1])
    return n, v


# ----------------------------------------------------------- interpretation
def interpretation(res: Mapping[str, Any]) -> dict[str, list[str]]:
    """Cautious, number-driven statements (descriptive; never confirmatory)."""
    p = res["primary"]
    h = p["hypotheses"]
    out: dict[str, list[str]] = {}
    fam = ("ols", "ridge", "two_part", "tweedie", "rf", "hgb")
    procs = tuple(
        f"procedure:{k}" for k in ("traditional", "actuarial", "nonlinear", "overall")
    )
    bf, bfv = best_of(res, fam)
    bp, bpv = best_of(res, procs)
    mean_rmse, per_rmse = _rmse(res, "mean"), _rmse(res, "persistence")
    out["best_procedures"] = [
        f"Among the single families, {SHORT[bf]} had the lowest pooled out-of-fold RMSE "
        f"({money(bfv)}); among the nested procedures, {SHORT[bp]} had the lowest "
        f"({money(bpv)}). The benchmarks were {money(mean_rmse)} (historical mean) and "
        f"{money(per_rmse)} (prior-year persistence).",
        "The overall procedure's family selection is made on inner-validation "
        "person-pooled MSE in each outer-training partition, so a procedure that always "
        "selects one family reproduces that family's predictions. Pooled RMSE is "
        "dominated by a small number of very large expenditures, so RMSE differences of "
        "a few percent between families are within what heavy-tail sampling variation "
        "can produce and are not claims of superiority.",
    ]
    sel = {
        n: p["sets"][n]["selected_by_fold"]
        for n in procs
        if p["sets"][n].get("complete")
    }
    out["best_procedures"].append(
        "Families selected by the procedures in the five outer folds: "
        + "; ".join(
            f"{SHORT[n]}: " + ", ".join(f"{k}={v}" for k, v in sorted(s.items()))
            for n, s in sel.items()
        )
        + ". A procedure that selects a single family in every fold coincides with that "
        "family's predictions."
    )
    ols_r = _rmse(res, "ols")
    act_r = _rmse(res, "procedure:actuarial")
    non_r = _rmse(res, "procedure:nonlinear")
    if ols_r is not None and act_r is not None and non_r is not None:
        out["best_procedures"].append(
            f"Pooled RMSE: OLS {money(ols_r)}, actuarial procedure {money(act_r)}, nonlinear "
            f"procedure {money(non_r)}. "
            + (
                "Neither the actuarial nor the nonlinear procedure had a lower pooled RMSE "
                "than OLS in this development evaluation."
                if min(act_r, non_r) >= ols_r
                else "At least one of the actuarial and nonlinear procedures had a lower "
                "pooled RMSE than OLS."
            )
        )
    h1 = h.get("H1", {})
    if "procedure_contrast" in h1:
        c = h1["procedure_contrast"]
        out["incremental_value_of_prior_year_expenditure"] = [
            f"Replacing the 35-variable policy (no prior-year expenditure information) "
            f"with the 54-variable policy changed the pooled RMSE of the same predefined "
            f"traditional procedure from {money(c['comparator_pooled_rmse'])} to "
            f"{money(c['candidate_pooled_rmse'])} "
            f"({pct(c['relative_rmse_improvement'])} relative improvement), with "
            f"{c['outer_fold_directions']['outer_folds_favouring_candidate']} of "
            f"{c['outer_fold_directions']['outer_folds_total']} outer folds favouring "
            "the 54-variable policy. This estimates the predictive value of access to "
            "expenditure information, not a causal effect of any feature.",
        ]
    h2 = h["H2"]["contrast"]
    out["actuarial_vs_linear"] = [
        f"The nested actuarial procedure had pooled RMSE {money(h2['candidate_pooled_rmse'])} "
        f"against {money(h2['comparator_pooled_rmse'])} for OLS "
        f"({pct(h2['relative_rmse_improvement'])} relative improvement; negative means "
        f"worse than OLS); MAE difference (OLS minus actuarial) "
        f"{money(h2['mae_difference_comparator_minus_candidate'])}. The Tweedie and "
        "two-part families are reported standalone in the tables; ridge is a descriptive "
        "benchmark and was never substituted for OLS.",
    ]
    h3 = h["H3"]["contrast"]
    out["nonlinear_vs_actuarial"] = [
        f"The nested nonlinear procedure had pooled RMSE {money(h3['candidate_pooled_rmse'])} "
        f"against {money(h3['comparator_pooled_rmse'])} for the nested actuarial "
        f"procedure ({pct(h3['relative_rmse_improvement'])} relative improvement; "
        f"{h3['outer_fold_directions']['outer_folds_favouring_candidate']} of "
        f"{h3['outer_fold_directions']['outer_folds_total']} folds favouring the "
        "nonlinear procedure). The original frozen comparison (gradient boosting against "
        "the traditional winner) is a separate descriptive sensitivity.",
    ]
    h4 = h["H4"]["person_pooled"]["top_5pct"]
    out["historical_vs_predictive_ranking"] = [
        f"At the top 5% capacity (k = {int(h4['capacity_k'])}), the nested overall "
        f"conditional-mean ranking captured {pct(h4['model_share'])} of realized "
        f"expenditure against {pct(h4['historical_ranking_share'])} for ranking on "
        f"prior-year expenditure and {pct(h4['perfect_hindsight_share'])} for perfect "
        f"hindsight ({num(h4['absolute_improvement_percentage_points'], 2)} percentage "
        "points absolute improvement). This is a descriptive capture comparison; no "
        "capacity was optimized and nothing is interpreted as savings.",
    ]
    cal = p["calibration"]["procedure:overall"]["by_predicted_group"]
    top = cal["top_groups"]["top_5pct"]
    out["aggregate_bias_and_calibration"] = [
        f"Pooled observed over expected was {num(_pooled(res, 'procedure:overall')['observed_over_expected'])} "
        f"for the overall procedure. In the top 5% of predictions the mean prediction was "
        f"{money(top.get('mean_predicted'))} against a mean observed {money(top.get('mean_observed'))} "
        f"(observed over expected {num(top.get('observed_over_expected'))}); error by "
        "observed range reflects regression to the mean and is distinct from calibration "
        "by predicted group. No correction was fitted.",
    ]
    panel_rmse = p["sets"]["procedure:overall"]["metrics"]["panels"]
    out["stability_across_panels"] = [
        "Panel-specific pooled RMSE of the overall procedure: "
        + "; ".join(f"{k} {money(v['rmse'])}" for k, v in sorted(panel_rmse.items()))
        + ". The outer-fold results share training data and are not independent "
        "replicates.",
    ]
    nn = p["sets"]["procedure:overall"]["metrics"]["nonnegative_rule"]
    out["heavy_tail_sensitivity"] = [
        f"Negative raw predictions occurred for {pct(nn['negative_prediction_prevalence'])} "
        f"of evaluated persons; clipping at zero changed the RMSE by "
        f"{money(nn['rmse_change_from_clipping'])}. The pooled RMSE, a squared-error metric "
        "on a heavy-tailed outcome, is highly sensitive to the largest expenditures; MAE, "
        "ranking and capture metrics are reported alongside for that reason.",
    ]
    sens = res["sensitivities"]
    done = [k for k, v in sens.items() if "scenario" in v]
    out["feature_policy_sensitivity"] = [
        "Feature-policy sensitivities that completed: "
        + (", ".join(done) if done else "none")
        + ". Restricted-roster sensitivities (no random forest) are compared only with the "
        "primary result restricted alike; they are not full-roster comparisons.",
        "The condition-flag policy carries an unresolved annual condition-flag "
        "information-timing question and is not promoted into the primary policy.",
    ]
    w = p["sets"]["procedure:overall"]["survey_weighted"]
    out["weighted_performance"] = [
        f"On the amended B/C population the equal-panel weighted RMSE of the overall "
        f"procedure was {money(w['survey_weighted']['equal_panel_rmse'])} against "
        f"{money(w['unweighted_same_population']['equal_panel_rmse'])} unweighted on the "
        "same rows. Models were fitted unweighted; weights are used only in evaluation "
        "and no variance is estimated.",
    ]
    acc = p["accounting"]
    out["computational_tradeoffs"] = [
        f"The primary run used {acc['total_estimator_fits']} estimator fits in "
        f"{acc['total_seconds']:.0f} s of compute; by family: "
        + ", ".join(
            f"{k} {v['seconds']:.0f} s" for k, v in sorted(acc["by_family"].items())
        )
        + ".",
    ]
    edge = []
    for fam_name, v in sorted(p["selection"].items()):
        for k, b in sorted(v["grid_boundary"].items()):
            if b.get("categorical"):
                continue
            if b["folds_at_lowest_grid_value"] == b["folds"]:
                edge.append(f"{fam_name}.{k} at the lowest grid value in every fold")
            elif b["folds_at_highest_grid_value"] == b["folds"]:
                edge.append(f"{fam_name}.{k} at the highest grid value in every fold")
    out["grid_boundary_selections"] = [
        "Hyperparameters selected at a grid edge in every outer fold: "
        + ("; ".join(edge) if edge else "none")
        + ". Grids were prespecified and are not expanded in response; an edge "
        "selection means the optimum may lie outside the prespecified range."
    ]
    ip = p["interpretability"]
    if ip.get("ols", {}).get("available"):
        top = ip["ols"]["top_variables_mean_magnitude"][0]
        cn = [
            c
            for c in ip["ols"]["design_rank_and_conditioning"][
                "condition_number_by_fold"
            ]
            if c
        ]
        ratio = ip.get("ridge", {}).get(
            "coefficient_norm_ratio_ridge_over_ols_by_fold", []
        )
        out["interpretability_caveats"] = [
            "Individual OLS coefficients are not interpretable here: the prior-year "
            "expenditure columns are related by accounting identities (totals are sums of "
            "service and source components), so the design is nearly collinear (condition "
            f"number about {np.mean(cn):.2g} on standardized inputs; largest mean "
            f"coefficient magnitude {top['mean_magnitude']:.2g} for {top['variable']}) and "
            "coefficients offset one another. Ridge shrank the coefficient norm to "
            + (f"{100 * float(np.mean(ratio)):.2g}% " if ratio else "a small fraction ")
            + "of the OLS norm. Tree importances are impurity-based, favour continuous "
            "inputs and are not causal; no importance was used for feature selection.",
        ]
    out["phase_5_implications"] = [
        "A Phase 5 procedure should keep the household-grouped, person-pooled-MSE "
        "selection used here and treat it as a development result only: a further "
        "protocol step (human review) must decide what, if anything, is frozen for the "
        "sealed holdout, including whether the confirmatory family is expanded.",
        "Predictive distributions, calibration development and portfolio simulation "
        "were not performed and remain reserved for Phase 5 after review. Probability "
        "of exceeding thresholds should come from dedicated distributional models; the "
        "conditional means here are not probabilities.",
        "MEPS total expenditure is not employer- or insurer-paid claims; any employer "
        "interpretation requires an explicit mapping assumption in Phase 5.",
    ]
    return out


# ---------------------------------------------------------------- markdown
def render_markdown(doc: Mapping[str, Any]) -> str:
    res = doc["results"]
    p = res["primary"]
    prov = doc["provenance"]
    lines: list[str] = []
    add = lines.append
    add("# Model development (Phase 4B)\n")
    add("> " + doc["status_statement"] + "\n")
    add("## 1. Provenance\n")
    add(
        md_table(
            ["item", "value"],
            [
                [k, f"`{v}`" if isinstance(v, str) else v]
                for k, v in sorted(prov.items())
                if k != "software_versions"
            ],
        )
    )
    add(
        "\nSoftware: "
        + ", ".join(f"{k} {v}" for k, v in prov["software_versions"].items())
        + ".\n"
    )
    dv = res["data_verification"]
    add("## 2. Development data verification\n")
    if "cohort_A_total" in dv:
        add(
            f"Cohort A has {dv['cohort_A_total']:,} persons "
            f"({', '.join(f'{k}: {v:,}' for k, v in dv['cohort_A_by_panel'].items())}); the amended "
            f"primary B/C populations are {', '.join(f'{k}: {v:,}' for k, v in dv['primary_BC_by_panel'].items())}. "
            f"Households: {dv['n_households']:,} ({dv['households_with_multiple_persons']:,} with more than one "
            f"person). The feature matrix contains only approved predictors; {dv['audit_columns_loaded']} "
            "audit-only variables are held separately and never enter fitting or selection; "
            "monetary values equal nominal values times one documented index factor per panel and "
            "reference year; reserved-code cells are missing and valid cells carry values.\n"
        )
    add("## 3. Executed scenarios and computation\n")
    acc = p["accounting"]
    rows = [
        [
            k,
            v["estimator_fits"],
            v["preprocessor_fits_attributed"],
            f"{v['seconds']:.1f}",
            v["failed_units"],
        ]
        for k, v in sorted(acc["by_family"].items())
    ]
    add("Primary scenario (five household-grouped outer folds, three inner folds):\n")
    add(
        md_table(
            [
                "family",
                "estimator fits",
                "preprocessor fits (attributed)",
                "seconds",
                "failed units",
            ],
            rows,
        )
    )
    add(
        f"\nTotal: {acc['total_estimator_fits']} estimator fits, "
        f"{acc['total_preprocessor_fits_attributed']} attributed preprocessor fits, "
        f"{acc['total_seconds']:.0f} s. Failed units: {acc['failed_units']}; outer-refit fallbacks to a "
        f"lower-ranked configuration: {acc['outer_refit_fallbacks_to_lower_ranked']}; inner configuration "
        f"failures by reason: {acc['inner_configuration_failures_by_reason'] or 'none'}.\n"
    )
    add(scenario_run_table(res))
    add("## 4. Pooled out-of-fold metrics (primary scenario, constant 2024 dollars)\n")
    add(
        "Primary metric: person-pooled RMSE, `sqrt(sum e^2 / N)` over all evaluated persons; the "
        "mean of panel RMSEs is never used as the pooled RMSE. *Ridge is a descriptive benchmark outside "
        "every roster.\n"
    )
    rows = []
    for name in SET_ORDER:
        s = p["sets"][name]
        if not s["complete"]:
            rows.append([SHORT[name], "INCOMPLETE", "", "", "", "", "", "", "", "", ""])
            continue
        m, ep = s["metrics"]["pooled"], s["metrics"]["equal_panel"]
        rows.append(
            [
                SHORT[name],
                usd(m["rmse"]),
                f"{m['mse']:.4g}",
                usd(m["mae"]),
                usd(m["bias"]),
                pct(m["aggregate_relative_error"]),
                num(m["observed_over_expected"]),
                usd(m["tweedie_deviance_p1_5"]),
                num(m["spearman"]),
                pct(m["capture"]["top_5pct"]["model"]),
                usd(ep["rmse"]),
            ]
        )
    add(
        md_table(
            [
                "model",
                "RMSE",
                "MSE",
                "MAE",
                "mean signed error",
                "aggregate rel. error",
                "O/E",
                "Tweedie dev. (p=1.5)",
                "Spearman",
                "top-5% capture",
                "equal-panel RMSE",
            ],
            rows,
        )
    )
    add(
        "\nTop-1% and top-10% capture and the per-panel metrics are in the JSON report.\n"
    )
    add("### 4.1 Panel-specific performance\n")
    rows = []
    for name in SET_ORDER:
        s = p["sets"][name]
        if not s["complete"]:
            continue
        pm = s["metrics"]["panels"]
        rows.append(
            [SHORT[name]]
            + [
                x
                for lab in sorted(pm)
                for x in (
                    usd(pm[lab]["rmse"]),
                    usd(pm[lab]["mae"]),
                    num(pm[lab]["observed_over_expected"]),
                )
            ]
        )
    labs = sorted(p["sets"]["ols"]["metrics"]["panels"])
    hdr = ["model"] + [f"{lab} {m}" for lab in labs for m in ("RMSE", "MAE", "O/E")]
    add(md_table(hdr, rows))
    add("\n### 4.2 Outer-fold performance (pooled RMSE per fold)\n")
    rows = []
    for name in SET_ORDER:
        s = p["sets"][name]
        if s["complete"]:
            rows.append([SHORT[name]] + [usd(f["rmse"]) for f in s["by_outer_fold"]])
    add(md_table(["model"] + [f"fold {i}" for i in range(5)], rows))
    add(
        "\nFolds share training data and are not independent replicates; no fold-based significance test is made.\n"
    )
    add("### 4.3 Prediction distributions and the nonnegative rule\n")
    rows = []
    for name in SET_ORDER:
        s = p["sets"][name]
        if not s["complete"]:
            continue
        d, nn = s["prediction_distribution"], s["metrics"]["nonnegative_rule"]
        q = d["quantiles"]
        rows.append(
            [
                SHORT[name],
                usd(d["mean"]),
                usd(d["sd"]),
                pct(d["share_exactly_zero"]),
                usd(q.get("p50")),
                usd(q.get("p95")),
                usd(q.get("p99")),
                pct(nn["negative_prediction_prevalence"], 2),
                usd(nn["rmse_change_from_clipping"]),
            ]
        )
    add(
        md_table(
            [
                "model",
                "mean",
                "SD",
                "share zero",
                "median",
                "p95",
                "p99",
                "negative raw prevalence",
                "RMSE change from clipping",
            ],
            rows,
        )
    )
    add(
        "\n### 4.4 Aggregate observed and predicted expenditure (constant 2024 dollars)\n"
    )
    rows = []
    for name in ("procedure:overall", "ols", "tweedie", "hgb", "persistence"):
        a = p["sets"][name]["aggregate_expenditure"]
        for lab in sorted(a):
            rows.append(
                [
                    SHORT[name],
                    lab,
                    f"{a[lab]['observed_total']:.4g}",
                    f"{a[lab]['predicted_total']:.4g}",
                    num(a[lab]["observed_over_expected"]),
                ]
            )
    add(md_table(["model", "panel", "observed total", "predicted total", "O/E"], rows))
    add("\n## 5. Selected hyperparameters and families\n")
    add(selection_tables(p))
    add("## 6. Hypothesis comparisons (descriptive)\n")
    add(hypothesis_tables(p["hypotheses"]))
    add("## 7. High-cost ranking discrimination\n")
    add(high_cost_tables(p["high_cost"]))
    add("## 8. Two-part diagnostics\n")
    add(two_part_text(p["two_part"]))
    add("## 9. Calibration diagnostics\n")
    add(calibration_tables(p["calibration"]))
    add("## 10. Survey-weighted B/C evaluation\n")
    add(weighted_table(p["sets"]))
    add("## 11. Sensitivity analyses\n")
    add(sensitivity_tables(res))
    add("## 12. Fairness diagnostics (audit-only variables)\n")
    add(fairness_text(p["fairness"]))
    add("## 13. Interpretability diagnostics\n")
    add(interpretability_text(p["interpretability"]))
    add("## 14. Full-development selection\n")
    add(full_dev_text(res.get("full_development", {})))
    add("## 15. Interpretation\n")
    ordered = [k for k in INTERPRETATION_ORDER if k in doc["interpretation"]]
    ordered += [k for k in doc["interpretation"] if k not in ordered]
    for key in ordered:
        add(f"### {key.replace('_', ' ').capitalize()}\n")
        for para in doc["interpretation"][key]:
            add(para + "\n")
    add("## 16. Limitations and deferred work\n")
    add(limitations_text(res))
    return "\n".join(lines) + "\n"


def scenario_run_table(res: Mapping[str, Any]) -> str:
    rows = []
    prim_acc = res["primary"]["accounting"]
    rows.append(
        [
            "primary",
            prim_acc["total_estimator_fits"],
            f"{prim_acc['total_seconds']:.0f}",
            "complete",
        ]
    )
    for name, s in res["sensitivities"].items():
        if "accounting" in s:
            rows.append(
                [
                    name,
                    s["accounting"]["total_estimator_fits"],
                    f"{s['accounting']['total_seconds']:.0f}",
                    "complete",
                ]
            )
        else:
            rows.append([name, "", "", s.get("status", "not run")])
    if "h1_reduced_scenario" in res:
        a = res["h1_reduced_scenario"]["accounting"]
        rows.append(
            [
                "h1_no_prior_year",
                a["total_estimator_fits"],
                f"{a['total_seconds']:.0f}",
                "complete",
            ]
        )
    for name in res.get("full_development", {}):
        rows.append([name, "", "", "complete"])
    return md_table(["scenario", "estimator fits", "seconds", "status"], rows) + "\n"


def selection_tables(p: Mapping[str, Any]) -> str:
    out = []
    rows = []
    for fam, v in sorted(p["selection"].items()):
        freq = "; ".join(
            f"{c} x{n}" for c, n in v["selected_configuration_frequency"].items()
        )
        rows.append([SHORT[fam], freq])
    out.append(
        md_table(
            ["family", "configuration selected in outer folds (x = number of folds)"],
            rows,
        )
    )
    rows = []
    for fam, v in sorted(p["selection"].items()):
        for k, b in sorted(v["grid_boundary"].items()):
            if b.get("categorical"):
                rows.append(
                    [
                        SHORT[fam],
                        k,
                        "categorical",
                        json.dumps(b["selection_frequency"]),
                        "",
                    ]
                )
            else:
                rows.append(
                    [
                        SHORT[fam],
                        k,
                        str(b["grid_values"]),
                        f"{b['folds_at_lowest_grid_value']} of {b['folds']}",
                        f"{b['folds_at_highest_grid_value']} of {b['folds']}",
                    ]
                )
    out.append("\nGrid-boundary selections (never used to expand a grid):\n")
    out.append(
        md_table(
            [
                "family",
                "hyperparameter",
                "grid values",
                "folds at lowest value",
                "folds at highest value",
            ],
            rows,
        )
    )
    rows = []
    for name in (
        "procedure:traditional",
        "procedure:actuarial",
        "procedure:nonlinear",
        "procedure:overall",
    ):
        s = p["sets"][name]
        sel = s["selected_by_fold"]
        rows.append(
            [SHORT[name], ", ".join(f"{k}: {v}" for k, v in sorted(sel.items()))]
        )
    out.append("\nFamily selected by each procedure in each outer fold:\n")
    out.append(md_table(["procedure", "selected family by outer fold"], rows))
    rows = []
    for fam, v in sorted(p["selection"].items()):
        for k, f in sorted(v["by_fold"].items()):
            rows.append(
                [
                    SHORT[fam],
                    k,
                    f["selected"],
                    f"{f['inner_rmse_equivalent']:,.0f}"
                    if f["inner_rmse_equivalent"]
                    else "n/a",
                    f["configurations_valid_inner"],
                    f["configurations_failed_inner"],
                    f["fallback_to_lower_ranked"],
                ]
            )
    out.append(
        "\nInner-validation scores of the selected configuration (sqrt of person-pooled inner MSE):\n"
    )
    out.append(
        md_table(
            [
                "family",
                "outer fold",
                "selected",
                "inner RMSE-equivalent",
                "valid configurations",
                "failed configurations",
                "fallback",
            ],
            rows,
        )
    )
    return "\n".join(out) + "\n"


def _contrast_row(label: str, c: Mapping[str, Any]) -> list[Any]:
    d = c["outer_fold_directions"]
    return [
        label,
        usd(c["comparator_pooled_rmse"]),
        usd(c["candidate_pooled_rmse"]),
        usd(c["rmse_difference_comparator_minus_candidate"]),
        pct(c["relative_rmse_improvement"]),
        usd(c["mae_difference_comparator_minus_candidate"]),
        usd(c["absolute_bias_difference_comparator_minus_candidate"]),
        num(c["spearman_difference_candidate_minus_comparator"]),
        f"{d['outer_folds_favouring_candidate']} of {d['outer_folds_total']}",
    ]


CONTRAST_HEADERS: Final = [
    "contrast (comparator -> candidate)",
    "comparator RMSE",
    "candidate RMSE",
    "RMSE difference (comparator minus candidate)",
    "relative RMSE improvement",
    "MAE difference",
    "absolute-bias difference",
    "Spearman difference (candidate minus comparator)",
    "folds favouring candidate",
]


def hypothesis_tables(h: Mapping[str, Any]) -> str:
    out = [
        "Positive differences favour the candidate. All contrasts are descriptive; no p-values or significance tests are computed on cross-validation folds.\n"
    ]
    rows = []
    h1 = h["H1"]
    if "procedure_contrast" in h1:
        rows.append(
            _contrast_row(
                "H1: 35-variable -> 54-variable traditional procedure",
                h1["procedure_contrast"],
            )
        )
        if "same_class_sensitivity" in h1:
            rows.append(
                _contrast_row(
                    "H1 same-class sensitivity",
                    h1["same_class_sensitivity"]["contrast"],
                )
            )
    h2 = h["H2"]
    rows.append(_contrast_row("H2: OLS -> nested actuarial procedure", h2["contrast"]))
    for k, c in h2["standalone_families_vs_ols"].items():
        if "outer_fold_directions" in c:
            rows.append(_contrast_row(f"H2 standalone: OLS -> {k}", c))
    if "ridge_descriptive_not_a_comparator" in h2:
        rows.append(
            _contrast_row(
                "descriptive: OLS -> ridge (not a comparator)",
                h2["ridge_descriptive_not_a_comparator"],
            )
        )
    h3 = h["H3"]
    rows.append(
        _contrast_row(
            "H3: nested actuarial -> nested nonlinear procedure", h3["contrast"]
        )
    )
    rows.append(
        _contrast_row(
            "H3 original frozen variant: traditional winner -> HGB",
            h3["original_frozen_variant"]["contrast"],
        )
    )
    out.append(md_table(CONTRAST_HEADERS, rows))
    if "policy_verification" in h1:
        v = h1["policy_verification"]
        out.append(
            f"\nH1 policy verification: primary {v['n_primary']} variables, reduced {v['n_reduced']}; removed "
            f"({len(v['removed_variables'])}): {', '.join(v['removed_variables'])}; expenditure-derived "
            f"predictors absent from the reduced policy: {v['expenditure_derived_predictors_absent_from_reduced']}; "
            f"utilization counts retained: {v['utilization_counts_retained']}. "
            "The H1 comparison is the incremental predictive value of access to expenditure information, "
            "not a causal feature effect.\n"
        )
        fr = h1["family_selection_frequency"]
        out.append(
            f"Family selected by the traditional procedure: primary policy {fr['primary_policy']}; reduced policy {fr['reduced_policy']}.\n"
        )
    out.append(
        f"\nH2 actuarial family selection: {h2['family_selection_frequency']}. H3 selection frequencies: {h3['family_selection_frequency']}.\n"
    )
    out.append(
        "\n### H1-H3 panel-specific RMSE differences (comparator minus candidate)\n"
    )
    rows = []
    for label, c in (
        ("H1", h1.get("procedure_contrast")),
        ("H2", h2["contrast"]),
        ("H3", h3["contrast"]),
    ):
        if c:
            rows.append(
                [label]
                + [
                    usd(v)
                    for _, v in sorted(
                        c["panel_rmse_difference_comparator_minus_candidate"].items()
                    )
                ]
            )
    labs = sorted(h2["contrast"]["panel_rmse_difference_comparator_minus_candidate"])
    out.append(md_table(["contrast", *labs], rows))
    out.append("\n### H4: top-fraction capture (descriptive)\n")
    rows = []
    h4 = h["H4"]
    for scope, blocks in [("pooled", h4["person_pooled"])] + [
        (k, v) for k, v in sorted(h4["by_panel"].items())
    ]:
        for label in ("top_1pct", "top_5pct", "top_10pct"):
            b = blocks[label]
            rows.append(
                [
                    scope,
                    label,
                    int(b["capacity_k"]),
                    pct(b["model_share"]),
                    pct(b["historical_ranking_share"]),
                    pct(b["perfect_hindsight_share"]),
                    pct(b["random_expectation_share"]),
                    num(b["absolute_improvement_percentage_points"], 2),
                    pct(b["relative_improvement"]),
                    num(b["fraction_of_hindsight_model"]),
                    num(b["fraction_of_hindsight_historical"]),
                ]
            )
    out.append(
        md_table(
            [
                "scope",
                "capacity",
                "k",
                "overall procedure share",
                "prior-year ranking share",
                "perfect hindsight",
                "random expectation",
                "improvement (pp)",
                "relative improvement",
                "fraction of hindsight (model)",
                "fraction of hindsight (prior-year)",
            ],
            rows,
        )
    )
    out.append(
        "\nRanking ties are broken by ascending original index (the frozen convention). Capacity is not optimized and nothing is selected on capture; no savings interpretation.\n"
    )
    return "\n".join(out) + "\n"


def high_cost_tables(hc: Mapping[str, Any]) -> str:
    out = [hc["note"] + "\n"]
    rows = []
    for name in ("procedure:overall", "ols", "tweedie", "hgb", "persistence"):
        s = hc["sets"][name]
        for key, label in (
            ("100000", "$100,000"),
            ("50000", "$50,000"),
            ("25000", "$25,000"),
        ):
            r = s["fixed"][key]
            if r.get("suppressed"):
                rows.append([SHORT[name], label, "suppressed", "", "", "", "", ""])
                continue
            c5 = r["at_capacity"]["top_5pct"]
            rows.append(
                [
                    SHORT[name],
                    label,
                    r["n_events"],
                    pct(r["prevalence"], 2),
                    num(r["auc"]),
                    num(r["average_precision"]),
                    pct(c5["precision"]),
                    pct(c5["recall"]),
                ]
            )
        r = s["fold_specific_p95"]
        if not r.get("suppressed"):
            c5 = r["at_capacity"]["top_5pct"]
            rows.append(
                [
                    SHORT[name],
                    "training-fold p95 (fold specific)",
                    r["n_events"],
                    pct(r["prevalence"], 2),
                    num(r["auc"]),
                    num(r["average_precision"]),
                    pct(c5["precision"]),
                    pct(c5["recall"]),
                ]
            )
    out.append(
        md_table(
            [
                "score",
                "event definition",
                "events",
                "prevalence",
                "ROC-AUC",
                "average precision",
                "precision at top 5%",
                "recall at top 5%",
            ],
            rows,
        )
    )
    out.append(
        "\nPrecision and recall at the top 1% and 10% capacities, and all other sets, are in the JSON report. Scores are conditional means, not probabilities; no dedicated classifier was fitted.\n"
    )
    return "\n".join(out) + "\n"


def two_part_text(tp: Mapping[str, Any]) -> str:
    if not tp.get("complete"):
        return f"Two-part diagnostics unavailable: {tp.get('reason', '')}\n"
    sev, unc = tp["positive_severity"], tp["unconditional"]
    out = [
        f"Observed positive-expenditure prevalence {pct(tp['positive_prevalence_observed'], 2)}; mean predicted probability "
        f"{pct(tp['mean_predicted_probability'], 2)}; Brier score {tp['brier_score']:.4f} against a constant-prevalence baseline "
        f"{tp['brier_score_constant_prevalence_baseline']:.4f}. Positive-severity RMSE {money(sev['rmse'])}, MAE {money(sev['mae'])}, "
        f"bias {money(sev['bias'])} (predicted/observed mean {num(sev['mean_ratio_predicted_over_observed'])}). "
        f"Unconditional RMSE {money(unc['rmse'])}, bias {money(unc['bias'])}. Identity E = p x severity holds to relative 1e-9: "
        f"{tp['identity_E_equals_p_times_severity']['holds_to_relative_1e-9']}. The Gamma part is fitted to positive "
        "outcomes only. No calibrator and no severity distribution was fitted.\n",
    ]
    rows = [
        [i + 1, b["n"], num(b["mean_predicted"], 4), num(b["observed_rate"], 4)]
        for i, b in enumerate(tp["calibration_bins"])
    ]
    out.append(
        md_table(
            ["probability bin", "persons", "mean predicted", "observed rate"], rows
        )
    )
    return "\n".join(out) + "\n"


def calibration_tables(cal: Mapping[str, Any]) -> str:
    out = []
    for name in ("procedure:overall", "ols", "hgb"):
        c = cal[name]
        g = c["by_predicted_group"]
        rows = [
            [
                i + 1,
                d["n"],
                usd(d.get("mean_predicted")),
                usd(d.get("mean_observed")),
                num(d.get("observed_over_expected")),
                usd(d.get("mean_signed_error")),
            ]
            for i, d in enumerate(g["deciles"])
        ]
        for label, d in g["top_groups"].items():
            rows.append(
                [
                    label,
                    d["n"],
                    usd(d.get("mean_predicted")),
                    usd(d.get("mean_observed")),
                    num(d.get("observed_over_expected")),
                    usd(d.get("mean_signed_error")),
                ]
            )
        out.append(
            f"\n**{SHORT[name]}**: calibration by predicted-expenditure group (ascending; top groups last)\n"
        )
        out.append(
            md_table(
                [
                    "group",
                    "persons",
                    "mean predicted",
                    "mean observed",
                    "O/E",
                    "mean signed error",
                ],
                rows,
            )
        )
    c = cal["procedure:overall"]
    for key, title in (
        ("error_by_observed_range", "observed"),
        ("error_by_prior_year_range", "prior-year"),
    ):
        rows = [
            [
                d["range"],
                d["n"],
                usd(d.get("mean_observed")),
                usd(d.get("mean_predicted")),
                usd(d.get("mean_signed_error")),
                usd(d.get("mae")),
                usd(d.get("rmse")),
            ]
            for d in c[key]
        ]
        out.append(
            f"\n**Overall procedure**: error by {title} expenditure range (distinct from calibration by predicted groups)\n"
        )
        out.append(
            md_table(
                [
                    "range (USD)",
                    "persons",
                    "mean observed",
                    "mean predicted",
                    "mean signed error",
                    "MAE",
                    "RMSE",
                ],
                rows,
            )
        )
    out.append(
        "\nNo correction was fitted and predictions were not altered; formal calibration is reserved for Phase 5.\n"
    )
    return "\n".join(out) + "\n"


def weighted_table(sets: Mapping[str, Any]) -> str:
    rows = []
    for name in SET_ORDER:
        s = sets[name]
        if not s["complete"]:
            continue
        w = s["survey_weighted"]
        sw, uw = w["survey_weighted"], w["unweighted_same_population"]
        rows.append(
            [
                SHORT[name],
                usd(uw["equal_panel_rmse"]),
                usd(sw["equal_panel_rmse"]),
                usd(sw["composite_weighted_rmse"]),
                usd(uw["mae"]),
                usd(sw["equal_panel_mae"]),
                usd(uw["bias"]),
                usd(sw["equal_panel_bias"]),
            ]
        )
    return (
        "Same amended B/C rows (positive LONGWT) for weighted and unweighted statistics; weighted values are "
        "equal-panel (headline) and composite across panels; models were fitted unweighted; no variance is "
        "estimated.\n\n"
        + md_table(
            [
                "model",
                "unweighted equal-panel RMSE",
                "weighted equal-panel RMSE",
                "weighted composite RMSE",
                "unweighted MAE",
                "weighted equal-panel MAE",
                "unweighted bias",
                "weighted equal-panel bias",
            ],
            rows,
        )
        + "\n"
    )


def sensitivity_tables(res: Mapping[str, Any]) -> str:
    out = []
    rows = []
    for name, s in res["sensitivities"].items():
        if "scenario" not in s:
            rows.append([name, s.get("status", ""), "", "", "", "", ""])
            continue
        for pn, c in s["comparison_to_primary"].items():
            if "rmse_change_scenario_minus_primary" in c:
                rows.append(
                    [
                        name,
                        pn,
                        usd(c["primary_rmse"]),
                        usd(c["scenario_rmse"]),
                        usd(c["rmse_change_scenario_minus_primary"]),
                        pct(c["relative_rmse_change"]),
                        s["roster"].split(" (")[0],
                    ]
                )
            else:
                rows.append(
                    [
                        name,
                        pn,
                        num(c["primary_normalized_rmse"]),
                        num(c["scenario_normalized_rmse"]),
                        "normalized",
                        "",
                        s["roster"].split(" (")[0],
                    ]
                )
    out.append(
        md_table(
            [
                "sensitivity",
                "procedure",
                "matched primary RMSE",
                "scenario RMSE",
                "RMSE change",
                "relative change",
                "roster",
            ],
            rows,
        )
    )
    for name, s in res["sensitivities"].items():
        if "scenario" in s:
            out.append(
                f"\n- **{name}**: {s['role']}. Comparator: {s['comparator_label']}."
            )
    out.append("")
    # selection under sensitivities
    rows = []
    for name, s in res["sensitivities"].items():
        if "procedures" in s:
            for pn, pr in s["procedures"].items():
                rows.append(
                    [
                        name,
                        pn,
                        ", ".join(
                            f"{k}: {v}"
                            for k, v in sorted(pr["selected_by_fold"].items())
                        ),
                    ]
                )
    out.append("\nFamily selected per outer fold under each sensitivity:\n")
    out.append(
        md_table(["sensitivity", "procedure", "selected family by outer fold"], rows)
    )
    r = res["restricted_roster_primary"]
    out.append(
        "\nMatched restricted-roster primary (no random forest): " + r["label"] + "\n"
    )
    rows = [
        [SHORT.get("procedure:" + n, n), usd(v["metrics"]["pooled"]["rmse"])]
        for n, v in r["procedures"].items()
        if v.get("complete")
    ]
    out.append(md_table(["procedure (no RF)", "pooled RMSE"], rows))
    out.append(
        "\nThe Panel 26 -> Panel 27 sensitivity uses the full primary roster including random forest, makes every "
        "preprocessing, tuning and selection decision on Panel 26 only and is reported separately; it is not a "
        "strictly non-overlapping calendar-period evaluation. The nominal-dollar sensitivity is compared on "
        "scale-free metrics only; the survey-weighted evaluation is Section 10.\n"
    )
    return "\n".join(out) + "\n"


def fairness_text(f: Mapping[str, Any]) -> str:
    if "variables" not in f:
        return f.get("status", "") + "\n"
    out = [f["policy"] + "\n"]
    for var, by_set in sorted(f["variables"].items()):
        s = by_set.get("procedure:overall", {})
        rows = []
        for g, v in sorted(s.items()):
            if v.get("suppressed"):
                rows.append([g, "suppressed", "", "", "", "", ""])
            else:
                rows.append(
                    [
                        g,
                        v["n"],
                        usd(v["rmse"]),
                        usd(v["mae"]),
                        usd(v["mean_signed_error"]),
                        num(v["observed_over_expected"]),
                        pct(v["share_of_group_in_predicted_top_5pct"]),
                    ]
                )
        out.append(f"\n**{var}** (overall procedure)\n")
        out.append(
            md_table(
                [
                    "group",
                    "persons",
                    "RMSE",
                    "MAE",
                    "mean signed error",
                    "O/E",
                    "in predicted top 5%",
                ],
                rows,
            )
        )
    out.append(
        "\nGroup differences are descriptive of predictive performance only; they are not evidence of discrimination, causal effects or regulatory compliance, and the audit variables were never used in fitting or selection. OLS and persistence results by group are in the JSON.\n"
    )
    return "\n".join(out) + "\n"


def interpretability_text(i: Mapping[str, Any]) -> str:
    out = [i["policy"] + "\n"]
    for fam in ("ols", "ridge", "tweedie"):
        if fam in i and i[fam].get("available"):
            e = i[fam]
            top = ", ".join(
                f"{t['variable']} ({t['mean_magnitude']:.3g})"
                for t in e["top_variables_mean_magnitude"][:5]
            )
            out.append(
                f"- **{SHORT[fam]}**: top standardized-coefficient magnitudes (by original variable): {top}. Mean pairwise rank correlation across folds {num(e['mean_pairwise_rank_correlation_across_folds'])}; share of the top 10 present in every fold {num(e['share_of_top10_present_in_every_fold'])}; share of common columns with constant sign {num(e.get('share_of_common_columns_with_constant_sign_across_folds'))}."
            )
    if "design_rank_and_conditioning" in i.get("ols", {}):
        d = i["ols"]["design_rank_and_conditioning"]
        out.append(
            f"- **OLS design**: rank-deficient folds {d['rank_deficient_folds']}; rank by fold {d['rank_by_fold']}; condition numbers {[None if c is None else float(f'{c:.3g}') for c in d['condition_number_by_fold']]}."
        )
    if "ridge" in i:
        out.append(
            f"- **Ridge regularization**: coefficient-norm ratio ridge/OLS by fold {[round(x, 3) for x in i['ridge'].get('coefficient_norm_ratio_ridge_over_ols_by_fold', [])]}; selected alpha {i['ridge'].get('selected_alpha_by_fold')}."
        )
    if "tweedie" in i:
        out.append(
            f"- **Tweedie convergence**: solver iterations by fold {i['tweedie'].get('solver_iterations_by_fold')}; selected {i['tweedie'].get('selected_by_fold')}."
        )
    if "two_part" in i:
        for part in ("logistic_part", "gamma_part"):
            e = i["two_part"][part]
            if e.get("available"):
                top = ", ".join(
                    f"{t['variable']} ({t['mean_magnitude']:.3g})"
                    for t in e["top_variables_mean_magnitude"][:5]
                )
                out.append(
                    f"- **Two-part {part.replace('_', ' ')}**: top magnitudes {top}; rank correlation across folds {num(e['mean_pairwise_rank_correlation_across_folds'])}."
                )
    if "rf" in i and i["rf"].get("available"):
        e = i["rf"]
        top = ", ".join(
            f"{t['variable']} ({t['mean_magnitude']:.3f})"
            for t in e["top_variables_mean_magnitude"][:5]
        )
        out.append(
            f"- **Random forest impurity importance**: top {top}; rank correlation across folds {num(e['mean_pairwise_rank_correlation_across_folds'])}. {e['kind']}."
        )
    out.append(
        f"- **Permutation importance**: {i['permutation_importance']['status']} ({i['permutation_importance']['reason']})."
    )
    out.append(
        "\nImportances and coefficients were not used for feature selection and are not causal."
    )
    return "\n".join(out) + "\n"


def full_dev_text(fd: Mapping[str, Any]) -> str:
    if not fd:
        return "Full-development selection was not run.\n"
    out = []
    for name, b in fd.items():
        out.append(f"**{name}**: {b['status']}\n")
        rows = [
            [k, v["selected_configuration"]] for k, v in sorted(b["families"].items())
        ]
        out.append(
            md_table(["family", "configuration selected on all development rows"], rows)
        )
        rows = [
            [
                k,
                v["selected_family"],
                v["selected_configuration"],
                usd(v["in_sample_refit_rmse_not_out_of_sample"])
                if v["complete"]
                else "n/a",
                ", ".join(v["roster"]),
            ]
            for k, v in sorted(b["procedures"].items())
        ]
        out.append(
            "\n"
            + md_table(
                [
                    "procedure",
                    "selected family",
                    "selected configuration",
                    "in-sample refit RMSE (NOT out-of-sample)",
                    "roster",
                ],
                rows,
            )
            + "\n"
        )
    out.append(
        "Models and person-level refit predictions are stored only in git-ignored locations and were not committed. No final-holdout protocol is frozen here.\n"
    )
    return "\n".join(out)


def limitations_text(res: Mapping[str, Any]) -> str:
    deferred = [k for k, v in res["sensitivities"].items() if "scenario" not in v]
    items = [
        "All results are development cross-validation on two panels (HC-244, HC-252); the household-grouped folds do not respect shared PSUs, so out-of-fold estimates are optimistic about between-fold independence and carry selection bias. No survey-design variance is estimated; an ordinary household bootstrap would not be a complete complex-survey variance estimator.",
        "H1-H3 are not confirmed and H4 is not confirmatory. The confirmatory family was not expanded; the nested nonlinear/actuarial and same-class H1 definitions follow amendment 002.",
        "Pooled RMSE is dominated by a small number of very large expenditures; differences of a few percent are within heavy-tail noise.",
        "The eight- versus ten-source expenditure reconciliation remains unresolved; rounding is only a possible explanation and official values are unchanged.",
        "The annual condition-flag information timing is unresolved; the condition-flag policy is a sensitivity only.",
        "Restricted-roster sensitivities exclude random forest by prespecified, cost-based rule and are comparable only with the matched restricted primary.",
        "Synthetic validation does not prove validity for the MEPS population; MEPS total expenditure is not insurer-paid claims or employer liability.",
        "Permutation importance was deferred (optional and bounded by the budget).",
        "No license is assigned to MEPS data; no data, person-level prediction or model is committed.",
    ]
    if deferred:
        items.append("Deferred or not run: " + ", ".join(deferred) + ".")
    return "\n".join(f"- {i}" for i in items) + "\n"


# ------------------------------------------------------------------ figures
def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": DPI,
            "savefig.dpi": DPI,
            "font.size": 9,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _save(fig: Any, directory: Path, name: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.png"
    fig.savefig(path, format="png", metadata={"Software": None}, bbox_inches="tight")
    plt.close(fig)
    return path


def _bar_colors(names: Sequence[str]) -> list[str]:
    out = []
    for n in names:
        if n.startswith("procedure"):
            out.append(COLORS["accent"])
        elif n in ("mean", "persistence"):
            out.append(COLORS["base"])
        elif n == "ridge":
            out.append(COLORS["light"])
        else:
            out.append(COLORS["primary"])
    return out


def render_figures(doc: Mapping[str, Any], directory: Path) -> list[Path]:
    _style()
    res = doc["results"]
    p = res["primary"]
    sets = {n: p["sets"][n] for n in SET_ORDER if p["sets"][n]["complete"]}
    paths: list[Path] = []
    names = list(sets)

    # 1 RMSE and MAE
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for a, key, title in (
        (ax[0], "rmse", "Pooled RMSE (USD)"),
        (ax[1], "mae", "MAE (USD)"),
    ):
        vals = [sets[n]["metrics"]["pooled"][key] for n in names]
        a.barh([SHORT[n] for n in names], vals, color=_bar_colors(names))
        a.set_title(title)
        a.invert_yaxis()
    fig.suptitle(
        "Out-of-fold performance, constant 2024 USD (grey: benchmarks; blue: families; orange: procedures; *ridge descriptive)",
        fontsize=9,
    )
    paths.append(_save(fig, directory, FIGURES[0][0]))

    # 2 aggregate observed vs predicted
    fig, ax = plt.subplots(figsize=(8, 4.2))
    panels = sorted(sets["ols"]["aggregate_expenditure"])
    panels = [x for x in panels if x != "pooled"]
    width = 0.8 / (len(panels) + 1)
    x = np.arange(len(names))
    obs = {
        lab: sets["ols"]["aggregate_expenditure"][lab]["observed_total"]
        for lab in panels
    }
    for i, lab in enumerate(panels):
        ratio = [
            sets[n]["aggregate_expenditure"][lab]["predicted_total"] / obs[lab]
            for n in names
        ]
        ax.bar(x + i * width, ratio, width, label=lab, color=COLORS.get(lab))
    ax.axhline(1.0, color="black", lw=1)
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels([SHORT[n] for n in names], rotation=60, ha="right")
    ax.set_ylabel("predicted / observed aggregate expenditure")
    ax.set_title("Aggregate predicted over observed (1.0 = perfect aggregate)")
    ax.legend()
    paths.append(_save(fig, directory, FIGURES[1][0]))

    # 3 calibration by prediction group
    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    for a, name in zip(ax, ("procedure:overall", "ols", "hgb"), strict=True):
        g = p["calibration"][name]["by_predicted_group"]
        dec = [d for d in g["deciles"] if not d.get("suppressed")]
        mp = [d["mean_predicted"] for d in dec]
        mo = [d["mean_observed"] for d in dec]
        a.plot(mp, mo, "o-", color=COLORS["primary"])
        top = [
            g["top_groups"][k]
            for k in ("top_5pct", "top_1pct")
            if not g["top_groups"][k].get("suppressed")
        ]
        a.plot(
            [t["mean_predicted"] for t in top],
            [t["mean_observed"] for t in top],
            "s",
            color=COLORS["alt"],
            label="top 5% / top 1%",
        )
        hi = max(
            mp
            + mo
            + [t["mean_predicted"] for t in top]
            + [t["mean_observed"] for t in top]
        )
        a.plot([0, hi], [0, hi], "k--", lw=1)
        a.set_xlabel("mean predicted (USD)")
        a.set_ylabel("mean observed (USD)")
        a.set_title(SHORT[name])
        a.legend()
    fig.suptitle(
        "Calibration by predicted-expenditure group (deciles; dashed = identity)",
        fontsize=9,
    )
    paths.append(_save(fig, directory, FIGURES[2][0]))

    h = p["hypotheses"]

    def contrast_fig(
        idx: int, items: Sequence[tuple[str, Mapping[str, Any]]], title: str
    ) -> None:
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
        labels = [t[0] for t in items]
        rel = [100 * t[1]["relative_rmse_improvement"] for t in items]
        ax[0].barh(
            labels,
            rel,
            color=[COLORS["accent"] if r > 0 else COLORS["alt"] for r in rel],
        )
        ax[0].axvline(0, color="black", lw=1)
        ax[0].set_xlabel("relative pooled-RMSE improvement of candidate (%)")
        ax[0].invert_yaxis()
        folds = items[0][1]["outer_fold_directions"]["folds"]
        for lab, c in items:
            d = [
                f["rmse_difference_comparator_minus_candidate"]
                for f in c["outer_fold_directions"]["folds"]
            ]
            ax[1].plot(range(len(d)), d, "o-", label=lab)
        ax[1].axhline(0, color="black", lw=1)
        ax[1].set_xticks(range(len(folds)))
        ax[1].set_xlabel("outer fold")
        ax[1].set_ylabel("RMSE difference (comparator minus candidate, USD)")
        ax[1].legend(fontsize=7)
        fig.suptitle(title + " (positive favours candidate; descriptive)", fontsize=9)
        paths.append(_save(fig, directory, FIGURES[idx][0]))

    h1 = h["H1"]
    items1 = (
        [("H1 54 vs 35 variables", h1["procedure_contrast"])]
        if "procedure_contrast" in h1
        else []
    )
    if "same_class_sensitivity" in h1:
        items1.append(("H1 same-class", h1["same_class_sensitivity"]["contrast"]))
    contrast_fig(3, items1, "H1: access to expenditure information")
    items2 = [("H2 actuarial vs OLS", h["H2"]["contrast"])]
    items2 += [
        (f"OLS vs {k}", c)
        for k, c in h["H2"]["standalone_families_vs_ols"].items()
        if "outer_fold_directions" in c
    ]
    contrast_fig(4, items2, "H2: actuarial vs OLS")
    items3 = [
        ("H3 nonlinear vs actuarial", h["H3"]["contrast"]),
        ("frozen: HGB vs traditional", h["H3"]["original_frozen_variant"]["contrast"]),
    ]
    contrast_fig(5, items3, "H3: nonlinear vs actuarial")

    # 7 capture curves
    cc = p["capture_curves"]
    fig, ax = plt.subplots(figsize=(7, 4.4))
    fr = [100 * f for f in cc["fractions"]]
    ax.plot(
        fr, [100 * v for v in cc["perfect_hindsight"]], "k-", label="perfect hindsight"
    )
    ax.plot(
        fr,
        [100 * v for v in cc["random_expectation"]],
        "k:",
        label="random expectation",
    )
    for name, col in (
        ("procedure:overall", COLORS["accent"]),
        ("persistence", COLORS["alt"]),
        ("ols", COLORS["primary"]),
        ("hgb", COLORS["light"]),
    ):
        if name in cc["sets"]:
            ax.plot(
                fr,
                [100 * v for v in cc["sets"][name]],
                "o-",
                color=col,
                label=SHORT[name]
                + (" (prior-year ranking)" if name == "persistence" else ""),
            )
    ax.set_xlabel("capacity: top share of persons ranked (%)")
    ax.set_ylabel("share of realized expenditure captured (%)")
    ax.set_title("Top-fraction capture (descriptive; no capacity optimized)")
    ax.legend(fontsize=8)
    paths.append(_save(fig, directory, FIGURES[6][0]))

    # 8 high-cost discrimination
    hc = p["high_cost"]["sets"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    keys = [
        ("25000", "$25k"),
        ("50000", "$50k"),
        ("100000", "$100k"),
        ("p95", "train-fold p95"),
    ]
    show = ("procedure:overall", "ols", "tweedie", "hgb", "persistence")
    wd = 0.8 / len(show)
    for j, name in enumerate(show):
        for a, metric in ((ax[0], "auc"), (ax[1], "average_precision")):
            vals = []
            for k, _ in keys:
                r = (
                    hc[name]["fold_specific_p95"]
                    if k == "p95"
                    else hc[name]["fixed"][k]
                )
                vals.append(
                    np.nan
                    if r.get("suppressed") or r.get(metric) is None
                    else r[metric]
                )
            a.bar(np.arange(len(keys)) + j * wd, vals, wd, label=SHORT[name])
    for a, t in zip(ax, ("ROC-AUC", "Average precision"), strict=True):
        a.set_xticks(np.arange(len(keys)) + 0.4 - wd / 2)
        a.set_xticklabels([k[1] for k in keys])
        a.set_title(t)
    ax[0].set_ylim(0.5, 1.0)
    ax[1].legend(fontsize=7)
    fig.suptitle(
        "Ranking discrimination of conditional-mean scores (not probabilities); fixed thresholds pooled, p95 fold specific",
        fontsize=9,
    )
    paths.append(_save(fig, directory, FIGURES[7][0]))

    # 9 panel-specific
    fig, ax = plt.subplots(figsize=(9, 4.2))
    labs = sorted(sets["ols"]["metrics"]["panels"])
    x = np.arange(len(names))
    wd = 0.8 / len(labs)
    for i, lab in enumerate(labs):
        ax.bar(
            x + i * wd,
            [sets[n]["metrics"]["panels"][lab]["rmse"] for n in names],
            wd,
            label=lab,
            color=COLORS.get(lab),
        )
    ax.set_xticks(x + wd / 2)
    ax.set_xticklabels([SHORT[n] for n in names], rotation=60, ha="right")
    ax.set_ylabel("panel RMSE (USD)")
    ax.set_title("Panel-specific out-of-fold RMSE")
    ax.legend()
    paths.append(_save(fig, directory, FIGURES[8][0]))

    # 10 sensitivities
    rows = []
    for name, s in res["sensitivities"].items():
        for pn, c in s.get("comparison_to_primary", {}).items():
            if "relative_rmse_change" in c:
                rows.append((f"{name}\n{pn}", 100 * c["relative_rmse_change"]))
    fig, ax = plt.subplots(figsize=(9, max(3.5, 0.3 * len(rows) + 1)))
    if rows:
        ax.barh(
            [r[0].replace("\n", ": ") for r in rows],
            [r[1] for r in rows],
            color=[COLORS["alt"] if r[1] > 0 else COLORS["accent"] for r in rows],
        )
        ax.invert_yaxis()
    ax.axvline(0, color="black", lw=1)
    ax.set_xlabel(
        "relative pooled-RMSE change vs matched primary (%; positive = worse)"
    )
    ax.set_title(
        "Sensitivity analyses (restricted-roster ones are compared with the restricted primary)"
    )
    paths.append(_save(fig, directory, FIGURES[9][0]))

    # 11 two-part components
    tp = p["two_part"]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    bins = tp["calibration_bins"]
    ax[0].plot(
        [b["mean_predicted"] for b in bins],
        [b["observed_rate"] for b in bins],
        "o-",
        color=COLORS["primary"],
    )
    ax[0].plot([0, 1], [0, 1], "k--", lw=1)
    ax[0].set_xlabel("mean predicted P(positive)")
    ax[0].set_ylabel("observed positive rate")
    ax[0].set_title("Logistic part (bins)")
    sev, unc = tp["positive_severity"], tp["unconditional"]
    ax[1].bar(
        ["severity RMSE", "severity MAE", "unconditional RMSE"],
        [sev["rmse"], sev["mae"], unc["rmse"]],
        color=[COLORS["primary"], COLORS["light"], COLORS["accent"]],
    )
    ax[1].set_ylabel("USD")
    ax[1].set_title("Error of the components")
    ax[1].tick_params(axis="x", labelrotation=20)
    ax[2].bar(
        ["bias: severity", "bias: unconditional"],
        [sev["bias"], unc["bias"]],
        color=[COLORS["alt"], COLORS["base"]],
    )
    ax[2].axhline(0, color="black", lw=1)
    ax[2].set_ylabel("mean signed error (USD)")
    ax[2].set_title("Bias (predicted minus observed)")
    paths.append(_save(fig, directory, FIGURES[10][0]))

    # 12 outer fold RMSE
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for name in (
        "procedure:traditional",
        "procedure:actuarial",
        "procedure:nonlinear",
        "procedure:overall",
        "persistence",
    ):
        s = p["sets"][name]
        ax.plot(
            [f["outer_fold"] for f in s["by_outer_fold"]],
            [f["rmse"] for f in s["by_outer_fold"]],
            "o-",
            label=SHORT[name],
        )
    ax.set_xlabel("outer fold")
    ax.set_ylabel("fold RMSE (USD)")
    ax.set_xticks(range(5))
    ax.set_title(
        "Outer-fold RMSE (folds share training data; not independent replicates)"
    )
    ax.legend(fontsize=8)
    paths.append(_save(fig, directory, FIGURES[11][0]))
    return paths


# ----------------------------------------------------------------- notebook
def build_notebook() -> dict[str, Any]:
    def md(text: str) -> dict[str, Any]:
        return {
            "cell_type": "markdown",
            "metadata": {},
            "source": text.splitlines(keepends=True),
        }

    def code(text: str) -> dict[str, Any]:
        return {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": text.splitlines(keepends=True),
        }

    figure_names = "\n".join(f'    "{n}",' for n, _ in FIGURES)
    cells = [
        md(
            "# 02 - Model development (Phase 4B)\n\nPresentation layer only. Every number is read from "
            "`reports/model_development.json`, produced by the tested modules in "
            "`healthcare_cost.modeling` (`python -m healthcare_cost.modeling.run report`). The notebook "
            "computes nothing from person-level data and fits nothing. " + WARNING
        ),
        code(
            "import json\nimport os\nfrom pathlib import Path\n\nimport matplotlib\n\n"
            'matplotlib.use("Agg")\n'
            "import matplotlib.image as mpimg\nimport matplotlib.pyplot as plt\nimport pandas as pd\n\n"
            'ROOT = Path(os.environ.get("HEALTHCARE_COST_ROOT", ".")).resolve()\n'
            'if not (ROOT / "reports").is_dir():\n    ROOT = ROOT.parent\n'
            'report = json.loads((ROOT / "reports/model_development.json").read_text())\n'
            'res = report["results"]\nprim = res["primary"]'
        ),
        md("## Provenance"),
        code(
            "pd.Series(\n"
            '    {k: v for k, v in report["provenance"].items() if k != "software_versions"},\n'
            '    name="value",\n'
            ").to_frame()"
        ),
        md("## Pooled out-of-fold metrics (constant 2024 USD)"),
        code(
            "rows = []\n"
            'for name, s in prim["sets"].items():\n'
            '    if s["complete"]:\n'
            '        m = s["metrics"]["pooled"]\n'
            "        rows.append(\n"
            "            {\n"
            '                "set": name,\n'
            '                "rmse": m["rmse"],\n'
            '                "mae": m["mae"],\n'
            '                "bias": m["bias"],\n'
            '                "O/E": m["observed_over_expected"],\n'
            '                "spearman": m["spearman"],\n'
            "            }\n"
            "        )\n"
            'pd.DataFrame(rows).set_index("set").round(3)'
        ),
        md("## Hypothesis contrasts (descriptive; positive favours the candidate)"),
        code(
            "rows = []\n"
            'h = prim["hypotheses"]\n'
            "for label, c in [\n"
            '    ("H1", h["H1"].get("procedure_contrast")),\n'
            '    ("H2", h["H2"]["contrast"]),\n'
            '    ("H3", h["H3"]["contrast"]),\n'
            "]:\n"
            "    if c:\n"
            "        rows.append(\n"
            "            {\n"
            '                "contrast": label,\n'
            '                "comparator_rmse": c["comparator_pooled_rmse"],\n'
            '                "candidate_rmse": c["candidate_pooled_rmse"],\n'
            '                "relative_improvement": c["relative_rmse_improvement"],\n'
            "            }\n"
            "        )\n"
            'pd.DataFrame(rows).set_index("contrast").round(4)'
        ),
        md("## Figures (aggregate only)"),
        code(
            f"for name in [\n{figure_names}\n]:\n"
            '    img = mpimg.imread(ROOT / "reports/figures" / f"{name}.png")\n'
            "    fig, ax = plt.subplots(figsize=(10, 5))\n"
            "    ax.imshow(img)\n"
            '    ax.axis("off")\n'
            "    plt.show()"
        ),
        md("## Interpretation"),
        code(
            'for key, paras in report["interpretation"].items():\n'
            '    print(key.replace("_", " ").upper())\n'
            "    for para in paras:\n"
            '        print("  -", para)'
        ),
        md(
            "Regenerate everything (no refitting): `python -m healthcare_cost.modeling.run render`."
        ),
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def render(root: Path) -> dict[str, Any]:
    """Regenerate the markdown report, figures and notebook from the committed JSON."""
    doc = json.loads((root / REPORT_JSON).read_text("ascii"))
    problems = disclosure.audit_report(doc)
    if problems:
        raise ValueError("disclosure audit failed: " + "; ".join(problems[:8]))
    (root / REPORT_MD).write_text(render_markdown(doc), "utf-8")
    figs = render_figures(doc, root / FIGURE_DIR)
    nb = root / NOTEBOOK
    nb.parent.mkdir(parents=True, exist_ok=True)
    nb.write_text(
        json.dumps(build_notebook(), indent=1, sort_keys=True) + "\n", "utf-8"
    )
    return {
        "markdown": REPORT_MD,
        "figures": [f.name for f in figs],
        "notebook": NOTEBOOK,
    }

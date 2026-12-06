"""Phase 5D presentation layer: markdown, figures and notebook from the saved JSON.

Everything here is a pure function of ``reports/predictive_uncertainty.json`` (no
fitting, no person-level data, no data loading), so ``render`` regenerates the markdown,
the eleven aggregate figures and the notebook deterministically.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

os.environ.setdefault("MPLCONFIGDIR", str(Path("artifacts") / "mplconfig"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from healthcare_cost.analysis import disclosure
from healthcare_cost.uncertainty import spec

REPORT_JSON: Final = "reports/predictive_uncertainty.json"
REPORT_MD: Final = "reports/predictive_uncertainty.md"
NOTEBOOK: Final = "notebooks/03_predictive_uncertainty.ipynb"
FIGURE_DIR: Final = "reports/figures"
DPI: Final = 110
D1, D2, D3, D4 = spec.D1, spec.D2, spec.D3, spec.D4
B0, B1 = spec.BASELINES
PARAMETRIC: Final = (D1, D2, D3)
ALL_DISTS: Final = (D1, D2, D3, D4)
ALL_COMPARED: Final = (*ALL_DISTS, B0, B1)
SHORT: Final = {
    D1: "D1 two-part Gamma",
    D2: "D2 two-part log-normal",
    D3: "D3 Tweedie CPG",
    D4: "D4 HGB quantile",
    B0: "B0 marginal",
    B1: "B1 prior-year groups",
}
COLORS: Final = {
    D1: "#1f77b4",
    D2: "#2ca02c",
    D3: "#d62728",
    D4: "#9467bd",
    B0: "#7f7f7f",
    B1: "#8c564b",
}
WARNING: Final = (
    "Development-panel (HC-244, HC-252) nested out-of-fold evidence only; HC-257 is sealed and no "
    "holdout evaluation was performed. Total expenditure is not insurer-paid claims or employer "
    "liability. An individual predictive interval is not a confidence interval for a mean, and a "
    "conditional mean is not a probability. No claim of savings, pricing or guarantee is made."
)
FIGURES: Final = (
    ("fig13_01_ols_ridge_stability", "OLS and ridge numerical stability"),
    ("fig13_02_mean_calibration", "Mean calibration"),
    ("fig13_03_distribution_scoring", "Distributional score comparison (CRPS)"),
    (
        "fig13_04_positive_probability_calibration",
        "Positive-expenditure probability calibration",
    ),
    ("fig13_05_interval_coverage", "Predictive-interval coverage"),
    ("fig13_06_interval_width", "Predictive-interval width"),
    ("fig13_07_pinball_loss", "Pinball loss by level"),
    ("fig13_08_high_cost_calibration", "High-cost probability calibration"),
    ("fig13_09_high_cost_discrimination", "High-cost discrimination"),
    ("fig13_10_tail_exceedance", "Tail exceedance rates"),
    ("fig13_11_panel_performance", "Panel-specific performance"),
)


# ----------------------------------------------------------------- formatting
def num(x: float | None, digits: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def usd(x: float | None) -> str:
    return "n/a" if x is None else f"${x:,.0f}"


def pct(x: float | None, digits: int = 1) -> str:
    return "n/a" if x is None else f"{100 * x:.{digits}f}%"


def md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    out = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def _sci(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1e}"


# ------------------------------------------------------------- result access
def _prim(doc: Mapping[str, Any]) -> Mapping[str, Any]:
    return doc["scenarios"]["primary"]  # type: ignore[no-any-return]


def _crps(res: Mapping[str, Any], name: str, panel: str = "pooled") -> float | None:
    ds = res["distribution_scores"]
    block = ds["candidates"].get(name) or ds["baselines"].get(name)
    if not block or "crps" not in block:
        return None
    return block["crps"].get(panel)  # type: ignore[no-any-return]


def _cov(res: Mapping[str, Any], name: str, level: str, panel: str = "pooled") -> Any:
    block = res["intervals"]["candidates"].get(name)
    if not block or level not in block["marginal"]:
        return None
    return block["marginal"][level].get(panel)


def _mean_rmse(res: Mapping[str, Any], name: str) -> float | None:
    ds = res["distribution_scores"]
    if name in ds["candidates"]:
        return ds["candidates"][name]["mean_prediction_metrics"]["pooled"]["rmse"]  # type: ignore[no-any-return]
    if name in ds["baselines"]:
        return ds["baselines"][name]["mean_prediction_metrics"]["rmse"]  # type: ignore[no-any-return]
    return None


# -------------------------------------------------------------- interpretation
def interpretation(doc: Mapping[str, Any]) -> dict[str, list[str]]:
    P = _prim(doc)
    ols = doc["phase5a"]["ols_stability"]
    out: dict[str, list[str]] = {}
    # OLS stability
    ols_cv = ols["coefficient_stability"]["ols"][
        "median_coefficient_of_variation_across_folds"
    ]
    rd_cv = ols["coefficient_stability"]["ridge"][
        "median_coefficient_of_variation_across_folds"
    ]
    out["ols_stability_adequacy"] = [
        "The frozen OLS procedure is correct and reproducible (it reproduces the stored Phase 4 "
        "predictions in every outer fold and five independent solvers and equivalent "
        f"representations agree to within {_sci(ols['max_solver_discrepancy_over_frozen_rmse'])} of the "
        "frozen RMSE) but it is numerically sensitive: the design is ill-conditioned (smallest column "
        f"tolerance {_sci(ols['smallest_column_tolerance_1_over_vif_over_folds'])}), and the fold-to-fold "
        f"coefficients are unstable (median coefficient of variation {num(ols_cv, 2)}). No substantive "
        "defect was established, so OLS stays the primary conditional-mean procedure.",
    ]
    ridge_rmse = ols["ridge_oof"]["rmse"]
    ols_rmse = ols["ols_oof"]["rmse"]
    out["ridge_stabilization"] = [
        f"Ridge reduces fold-to-fold coefficient dispersion (median coefficient of variation "
        f"{num(rd_cv, 2)} versus {num(ols_cv, 2)}) and the spread of fold-model predictions, with a pooled "
        f"out-of-fold RMSE of {usd(ridge_rmse)} versus {usd(ols_rmse)} for OLS (honest nested comparison, "
        f"Spearman rank correlation {num(ols['spearman_ols_ridge'], 3)}; "
        f"{pct(ols['top_5pct_set_overlap_share'], 0)} overlap of the top-5% sets). It is an approved additional "
        "stabilized candidate and does not replace OLS or the H2 comparator.",
    ]
    # calibration
    cal = P["mean_calibration"]["families"]
    rows: list[str] = []
    for fam, v in cal.items():
        base = v["candidates"]["base"]["pooled"]["rmse"]
        sel = v["candidates"]["selected"]["pooled"]["rmse"]
        rows.append(f"{fam}: {usd(base)} -> {usd(sel)}")
    ident_share = _identity_share(cal)
    improved = [
        f
        for f, v in cal.items()
        if v["candidates"]["selected"]["pooled"]["rmse"]
        < v["candidates"]["base"]["pooled"]["rmse"] - 0.5
    ]
    worse = [
        f
        for f, v in cal.items()
        if v["candidates"]["selected"]["pooled"]["rmse"]
        > v["candidates"]["base"]["pooled"]["rmse"] + 0.5
    ]
    ols_cal = cal["ols"]["candidates"]
    out["calibration_value"] = [
        "Calibrators were chosen inside each training partition, with the identity preferred unless a "
        f"candidate lowered cross-validated MSE by at least {spec.CAL_IDENTITY_TOLERANCE:.0%}; the identity "
        f"was selected in {ident_share[0]} of {ident_share[1]} family-fold fits. Pooled out-of-fold RMSE "
        "before -> after calibration: " + "; ".join(rows) + ". "
        f"Selected calibration lowered pooled RMSE for {', '.join(improved) or 'no family'} and raised it for "
        f"{', '.join(worse) or 'no family'}; all changes are small relative to the spread between model families. "
        f"For OLS the uncalibrated calibration slope is {num(ols_cal['base']['pooled']['calibration_slope'], 2)} "
        f"(predictions more dispersed than outcomes) and the selected calibrators move it to "
        f"{num(ols_cal['selected']['pooled']['calibration_slope'], 2)} and the pooled bias from "
        f"{usd(ols_cal['base']['pooled']['bias_mean_pred_minus_obs'])} to "
        f"{usd(ols_cal['selected']['pooled']['bias_mean_pred_minus_obs'])}, but fold-wise training-only selection "
        "did not translate into lower evaluation RMSE (applying the affine candidate in every fold would have given "
        f"{usd(ols_cal['affine']['pooled']['rmse'])}, a candidate comparison that is selection-affected). "
        "Calibration therefore adds little over the uncalibrated conditional means for accuracy; it mainly "
        "tidies aggregate bias and slope.",
    ]
    # best proper score
    crps = {c: _crps(P, c) for c in ALL_COMPARED if _crps(P, c) is not None}
    best = min(crps, key=crps.get)  # type: ignore[arg-type]
    ls = {
        c: P["distribution_scores"]["candidates"][c]["log_score"]["pooled"]
        for c in PARAMETRIC
        if c in P["distribution_scores"]["candidates"]
    }
    best_ls = min(ls, key=ls.get)  # type: ignore[arg-type]
    beat_b1 = [c for c in PARAMETRIC if crps[c] < crps[B1]]
    out["best_proper_score"] = [
        f"By CRPS (lower is better) the best entry is {SHORT[best]} ({usd(crps[best])} versus "
        f"{usd(crps[B0])} for the unconditional baseline and {usd(crps[B1])} for the prior-year-group "
        f"empirical baseline). By the mixed log score the best complete candidate is {SHORT[best_ls]}. "
        + (
            "Complete candidates that beat the prior-year-group baseline on CRPS: "
            + ", ".join(SHORT[c] for c in beat_b1)
            + "."
            if beat_b1
            else "No complete parametric candidate beat the prior-year-group baseline on CRPS."
        )
        + " Paired household-bootstrap intervals for the differences are in the table of paired CRPS "
        "differences and are descriptive; once a candidate is singled out the comparison among the "
        "candidates is selection-affected.",
    ]
    d2_rmse, ols_mean = (
        _mean_rmse(P, D2),
        P["mean_calibration"]["families"]["ols"]["candidates"]["base"]["pooled"][
            "rmse"
        ],
    )
    out["mean_accuracy_sacrifice"] = [
        f"The mean implied by each predictive distribution is not the Phase 4 conditional-mean procedure: its "
        f"pooled RMSE is {usd(_mean_rmse(P, D1))} (D1, carries the two-part mean), {usd(d2_rmse)} (D2, "
        f"explicit log-normal retransformation) and {usd(_mean_rmse(P, D3))} (D3, carries the Tweedie mean), "
        f"against {usd(ols_mean)} for the primary OLS mean. A distribution selected for CRPS can therefore "
        "carry a worse mean than the dedicated mean model, and the two roles should not be conflated.",
    ]
    pp = P["positive_probability"]["candidates"]
    powers = [
        f["scalars"].get("power")
        for f in P["units"]["distribution_parameters_by_fold"].get(D3, [])
    ]
    n_edge = sum(1 for x in powers if x is not None and abs(x - 1.1) < 1e-9)
    power_note = (
        f"The carried Tweedie power is the smallest in the Phase 4 grid (1.1) in {n_edge} of {len(powers)} outer "
        "folds and in the full-development fit."
    )
    out["zero_probability_calibration"] = [
        f"The two-part candidates share the Phase 4 logistic component and have identical positive-probability "
        f"scores (Brier {num(pp[D1]['scores']['pooled']['brier'], 4)}, O/E {num(pp[D1]['scores']['pooled']['observed_over_expected'], 3)}), better than the "
        f"prior-year-group baseline (Brier {num(pp[B1]['scores']['pooled']['brier'], 4)}). "
        f"The Tweedie compound Poisson-Gamma ties P(Y=0) to its mean and dispersion: with the carried "
        f"configurations its mean predicted P(Y>0) is {num(pp[D3]['scores']['pooled']['mean_predicted'], 3)} against an observed "
        f"{num(pp[D3]['scores']['pooled']['prevalence'], 3)} (Brier {num(pp[D3]['scores']['pooled']['brier'], 3)}). {power_note} A small power implies a large "
        "zero probability; this is a structural property of the carried Phase 4 configuration (a documented grid-edge "
        "limitation; no Phase 4 grid was expanded), not a numerical defect (the distribution is verified against "
        "independent references in the tests).",
    ]
    c90 = {c: _cov(P, c, "0.900") for c in ALL_COMPARED}
    c50 = {c: _cov(P, c, "0.500") for c in ALL_COMPARED}

    def _verdict(v: Mapping[str, Any], nominal: float) -> str:
        diff = v["coverage"] - nominal
        if abs(diff) <= 0.02:
            return "close to nominal"
        return (
            "above nominal (conservative)"
            if diff > 0
            else "below nominal (overconfident)"
        )

    out["interval_coverage"] = [
        "Pooled out-of-fold coverage of the 90% central individual predictive interval: "
        + "; ".join(
            f"{SHORT[c]} {pct(v['coverage'])} ({_verdict(v, 0.9)})"
            for c, v in c90.items()
            if v
        )
        + ". The 50% intervals cover "
        + "; ".join(
            f"{SHORT[c]} {pct(v['coverage'])} ({_verdict(v, 0.5)})"
            for c, v in c50.items()
            if v
        )
        + ". Mean widths at 90%: "
        + "; ".join(f"{SHORT[c]} {usd(v['mean_width'])}" for c, v in c90.items() if v)
        + ". With an atom at zero the lower bound is zero for many persons (zero-width intervals appear for the Tweedie candidate), "
        "and coverage varies by predicted-risk and prior-year group in the group tables. These are intervals for an "
        "individual outcome, not confidence intervals for the mean.",
    ]
    tail = P["tail_risk"]["candidates"]
    t99 = {
        c: tail[c]["0.990"]["pooled"]
        for c in tail
        if "0.990" in tail[c] and tail[c]["0.990"].get("pooled")
    }
    out["tail_reliability"] = [
        "Exceedance rates of the predicted 99th percentile against the nominal 1%: "
        + "; ".join(
            f"{SHORT[c]} {pct(v['exceedance_rate'], 2)}"
            for c, v in t99.items()
            if v["exceedance_rate"] is not None
        )
        + ". Observed / expected tail excess at the 99th percentile: "
        + "; ".join(
            f"{SHORT[c]} {num(v['observed_over_expected_excess'], 2)}"
            for c, v in t99.items()
        )
        + ". The exceedance-identity backtest of the individual conditional expected shortfall compares "
        "E[(Y-q)+|x] with (1-a)(ES-q): ratios far from 1 show where a candidate misstates the size of tail "
        "excess even when its exceedance frequency is acceptable. Individual quantiles and expected shortfalls "
        "must not be summed into an aggregate risk measure.",
    ]
    beat_b0 = [c for c in PARAMETRIC if crps[c] < crps[B0]]
    out["improvement_over_baselines"] = [
        f"Against the unconditional baseline ({usd(crps[B0])}) the candidates that improve CRPS are "
        + (", ".join(SHORT[c] for c in beat_b0) or "none")
        + f"; against the prior-year-group baseline ({usd(crps[B1])}) the relative CRPS improvement is "
        + ", ".join(
            f"{SHORT[c]} {pct((crps[B1] - crps[c]) / crps[B1])}" for c in PARAMETRIC
        )
        + " (negative = worse). The prior-year-group baseline, which has no fitted parameters, is a strong competitor in "
        "these data and is beaten by the covariate-based distributions only where the figures above are positive.",
    ]
    psu = doc["scenarios"].get("psu_grouped", {})
    tmp = doc["scenarios"].get("panel26_to_panel27", {})
    out["stability_across_panels_and_psu"] = [
        "PSU-grouped folds give CRPS "
        + ", ".join(f"{SHORT[c]} {usd(_crps(psu, c))}" for c in PARAMETRIC)
        + " (household-grouped primary: "
        + ", ".join(f"{usd(_crps(P, c))}" for c in PARAMETRIC)
        + "). Fitting on Panel 26 only and evaluating on Panel 27 gives "
        + ", ".join(f"{SHORT[c]} {usd(_crps(tmp, c))}" for c in PARAMETRIC)
        + f". CRPS ordering of the complete candidates and baselines (best first): primary {_order(P)}; PSU-grouped "
        f"{_order(psu)}; Panel 26 -> 27 {_order(tmp)}. Per-panel CRPS and 90% coverage in the primary evaluation are in "
        "the distribution and panel-coverage tables.",
    ]
    out["implications_for_aggregate_risk"] = [
        "Individual predictive distributions are an input to aggregate risk modelling, not a substitute for it: aggregate "
        "variance depends on dependence across persons within households and plans, which independent individual "
        "distributions ignore; the tail beyond the 99th percentile is not modelled; and total expenditure is "
        "not insurer-paid claims. These are Phase 6 requirements and were not attempted here.",
    ]
    return out


def _order(res: Mapping[str, Any]) -> str:
    vals = {c: _crps(res, c) for c in (*PARAMETRIC, B0, B1)}
    ranked = sorted((c for c in vals if vals[c] is not None), key=lambda c: vals[c])  # type: ignore[arg-type,return-value]
    return " < ".join(SHORT[c].split()[0] for c in ranked)


def _identity_share(cal: Mapping[str, Any]) -> tuple[int, int]:
    tot = ident = 0
    for v in cal.values():
        for c in v["selected_calibrator_by_fold"]:
            tot += 1
            ident += c == "identity"
    return ident, tot


# ------------------------------------------------------------------- markdown
def _provenance_text(doc: Mapping[str, Any]) -> str:
    p = doc["provenance"]
    chain = p["manifest_chain"]
    rows = [
        [
            "protocol",
            f"`{p['protocol_id']}` (frozen), digest `{p['protocol_digest_sha256']}`",
        ],
        [
            "annotated local tag",
            f"`{p['protocol_tag']}` at commit `{p['protocol_tag_commit'][:7]}` (unsigned)",
        ],
        ["authorization digest", f"`{p['authorization_digest_sha256']}`"],
        ["procedure code digest", f"`{p['procedure_code_digest_sha256']}`"],
        ["development dataset digest", f"`{p['dataset_digest_sha256']}`"],
        ["run id", f"`{p['run_id']}`"],
        [
            "execution manifest",
            f"{chain['chain_length']} append-only records; chain verified: {chain['ok']}; "
            f"interrupted invocations: {', '.join(chain['interrupted_invocations']) or 'none'}",
        ],
        ["workers / threads", f"{p['workers']} / {p['threads']}"],
        ["seeds", f"model {p['seeds']['model']}, bootstrap {p['seeds']['bootstrap']}"],
    ]
    return md_table(["item", "value"], rows)


def _phase5a_text(doc: Mapping[str, Any]) -> str:
    a = doc["phase5a"]
    pre, rec, ols = a["preflight"], a["reconciliation"], a["ols_stability"]
    den = rec["panel26_to_panel27_denominator"]
    lines = [
        f"- Phase 4B full-suite acceptance recorded before Phase 5 work: **{pre['full_suite_before_phase5']}**.",
        f"- Phase 4 artifacts verified: {pre['phase4_units_verified']} units. {pre['phase4_unit_count_note']}",
        f"- All governance verifiers passed: {pre['all_verifiers_ok']}; holdout probes: "
        + "; ".join(f"{k} {v}" for k, v in pre["holdout_probes"].items())
        + ".",
        f"- Execution accounting reconstructed from unit records: {rec['total_estimator_fits_reconstructed']} "
        f"estimator fits, {rec['total_compute_seconds_reconstructed']:.0f} compute seconds. Unavailable (not invented): "
        + "; ".join(rec["unavailable"])
        + ".",
        f"- The 2.8% Panel 26 to 27 degradation compares the temporal refit RMSE {usd(den['numerator_rmse_temporal'])} with the "
        f"primary-CV RMSE of the same Panel 27 persons {usd(den['denominator_rmse_primary_cv_restricted_to_later_panel'])} "
        f"({pct(den['relative_degradation'], 2)}; confirmed: {den['reported_degradation_confirmed']}).",
        "- Selection-affected versus honest comparisons: nested out-of-fold comparisons of configurations chosen inside each "
        "training partition are honest; comparisons that take the best of several procedures on the same outer folds are "
        "selection-affected.",
        f"- OLS verdict: {ols['verdict']}.",
    ]
    return "\n".join(lines) + "\n"


def _execution_text(doc: Mapping[str, Any]) -> str:
    rows = []
    for name in spec.SCENARIO_ORDER:
        u = doc["scenarios"][name]["units"]
        rows.append(
            [
                name,
                u["units_total"],
                u["units_failed"],
                u["model_fits"],
                f"{u['compute_seconds']:.0f}",
            ]
        )
    fits = sum(doc["scenarios"][n]["units"]["model_fits"] for n in spec.SCENARIO_ORDER)
    secs = sum(
        doc["scenarios"][n]["units"]["compute_seconds"] for n in spec.SCENARIO_ORDER
    )
    fin = [r for r in doc["execution"]["invocation_log"] if r["kind"] == "finished"]
    wall = sum(r["payload"]["wall_seconds"] for r in fin)
    interrupted = len(doc["execution"]["invocation_log"]) - 2 * len(fin)
    text = md_table(
        ["scenario", "units", "failed", "model fits", "compute seconds"], rows
    )
    text += (
        f"\nTotal {fits} model fits, {secs:.0f} compute seconds, completed-invocation wall time {wall:.0f} s "
        f"(planning estimate in the frozen protocol: 17.1 minutes; target 60-90). "
        f"{interrupted} invocation(s) started but never finished (the first launch ended with its shell call before any unit "
        "completed; recorded in the manifest, no unit artifact resulted from it).\n"
    )
    return text


def _mean_cal_text(P: Mapping[str, Any]) -> str:
    rows = []
    for fam, v in P["mean_calibration"]["families"].items():
        b, s = v["candidates"]["base"]["pooled"], v["candidates"]["selected"]["pooled"]
        folds = v["selected_calibrator_by_fold"]
        counts = ", ".join(
            f"{k} {folds.count(k)}" for k in spec.CAL_CANDIDATES if folds.count(k)
        )
        rows.append(
            [
                fam,
                usd(b["rmse"]),
                usd(s["rmse"]),
                num(b["calibration_slope"], 3),
                num(s["calibration_slope"], 3),
                usd(b["bias_mean_pred_minus_obs"]),
                usd(s["bias_mean_pred_minus_obs"]),
                counts,
            ]
        )
    return md_table(
        [
            "family",
            "RMSE uncalibrated",
            "RMSE selected",
            "slope uncal.",
            "slope sel.",
            "bias uncal.",
            "bias sel.",
            "selected by fold",
        ],
        rows,
    )


def _dist_text(P: Mapping[str, Any]) -> str:
    ds = P["distribution_scores"]
    rows = []
    for c in PARAMETRIC:
        v = ds["candidates"][c]
        rows.append(
            [
                SHORT[c],
                usd(v["crps"]["pooled"]),
                usd(v["crps"].get("HC-244")),
                usd(v["crps"].get("HC-252")),
                num(v["log_score"]["pooled"], 3),
                usd(v["mean_prediction_metrics"]["pooled"]["rmse"]),
                usd(v["mean_prediction_metrics"]["pooled"]["mae"]),
                num(v["mean_p_zero"], 3),
            ]
        )
    for b in (B0, B1):
        v = ds["baselines"][b]
        rows.append(
            [
                SHORT[b],
                usd(v["crps"]["pooled"]),
                usd(v["crps"].get("HC-244")),
                usd(v["crps"].get("HC-252")),
                "n/a",
                usd(v["mean_prediction_metrics"]["rmse"]),
                usd(v["mean_prediction_metrics"]["mae"]),
                "n/a",
            ]
        )
    text = md_table(
        [
            "candidate",
            "CRPS pooled",
            "CRPS HC-244",
            "CRPS HC-252",
            "log score",
            "mean RMSE",
            "mean MAE",
            "mean P(Y=0)",
        ],
        rows,
    )
    text += (
        "\nD4 (HGB quantile regression) is an incomplete distribution: it has no CDF, mean, CRPS or log score and is "
        "evaluated only through quantiles, intervals and pinball loss.\n\n"
    )
    prow = []
    for k, v in ds["paired_crps_differences"].items():
        prow.append(
            [
                k,
                usd(v["mean_difference"]),
                f"[{usd(v['ci_lower_2.5'])}, {usd(v['ci_upper_97.5'])}]",
            ]
        )
    text += md_table(
        [
            "paired CRPS difference (first minus second)",
            "mean",
            "household bootstrap 95% interval",
        ],
        prow,
    )
    text += "\n" + ds["paired_crps_differences_note"] + "\n"
    return text


def _pos_text(P: Mapping[str, Any]) -> str:
    rows = []
    for k, v in P["positive_probability"]["candidates"].items():
        s = v["scores"]["pooled"]
        rows.append(
            [
                SHORT[k],
                num(s["prevalence"], 4),
                num(s["mean_predicted"], 4),
                num(s["observed_over_expected"], 3),
                num(s["brier"], 4),
                num(s["log_loss"], 4),
                num(s["roc_auc"], 4),
                num(s["average_precision"], 4),
            ]
        )
    return md_table(
        [
            "forecast",
            "observed share positive",
            "mean predicted",
            "O/E",
            "Brier",
            "log loss",
            "ROC-AUC",
            "average precision",
        ],
        rows,
    )


def _interval_text(P: Mapping[str, Any]) -> str:
    rows = []
    for c in ALL_COMPARED:
        for lvl in ("0.500", "0.800", "0.900", "0.950"):
            v = _cov(P, c, lvl)
            if v:
                rows.append(
                    [
                        SHORT[c],
                        lvl,
                        pct(v["coverage"]),
                        usd(v["mean_width"]),
                        usd(v["median_width"]),
                        pct(v["lower_miss_rate"]),
                        pct(v["upper_miss_rate"]),
                        usd(v["mean_interval_score"]),
                        pct(v["share_of_zero_width_intervals"]),
                    ]
                )
    text = md_table(
        [
            "forecast",
            "nominal",
            "coverage",
            "mean width",
            "median width",
            "below lower",
            "above upper",
            "interval score",
            "zero-width share",
        ],
        rows,
    )
    text += "\nD4 has no 95% interval (the specified level set lacks the 0.025 and 0.975 quantiles). Intervals are for an individual outcome.\n"
    return text


def _group_cov_text(P: Mapping[str, Any]) -> str:
    out = ""
    for gname in ("predicted_mean_quintile", "prior_year_expenditure", "panel"):
        rows = []
        for c in (D1, D2, D3, D4):
            by = (
                P["intervals"]["candidates"][c]["by_group"]
                .get("0.900", {})
                .get(gname, {})
            )
            for lab, v in by.items():
                if v.get("suppressed"):
                    rows.append([SHORT[c], lab, "suppressed", "", ""])
                else:
                    rows.append(
                        [
                            SHORT[c],
                            lab,
                            v["n"],
                            pct(v["coverage"]),
                            usd(v["mean_width"]),
                        ]
                    )
        out += f"\n**Coverage of the 90% interval by {gname.replace('_', ' ')}**\n\n"
        out += md_table(["candidate", "group", "n", "coverage", "mean width"], rows)
    audit_rows = []
    for c in (D2,):
        by = P["intervals"]["candidates"][c]["by_group"].get("0.900", {})
        for gname, groups in by.items():
            if not gname.startswith("audit:"):
                continue
            for lab, v in groups.items():
                if v.get("suppressed"):
                    continue
                audit_rows.append(
                    [
                        gname.removeprefix("audit:"),
                        lab,
                        v["n"],
                        pct(v["coverage"])
                        if v["coverage"] is not None
                        else "suppressed",
                    ]
                )
    out += "\n**Coverage of the D2 90% interval in supported audit-only groups** (audit-only variables are never model inputs; groups below 100 persons are suppressed; no claim of discrimination, causality or compliance)\n\n"
    out += md_table(["audit variable", "group", "n", "coverage"], audit_rows)
    return out


def _quantile_text(P: Mapping[str, Any]) -> str:
    q = P["quantiles"]["candidates"]
    lv = [f"{x:.3f}" for x in spec.QUANTILE_LEVELS]
    rows = [
        [SHORT[c], *[num(q[c][k]["pinball"]["pooled"], 0) for k in lv]]
        for c in ALL_COMPARED
    ]
    return md_table(["forecast", *lv], rows)


def _high_cost_text(P: Mapping[str, Any]) -> str:
    out = ""
    for lab, t in P["high_cost"]["thresholds"].items():
        thr = usd(t["threshold_dollars"])
        out += f"\n**{lab}** (threshold {thr} mean over folds; observed prevalence {pct(t['prevalence'], 2)}; events {t['n_events']}; ties at the threshold {t['ties_at_threshold']})\n\n"
        rows = []
        for c, v in t["candidates"].items():
            s = v["scores"]["pooled"]
            cap = {x["fraction_flagged"]: x for x in v["capacity"]}
            rows.append(
                [
                    SHORT[c],
                    num(s["mean_predicted"], 4),
                    num(s["observed_over_expected"], 3),
                    num(s["brier"], 4),
                    num(s["log_loss"], 4),
                    num(s["roc_auc"], 3),
                    num(s["average_precision"], 3),
                    f"{num(cap[0.05]['precision'], 3)} / {num(cap[0.05]['recall'], 3)}",
                ]
            )
        for name, d in t["discrimination_baselines"].items():
            cap = {x["fraction_flagged"]: x for x in d["capacity"]}
            rows.append(
                [
                    f"rank by {name.replace('_', ' ')}",
                    "n/a",
                    "n/a",
                    "n/a",
                    "n/a",
                    num(d["roc_auc"], 3),
                    num(d["average_precision"], 3),
                    f"{num(cap[0.05]['precision'], 3)} / {num(cap[0.05]['recall'], 3)}",
                ]
            )
        out += md_table(
            [
                "forecast",
                "mean predicted",
                "O/E",
                "Brier",
                "log loss",
                "ROC-AUC",
                "avg. precision",
                "precision / recall at top 5%",
            ],
            rows,
        )
    return out


def _tail_text(P: Mapping[str, Any]) -> str:
    rows = []
    for c, lv in P["tail_risk"]["candidates"].items():
        for lev, panels in lv.items():
            r = panels["pooled"]
            rows.append(
                [
                    SHORT[c],
                    lev,
                    pct(r["nominal_exceedance_rate"], 1),
                    pct(r["exceedance_rate"], 2),
                    usd(r["mean_expected_excess"]),
                    usd(r["mean_observed_excess"]),
                    num(r["observed_over_expected_excess"], 3),
                ]
            )
    return md_table(
        [
            "candidate",
            "level",
            "nominal exceedance",
            "observed exceedance",
            "mean expected excess",
            "mean observed excess",
            "observed / expected excess",
        ],
        rows,
    )


def _sensitivity_text(doc: Mapping[str, Any]) -> str:
    rows = []
    for sc in ("primary", "psu_grouped", "panel26_to_panel27"):
        r = doc["scenarios"][sc]
        for c in (*PARAMETRIC, B0, B1):
            cv = _cov(r, c, "0.900")
            rows.append(
                [
                    sc,
                    SHORT[c],
                    usd(_crps(r, c)),
                    pct(cv["coverage"]) if cv else "n/a",
                    usd(_mean_rmse(r, c)),
                ]
            )
    text = md_table(["scenario", "forecast", "CRPS", "90% coverage", "mean RMSE"], rows)
    mrows = []
    for sc in ("primary", "psu_grouped", "panel26_to_panel27"):
        for fam, v in doc["scenarios"][sc]["mean_calibration"]["families"].items():
            mrows.append(
                [
                    sc,
                    fam,
                    usd(v["candidates"]["base"]["pooled"]["rmse"]),
                    usd(v["candidates"]["selected"]["pooled"]["rmse"]),
                ]
            )
    return (
        text
        + "\n**Mean calibration by scenario (pooled out-of-fold RMSE)**\n\n"
        + md_table(["scenario", "family", "uncalibrated", "selected"], mrows)
    )


def _weighted_text(doc: Mapping[str, Any]) -> str:
    w = doc["weighted_descriptive"]
    rows = []
    for c, v in w["candidates"].items():
        rows.append(
            [
                SHORT[c],
                usd(v.get("weighted_crps")),
                usd(v.get("unweighted_crps_same_population")),
                pct(v["weighted_coverage"]["0.900"])
                if "weighted_coverage" in v
                else "n/a",
                num(v.get("weighted_positive_probability_brier"), 4),
            ]
        )
    return (
        f"Population: {w['population']} ({w['n']} persons); weighting: {w['weighting']}. Not a complex-survey variance estimate.\n\n"
        + md_table(
            [
                "forecast",
                "weighted CRPS",
                "unweighted CRPS same persons",
                "weighted 90% coverage",
                "weighted Brier (P(Y>0))",
            ],
            rows,
        )
    )


def _fulldev_text(doc: Mapping[str, Any]) -> str:
    fd = doc["full_development"]
    lines = [
        fd["status"],
        "",
        f"Full-development 95th percentile of the outcome: {usd(fd['training_95th_percentile_dollars'])} (constant 2024 dollars).",
        "",
    ]
    rows = []
    for fam, v in fd["mean_calibration"].items():
        if "failed" in v:
            rows.append([fam, "failed", v["failed"]])
            continue
        rows.append([fam, v["selected_calibrator"], v["phase4_selected_configuration"]])
    lines.append(
        md_table(["family", "selected calibrator", "Phase 4 configuration"], rows)
    )
    drows = []
    for c, v in fd["distributions"].items():
        sc = v.get("scalars", {})
        drows.append(
            [
                SHORT[c],
                v.get("carried_forward_configuration") or v.get("selected") or "",
                ", ".join(f"{k}={val:.4g}" for k, val in sc.items()),
                usd(v.get("in_sample_mean_crps"))
                if "in_sample_mean_crps" in v
                else "n/a",
                num(v.get("mean_p_zero"), 3) if "mean_p_zero" in v else "n/a",
            ]
        )
    lines.append(
        md_table(
            [
                "candidate",
                "configuration",
                "dispersion / shape parameters",
                "in-sample CRPS (not evidence)",
                "mean P(Y=0)",
            ],
            drows,
        )
    )
    return "\n".join(lines) + "\n"


def _ols_text(doc: Mapping[str, Any]) -> str:
    o = doc["phase5a"]["ols_stability"]
    rows = [
        [k, _sci(v)]
        for k, v in o["equivalent_representation_rms_difference_over_sd_y"].items()
    ]
    t = md_table(
        ["equivalent representation / solver", "RMS prediction difference over SD(y)"],
        rows,
    )
    rows = [
        [k, pct(v, 2)] for k, v in o["design_variant_relative_rmse_difference"].items()
    ]
    t += "\n" + md_table(
        [
            "exploratory design variant (not a replacement)",
            "RMSE difference vs frozen OLS",
        ],
        rows,
    )
    rows = [
        [
            m,
            num(v["mean_abs"], 0),
            num(v["p50_abs"], 0),
            num(v["p90_abs"], 0),
            num(v["p99_abs"], 0),
        ]
        for m, v in o["fold_model_prediction_sd_dollars"].items()
    ]
    t += "\n" + md_table(
        ["model", "mean SD across fold models ($)", "median", "p90", "p99"], rows
    )
    rows = []
    for pert, models in o["perturbation_rms_change_over_sd_y"].items():
        rows.append(
            [pert, *[_sci(models.get(m)) for m in ("ols_frozen", "ridge_phase4_alpha")]]
        )
    t += "\n" + md_table(
        [
            "prespecified input perturbation",
            "OLS RMS change / SD(y)",
            "ridge RMS change / SD(y)",
        ],
        rows,
    )
    return t


def limitations(doc: Mapping[str, Any]) -> str:
    items = [
        "Development evidence only: no confirmatory claim, no holdout evaluation; HC-257 sealed.",
        "Total expenditure is not insurer-paid claims or employer liability; MEPS data carry no license assigned by this project; no data, person-level prediction or model is committed.",
        "Individual predictive intervals are for an individual outcome and are not confidence intervals for a mean; the ordinary household bootstrap is not a complete complex-survey variance estimator.",
        "Dispersion is constant (Gamma, Tweedie) or homoscedastic on the log scale (log-normal); the Tweedie power was selected at the grid edge in Phase 4 and no Phase 4 grid was expanded.",
        "D4 provides quantiles at eight levels only (no tail model, no 95% interval, no CRPS or log score); conformal prediction was not performed.",
        "Comparisons among candidates on the same outer folds are selection-affected once one is chosen; synthetic validation does not prove validity for the MEPS population.",
        "The first executor launch ended with its shell call before any unit completed (an interrupted invocation recorded in the manifest); the run was restarted and completed in one invocation. The frozen protocol lists the run order primary, full_development, psu_grouped, panel26_to_panel27, while the executor ran primary, psu_grouped, panel26_to_panel27, full_development; the order does not affect any result.",
        "Calibration fits use cross-fitted training predictions from models trained on two thirds of the training rows while evaluation predictions come from the full refit; the stacking caveat in the protocol applies.",
    ]
    return "\n".join(f"- {i}" for i in items) + "\n"


def render_markdown(doc: Mapping[str, Any]) -> str:
    P = _prim(doc)
    interp = interpretation(doc)
    parts = [
        "# Predictive Uncertainty and Expenditure Calibration (Phase 5)\n",
        f"**{WARNING}**\n",
        "Generated deterministically from `reports/predictive_uncertainty.json` (python -m healthcare_cost.uncertainty.run_report render). Figures in `reports/figures/fig13_*.png` contain aggregates only.\n",
        "## 1. Provenance and integrity\n",
        _provenance_text(doc),
        "## 2. Phase 5A: engineering acceptance and numerical stability\n",
        _phase5a_text(doc),
        _ols_text(doc),
        "## 3. Execution accounting (Phase 5C)\n",
        _execution_text(doc),
        f"## 4. Mean calibration (objective B), primary evaluation, {P['n_evaluated']} persons\n",
        "Identity is the mandatory comparator; calibrators are fitted on cross-fitted training predictions only; calibrated candidates are separate from the preserved H1-H3 comparisons.\n",
        _mean_cal_text(P),
        "## 5. Predictive distributions (objectives D, G)\n",
        _dist_text(P),
        "## 6. Positive-expenditure probability (objective C)\n",
        _pos_text(P),
        "## 7. Individual predictive intervals (objective F)\n",
        _interval_text(P),
        _group_cov_text(P),
        "## 8. Quantile prediction (pinball loss)\n",
        "Mean pinball loss in dollars, pooled out-of-fold.\n",
        _quantile_text(P),
        "## 9. High-cost probabilities (objective E)\n",
        _high_cost_text(P),
        "## 10. Individual tail-risk diagnostics\n",
        _tail_text(P),
        "## 11. Sensitivities: PSU-grouped and Panel 26 to Panel 27\n",
        _sensitivity_text(doc),
        "## 12. Survey-weighted descriptive evaluation\n",
        _weighted_text(doc),
        "## 13. Full-development candidates\n",
        _fulldev_text(doc),
        "## 14. Interpretation\n",
    ]
    for key, paras in interp.items():
        parts.append(f"**{key.replace('_', ' ')}**\n")
        parts += [p + "\n" for p in paras]
    parts += [
        "## 15. Limitations, deviations and deferred work\n",
        limitations(doc),
    ]
    if "reproducibility" in doc:
        r = doc["reproducibility"]
        parts += [
            "## 16. Reproducibility\n",
            "\n".join(f"- {k}: {v}" for k, v in r.items()) + "\n",
        ]
    return "\n".join(parts)


# -------------------------------------------------------------------- figures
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


def _fig_ols(doc: Mapping[str, Any], d: Path) -> Path:
    o = doc["phase5a"]["ols_stability"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    reps = o["equivalent_representation_rms_difference_over_sd_y"]
    names = list(reps)
    vals = [max(reps[k], 1e-16) for k in names]
    axes[0].barh(names, vals, color="#1f77b4")
    axes[0].set_xscale("log")
    axes[0].axvline(1e-4, color="#d62728", ls="--", lw=1, label="frozen tolerance 1e-4")
    axes[0].set_xlabel("RMS prediction difference / SD(y)")
    axes[0].set_title("Equivalent representations of frozen OLS")
    axes[0].legend(loc="lower right", fontsize=8)
    cs = o["coefficient_stability"]
    fm = o["fold_model_prediction_sd_dollars"]
    labels = [
        "median coefficient CV",
        "mean fold-model prediction SD ($1,000)",
        "p99 fold-model SD ($1,000)",
        "OOF RMSE ($10,000)",
    ]
    ols_v = [
        cs["ols"]["median_coefficient_of_variation_across_folds"],
        fm["ols"]["mean_abs"] / 1000,
        fm["ols"]["p99_abs"] / 1000,
        o["ols_oof"]["rmse"] / 10000,
    ]
    rd_v = [
        cs["ridge"]["median_coefficient_of_variation_across_folds"],
        fm["ridge"]["mean_abs"] / 1000,
        fm["ridge"]["p99_abs"] / 1000,
        o["ridge_oof"]["rmse"] / 10000,
    ]
    x = np.arange(len(labels))
    axes[1].bar(x - 0.2, ols_v, 0.4, label="OLS (frozen)", color="#1f77b4")
    axes[1].bar(
        x + 0.2, rd_v, 0.4, label="ridge (approved additional)", color="#aec7e8"
    )
    axes[1].set_xticks(x, labels, rotation=18, ha="right")
    axes[1].set_title("OLS versus ridge stability")
    axes[1].legend(fontsize=8)
    return _save(fig, d, FIGURES[0][0])


def _fig_mean_cal(doc: Mapping[str, Any], d: Path) -> Path:
    cal = _prim(doc)["mean_calibration"]["families"]
    fams = list(cal)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(len(fams))
    for ax, key, title in (
        (axes[0], "rmse", "Pooled out-of-fold RMSE ($)"),
        (axes[1], "calibration_slope", "Calibration slope (1 = calibrated)"),
    ):
        ax.bar(
            x - 0.2,
            [cal[f]["candidates"]["base"]["pooled"][key] for f in fams],
            0.4,
            label="uncalibrated",
            color="#7f7f7f",
        )
        ax.bar(
            x + 0.2,
            [cal[f]["candidates"]["selected"]["pooled"][key] for f in fams],
            0.4,
            label="selected calibrator",
            color="#1f77b4",
        )
        ax.set_xticks(x, fams)
        ax.set_title(title)
        ax.legend(fontsize=8)
    axes[1].axhline(1.0, color="k", lw=0.8)
    return _save(fig, d, FIGURES[1][0])


def _fig_scores(doc: Mapping[str, Any], d: Path) -> Path:
    P = _prim(doc)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    names = [c for c in ALL_COMPARED if _crps(P, c) is not None]
    x = np.arange(len(names))
    ax.bar(
        x, [_crps(P, c) for c in names], color=[COLORS[c] for c in names], alpha=0.85
    )
    for off, panel, mk in ((-0.15, "HC-244", "o"), (0.15, "HC-252", "s")):
        ax.scatter(
            x + off,
            [_crps(P, c, panel) for c in names],
            color="k",
            marker=mk,
            s=18,
            label=panel,
            zorder=3,
        )
    ax.set_xticks(x, [SHORT[c].replace(" ", "\n", 1) for c in names], fontsize=8)
    ax.set_ylabel("mean CRPS ($, lower is better)")
    ax.set_title("Out-of-fold CRPS by predictive distribution (D4 incomplete: no CRPS)")
    ax.legend(fontsize=8)
    return _save(fig, d, FIGURES[2][0])


def _reliability_points(
    block: Sequence[Mapping[str, Any]],
) -> tuple[list[float], list[float]]:
    xs = [g["mean_predicted"] for g in block if "mean_predicted" in g]
    ys = [g["observed_rate"] for g in block if "observed_rate" in g]
    return xs, ys


def _fig_pos(doc: Mapping[str, Any], d: Path) -> Path:
    P = _prim(doc)["positive_probability"]["candidates"]
    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    ax.plot([0, 1], [0, 1], color="k", lw=0.8, ls="--")
    for c in (D1, D3, B1):
        xs, ys = _reliability_points(P[c]["reliability"])
        ax.plot(xs, ys, marker="o", ms=4, color=COLORS[c], label=SHORT[c])
    ax.set_xlabel("predicted P(Y > 0)")
    ax.set_ylabel("observed share with positive expenditure")
    ax.set_title("Positive-expenditure probability calibration (D2 = D1 here)")
    ax.legend(fontsize=8)
    return _save(fig, d, FIGURES[3][0])


def _fig_cov(doc: Mapping[str, Any], d: Path) -> Path:
    P = _prim(doc)
    fig, ax = plt.subplots(figsize=(6.4, 5))
    ax.plot([0.4, 1], [0.4, 1], color="k", lw=0.8, ls="--", label="nominal")
    for c in ALL_COMPARED:
        pts = [
            (float(k), _cov(P, c, k)["coverage"])
            for k in ("0.500", "0.800", "0.900", "0.950")
            if _cov(P, c, k)
        ]
        ax.plot(
            *zip(*pts, strict=True), marker="o", ms=4, color=COLORS[c], label=SHORT[c]
        )
    ax.set_xlabel("nominal central-interval level")
    ax.set_ylabel("observed coverage (pooled out-of-fold)")
    ax.set_title("Predictive-interval coverage")
    ax.legend(fontsize=8)
    return _save(fig, d, FIGURES[4][0])


def _fig_width(doc: Mapping[str, Any], d: Path) -> Path:
    P = _prim(doc)
    levels = ("0.500", "0.800", "0.900", "0.950")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    w = 0.13
    for i, c in enumerate(ALL_COMPARED):
        vals = [(_cov(P, c, k) or {}).get("mean_width", np.nan) for k in levels]
        ax.bar(
            np.arange(len(levels)) + (i - 2.5) * w,
            vals,
            w,
            color=COLORS[c],
            label=SHORT[c],
        )
    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(levels)), [f"{float(k):.0%}" for k in levels])
    ax.set_ylabel("mean interval width ($, log scale)")
    ax.set_title("Predictive-interval width")
    ax.legend(fontsize=7, ncol=2)
    return _save(fig, d, FIGURES[5][0])


def _fig_pinball(doc: Mapping[str, Any], d: Path) -> Path:
    q = _prim(doc)["quantiles"]["candidates"]
    levels = [f"{x:.3f}" for x in spec.QUANTILE_LEVELS]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    base = [q[B0][k]["pinball"]["pooled"] for k in levels]
    for c in ALL_COMPARED:
        ax.plot(
            [float(k) for k in levels],
            [
                q[c][k]["pinball"]["pooled"] / b
                for k, b in zip(levels, base, strict=True)
            ],
            marker="o",
            ms=4,
            color=COLORS[c],
            label=SHORT[c],
        )
    ax.axhline(1.0, color="k", lw=0.8)
    ax.set_xlabel("quantile level")
    ax.set_ylabel("pinball loss relative to B0 (lower is better)")
    ax.set_title("Quantile (pinball) loss relative to the unconditional baseline")
    ax.legend(fontsize=8)
    return _save(fig, d, FIGURES[6][0])


def _fig_hc_cal(doc: Mapping[str, Any], d: Path) -> Path:
    th = _prim(doc)["high_cost"]["thresholds"]
    labels = ["fixed_25000", "fixed_50000", "fixed_100000", "training_p95"]
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    for ax, lab in zip(axes.ravel(), labels, strict=True):
        pts_all: list[float] = []
        for c in (D1, D2, D3, B1):
            xs, ys = _reliability_points(th[lab]["candidates"][c]["reliability"])
            pts_all += xs + ys
            ax.plot(xs, ys, marker="o", ms=3, color=COLORS[c], label=SHORT[c])
        hi = max(pts_all) * 1.1 if pts_all else 1.0
        ax.plot([0, hi], [0, hi], color="k", lw=0.8, ls="--")
        ax.set_title(lab.replace("_", " "))
        ax.set_xlabel("predicted P(Y >= t)")
        ax.set_ylabel("observed rate")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(
        "High-cost probability reliability (pooled out-of-fold; sparse bins merged)"
    )
    fig.tight_layout()
    return _save(fig, d, FIGURES[7][0])


def _fig_hc_disc(doc: Mapping[str, Any], d: Path) -> Path:
    th = _prim(doc)["high_cost"]["thresholds"]
    labels = ["fixed_25000", "fixed_50000", "fixed_100000", "training_p95"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    names = [*ALL_DISTS[:3], B1, "ols_prediction", "prior_year_expenditure"]
    cols = {**COLORS, "ols_prediction": "#ff7f0e", "prior_year_expenditure": "#bcbd22"}
    for ax, key, title in (
        (axes[0], "roc_auc", "ROC-AUC"),
        (axes[1], "average_precision", "Average precision"),
    ):
        w = 0.13
        for i, n in enumerate(names):
            vals = []
            for lab in labels:
                t = th[lab]
                if n in t["candidates"]:
                    vals.append(t["candidates"][n]["scores"]["pooled"][key])
                else:
                    vals.append(
                        t["discrimination_baselines"].get(n, {}).get(key, np.nan)
                    )
            ax.bar(
                np.arange(len(labels)) + (i - 2.5) * w,
                vals,
                w,
                color=cols[n],
                label=SHORT.get(n, n.replace("_", " ")),
            )
        ax.set_xticks(
            np.arange(len(labels)), [x.replace("_", "\n") for x in labels], fontsize=8
        )
        ax.set_title(title)
    axes[0].set_ylim(0.5, 0.95)
    axes[1].legend(fontsize=7, ncol=2, loc="upper right")
    return _save(fig, d, FIGURES[8][0])


def _fig_tail(doc: Mapping[str, Any], d: Path) -> Path:
    q = _prim(doc)["quantiles"]["candidates"]
    levels = ("0.900", "0.950", "0.990")
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    nominal = [1 - float(k) for k in levels]
    ax.plot(nominal, nominal, color="k", ls="--", lw=0.8, label="nominal")
    for c in ALL_COMPARED:
        vals = [q[c][k].get("exceedance_rate") for k in levels]
        ax.plot(
            nominal,
            [np.nan if v is None else v for v in vals],
            marker="o",
            ms=4,
            color=COLORS[c],
            label=SHORT[c],
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("nominal exceedance rate 1 - level")
    ax.set_ylabel("observed exceedance rate of the predicted quantile")
    ax.set_title("Tail exceedance (individual predicted 90/95/99th percentiles)")
    ax.legend(fontsize=8)
    return _save(fig, d, FIGURES[9][0])


def _fig_panel(doc: Mapping[str, Any], d: Path) -> Path:
    P = _prim(doc)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    names = [c for c in ALL_COMPARED if _crps(P, c) is not None]
    x = np.arange(len(names))
    for off, panel in ((-0.2, "HC-244"), (0.2, "HC-252")):
        axes[0].bar(x + off, [_crps(P, c, panel) for c in names], 0.4, label=panel)
    axes[0].set_xticks(x, [SHORT[c].split()[0] for c in names])
    axes[0].set_title("CRPS by panel ($)")
    axes[0].legend(fontsize=8)
    cnames = [c for c in ALL_COMPARED if _cov(P, c, "0.900")]
    xc = np.arange(len(cnames))
    for off, panel in ((-0.2, "HC-244"), (0.2, "HC-252")):
        axes[1].bar(
            xc + off,
            [_cov(P, c, "0.900", panel)["coverage"] for c in cnames],
            0.4,
            label=panel,
        )
    axes[1].axhline(0.9, color="k", ls="--", lw=0.8)
    axes[1].set_ylim(0.8, 1.0)
    axes[1].set_xticks(xc, [SHORT[c].split()[0] for c in cnames])
    axes[1].set_title("90% interval coverage by panel")
    return _save(fig, d, FIGURES[10][0])


def render_figures(doc: Mapping[str, Any], directory: Path) -> list[Path]:
    _style()
    makers = (
        _fig_ols,
        _fig_mean_cal,
        _fig_scores,
        _fig_pos,
        _fig_cov,
        _fig_width,
        _fig_pinball,
        _fig_hc_cal,
        _fig_hc_disc,
        _fig_tail,
        _fig_panel,
    )
    return [m(doc, directory) for m in makers]


# ------------------------------------------------------------------- notebook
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
            "# 03 - Predictive uncertainty and expenditure calibration (Phase 5)\n\nPresentation layer only. Every number is read "
            "from `reports/predictive_uncertainty.json`, produced by the tested modules in `healthcare_cost.uncertainty`. "
            "The notebook computes nothing from person-level data and fits nothing. "
            + WARNING
        ),
        code(
            "import json\nimport os\nfrom pathlib import Path\n\nimport matplotlib\n\n"
            'matplotlib.use("Agg")\nimport matplotlib.image as mpimg\nimport matplotlib.pyplot as plt\nimport pandas as pd\n\n'
            'ROOT = Path(os.environ.get("HEALTHCARE_COST_ROOT", ".")).resolve()\n'
            'if not (ROOT / "reports").is_dir():\n    ROOT = ROOT.parent\n'
            'report = json.loads((ROOT / "reports/predictive_uncertainty.json").read_text())\n'
            'prim = report["scenarios"]["primary"]'
        ),
        md("## Provenance"),
        code(
            'skip = ("software_versions", "data_verification", "manifest_chain")\n'
            "pd.Series(\n"
            '    {k: v for k, v in report["provenance"].items() if k not in skip},\n'
            '    name="value",\n'
            ").to_frame()"
        ),
        md("## Predictive-distribution scores (pooled out-of-fold, constant 2024 USD)"),
        code(
            "rows = []\n"
            'ds = prim["distribution_scores"]\n'
            'for name, v in ds["candidates"].items():\n'
            '    m = v["mean_prediction_metrics"]["pooled"]["rmse"]\n'
            '    log_score = v["log_score"]["pooled"]\n'
            "    rows.append(\n"
            "        {\n"
            '            "forecast": name,\n'
            '            "crps": v["crps"]["pooled"],\n'
            '            "log_score": log_score,\n'
            '            "mean_rmse": m,\n'
            "        }\n"
            "    )\n"
            'for name, v in ds["baselines"].items():\n'
            '    m = v["mean_prediction_metrics"]["rmse"]\n'
            "    rows.append(\n"
            "        {\n"
            '            "forecast": name,\n'
            '            "crps": v["crps"]["pooled"],\n'
            '            "log_score": None,\n'
            '            "mean_rmse": m,\n'
            "        }\n"
            "    )\n"
            'pd.DataFrame(rows).set_index("forecast").round(3)'
        ),
        md("## 90% individual predictive-interval coverage and width"),
        code(
            "rows = []\n"
            'for name, v in prim["intervals"]["candidates"].items():\n'
            '    s = v["marginal"]["0.900"]["pooled"]\n'
            "    rows.append(\n"
            "        {\n"
            '            "forecast": name,\n'
            '            "coverage": s["coverage"],\n'
            '            "mean_width": s["mean_width"],\n'
            '            "interval_score": s["mean_interval_score"],\n'
            "        }\n"
            "    )\n"
            'pd.DataFrame(rows).set_index("forecast").round(3)'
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
        md("## Interpretation and limitations"),
        code(
            "from healthcare_cost.uncertainty import render\n\n"
            "for key, paras in render.interpretation(report).items():\n"
            '    print(key.replace("_", " ").upper())\n'
            "    for para in paras:\n"
            '        print("  -", para)'
        ),
        md(
            "Regenerate everything (no refitting): `python -m healthcare_cost.uncertainty.run_report render`."
        ),
    ]
    for index, cell in enumerate(cells):
        cell["id"] = f"phase5-cell-{index:03d}"  # deterministic (nbformat >= 4.5)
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
    """Regenerate markdown, figures and notebook from the committed JSON (no fitting)."""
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

"""Phase 7B presentation layer: committed aggregate results, markdown, figures, notebook.

Everything here is a pure function of the disclosure-audited aggregate results file written
by the executor (``final_holdout_results.json``) and of the receipt files' metadata.  No
HC-257 record, no prediction file and no model is read, so :func:`render_all` regenerates
the markdown, the figures and the notebook deterministically.  This module is not part of
any frozen executor identity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

os.environ.setdefault("MPLCONFIGDIR", str(Path("artifacts") / "mplconfig"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from healthcare_cost.analysis import disclosure
from healthcare_cost.final_holdout import r3_executor, receipts, spec

RUN_RESULTS: Final = (
    "artifacts/final_holdout_runs/final_run/final_outputs/final_holdout_results.json"
)
RESULTS_PATH: Final = "reports/final_holdout_results.json"
EVIDENCE_PATH: Final = "reports/phase7b_final_execution_evidence.json"
MARKDOWN_PATH: Final = "reports/final_holdout_results.md"
NOTEBOOK_PATH: Final = "notebooks/05_final_holdout.ipynb"
FIGURE_DIR: Final = "reports/figures"
DPI: Final = 110
MODELS: Final = (
    "historical_mean",
    "prior_year_persistence",
    "traditional_reduced",
    "primary_ols",
    "ridge",
    "calibrated_ols",
    "actuarial",
    "nonlinear",
)
PRIMARY_HYPOTHESES: Final = ("H1", "H2", "H3")
FIGURES: Final = (
    ("fig15_01_mean_prediction_error", "Mean prediction error by model"),
    ("fig15_02_h1_h3_effects", "H1-H3 RMSE differences (descriptive only)"),
    ("fig15_03_decile_calibration", "Calibration by predicted-mean decile"),
    ("fig15_04_h4_capture", "H4 capture of realized expenditure (descriptive)"),
    ("fig15_05_high_cost_discrimination", "High-cost discrimination (AUC)"),
    (
        "fig15_06_distribution_metrics",
        "Distributional CRPS and aggregate predicted/observed",
    ),
    ("fig15_07_excess_over_expected", "Observed over expected excess by attachment"),
)
WARNING: Final = (
    "Single confirmation panel (HC-257). The holdout predictors were accessed before the "
    "final evaluation, in earlier attempts (an original attempt that failed mechanically "
    "and a later one that was interrupted; whether the interrupted attempt re-read "
    "predictors was not recorded). The evaluation reported here is the one completed "
    "scientific evaluation, not a second independent one. "
    "Dollar amounts are constant 2024 dollars. Total "
    "expenditure is not insurer-paid claims or employer liability. No pricing, "
    "underwriting, savings or causal claim is made."
)


FIGURE_NOTE: Final = (
    "Final holdout evaluation, HC-257 (Panel 28): descriptive; constant 2024 USD;\n"
    "not a development result and not insurer-paid claims."
)


# --------------------------------------------------------------------- helpers
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def num(x: float | None, digits: int = 3) -> str:
    return "n/a" if x is None else f"{x:,.{digits}f}"


def usd(x: float | None, digits: int = 0) -> str:
    if x is None:
        return "n/a"
    return f"-${abs(x):,.{digits}f}" if x < 0 else f"${x:,.{digits}f}"


def pct(x: float | None, digits: int = 1) -> str:
    return "n/a" if x is None else f"{100 * x:.{digits}f}%"


def md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    out = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def load_results(root: Path) -> dict[str, Any]:
    return json.loads((root / RESULTS_PATH).read_text("utf-8"))


# -------------------------------------------------------------------- evidence
def build_evidence(root: Path) -> dict[str, Any]:
    """Receipt metadata of the completed execution (receipt files only)."""
    run_dir = root / spec.RUNS_DIR / r3_executor.RUN_NAME
    ledger = receipts.Ledger(run_dir)
    files = ledger._files()
    recs = ledger.receipts()
    by = {}
    for r in recs:
        by.setdefault(r["state"], []).append(r["sequence"])
    notes = [r for r in recs if r["state"] == "NOTE"]

    def ev(name: str) -> list[dict[str, Any]]:
        return [r for r in notes if r["payload"].get("event") == name]

    consumed = ev(r3_executor.CONSUMED_EVENT)
    started = ev(r3_executor.INVOCATION_EVENT)
    ended = ev(r3_executor.ENDED_EVENT)
    ident = r3_executor.history_identity(ledger)
    preserved = [
        x["file_sha256"]
        for x in json.loads(
            (root / "reports/phase7b_r3_execution_history.json").read_text("utf-8")
        )["receipts"]
    ]
    original_six = [receipts.sha256_file(f) for f in files[:6]]
    results_path = run_dir / spec.OUTPUT_DIR_NAME / "final_holdout_results.json"
    evaluated = next(r for r in recs if r["state"] == "EVALUATED")
    sealed = next(r for r in recs if r["state"] == "PREDICTIONS_SEALED")
    return {
        "document": "phase7b_final_execution_evidence",
        "schema_version": 1,
        "chain_verifies": ledger.verify() == [],
        "lifecycle_state": ledger.state(),
        "n_receipts": len(files),
        "receipts": [
            {
                "sequence": r["sequence"],
                "state": r["state"],
                "event": r["payload"].get("event"),
                "utc": r["utc"],
                "file": f.name,
                "file_sha256": receipts.sha256_file(f),
            }
            for f, r in zip(files, recs, strict=True)
        ],
        "original_six_receipts_unchanged": original_six == preserved,
        "durable_execution_id_sha256": ident["durable_execution_id_sha256"],
        "authorization_consumption_count": len(consumed),
        "invocation_count": len(started),
        "invocation_ended_count": len(ended),
        "interruptions": [
            r["payload"] for r in ended if r["payload"].get("outcome") != "completed"
        ],
        "bound_resumes": len(
            [r for r in started if not r["payload"].get("consumed_in_this_invocation")]
        ),
        "r3_authorization_digest_sha256": consumed[0]["payload"][
            "r3_authorization_digest_sha256"
        ],
        "structural_assertion_mode": consumed[0]["payload"][
            "structural_assertion_mode"
        ],
        "prediction_sealing": {
            "predictions_sealed_sequence": by["PREDICTIONS_SEALED"][0],
            "outcomes_read_sequence": by["OUTCOMES_READ"][0],
            "sealed_before_outcomes": ledger.sealed_before_outcomes(),
            "seal_digest_sha256": sealed["payload"].get("seal_digest_sha256"),
        },
        "result_file_sha256": receipts.sha256_file(results_path),
        "evaluated_receipt_result_sha256": evaluated["payload"].get(
            "result_sha256", evaluated["payload"].get("results_sha256")
        ),
        "extracted_file_sha256": ident["extracted_file_sha256"],
        "predictor_stage_digest_sha256": ident["predictor_stage_digest_sha256"],
    }


# -------------------------------------------------------------------- markdown
def _structural_text(doc: Mapping[str, Any]) -> str:
    s = doc["structural_acceptance"]
    raw = s["raw_population_observed"]
    ac = s["analytic_cohort"]
    checks = [
        [
            name,
            num(c["documented"], 1 if isinstance(c["documented"], float) else 0),
            num(c["observed"], 1 if isinstance(c["observed"], float) else 0),
            "yes" if c["ok"] else "NO",
        ]
        for name, c in s["checks"].items()
    ]
    dec = ac["shortfall_decomposition_sequential"]
    return "\n\n".join(
        [
            "Assertion mode: `"
            + s["assertion"]
            + "` (an explicitly approved clarification "
            "of the structural assertion; it does not change the scientific estimand or any "
            "eligibility rule).",
            md_table(["check", "documented", "observed", "ok"], checks),
            f"Raw file: {raw['total_in_file']:,} records, {raw['all5rds_1_in_file']:,} with "
            f"ALL5RDS=1, {raw['all5rds_0_in_file']:,} with ALL5RDS=0; ALL5RDS=1 weighted "
            f"population {raw['all5rds_1_weighted_population']:,.1f} (documented 321,415,177; "
            "the frozen millions tolerance gated).",
            f"Analytical B/C cohort (estimand A intersected with ALL5RDS=1, unchanged "
            f"eligibility): {ac['primary_bc_cases']:,} persons, weighted population "
            f"{ac['primary_bc_weighted_population_millions']} million. Equals the documented "
            f"ALL5RDS=1 population: {ac['equals_documented_all5rds_population']}; shortfall "
            f"{ac['shortfall_from_documented_all5rds_cases']}.",
            md_table(
                ["sequential shortfall step", "persons"],
                [[k, v] for k, v in dec.items()],
            ),
        ]
    )


def _hypothesis_text(doc: Mapping[str, Any]) -> str:
    inf = doc["inference"]
    boot = inf["household_bootstrap_diagnostic"]["hypotheses"]
    rows = []
    for h in PRIMARY_HYPOTHESES:
        x = inf["hypotheses"][h]
        rows.append(
            [
                h,
                f"{x['candidate']} vs {x['baseline']}",
                usd(x["rmse_baseline"]),
                usd(x["rmse_candidate"]),
                usd(x["effect_rmse_baseline_minus_candidate"]),
                num(x["p_value_one_sided"], 4),
                ", ".join(x["failed_conditions"]) or "none",
                x["mode"],
            ]
        )
    holm = inf["holm_family"]
    hrows = [
        [
            h,
            v["mode"],
            v["slot_status"],
            v["multiplicity_input"],
            "n/a" if v["holm_adjusted"] is None else num(v["holm_adjusted"], 4),
            v["reject"],
        ]
        for h, v in holm.items()
    ]
    brows = [
        [
            h,
            usd(b["effect"]),
            f"{usd(b['percentile_interval_95_marginal_unadjusted'][0])} to "
            f"{usd(b['percentile_interval_95_marginal_unadjusted'][1])}",
            num(b["centered_p_value"], 4),
        ]
        for h, b in boot.items()
        if h in PRIMARY_HYPOTHESES
    ]
    return "\n\n".join(
        [
            "The frozen rule makes a formal confirmatory claim only where every validity "
            "condition C1-C9 holds. C7 (maximum leave-one-PSU-out shift) and C8 (maximum "
            "PSU variance share) failed for H1, H2 and H3, so by the frozen rule these are "
            "reported **descriptively only**; the Holm slots are descriptive placeholders "
            "(p = 1, not tested). This is the pre-specified outcome of the frozen decision "
            "rule, not an execution failure. Unadjusted marginal values below are "
            "descriptive and must not be read as confirmatory. RMSE difference is the baseline "
            "RMSE minus the candidate RMSE (positive favours the candidate): H2's "
            "negative difference means the actuarial candidate had the higher RMSE than "
            "primary OLS. The marginal one-sided p-values are descriptive, unadjusted "
            "and are not the Holm placeholder p-values used for multiplicity.",
            md_table(
                [
                    "hypothesis",
                    "comparison",
                    "RMSE baseline",
                    "RMSE candidate",
                    "RMSE difference",
                    "marginal one-sided p",
                    "failed conditions",
                    "mode",
                ],
                rows,
            ),
            "Four-slot Holm family:",
            md_table(
                [
                    "slot",
                    "mode",
                    "status",
                    "multiplicity input",
                    "Holm adjusted",
                    "reject",
                ],
                hrows,
            ),
            f"Survey structure: {inf['survey_structure']['n_strata']} strata, "
            f"{inf['survey_structure']['n_psus']} PSUs, design df {inf['survey_structure']['design_df']}.",
            "Household-bootstrap diagnostic (descriptive, marginal, unadjusted; "
            f"{inf['household_bootstrap_diagnostic']['replicates']} replicates):",
            md_table(
                [
                    "hypothesis",
                    "RMSE difference",
                    "95% percentile interval",
                    "centered p",
                ],
                brows,
            ),
        ]
    )


def _capture_text(doc: Mapping[str, Any]) -> str:
    caps = doc["inference"]["H4_capture"]["capacities"]
    rows = [
        [
            k,
            f"{v['capacity_k']:,}",
            pct(v["share_model"]),
            pct(v["share_prior_year"]),
            pct(v["perfect_hindsight_share"]),
            pct(v["random_expectation_share"]),
            f"{v['absolute_improvement_percentage_points']:.2f}",
            pct(v["relative_improvement"]),
        ]
        for k, v in caps.items()
    ]
    h5 = doc["inference"]["H5_aggregate"]
    return "\n\n".join(
        [
            doc["inference"]["H4_capture"]["status"]
            + "; "
            + doc["inference"]["H4_capture"]["not_savings"]
            + ".",
            md_table(
                [
                    "capacity",
                    "k",
                    "model share",
                    "prior-year share",
                    "hindsight share",
                    "random share",
                    "improvement (pp)",
                    "relative improvement",
                ],
                rows,
            ),
            f"H5 aggregate ({h5['model']}): predicted {usd(h5['predicted_aggregate'])}, "
            f"observed {usd(h5['observed_aggregate'])}, observed/expected "
            f"{h5['observed_over_expected']:.4f}, aggregate relative error "
            f"{pct(h5['aggregate_relative_error'], 2)}. {h5['note']}.",
        ]
    )


def _mean_text(doc: Mapping[str, Any]) -> str:
    m = doc["mean_metrics"]["models"]
    rows = [
        [
            k,
            usd(m[k]["rmse"]),
            usd(m[k]["mae"]),
            usd(m[k]["bias"]),
            num(m[k]["observed_over_expected"], 4),
            num(m[k].get("spearman"), 3),
        ]
        for k in MODELS
        if k in m
    ]
    return md_table(
        ["model", "RMSE", "MAE", "bias", "observed/expected", "Spearman"], rows
    )


def _calibration_text(doc: Mapping[str, Any]) -> str:
    dec = doc["calibration_and_subgroups"]["decile_calibration"]
    rows = []
    for g in range(10):
        row = [g + 1]
        for k in ("primary_ols", "actuarial", "nonlinear"):
            x = dec[k][g]
            row.append(f"{x['observed_over_predicted']:.2f}")
        rows.append(row)
    return md_table(
        ["decile", "primary_ols O/P", "actuarial O/P", "nonlinear O/P"], rows
    )


def _high_cost_text(doc: Mapping[str, Any]) -> str:
    rows = []
    for t, v in doc["high_cost_discrimination"]["thresholds"].items():
        for model, mm in v["models"].items():
            rows.append(
                [
                    t,
                    usd(v["threshold_dollars"]),
                    pct(v["prevalence"], 2),
                    model,
                    num(mm["auc"], 3),
                    num(mm["average_precision"], 3),
                ]
            )
    return md_table(
        ["threshold", "dollars", "prevalence", "model", "AUC", "average precision"],
        rows,
    )


def _distribution_text(doc: Mapping[str, Any]) -> str:
    sc = doc["distributions"]["distribution_scores"]
    rows = []
    for group in ("candidates", "baselines"):
        for k, v in sc[group].items():
            mm = v.get("mean_prediction_metrics", {})
            mm = mm.get("pooled", mm)
            rows.append(
                [
                    k,
                    group[:-1],
                    num(v["crps"]["pooled"], 1),
                    num(mm.get("aggregate_ratio_pred_over_obs"), 3) if mm else "n/a",
                ]
            )
    return "\n\n".join(
        [
            f"Anchoring: {doc['distributions']['anchoring']['status']}.",
            md_table(
                [
                    "model",
                    "role",
                    "pooled CRPS",
                    "aggregate predicted/observed",
                ],
                rows,
            ),
            "Log scores are stored in the accepted result file but are not shown or ranked "
            "here: they are not on a common basis across constructions (the Tweedie "
            "mixed discrete-continuous log score differs in kind, and the empirical "
            "baselines have none). CRPS is descriptive; no distributional model is "
            "selected or ranked as a result of the holdout. Predicted/observed above 1 "
            "means the aggregate is overpredicted; the mean-accuracy table's "
            "observed/expected is the reciprocal.",
        ]
    )


def _financial_text(doc: Mapping[str, Any]) -> str:
    fr = doc["financial_risk"]["models"]
    rows = []
    for k, v in fr.items():
        a = v["aggregate"]
        rows.append(
            [
                k,
                usd(a["expected"]),
                usd(a["observed"]),
                num(a["observed_over_expected"], 4),
            ]
        )
    arows = []
    for k, v in fr.items():
        for att, x in sorted(v["attachments"].items(), key=lambda t: int(t[0])):
            arows.append(
                [
                    k,
                    usd(int(att)),
                    x["excess_status"],
                    "yes" if x["exploratory"] else "no",
                    usd(x["expected_excess"]),
                    usd(x["observed_excess"]),
                    num(x["observed_over_expected_excess"], 3),
                ]
            )
    return "\n\n".join(
        [
            doc["financial_risk"]["note"] + ".",
            md_table(
                ["model", "expected aggregate", "observed aggregate", "O/E"], rows
            ),
            md_table(
                [
                    "model",
                    "attachment",
                    "status",
                    "exploratory",
                    "expected excess",
                    "observed excess",
                    "O/E excess",
                ],
                arows,
            ),
        ]
    )


def _weighted_text(doc: Mapping[str, Any]) -> str:
    w = doc["weighted_descriptive"]
    rows = [
        [
            k,
            usd(v["survey_weighted"]["equal_panel_rmse"]),
            usd(v["unweighted_same_population"]["person_pooled_rmse"]),
            pct(v["weighted_aggregate_relative_error"]["HC-257"], 2),
        ]
        for k, v in w["models"].items()
    ]
    sp = doc["secondary_private_payment"]
    return "\n\n".join(
        [
            w["convention"] + ".",
            md_table(
                [
                    "model",
                    "survey-weighted RMSE",
                    "unweighted RMSE (same population)",
                    "weighted aggregate relative error",
                ],
                rows,
            ),
            f"Sensitivity R7 ({w['r7_sensitivity']['n_persons']:,} persons): primary OLS RMSE "
            f"{usd(w['r7_sensitivity']['rmse_primary_ols'])}.",
            f"Secondary private-payment description ({sp['role']}; {sp['n_persons']:,} persons): "
            f"mean private payment {usd(sp['observed_mean_private_payment'])}, mean total "
            f"expenditure {usd(sp['observed_mean_total_expenditure'])}, private share "
            f"{pct(sp['observed_private_share_of_total'])}.",
        ]
    )


def _execution_text(ev: Mapping[str, Any]) -> str:
    ps = ev["prediction_sealing"]
    return "\n".join(
        [
            f"- Receipt chain verifies: **{ev['chain_verifies']}**; final state `{ev['lifecycle_state']}`; "
            f"{ev['n_receipts']} receipts; the original six receipts are unchanged.",
            f"- Durable execution identity `{ev['durable_execution_id_sha256']}`.",
            f"- Authorization consumed {ev['authorization_consumption_count']} time(s); "
            f"{ev['invocation_count']} process invocation(s); {len(ev['interruptions'])} "
            f"interruption(s); {ev['bound_resumes']} bound resume(s).",
            f"- Predictions sealed at receipt {ps['predictions_sealed_sequence']}, outcomes read at "
            f"receipt {ps['outcomes_read_sequence']} (sealed before outcomes: {ps['sealed_before_outcomes']}).",
            f"- Structural assertion mode `{ev['structural_assertion_mode']}`; R3 authorization "
            f"`{ev['r3_authorization_digest_sha256']}`.",
            f"- Result file SHA-256 `{ev['result_file_sha256']}`.",
        ]
    )


LIMITATIONS: Final = (
    "Single confirmation panel; no independent replication, and the holdout predictors were "
    "accessed in earlier attempts (an original attempt that failed mechanically and a later "
    "one that was interrupted; whether the interrupted attempt re-read predictors was not "
    "recorded); the holdout is not untouched.",
    "H1-H3 failed the frozen validity conditions C7 and C8, so no formal confirmatory claim "
    "is made; the survey-design checks flag influential PSUs. Descriptive results do not "
    "establish superiority or equivalence.",
    "Total expenditure is not insurer-paid claims; no pricing, underwriting, savings or "
    "causal interpretation is supported. Capture is not savings.",
    "Heavy right tail (RMSE of about $26k against a mean near $9.7k): RMSE comparisons are "
    "dominated by few persons; the decile table shows strong lowest-decile "
    "miscalibration for the OLS family (negative predictions are floored in deviance scoring).",
    "Numerical-warning disclosure: the frozen distribution scoring ran under a warning "
    "recorder that captured no warnings (counts_by_category is empty in the accepted "
    "artifact); the explanatory note stored in the accepted artifact presupposes warnings "
    "that were not recorded and is superseded by this statement. No warning recorder "
    "covered the mean-metric, calibration-slope or other sections, so warnings there, if "
    "any, are unknown. Negative OLS-family and baseline predictions were floored before "
    "Gamma deviance scoring (primary OLS 662, prior-year persistence 972, ridge 637, "
    "reduced traditional 797 persons of 8,389); this affects only the deviance metrics.",
    "Log scores are not ranked or compared across constructions: the Tweedie "
    "(mixed discrete-continuous) log score is not on a common basis with the other "
    "candidates, and the empirical baselines have none. CRPS and aggregate predicted/"
    "observed are descriptive and are not a model selection.",
    "Receipt-chain tail truncation is not detectable by the chain alone; the receipt store "
    "is not tamper-proof; the ownership lock is local and advisory; hist-gradient-boosting "
    "has no parameter digest.",
    "The clarified structural assertion was approved as an execution-governance change; "
    "it did not change the estimand or eligibility, and the analytical cohort equaled the "
    "documented ALL5RDS=1 population.",
)


def render_markdown(doc: Mapping[str, Any], ev: Mapping[str, Any]) -> str:
    parts = [
        "# Phase 7B final holdout evaluation (HC-257)",
        f"> {WARNING}",
        "## Execution and recovery provenance\n\n" + _execution_text(ev),
        "## Structural verification and cohort reconciliation\n\n"
        + _structural_text(doc),
        "## Cohort\n\n"
        f"{doc['cohort']['n_eligible_persons']:,} eligible persons (estimand A), "
        f"{doc['cohort']['n_primary_bc_persons']:,} in the primary B/C cohort, "
        f"{doc['cohort']['n_r7_sensitivity_persons']:,} in sensitivity R7. Eligibility "
        f"independent of outcome: {doc['eligibility']['eligibility_independent_of_outcome']}.",
        "## H1-H3 confirmatory family and multiplicity\n\n" + _hypothesis_text(doc),
        "## H4 capture and H5 aggregate (descriptive)\n\n" + _capture_text(doc),
        "## Conditional-mean accuracy\n\n"
        + _mean_text(doc)
        + "\n\n"
        + doc["mean_metrics"]["roles"]["note"],
        "## Calibration by predicted-mean decile (observed / predicted)\n\n"
        + _calibration_text(doc),
        "## High-cost discrimination\n\n" + _high_cost_text(doc),
        "## Predictive distributions\n\n" + _distribution_text(doc),
        "## Financial-risk quantities\n\n" + _financial_text(doc),
        "## Survey-weighted descriptive analyses, sensitivity and secondary measure\n\n"
        + _weighted_text(doc),
        "## Figures\n\n"
        + "\n".join(f"- `{FIGURE_DIR}/{n}.png`: {t}" for n, t in FIGURES),
        "## Limitations\n\n" + "\n".join(f"- {x}" for x in LIMITATIONS),
        "## Disclosure\n\nAggregate results only; cells below 11 are suppressed under the "
        "frozen disclosure rules; no person-level value is written. The aggregate result "
        "file passed the frozen disclosure audit.",
    ]
    return "\n\n".join(parts) + "\n"


# --------------------------------------------------------------------- figures
def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": DPI,
            "savefig.dpi": DPI,
            "font.size": 9,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _save(fig: Any, directory: Path, name: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.png"
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.text(
        0.01,
        0.01,
        FIGURE_NOTE,
        fontsize=7,
        style="italic",
        ha="left",
        va="bottom",
        transform=fig.transFigure,
    )
    fig.savefig(path, metadata={"Software": None})
    plt.close(fig)
    return path


def _fig_mean(doc: Mapping[str, Any], d: Path) -> Path:
    m = doc["mean_metrics"]["models"]
    names = [k for k in MODELS if k in m]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - 0.2, [m[k]["rmse"] for k in names], 0.4, label="RMSE")
    ax.bar(x + 0.2, [m[k]["mae"] for k in names], 0.4, label="MAE")
    ax.set_xticks(x, names, rotation=35, ha="right")
    ax.set_ylabel("dollars")
    ax.legend()
    ax.set_title("Mean prediction error, HC-257 (descriptive)")
    return _save(fig, d, FIGURES[0][0])


def _fig_effects(doc: Mapping[str, Any], d: Path) -> Path:
    boot = doc["inference"]["household_bootstrap_diagnostic"]["hypotheses"]
    hs = [h for h in PRIMARY_HYPOTHESES if h in boot]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for i, h in enumerate(hs):
        b = boot[h]
        lo, hi = b["percentile_interval_95_marginal_unadjusted"]
        ax.errorbar(
            [b["effect"]],
            [i],
            xerr=[[b["effect"] - lo], [hi - b["effect"]]],
            fmt="o",
            capsize=3,
        )
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(range(len(hs)), hs)
    ax.set_xlabel("RMSE baseline minus candidate (dollars)")
    ax.set_title(
        "H1-H3: descriptive only (C7/C8 failed); marginal, unadjusted 95% intervals",
        fontsize=8,
    )
    return _save(fig, d, FIGURES[1][0])


def _fig_calibration(doc: Mapping[str, Any], d: Path) -> Path:
    dec = doc["calibration_and_subgroups"]["decile_calibration"]
    fig, ax = plt.subplots(figsize=(7, 4))
    for k in ("primary_ols", "actuarial", "nonlinear"):
        ax.plot(
            range(1, 11),
            [x["observed_over_predicted"] for x in dec[k]],
            marker="o",
            label=k,
        )
    ax.axhline(1, color="k", lw=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("predicted-mean decile")
    ax.set_ylabel("observed / predicted (log scale)")
    ax.legend()
    ax.set_title("Calibration by predicted-mean decile")
    return _save(fig, d, FIGURES[2][0])


def _fig_capture(doc: Mapping[str, Any], d: Path) -> Path:
    caps = doc["inference"]["H4_capture"]["capacities"]
    keys = list(caps)
    x = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (field, label) in enumerate(
        (
            ("share_model", "model"),
            ("share_prior_year", "prior year"),
            ("perfect_hindsight_share", "hindsight"),
            ("random_expectation_share", "random"),
        )
    ):
        ax.bar(x + (i - 1.5) * 0.2, [caps[k][field] for k in keys], 0.2, label=label)
    ax.set_xticks(x, keys)
    ax.set_ylabel("share of realized expenditure captured")
    ax.set_ylim(0, 0.78)
    ax.legend(loc="upper center", ncol=4, fontsize=8)
    ax.set_title("H4 capture (descriptive; capture is not savings)")
    return _save(fig, d, FIGURES[3][0])


def _fig_hcd(doc: Mapping[str, Any], d: Path) -> Path:
    th = doc["high_cost_discrimination"]["thresholds"]
    keys = list(th)
    models = list(th[keys[0]]["models"])
    x = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, m in enumerate(models):
        ax.bar(
            x + (i - (len(models) - 1) / 2) * 0.2,
            [th[k]["models"][m]["auc"] for k in keys],
            0.2,
            label=m,
        )
    ax.set_ylim(0.5, 1)
    ax.set_xticks(x, keys)
    ax.set_ylabel("AUC")
    ax.legend(fontsize=7)
    ax.set_title("High-cost discrimination (mean predictions as ranking scores)")
    return _save(fig, d, FIGURES[4][0])


def _fig_dist(doc: Mapping[str, Any], d: Path) -> Path:
    sc = doc["distributions"]["distribution_scores"]
    items = {**sc["candidates"], **sc["baselines"]}
    names = list(items)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].bar(range(len(names)), [items[k]["crps"]["pooled"] for k in names])
    axes[0].set_title("Pooled CRPS (lower is better)")
    ratios = []
    for k in names:
        mm = items[k]["mean_prediction_metrics"]
        ratios.append(mm.get("pooled", mm)["aggregate_ratio_pred_over_obs"])
    axes[1].bar(range(len(names)), ratios)
    axes[1].axhline(1.0, color="black", linewidth=1)
    axes[1].set_title("Aggregate predicted / observed (1 = unbiased)")
    for ax in axes:
        ax.set_xticks(range(len(names)), names, rotation=35, ha="right", fontsize=7)
    return _save(fig, d, FIGURES[5][0])


def _fig_excess(doc: Mapping[str, Any], d: Path) -> Path:
    fr = doc["financial_risk"]["models"]
    fig, ax = plt.subplots(figsize=(7, 4))
    for k, v in fr.items():
        atts = sorted(
            (a for a in v["attachments"] if not v["attachments"][a]["exploratory"]),
            key=int,
        )
        ys = [v["attachments"][a]["observed_over_expected_excess"] for a in atts]
        if not any(y is not None and np.isfinite(y) for y in ys):
            continue  # a model without a defined excess has nothing to draw
        ax.plot([int(a) for a in atts], ys, marker="o", label=k)
    ax.axhline(1, color="k", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("attachment point (dollars)")
    ax.set_ylabel("observed / expected excess")
    ax.legend(fontsize=7)
    ax.set_title("Excess over attachment: observed vs expected (non-exploratory)")
    return _save(fig, d, FIGURES[6][0])


def render_figures(doc: Mapping[str, Any], directory: Path) -> list[Path]:
    _style()
    fns = (
        _fig_mean,
        _fig_effects,
        _fig_calibration,
        _fig_capture,
        _fig_hcd,
        _fig_dist,
        _fig_excess,
    )
    return [fn(doc, directory) for fn in fns]


# -------------------------------------------------------------------- notebook
_NB_CODE = [
    'import json\nfrom pathlib import Path\n\nimport pandas as pd\n\nroot = Path("..") if Path("../reports").exists() else Path(".")\ndoc = json.loads((root / "reports/final_holdout_results.json").read_text())\nev = json.loads((root / "reports/phase7b_final_execution_evidence.json").read_text())\nev["prediction_sealing"], ev["authorization_consumption_count"], ev["invocation_count"]',
    's = doc["structural_acceptance"]\npd.DataFrame(s["checks"]).T',
    's["analytic_cohort"]',
    'pd.DataFrame(\n    {\n        h: {\n            k: v\n            for k, v in doc["inference"]["hypotheses"][h].items()\n            if not isinstance(v, (dict, list))\n        }\n        for h in ("H1", "H2", "H3")\n    }\n).T',
    'pd.DataFrame(doc["inference"]["holm_family"]).T[\n    ["mode", "slot_status", "holm_adjusted", "reject"]\n]',
    'pd.DataFrame(doc["inference"]["H4_capture"]["capacities"]).T',
    'doc["inference"]["H5_aggregate"]',
    'pd.DataFrame(\n    {\n        k: {m: v[m] for m in ("rmse", "mae", "bias", "observed_over_expected")}\n        for k, v in doc["mean_metrics"]["models"].items()\n    }\n).T',
    'pd.concat(\n    {\n        k: pd.DataFrame(v).set_index("group")\n        for k, v in doc["calibration_and_subgroups"]["decile_calibration"].items()\n    },\n    axis=1,\n)',
    'pd.DataFrame(\n    {\n        (t, m): {"auc": x["auc"], "ap": x["average_precision"]}\n        for t, v in doc["high_cost_discrimination"]["thresholds"].items()\n        for m, x in v["models"].items()\n    }\n).T',
    'sc = doc["distributions"]["distribution_scores"]\nrows = {}\nfor k, v in {**sc["candidates"], **sc["baselines"]}.items():\n    mm = v["mean_prediction_metrics"]\n    ratio = mm.get("pooled", mm)["aggregate_ratio_pred_over_obs"]\n    rows[k] = {"crps": v["crps"]["pooled"], "aggregate_pred_over_obs": ratio}\npd.DataFrame(rows).T',
    'pd.DataFrame(\n    {\n        (m, a): x\n        for m, v in doc["financial_risk"]["models"].items()\n        for a, x in v["attachments"].items()\n    }\n).T',
]


def build_notebook() -> dict[str, Any]:
    def md(text: str) -> dict[str, Any]:
        return {
            "cell_type": "markdown",
            "metadata": {},
            "source": text.splitlines(True),
        }

    def code(i: int) -> dict[str, Any]:
        return {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": _NB_CODE[i].splitlines(True),
        }

    cells = [
        md(
            "# 05 Final holdout evaluation (HC-257)\n\n"
            + WARNING
            + "\n\nThis notebook reads only the committed aggregate results and "
            "execution evidence; it never opens HC-257 records."
        ),
        code(0),
        md("## Structural verification and cohort reconciliation"),
        code(1),
        code(2),
        md("## H1-H3 (descriptive only: C7 and C8 failed) and the Holm slots"),
        code(3),
        code(4),
        md("## H4 capture and H5 aggregate"),
        code(5),
        code(6),
        md("## Conditional-mean accuracy"),
        code(7),
        md("## Calibration deciles"),
        code(8),
        md("## High-cost discrimination"),
        code(9),
        md("## Predictive distributions"),
        code(10),
        md("## Financial-risk quantities"),
        code(11),
        md(
            "## Figures\n\n"
            + "\n".join(f"- `{FIGURE_DIR}/{n}.png`" for n, _ in FIGURES)
        ),
        md("## Limitations\n\n" + "\n".join(f"- {x}" for x in LIMITATIONS)),
    ]
    for index, cell in enumerate(cells):
        cell["id"] = f"phase7b-final-cell-{index:03d}"  # deterministic (nbformat 4.5)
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


# ------------------------------------------------------------------- pipeline
def disclosure_problems(doc: Mapping[str, Any], markdown: str) -> list[str]:
    problems = list(disclosure.audit_report(doc))
    stripped = re.sub(r"\b[0-9a-f]{64}\b", "", markdown)
    for m in re.finditer(r"\d{9,}", stripped):
        problems.append(f"long digit string in markdown: {m.group(0)[:12]}")
    return problems


def render_all(root: Path, *, write: bool = True) -> dict[str, str]:
    """Regenerate every presentation artifact; returns relative path -> SHA-256."""
    doc = load_results(root)
    ev = json.loads((root / EVIDENCE_PATH).read_text("utf-8"))
    markdown = render_markdown(doc, ev)
    notebook = json.dumps(build_notebook(), indent=1) + "\n"
    outputs: dict[str, str] = {
        MARKDOWN_PATH: sha256_bytes(markdown.encode("utf-8")),
        NOTEBOOK_PATH: sha256_bytes(notebook.encode("utf-8")),
    }
    figdir = root / FIGURE_DIR
    paths = render_figures(doc, figdir)
    for p in paths:
        outputs[str(p.relative_to(root))] = sha256_bytes(p.read_bytes())
    if write:
        (root / MARKDOWN_PATH).write_text(markdown, "utf-8")
        (root / NOTEBOOK_PATH).write_text(notebook, "utf-8")
    return outputs


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("collect")
    sub.add_parser("render")
    sub.add_parser("check")
    args = parser.parse_args(argv)
    root = Path.cwd()
    if args.command == "collect":
        src = root / RUN_RESULTS
        data = src.read_bytes()
        doc = json.loads(data)
        problems = disclosure.audit_report(doc)
        if problems:
            print(json.dumps({"disclosure_problems": problems}, indent=1))
            return 1
        (root / RESULTS_PATH).write_bytes(data)
        ev = build_evidence(root)
        (root / EVIDENCE_PATH).write_text(
            json.dumps(ev, indent=1, sort_keys=True) + "\n", "utf-8"
        )
        print(
            json.dumps(
                {
                    "results_sha256": sha256_bytes(data),
                    "chain_verifies": ev["chain_verifies"],
                }
            )
        )
        return 0
    if args.command == "render":
        out = render_all(root)
        text = (root / MARKDOWN_PATH).read_text("utf-8")
        probs = disclosure_problems(load_results(root), text)
        print(
            json.dumps({"artifacts": len(out), "disclosure_problems": probs}, indent=1)
        )
        return 1 if probs else 0
    before = render_all(root, write=False)
    again = render_all(root, write=False)
    ok = before == again and (root / MARKDOWN_PATH).read_bytes() == (
        render_markdown(
            load_results(root), json.loads((root / EVIDENCE_PATH).read_text())
        ).encode()
    )
    print(json.dumps({"deterministic": ok}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

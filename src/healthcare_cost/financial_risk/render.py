"""Phase 6D presentation layer: markdown, twelve figures and the notebook.

Everything here is a pure function of ``reports/financial_risk.json`` (no simulation,
no fitting, no data loading, no person-level content), so :func:`render_all`
regenerates the markdown, the figures and the notebook deterministically.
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
from healthcare_cost.financial_risk import report as rep

DPI: Final = 110
LABEL: Final = {
    "D2": "D2 two-part log-normal (primary)",
    "D1": "D1 two-part Gamma",
    "B1": "B1 prior-year groups",
    "B0": "B0 marginal",
    "D2_ols": "D2 anchored to OLS",
    "D2_ridge": "D2 anchored to ridge",
    "D1_ols": "D1 anchored to OLS",
    "D1_ridge": "D1 anchored to ridge",
}
COLORS: Final = {
    "D2": "#2ca02c",
    "D1": "#1f77b4",
    "B1": "#8c564b",
    "B0": "#7f7f7f",
    "D2_ols": "#98df8a",
    "D2_ridge": "#17becf",
    "D1_ols": "#aec7e8",
    "D1_ridge": "#9467bd",
}
WARNING: Final = (
    "Development-panel (HC-244, HC-252) simulations of hypothetical populations; HC-257 is sealed "
    "and no holdout evaluation was performed. Total expenditure is not insurer-paid claims or "
    "employer liability. Stress scenarios are hypothetical, not probabilities. No claim of pricing, "
    "savings or guarantee is made, and no interval here is a confidence interval."
)
HEADINGS: Final = {
    "phase7_implications": "Implications for Phase 7",
    "tail_and_model_risk": "Tail and model risk",
    "mean_level_and_model_roles": "Mean level and model roles",
}
FIGURES: Final = (
    (
        "fig14_01_aggregate_distributions",
        "Aggregate predictive expenditure distributions",
    ),
    ("fig14_02_population_diversification", "Population-size diversification"),
    (
        "fig14_03_independent_vs_household",
        "Independent versus household-dependent uncertainty",
    ),
    ("fig14_04_budget_exceedance", "Budget exceedance curves"),
    ("fig14_05_aggregate_var_es", "Aggregate VaR and ES"),
    ("fig14_06_individual_attachment_exposure", "Individual attachment-point exposure"),
    ("fig14_07_retained_vs_excess", "Retained versus excess expenditure"),
    (
        "fig14_08_aggregate_attachment_sensitivity",
        "Aggregate attachment-point sensitivity",
    ),
    ("fig14_09_systematic_shocks", "Systematic expenditure shocks"),
    ("fig14_10_gamma_vs_lognormal", "Gamma versus log-normal model risk"),
    ("fig14_11_native_vs_anchored", "Native versus mean-anchored distributions"),
    ("fig14_12_mc_convergence", "Monte Carlo convergence"),
)


# ----------------------------------------------------------------- formatting
def num(x: float | None, digits: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def usd(x: float | None) -> str:
    return "n/a" if x is None else f"${x:,.0f}"


def musd(x: float | None, digits: int = 2) -> str:
    return "n/a" if x is None else f"${x / 1e6:,.{digits}f}M"


def pct(x: float | None, digits: int = 1) -> str:
    return "n/a" if x is None else f"{100 * x:.{digits}f}%"


def md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    out = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    out += [
        "| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |" for r in rows
    ]
    return "\n".join(out) + "\n"


def _u(doc: Mapping[str, Any], model: str, dep: str, n: int) -> Mapping[str, Any]:
    return doc["units"][f"{model}|{dep}|N{n}"]  # type: ignore[no-any-return]


def _has(doc: Mapping[str, Any], model: str, dep: str, n: int) -> bool:
    return f"{model}|{dep}|N{n}" in doc["units"]


def _attach(r: Mapping[str, Any], a: str) -> Mapping[str, Any]:
    return r["individual_attachments"][a]  # type: ignore[no-any-return]


def _observed_total(doc: Mapping[str, Any], n: int) -> float:
    """Observed total expenditure of the same persons (budget at 0% margin)."""
    return float(
        doc["budgets"][f"D2|indep|N{n}"]["external_observed_total"]["0.00"]["budget"]
    )


# --------------------------------------------------------------- interpretation
def interpretation(doc: Mapping[str, Any]) -> dict[str, list[str]]:
    """Section 23 interpretation, with every number read from the report."""
    d2, d1, b1 = (
        _u(doc, "D2", "indep", 1000),
        _u(doc, "D1", "indep", 1000),
        _u(doc, "B1", "indep", 1000),
    )
    d2h = _u(doc, "D2", "hh_hat", 1000)
    obs = _observed_total(doc, 1000)
    anch = doc["anchoring"]["families"]["D2"]
    native = anch["native"]
    dep = doc["dependence"]["estimates"]["D2"]
    lo, hi = dep["bootstrap_interval_95"]
    cv = {n: _u(doc, "D2", "indep", n)["cv"] for n in (100, 500, 1000, 5000, 10000)}
    var99 = _u(doc, "D2", "indep", 5000)["var99_over_mean"]
    div = {
        k.split("|")[1]: v
        for k, v in doc["diversification"].items()
        if k.startswith("D2|")
    }
    exp = native["excess"]
    obs_exceed = doc["budgets"]["D2|indep|N1000"]["external_observed_total"]
    t1000 = doc["tail_and_model_risk"]["N1000"]["models"]["D1"]
    return {
        "what_was_simulated": [
            "Each unit draws aggregate expenditure for a fixed hypothetical population of development persons from a fitted predictive distribution (the full-development refit of the Phase 5 construction). It describes the fitted models under stated assumptions, not what a real employer group would incur.",
            "The predictive distributions are in-sample for the persons simulated; the out-of-fold behaviour of the same constructions is the Phase 5 evidence and is what limits how far the simulated tails should be trusted.",
        ],
        "mean_level_and_model_roles": [
            f"For the 1,000-person population the expected aggregate is {musd(d2['analytic_mean'])} under D2, {musd(d1['analytic_mean'])} under D1 and {musd(b1['analytic_mean'])} under B1, while the observed total expenditure of the same persons is {musd(obs)}. D2 is {pct(d2['analytic_mean'] / obs - 1, 0)} above the observed total, D1 {pct(d1['analytic_mean'] / obs - 1, 0)} and B1 {pct(b1['analytic_mean'] / obs - 1, 0)}.",
            f"On the full development set D2 predicts a total of {musd(native['mean_predicted_total'], 1)} against an observed {musd(native['observed_total'], 1)}; D2 native keeps its protocol role as the primary complete distribution, its mean overstatement is a documented limitation, and the mean-anchored sensitivities are reported alongside it to bracket that limitation.",
            "No construction was promoted. Anchoring removes the mean bias by construction but fails the frozen zero-mass criterion, so mean-anchored results are a model-risk range.",
        ],
        "diversification": [
            f"The D2 coefficient of variation of the aggregate falls from {num(cv[100])} (100 persons) to {num(cv[1000])} (1,000) and {num(cv[10000])} (10,000). It does not fall exactly like 1/sqrt(N) because the realised populations differ in composition (a few high-expected-cost persons dominate the variance) and the pool is small; composition spread is reported separately.",
            f"Relative tail loading shrinks with size but is never negligible: D2 VaR99 is {num(var99, 2)} times the expected aggregate at 5,000 persons and {num(_u(doc, 'D2', 'indep', 100)['var99_over_mean'], 2)} times at 100 persons.",
        ],
        "household_dependence": [
            f"The estimated latent household correlation is {num(dep['estimate'], 3)} (household-cluster bootstrap interval {num(lo, 3)} to {num(hi, 3)}); the latent correlation is not the Pearson correlation and the estimate is attenuated by the zero atom.",
            f"With the estimated dependence the aggregate SD at 1,000 persons is {num(div['hh_hat'][2]['sd_ratio_to_independent_run'], 3)} times that of the independent unit (Monte Carlo SE of the SD about {pct(d2h['sd_mc_se'] / d2h['sd'], 1)} each, distinct seeds); at the hypothetical latent correlation 0.30 the ratio is {num(div['hh_hyp'][0]['sd_ratio_to_independent_run'], 3)}. Within-unit tracked household pairs confirm the dependence was applied, but its aggregate effect is small relative to Monte Carlo noise and heavy-tail sampling variability.",
            "Household dependence is the only dependence estimated from data. It says nothing about employer-wide, geographic or temporal common shocks, which appear only in the hypothetical stress scenarios.",
        ],
        "budgets": [
            "Exceedance probabilities against model-implied budgets describe the model's own aggregate uncertainty. Against the observed total of the same persons D2 exceeds a budget set at that total with probability "
            + pct(obs_exceed["0.00"]["p_exceed"], 0)
            + " and one set 20% higher with probability "
            + pct(obs_exceed["0.20"]["p_exceed"], 0)
            + ", which restates the mean overstatement and is not a risk estimate for a real group.",
        ],
        "attachments": [
            "Expected excess above fixed individual attachments is an exposure measure under the fitted distribution, not a stop-loss premium. Out of fold, observed excess over D2 expected excess was "
            + num(exp["50000"]["observed_over_expected"], 2)
            + " at $50,000 and "
            + num(exp["100000"]["observed_over_expected"], 2)
            + " at $100,000 (below one means the model overstates excess), so D2 excess totals here lean to the high side.",
            "Aggregate attachments (a multiple of the expected aggregate) measure how far the simulated total may exceed its own expectation; the fixed-dollar and the relative attachments answer different questions and are not interchangeable.",
        ],
        "tail_and_model_risk": [
            "The D2/D1/B1 range at identical persons is a model-risk range, not an interval. For 1,000 persons D1 has "
            + num(t1000["mean_over_D2"], 2)
            + " times the D2 mean, "
            + num(t1000["es99_over_D2"], 2)
            + " times the D2 ES99 and "
            + num(t1000["expected_excess_over_D2"]["50000"], 2)
            + " times the D2 expected excess at $50,000: part of the gap is the mean difference and the rest is distributional shape.",
            "No construction is selected because of the risk it produces.",
        ],
        "uncertainty_sources": [
            "Four distinct sources are kept separate: within-population predictive randomness (the Monte Carlo distribution), parameter uncertainty (household-bootstrap refits), population composition and the dependence assumption. They are not added together.",
            "Monte Carlo standard errors measure simulation noise only.",
        ],
        "not_concluded": [
            "These results do not give a price, a premium, a savings estimate, a reserve or a probability of employer loss. They do not validate the models for MEPS, the sealed holdout or any real population.",
            "Synthetic validation checks the code against known truth; it does not prove the models are valid for MEPS.",
        ],
        "phase7_implications": [
            "Phase 7 should treat the Phase 6 results as development evidence only and use the proposed checklist (docs/phase7_proposed_holdout_checklist.md) as a draft requiring separate human approval before any holdout access.",
        ],
    }


# -------------------------------------------------------------------- markdown
def _provenance_text(doc: Mapping[str, Any]) -> str:
    p = doc["provenance"]
    rows = [
        ("Protocol digest (sha256)", f"`{p['protocol_digest_sha256']}`"),
        (
            "Protocol tag (annotated, unsigned, local)",
            f"`{p['protocol_tag']}` at `{p['protocol_commit'][:12]}`",
        ),
        ("Authorization digest", f"`{p['authorization_digest_sha256']}`"),
        ("Procedure code digest", f"`{p['procedure_code_digest_sha256']}`"),
        ("Development dataset digest", f"`{p['dataset_digest_sha256']}`"),
        (
            "Phase 5 run / manifest head",
            f"`{p['phase5_run_id']}` / `{p['phase5_manifest_head_sha256'][:16]}...`",
        ),
        ("Run", f"`{p['run_id']}`"),
    ]
    return (
        md_table(["Item", "Value"], rows)
        + "\n**Freeze placement (disclosed deviation).** "
        + p["freeze_placement"]
        + "\n"
    )


def _execution_text(doc: Mapping[str, Any]) -> str:
    e = doc["execution"]
    prec = doc["monte_carlo_precision"]
    reps = sorted({x["replications"] for x in prec})
    met = sum(1 for x in prec if x["convergence_met"])
    worst_es = max(x["es99_relative_se"] for x in prec)
    worst_var = max(x["var99_relative_se"] for x in prec)
    worst_z = max(abs(x["mean_z_vs_analytic"]) for x in prec)
    inv = e["invocations"]
    rows = [
        (
            i["invocation"],
            "yes" if i["started"] else "no",
            "yes" if i["finished"] else "NO (interrupted)",
            i.get("completed", "-"),
            i.get("resumed", "-"),
            i.get("wall_seconds", "-"),
        )
        for i in inv
    ]
    total = (
        e["compute_seconds_simulation_units"]
        + e["compute_seconds_refits"]
        + e["compute_seconds_composition"]
    )
    return (
        f"Core simulation units: {e['core_units_completed']}/{e['core_units']}; optional extensions: "
        f"{e['optional_units_completed']}/{e['optional_units']}; composition units: {e['composition_units']}; "
        f"parameter refits: {e['parameter_refits_completed']}/{doc['parameter_uncertainty']['refits_requested']}; "
        f"failed units: {len(e['failed_units'])}. Workers {e['workers']}, one thread each. Compute time summed over units "
        f"{total / 60:.1f} minutes of a {e['wall_budget_minutes']}-minute budget; the planning target of 60-90 minutes was not "
        "needed because the frozen replication counts were met quickly, and no replication count or scenario was reduced.\n\n"
        f"Replications per unit ranged over {reps}; {met}/{len(prec)} units met the frozen convergence rule "
        f"(ES99 relative SE at most 2%, VaR99 relative SE at most 1.5%); worst ES99 relative SE {pct(worst_es, 2)}, "
        f"worst VaR99 relative SE {pct(worst_var, 2)}. The largest absolute z of the simulated mean against its analytic "
        f"value over all units was {num(worst_z, 2)} (rule: below 5).\n\n"
        + md_table(
            [
                "Invocation",
                "Started",
                "Finished",
                "Units computed",
                "Units reused",
                "Wall s",
            ],
            rows,
        )
        + f"\nManifest chain intact: {e['manifest_chain']['ok']}; interrupted invocations: "
        f"{e['manifest_chain']['interrupted_invocations']}. The first invocation was launched as a background process of a shell "
        "call that ended and terminated it; units it had finished carry verified receipts and were reused, nothing it left "
        "partially written was used, and the interruption is recorded here rather than hidden.\n"
    )


def _anchoring_text(doc: Mapping[str, Any]) -> str:
    out = []
    for fam in ("D2", "D1"):
        f = doc["anchoring"]["families"][fam]
        nat = f["native"]
        rows = [
            (
                f"{fam} native",
                musd(nat["mean_predicted_total"], 1),
                musd(nat["observed_total"], 1),
                num(nat["mean_crps"], 0),
                num(nat["rmse_mean"], 0),
                num(nat["mean_p_positive"], 3),
                "-",
            )
        ]
        for tgt in ("ols", "ridge"):
            a = f["anchored"][tgt]
            m = a["metrics"]
            crit = a["assessment"]["criteria"]
            flags = " ".join(
                f"{k.split('_')[0]}={'pass' if v['passed'] else 'FAIL'}"
                for k, v in crit.items()
            )
            rows.append(
                (
                    f"{fam} anchored to {tgt}",
                    musd(m["mean_predicted_total"], 1),
                    musd(m["observed_total"], 1),
                    num(m["mean_crps"], 0),
                    num(m["rmse_mean"], 0),
                    num(m["mean_p_positive"], 3),
                    flags,
                )
            )
        out.append(
            md_table(
                [
                    "Construction",
                    "Predicted total",
                    "Observed total",
                    "Mean CRPS",
                    "RMSE of mean",
                    "Mean P(positive)",
                    "Frozen criteria",
                ],
                rows,
            )
        )
    d2o = doc["anchoring"]["families"]["D2"]["anchored"]["ols"]
    return (
        "Household-grouped nested out-of-fold evaluation (Phase 5 run), pooled development persons. Criteria AC1-AC5 were frozen "
        "before the evaluation; passing all five would only make a construction eligible for human promotion review.\n\n"
        + "\n".join(out)
        + f"\nThe zero-target share (persons whose OLS or ridge target is nonpositive, so the anchored distribution is a point mass "
        f"at zero) is {pct(d2o['anchoring_report']['share_zero_effective_target_point_mass_at_zero'], 1)}, which is why AC4 "
        "(zero-mass agreement) fails; the criterion was not changed after seeing this. **No anchored construction is promoted; "
        "D2 native remains the primary distribution.**\n"
    )


def _dependence_text(doc: Mapping[str, Any]) -> str:
    est = doc["dependence"]["estimates"]
    rows = [
        (
            m,
            num(v["estimate"], 4),
            f"{num(v['bootstrap_interval_95'][0], 4)} to {num(v['bootstrap_interval_95'][1], 4)}",
            f"{num(v['replicate_estimates_min'], 3)} to {num(v['replicate_estimates_max'], 3)}",
            "yes" if v["supported"] else "no",
        )
        for m, v in est.items()
    ]
    return (
        "Latent Gaussian copula with one household factor, estimated on development out-of-fold residuals by a randomized "
        "probability integral transform and a one-way ANOVA intraclass correlation, with a household-cluster bootstrap. "
        "Randomization inside the zero atom loses pair information, so the estimate is attenuated "
        "(a synthetic check found an attenuation ratio near 0.95 at a 14% zero share).\n\n"
        + md_table(
            [
                "Model",
                "Latent correlation",
                "95% household-bootstrap interval",
                "Spread over randomizations",
                "Supported",
            ],
            rows,
        )
        + f"\nSimulations use {num(doc['dependence']['latent_correlation_used'], 4)} (D2 estimate) for `hh_hat` and the hypothetical "
        f"{doc['dependence']['hypothetical_latent_correlation']} for `hh_hyp`. Equicorrelation blocks are positive semidefinite for all household sizes: "
        f"{doc['dependence']['positive_definite_for_all_household_sizes']}.\n"
    )


def _diversification_text(doc: Mapping[str, Any]) -> str:
    out = []
    for key in ("D2|indep", "D2|hh_hat", "D1|indep", "B1|indep"):
        seq = doc["diversification"].get(key)
        if not seq:
            continue
        model, dep = key.split("|")
        rows = [
            (
                r["target_size"],
                r["replications"],
                musd(r["mean"]),
                musd(r["sd"]),
                f"{musd(r['sd_mc_se'])}",
                num(r["cv"], 4),
                num(r["var99_over_mean"], 3),
                num(r["es99_over_mean"], 3),
                pct(r["top_1_percent_share"], 1),
            )
            for r in seq
        ]
        out.append(
            f"**{LABEL[model]}, {dep}**\n\n"
            + md_table(
                [
                    "Size",
                    "Reps",
                    "Mean",
                    "SD",
                    "SD MC SE",
                    "CV",
                    "VaR99 / mean",
                    "ES99 / mean",
                    "Share from top 1% of persons",
                ],
                rows,
            )
        )
    return "\n".join(out)


def _comparison_text(doc: Mapping[str, Any]) -> str:
    out = []
    obs_note = ""
    for n in (1000, 5000):
        key = f"N{n}|indep"
        group = doc["model_comparison"].get(key)
        if not group:
            continue
        ref = group["D2"]
        rows = []
        for m in ("D2", "D1", "B1", "B0", "D2_ols", "D2_ridge", "D1_ols", "D1_ridge"):
            if m not in group:
                continue
            r = group[m]
            rows.append(
                (
                    LABEL[m],
                    musd(r["analytic_mean"]),
                    num(r["cv"], 4),
                    musd(r["var"]["0.95"]),
                    musd(r["var"]["0.99"]),
                    musd(r["es"]["0.99"]),
                    f"{musd(r['es_mc_se']['0.99'])}",
                    num(r["es"]["0.99"] / ref["es"]["0.99"], 3),
                )
            )
        out.append(
            f"**{n:,} persons (independent)**; observed total of the same persons {musd(_observed_total(doc, n))}\n\n"
            + md_table(
                [
                    "Construction",
                    "Expected",
                    "CV",
                    "VaR95",
                    "VaR99",
                    "ES99",
                    "ES99 MC SE",
                    "ES99 / D2",
                ],
                rows,
            )
        )
    note = (
        "\nAnchored variants rescale each person's distribution by a factor that varies from about 0.1 to 10 "
        f"(above 10 for at most {pct(doc['anchoring']['families']['D2']['anchored']['ols']['anchoring_report']['max_share_scale_factor_above_10'], 1)} "
        "of persons in any outer fold), which concentrates variance in few persons; at 5,000 persons their relative dispersion "
        "can therefore exceed that of native D2 even though their mean is lower.\n"
    )
    return obs_note + "\n".join(out) + note


def _budget_text(doc: Mapping[str, Any]) -> str:
    out = []
    for uid in (
        "D2|indep|N1000",
        "D2|hh_hat|N1000",
        "D2|indep|N5000",
        "D1|indep|N1000",
        "B1|indep|N1000",
    ):
        if uid not in doc["budgets"]:
            continue
        b = doc["budgets"][uid]
        rows = []
        for m, v in b["model_implied"].items():
            e = b["external_observed_total"][m]
            rows.append(
                (
                    f"+{float(m) * 100:.0f}%",
                    pct(v["p_exceed"], 1),
                    pct(v["p_exceed_mc_se"], 2),
                    usd(v["conditional_excess"]),
                    usd(v["expected_excess"]),
                    pct(e["p_exceed"], 1),
                )
            )
        out.append(
            f"**{uid}**\n\n"
            + md_table(
                [
                    "Margin",
                    "P(S > budget), model-implied",
                    "MC SE",
                    "Mean excess given exceedance",
                    "Expected excess",
                    "P(S > observed-total budget)",
                ],
                rows,
            )
        )
    return (
        "Model-implied budgets equal the analytic expected aggregate times (1 + margin); budgets built on the observed total "
        "expenditure of the same persons are shown separately and are an external benchmark, not a forecast.\n\n"
        + "\n".join(out)
    )


def _var_es_text(doc: Mapping[str, Any]) -> str:
    rows = []
    for n in (100, 500, 1000, 5000, 10000):
        for dep in ("indep", "hh_hat"):
            if not _has(doc, "D2", dep, n):
                continue
            r = _u(doc, "D2", dep, n)
            rows.append(
                (
                    n,
                    dep,
                    musd(r["var"]["0.95"]),
                    musd(r["var"]["0.99"]),
                    f"{pct(r['var_mc_se']['0.99'] / r['var']['0.99'], 2)}",
                    musd(r["es"]["0.95"]),
                    musd(r["es"]["0.99"]),
                    f"{pct(r['es_mc_se']['0.99'] / r['es']['0.99'], 2)}",
                    r["replications"],
                )
            )
    return (
        "Aggregate VaR is the lower quantile of the simulated aggregate; ES is the integrated-quantile tail mean. Neither is "
        "obtained by summing individual quantities.\n\n"
        + md_table(
            [
                "Size",
                "Dependence",
                "VaR95",
                "VaR99",
                "VaR99 rel. SE",
                "ES95",
                "ES99",
                "ES99 rel. SE",
                "Reps",
            ],
            rows,
        )
    )


def _excess_text(doc: Mapping[str, Any]) -> str:
    out = []
    for n in (1000, 5000):
        rows = []
        for m in ("D2", "D1", "B1", "B0", "D2_ols", "D1_ols"):
            if not _has(doc, m, "indep", n):
                continue
            r = _u(doc, m, "indep", n)
            row: list[Any] = [LABEL[m]]
            for a in ("25000", "50000", "100000", "250000"):
                row.append(usd(_attach(r, a)["per_person"]))
            row.append(
                num(
                    _attach(r, "50000")["expected_excess_total"]
                    / _attach(r, "50000")["analytic_expected_excess_total"],
                    4,
                )
            )
            rows.append(row)
        out.append(
            f"**{n:,} persons**: expected excess per person above the attachment (independent); the last column is simulated over analytic expected excess at $50,000\n\n"
            + md_table(
                [
                    "Construction",
                    "$25,000",
                    "$50,000",
                    "$100,000",
                    "$250,000 (exploratory)",
                    "MC / analytic at $50k",
                ],
                rows,
            )
        )
    r = _u(doc, "D2", "indep", 1000)
    share = ", ".join(
        f"{k}: {pct(_attach(r, k)['excess_share_of_total'], 1)}"
        for k in ("25000", "50000", "100000", "250000")
    )
    return (
        "\n".join(out)
        + f"\nShare of D2 expected total expenditure that lies above each attachment (1,000 persons): {share}. Attachments are not "
        "chosen from the results; $250,000 is exploratory under the frozen protocol and rests on very few expenditures.\n"
    )


def _agg_attach_text(doc: Mapping[str, Any]) -> str:
    out = []
    for uid in (
        "D2|indep|N1000",
        "D2|hh_hat|N1000",
        "D1|indep|N1000",
        "B1|indep|N1000",
        "D2|indep|N5000",
    ):
        if uid not in doc["budgets"]:
            continue
        rows = [
            (
                f"{float(k) * 100:.0f}%",
                musd(v["budget"]),
                pct(v["p_exceed"], 2),
                pct(v["p_exceed_mc_se"], 2),
                usd(v["expected_excess"]),
                usd(v["conditional_excess"]),
            )
            for k, v in doc["budgets"][uid]["aggregate_attachments"].items()
        ]
        out.append(
            f"**{uid}**\n\n"
            + md_table(
                [
                    "Attachment (x expected)",
                    "Level",
                    "P(S > level)",
                    "MC SE",
                    "Expected excess",
                    "Mean excess given exceedance",
                ],
                rows,
            )
        )
    return "\n".join(out)


def _shock_text(doc: Mapping[str, Any]) -> str:
    out = []
    for uid in ("D2|indep|N1000", "D2|indep|N5000"):
        sc = doc["shocks_and_stress"].get(uid)
        if not sc:
            continue
        base = sc["base"]
        rows = []
        for sid, v in sc.items():
            kind = v["definition"]["kind"]
            label = {
                "level": "level shift",
                "factor": "common factor (mean-preserving)",
                "tail": "tail stress above $50,000",
            }[kind]
            rows.append(
                (
                    sid,
                    label,
                    musd(v["analytic_mean"]),
                    num(v["cv"], 4),
                    musd(v["var"]["0.99"]),
                    musd(v["es"]["0.99"]),
                    num(v["es"]["0.99"] / base["es"]["0.99"], 3),
                    pct(v["budget_at_base_expectation"]["0.10"]["p_exceed"], 1),
                )
            )
        out.append(
            f"**{uid}**\n\n"
            + md_table(
                [
                    "Scenario",
                    "Kind",
                    "Expected",
                    "CV",
                    "VaR99",
                    "ES99",
                    "ES99 / base",
                    "P(S > base expected x 1.10)",
                ],
                rows,
            )
        )
    return (
        "Level shifts rescale every expenditure; the mean-preserving lognormal common factor adds correlation without moving the "
        "mean; the tail stress multiplies the part of each expenditure above $50,000 and changes the mean. All are "
        "**hypothetical stress scenarios, not forecasts and not probabilities**; budgets remain at the base-scenario "
        "expectation so the exceedance column shows the stress.\n\n" + "\n".join(out)
    )


def _tail_text(doc: Mapping[str, Any]) -> str:
    out = []
    for n in (1000, 5000):
        t = doc["tail_and_model_risk"].get(f"N{n}")
        if not t:
            continue
        rows = []
        for m, v in t["models"].items():
            ex = v["expected_excess_over_D2"]
            rows.append(
                (
                    LABEL[m],
                    num(v["mean_over_D2"], 3),
                    num(v["cv_over_D2"], 3),
                    num(v["var99_over_D2"], 3),
                    num(v["es99_over_D2"], 3),
                    num(ex.get("50000"), 3),
                    num(ex.get("100000"), 3),
                )
            )
        out.append(
            f"**{n:,} persons**, ratio to D2 on identical persons\n\n"
            + md_table(
                [
                    "Construction",
                    "Mean",
                    "CV",
                    "VaR99",
                    "ES99",
                    "Excess $50k",
                    "Excess $100k",
                ],
                rows,
            )
        )
    return (
        "\n".join(out)
        + "\nA model-risk range, not a confidence interval; no model is selected by the risk it produces.\n"
    )


def _uncertainty_text(doc: Mapping[str, Any]) -> str:
    pu = doc["parameter_uncertainty"]
    rows = []
    for n, v in pu["populations"].items():
        for k in (
            "mean_total",
            "sd_total_independent",
            "expected_excess_50000",
            "expected_excess_100000",
        ):
            s = v[k]
            rows.append(
                (
                    n,
                    k,
                    musd(s["reference_full_development"]),
                    musd(s["refit_mean"]),
                    pct(s["refit_coefficient_of_variation"], 1),
                    f"{musd(s['refit_percentile_2.5'])} to {musd(s['refit_percentile_97.5'])}",
                )
            )
    comp = doc["composition_uncertainty"]["sizes"]
    crow = []
    for n, v in sorted(comp.items(), key=lambda kv: int(kv[0])):
        for m, per in v["models"].items():
            s = per["mean_per_person"]
            e = per["expected_excess_per_person_50000"]
            crow.append(
                (
                    n,
                    m,
                    usd(s["mean"]),
                    pct(s["coefficient_of_variation"], 1),
                    usd(e["mean"]),
                    pct(e["coefficient_of_variation"], 1),
                )
            )
    pos = []
    for n in (500, 1000, 5000):
        if str(n) in comp and _has(doc, "D2", "indep", n):
            r = _u(doc, "D2", "indep", n)
            per = comp[str(n)]["models"]["D2"]["mean_per_person"]
            z = (r["analytic_mean"] / r["realized_size"] - per["mean"]) / per["sd"]
            pos.append(
                f"{n:,} persons: core population D2 expected per person "
                f"{usd(r['analytic_mean'] / r['realized_size'])} versus composition mean "
                f"{usd(per['mean'])} ({z:+.1f} composition SD)"
            )
    pos_text = (
        "\nPosition of the fixed core populations among random compositions (D2): "
        + "; ".join(pos)
        + ". The core populations (deterministic greedy fill) are not typical draws, so absolute aggregate levels by size "
        "are specific to those populations and should not be compared across sizes as a trend.\n"
        if pos
        else ""
    )
    return (
        f"**Parameter uncertainty** ({pu['refits_completed']} household-bootstrap refits of D2, hyperparameters held at the Phase 5 "
        f"selections; refits failed: {pu['refits_failed']}). {pu['status']}.\n\n"
        + md_table(
            [
                "Size",
                "Functional",
                "Full-development reference",
                "Refit mean",
                "Refit CV",
                "Refit 2.5-97.5 percentile range",
            ],
            rows,
        )
        + "\n**Composition uncertainty** (300 household-preserving random compositions per size drawn from the development pool; "
        "separate from predictive uncertainty and not combined with it).\n\n"
        + md_table(
            [
                "Size",
                "Model",
                "Mean per person",
                "CV across compositions",
                "Excess $50k per person",
                "CV across compositions",
            ],
            crow,
        )
        + pos_text
        + f"\nSize 10,000 was not evaluated: {doc['composition_uncertainty']['sizes_not_evaluated']['10000']}.\n"
    )


def _reproducibility_text(doc: Mapping[str, Any]) -> str:
    sv = doc["synthetic_validation"]
    rr = doc["reproducibility"]
    lines = [
        f"Synthetic validation: {sv['n_checks']} checks, passed = {sv['passed']}. {sv['statement']}",
    ]
    if rr:
        rows = [
            (
                u,
                f"{v['max_relative_difference_summary_values']:.1e}",
                f"{v['max_relative_difference_series']:.1e}",
                "pass" if v["passed"] else "FAIL",
            )
            for u, v in rr["units"].items()
        ]
        lines.append(
            f"\nIndependent bounded rerun (recomputed from the frozen inputs, distinct from regenerating reports): "
            f"{len(rr['subset'])} predeclared units, relative tolerance {rr['tolerance_relative']:.0e} ({rr['tolerance_scope']}), "
            f"passed = {rr['passed']}.\n\n"
            + md_table(
                [
                    "Unit",
                    "Max relative difference (summary values)",
                    "Max relative difference (series)",
                    "Result",
                ],
                rows,
            )
        )
    return "\n".join(lines)


def limitations(doc: Mapping[str, Any]) -> str:
    return "\n".join(f"- {t}" for t in doc["limitations"]) + "\n"


def _figure_list() -> str:
    return (
        "\n".join(f"{i}. `{n}.png` - {t}" for i, (n, t) in enumerate(FIGURES, start=1))
        + "\n"
    )


def _interp_markdown(doc: Mapping[str, Any]) -> str:
    out = []
    for key, paras in interpretation(doc).items():
        out.append(f"### {HEADINGS.get(key, key.replace('_', ' ').capitalize())}\n")
        out += [f"- {p}" for p in paras]
        out.append("")
    return "\n".join(out)


def render_markdown(doc: Mapping[str, Any]) -> str:
    parts = [
        "# Aggregate financial risk modeling (Phase 6)\n",
        f"> {WARNING}\n",
        "## 1. Provenance and integrity\n",
        _provenance_text(doc),
        "## 2. Model roles\n",
        md_table(
            ["Construction", "Role"],
            [
                (k, v)
                for k, v in {
                    **doc["model_roles"]["native"],
                    **doc["model_roles"]["anchored"],
                }.items()
            ]
            + [
                (k, f"EXCLUDED: {v}") for k, v in doc["model_roles"]["excluded"].items()
            ],
        ),
        "## 3. Execution, precision and resources\n",
        _execution_text(doc),
        "## 4. Native versus mean-anchored distributions (out-of-fold)\n",
        _anchoring_text(doc),
        "## 5. Household dependence\n",
        _dependence_text(doc),
        "## 6. Aggregate results and diversification\n",
        _diversification_text(doc),
        "## 7. Construction comparison (independent)\n",
        _comparison_text(doc),
        "## 8. Budget exceedance\n",
        _budget_text(doc),
        "## 9. Aggregate VaR and ES\n",
        _var_es_text(doc),
        "## 10. Individual excess\n",
        _excess_text(doc),
        "## 11. Aggregate attachments\n",
        _agg_attach_text(doc),
        "## 12. Systematic shocks and tail stress\n",
        _shock_text(doc),
        "## 13. Tail and model risk\n",
        _tail_text(doc),
        "## 14. Parameter and composition uncertainty\n",
        _uncertainty_text(doc),
        "## 15. Synthetic validation and reproducibility\n",
        _reproducibility_text(doc),
        "## 16. Interpretation\n",
        _interp_markdown(doc),
        "## 17. Limitations\n",
        limitations(doc),
        "## 18. Figures\n",
        _figure_list(),
        "\nRegenerate (no simulation): `python -m healthcare_cost.financial_risk.run render --write`.\n",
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


HYPOTHETICAL_NOTE: Final = (
    "Hypothetical aggregate simulation under fitted development-panel models "
    "(not a forecast, price or observed outcome; constant 2024 USD)."
)


def _save(fig: Any, directory: Path, name: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.png"
    fig.text(
        0.01,
        -0.01,
        HYPOTHETICAL_NOTE,
        fontsize=7,
        style="italic",
        ha="left",
        va="top",
        transform=fig.transFigure,
    )
    fig.savefig(path, format="png", metadata={"Software": None}, bbox_inches="tight")
    plt.close(fig)
    return path


def _cdf(doc: Mapping[str, Any], uid: str) -> tuple[np.ndarray, np.ndarray]:
    f = doc["figure_data"][uid]
    return np.array(f["quantiles"]) / 1e6, np.array(f["quantile_levels"])


def _fig_distributions(doc: Mapping[str, Any], d: Path) -> Path:
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for m, uid in (
        ("D2", "D2|indep|N1000"),
        ("D1", "D1|indep|N1000"),
        ("B1", "B1|indep|N1000"),
        ("D2_ols", "D2_ols|indep|N1000"),
    ):
        x, y = _cdf(doc, uid)
        ax[0].plot(x, y, color=COLORS[m], label=LABEL[m])
    ax[0].axvline(
        _observed_total(doc, 1000) / 1e6,
        color="k",
        ls="--",
        lw=1,
        label="observed total (same persons)",
    )
    ax[0].set(
        xlabel="aggregate expenditure, $ millions",
        ylabel="cumulative probability",
        title="1,000 persons, independent",
    )
    ax[0].legend(fontsize=7)
    for n, c in ((1000, "#2ca02c"), (5000, "#ff7f0e")):
        uid = f"D2|indep|N{n}"
        if uid in doc["figure_data"]:
            f = doc["figure_data"][uid]
            ax[1].plot(
                np.array(f["quantiles"]) / f["analytic_mean"],
                f["quantile_levels"],
                color=c,
                label=f"D2, {n:,} persons",
            )
    ax[1].axvline(1.0, color="k", ls=":", lw=1)
    ax[1].set(
        xlabel="aggregate / expected aggregate",
        ylabel="cumulative probability",
        title="Scale-free shape (D2)",
    )
    ax[1].legend(fontsize=7)
    return _save(fig, d, FIGURES[0][0])


def _fig_diversification(doc: Mapping[str, Any], d: Path) -> Path:
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for key, m, ls in (
        ("D2|indep", "D2", "-"),
        ("D2|hh_hat", "D2", "--"),
        ("D1|indep", "D1", "-"),
        ("B1|indep", "B1", "-"),
    ):
        seq = doc["diversification"].get(key)
        if not seq:
            continue
        n = np.array([r["realized_size"] for r in seq])
        ax[0].plot(
            n,
            [r["cv"] for r in seq],
            marker="o",
            ls=ls,
            color=COLORS[m],
            label=f"{LABEL[m]} {key.split('|')[1]}",
        )
        ax[1].plot(
            n, [r["es99_over_mean"] for r in seq], marker="o", ls=ls, color=COLORS[m]
        )
    ref = doc["diversification"]["D2|indep"]
    n0, c0 = ref[0]["realized_size"], ref[0]["cv"]
    grid = np.array([r["realized_size"] for r in ref])
    ax[0].plot(
        grid, c0 * np.sqrt(n0 / grid), color="k", ls=":", label="1/sqrt(N) from N=100"
    )
    ax[0].set(
        xscale="log",
        yscale="log",
        xlabel="population size",
        ylabel="coefficient of variation",
        title="Relative dispersion",
    )
    ax[0].legend(fontsize=7)
    ax[1].axhline(1.0, color="k", ls=":", lw=1)
    ax[1].set(
        xscale="log",
        xlabel="population size",
        ylabel="ES99 / expected aggregate",
        title="Relative tail loading",
    )
    return _save(fig, d, FIGURES[1][0])


def _fig_dependence(doc: Mapping[str, Any], d: Path) -> Path:
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for n, c in ((1000, "#2ca02c"), (5000, "#ff7f0e")):
        for dep in ("indep", "hh_hat", "hh_hyp"):
            if _has(doc, "D2", dep, n):
                r = _u(doc, "D2", dep, n)
                ax[0].errorbar(
                    [f"{n:,}\n{dep}"],
                    [r["sd"] / r["analytic_independent_sd"]],
                    yerr=[r["sd_mc_se"] / r["analytic_independent_sd"]],
                    fmt="o",
                    color=c,
                    capsize=3,
                )
    ax[0].axhline(1.0, color="k", ls=":", lw=1)
    ax[0].set(
        ylabel="SD / analytic independent SD", title="Aggregate SD (D2); bars = MC SE"
    )
    for dep, ls, c in (("indep", "-", "#2ca02c"), ("hh_hat", "--", "#d62728")):
        uid = f"D2|{dep}|N1000"
        if uid in doc["figure_data"]:
            f = doc["figure_data"][uid]
            ax[1].plot(
                np.array(f["quantiles"]) / f["analytic_mean"],
                f["quantile_levels"],
                ls=ls,
                color=c,
                label=f"{dep}",
            )
    ax[1].set(
        xlabel="aggregate / expected aggregate",
        ylabel="cumulative probability",
        title="1,000 persons: shape (D2)",
    )
    ax[1].legend(fontsize=7)
    return _save(fig, d, FIGURES[2][0])


def _fig_exceedance(doc: Mapping[str, Any], d: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for uid, label, c, ls in (
        ("D2|indep|N1000", "D2 1,000 indep", COLORS["D2"], "-"),
        ("D2|hh_hat|N1000", "D2 1,000 household", COLORS["D2"], "--"),
        ("D2|indep|N5000", "D2 5,000 indep", "#ff7f0e", "-"),
        ("D1|indep|N1000", "D1 1,000 indep", COLORS["D1"], "-"),
        ("B1|indep|N1000", "B1 1,000 indep", COLORS["B1"], "-"),
    ):
        if uid in doc["figure_data"]:
            f = doc["figure_data"][uid]
            ax.plot(
                f["fractions_of_expected"], f["exceedance"], ls=ls, color=c, label=label
            )
    ax.set(
        yscale="log",
        ylim=(1e-4, 1.05),
        xlabel="budget / own expected aggregate",
        ylabel="P(aggregate > budget)",
        title="Budget exceedance",
    )
    ax.legend(fontsize=7)
    return _save(fig, d, FIGURES[3][0])


def _fig_var_es(doc: Mapping[str, Any], d: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4))
    sizes = [n for n in (100, 500, 1000, 5000, 10000) if _has(doc, "D2", "indep", n)]
    width = 0.2
    x = np.arange(len(sizes))
    for k, (kind, lvl, lab) in enumerate(
        (
            ("var", "0.95", "VaR95"),
            ("var", "0.99", "VaR99"),
            ("es", "0.95", "ES95"),
            ("es", "0.99", "ES99"),
        )
    ):
        vals = [
            _u(doc, "D2", "indep", n)[kind][lvl]
            / _u(doc, "D2", "indep", n)["analytic_mean"]
            for n in sizes
        ]
        errs = [
            _u(doc, "D2", "indep", n)[f"{kind}_mc_se"][lvl]
            / _u(doc, "D2", "indep", n)["analytic_mean"]
            for n in sizes
        ]
        ax.bar(x + (k - 1.5) * width, vals, width, yerr=errs, capsize=2, label=lab)
    ax.axhline(1.0, color="k", ls=":", lw=1)
    ax.set_xticks(x, [f"{n:,}" for n in sizes])
    ax.set(
        xlabel="population size",
        ylabel="measure / expected aggregate",
        title="D2 independent aggregate VaR and ES (bars = MC SE)",
    )
    ax.legend(fontsize=7)
    return _save(fig, d, FIGURES[4][0])


def _fig_attachment_exposure(doc: Mapping[str, Any], d: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6.5, 4))
    atts = ["25000", "50000", "100000", "250000"]
    for m in ("D2", "D1", "B1", "B0", "D2_ols", "D1_ols"):
        if _has(doc, m, "indep", 1000):
            r = _u(doc, m, "indep", 1000)
            ax.plot(
                [int(a) / 1000 for a in atts],
                [_attach(r, a)["per_person"] for a in atts],
                marker="o",
                color=COLORS[m],
                label=LABEL[m],
            )
    ax.set(
        yscale="log",
        xlabel="individual attachment, $ thousands",
        ylabel="expected excess per person, $",
        title="Expected excess above attachment (1,000 persons)",
    )
    ax.legend(fontsize=7)
    return _save(fig, d, FIGURES[5][0])


def _fig_retained(doc: Mapping[str, Any], d: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for ax, m in zip(axes, ("D2", "D1", "B1"), strict=True):
        r = _u(doc, m, "indep", 1000)
        atts = ["25000", "50000", "100000", "250000"]
        excess = np.array([_attach(r, a)["per_person"] for a in atts])
        retained = np.array(
            [_attach(r, a)["expected_retained"] / r["realized_size"] for a in atts]
        )
        x = np.arange(len(atts))
        ax.bar(x, retained, color="#7f9fbf", label="retained (below attachment)")
        ax.bar(
            x,
            excess,
            bottom=retained,
            color="#d9822b",
            label="excess (above attachment)",
        )
        ax.set_xticks(x, [f"${int(a) // 1000}k" for a in atts])
        ax.set(title=LABEL[m], xlabel="attachment")
    axes[0].set_ylabel("expected expenditure per person, $")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        fontsize=8,
        bbox_to_anchor=(0.5, -0.1),
    )
    return _save(fig, d, FIGURES[6][0])


def _fig_agg_attach(doc: Mapping[str, Any], d: Path) -> Path:
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for uid, label, c, ls in (
        ("D2|indep|N1000", "D2 indep", COLORS["D2"], "-"),
        ("D2|hh_hat|N1000", "D2 household", COLORS["D2"], "--"),
        ("D1|indep|N1000", "D1 indep", COLORS["D1"], "-"),
        ("B1|indep|N1000", "B1 indep", COLORS["B1"], "-"),
    ):
        if uid not in doc["budgets"]:
            continue
        a = doc["budgets"][uid]["aggregate_attachments"]
        ks = sorted(a, key=float)
        mean = _u(doc, *uid.split("|")[:2], int(uid.split("N")[-1]))["analytic_mean"]
        ax[0].errorbar(
            [float(k) for k in ks],
            [a[k]["p_exceed"] for k in ks],
            yerr=[a[k]["p_exceed_mc_se"] for k in ks],
            marker="o",
            ls=ls,
            color=c,
            label=label,
            capsize=2,
        )
        ax[1].plot(
            [float(k) for k in ks],
            [a[k]["expected_excess"] / mean for k in ks],
            marker="o",
            ls=ls,
            color=c,
        )
    ax[0].set(
        yscale="log",
        xlabel="attachment / expected aggregate",
        ylabel="P(aggregate > attachment)",
        title="Exceedance probability",
    )
    ax[0].legend(fontsize=7)
    ax[1].set(
        yscale="log",
        xlabel="attachment / expected aggregate",
        ylabel="expected excess / expected aggregate",
        title="Expected excess",
    )
    return _save(fig, d, FIGURES[7][0])


def _fig_shocks(doc: Mapping[str, Any], d: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 4))
    ids = [
        "base",
        "level_5",
        "level_10",
        "level_20",
        "factor_0.05",
        "factor_0.10",
        "tail_1.25",
        "tail_1.50",
    ]
    x = np.arange(len(ids))
    for k, (n, c) in enumerate(((1000, "#2ca02c"), (5000, "#ff7f0e"))):
        sc = doc["shocks_and_stress"].get(f"D2|indep|N{n}")
        if not sc:
            continue
        mean = _u(doc, "D2", "indep", n)["analytic_mean"]
        vals = [sc[i]["es"]["0.99"] / mean for i in ids]
        errs = [sc[i]["es_mc_se"]["0.99"] / mean for i in ids]
        ax.bar(
            x + (k - 0.5) * 0.38,
            vals,
            0.38,
            yerr=errs,
            capsize=2,
            color=c,
            label=f"{n:,} persons",
        )
    ax.set_xticks(x, ids, rotation=30, ha="right")
    ax.axhline(1.0, color="k", ls=":", lw=1)
    ax.set(
        ylabel="ES99 / base expected aggregate",
        title="D2 hypothetical stress scenarios (not forecasts or probabilities)",
    )
    ax.legend(fontsize=7)
    return _save(fig, d, FIGURES[8][0])


def _fig_gamma(doc: Mapping[str, Any], d: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4))
    labels = ["mean", "CV", "VaR99", "ES99", "excess $50k", "excess $100k"]
    x = np.arange(len(labels))
    k = 0
    for n in (1000, 5000):
        t = doc["tail_and_model_risk"].get(f"N{n}")
        if not t:
            continue
        for m in ("D1", "B1"):
            if m not in t["models"]:
                continue
            v = t["models"][m]
            vals = [
                v["mean_over_D2"],
                v["cv_over_D2"],
                v["var99_over_D2"],
                v["es99_over_D2"],
                v["expected_excess_over_D2"]["50000"],
                v["expected_excess_over_D2"]["100000"],
            ]
            ax.bar(
                x + (k - 1.5) * 0.2,
                vals,
                0.2,
                color=COLORS[m],
                alpha=1.0 if n == 1000 else 0.55,
                label=f"{m} / D2, {n:,}",
            )
            k += 1
    ax.axhline(1.0, color="k", ls=":", lw=1)
    ax.set_xticks(x, labels)
    ax.set(
        ylabel="ratio to D2",
        title="Gamma and empirical constructions relative to log-normal D2 (identical persons)",
    )
    ax.legend(fontsize=7)
    return _save(fig, d, FIGURES[9][0])


def _fig_native_anchored(doc: Mapping[str, Any], d: Path) -> Path:
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for m, ls in (
        ("D2", "-"),
        ("D2_ols", "-"),
        ("D2_ridge", "--"),
        ("D1", "-"),
        ("D1_ols", "--"),
    ):
        uid = f"{m}|indep|N1000"
        if uid in doc["figure_data"]:
            x, y = _cdf(doc, uid)
            ax[0].plot(x, y, ls=ls, color=COLORS[m], label=LABEL[m])
    ax[0].axvline(
        _observed_total(doc, 1000) / 1e6,
        color="k",
        ls="--",
        lw=1,
        label="observed total",
    )
    ax[0].set(
        xlabel="aggregate expenditure, $ millions",
        ylabel="cumulative probability",
        title="1,000 persons, independent",
    )
    ax[0].legend(fontsize=6)
    ms = [
        m
        for m in ("D2", "D2_ols", "D2_ridge", "D1", "D1_ols", "D1_ridge")
        if _has(doc, m, "indep", 1000)
    ]
    ax[1].bar(
        range(len(ms)),
        [_attach(_u(doc, m, "indep", 1000), "50000")["per_person"] for m in ms],
        color=[COLORS[m] for m in ms],
    )
    ax[1].set_xticks(range(len(ms)), ms, rotation=30, ha="right")
    ax[1].set(
        ylabel="expected excess above $50,000 per person, $",
        title="Excess exposure, native vs anchored",
    )
    return _save(fig, d, FIGURES[10][0])


def _fig_convergence(doc: Mapping[str, Any], d: Path) -> Path:
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for p in doc["monte_carlo_precision"]:
        if p["unit"].startswith("sim|D2|indep"):
            reps = [h["replications"] for h in p["history"]]
            ax[0].plot(
                reps,
                [h["es99_relative_se"] for h in p["history"]],
                marker="o",
                label=p["unit"].split("|")[-1],
            )
            ax[1].plot(reps, [h["var99_relative_se"] for h in p["history"]], marker="o")
    ax[0].axhline(0.02, color="k", ls="--", lw=1, label="frozen limit 2%")
    ax[1].axhline(0.015, color="k", ls="--", lw=1, label="frozen limit 1.5%")
    ax[0].set(
        xlabel="replications",
        ylabel="ES99 relative MC SE",
        title="ES99 precision (D2 independent)",
    )
    ax[1].set(
        xlabel="replications",
        ylabel="VaR99 relative MC SE",
        title="VaR99 precision (D2 independent)",
    )
    for a in ax:
        a.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    ax[0].legend(fontsize=7)
    ax[1].legend(fontsize=7)
    return _save(fig, d, FIGURES[11][0])


def render_figures(doc: Mapping[str, Any], directory: Path) -> list[Path]:
    _style()
    makers = (
        _fig_distributions,
        _fig_diversification,
        _fig_dependence,
        _fig_exceedance,
        _fig_var_es,
        _fig_attachment_exposure,
        _fig_retained,
        _fig_agg_attach,
        _fig_shocks,
        _fig_gamma,
        _fig_native_anchored,
        _fig_convergence,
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

    names = "\n".join(f'    "{n}",' for n, _ in FIGURES)
    cells = [
        md(
            "# 04 - Aggregate financial risk modeling (Phase 6)\n\nPresentation layer only. Every number is read from "
            "`reports/financial_risk.json`, produced by the tested modules in `healthcare_cost.financial_risk`. The notebook "
            "simulates nothing, fits nothing and loads no person-level data. " + WARNING
        ),
        code(
            "import json\nimport os\nfrom pathlib import Path\n\nimport matplotlib\n\n"
            'matplotlib.use("Agg")\nimport matplotlib.image as mpimg\nimport matplotlib.pyplot as plt\nimport pandas as pd\n\n'
            'ROOT = Path(os.environ.get("HEALTHCARE_COST_ROOT", ".")).resolve()\n'
            'if not (ROOT / "reports").is_dir():\n    ROOT = ROOT.parent\n'
            'report = json.loads((ROOT / "reports/financial_risk.json").read_text())'
        ),
        md("## Provenance and execution"),
        code(
            'skip = (\n    "software_versions",\n    "development_data_verification",\n    "freeze_placement",\n    "seeds",\n)\n'
            "pd.Series(\n"
            '    {k: v for k, v in report["provenance"].items() if k not in skip},\n'
            '    name="value",\n'
            ").to_frame()"
        ),
        md("## Aggregate results per unit (constant 2024 USD)"),
        code(
            "rows = []\n"
            'for uid, r in report["units"].items():\n'
            "    rows.append(\n"
            "        {\n"
            '            "unit": uid,\n'
            '            "reps": r["replications"],\n'
            '            "expected": r["analytic_mean"],\n'
            '            "cv": r["cv"],\n'
            '            "var99": r["var"]["0.99"],\n'
            '            "es99": r["es"]["0.99"],\n'
            '            "es99_mc_se": r["es_mc_se"]["0.99"],\n'
            "        }\n"
            "    )\n"
            'pd.DataFrame(rows).set_index("unit").round(3)'
        ),
        md("## Monte Carlo precision"),
        code(
            'prec = pd.DataFrame(report["monte_carlo_precision"])\n'
            'prec = prec.drop(columns=["history", "tail_effective_sample_size"])\n'
            'prec.set_index("unit").round(4)'
        ),
        md("## Figures (aggregate only)"),
        code(
            f"for name in [\n{names}\n]:\n"
            '    img = mpimg.imread(ROOT / "reports/figures" / f"{name}.png")\n'
            "    fig, ax = plt.subplots(figsize=(10, 5))\n"
            "    ax.imshow(img)\n"
            '    ax.axis("off")\n'
            "    plt.show()"
        ),
        md("## Interpretation and limitations"),
        code(
            "from healthcare_cost.financial_risk import render\n\n"
            "for key, paras in render.interpretation(report).items():\n"
            '    print(key.replace("_", " ").upper())\n'
            "    for para in paras:\n"
            '        print("  -", para)\n'
            'print("LIMITATIONS")\n'
            'for item in report["limitations"]:\n'
            '    print("  -", item)'
        ),
        md(
            "Regenerate everything (no simulation): `python -m healthcare_cost.financial_risk.run render --write`."
        ),
    ]
    for index, cell in enumerate(cells):
        cell["id"] = f"phase6-cell-{index:03d}"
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


def render_all(root: Path, *, write: bool = True) -> dict[str, Any]:
    """Regenerate markdown, figures and notebook from the saved JSON (no simulation)."""
    doc = json.loads((root / rep.REPORT_JSON).read_text("ascii"))
    problems = disclosure.audit_report(doc)
    if problems:
        raise ValueError("disclosure audit failed: " + "; ".join(problems[:8]))
    text = render_markdown(doc)
    if write:
        (root / rep.REPORT_MD).write_text(text, "utf-8")
        figs = render_figures(doc, root / rep.FIGURE_DIR)
        nb = root / rep.NOTEBOOK
        nb.parent.mkdir(parents=True, exist_ok=True)
        nb.write_text(
            json.dumps(build_notebook(), indent=1, sort_keys=True) + "\n", "utf-8"
        )
    else:
        figs = []
    return {
        "markdown": rep.REPORT_MD,
        "figures": [f.name for f in figs],
        "notebook": rep.NOTEBOOK,
    }

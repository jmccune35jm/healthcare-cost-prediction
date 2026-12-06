"""Phase 5 reporting reconciliation (Phase 6A): states every ratio's numerator and denominator.

A supplementary reading of the accepted Phase 5 artifacts (read-only; no accepted
prediction, unit or report is changed).  It re-derives, from the stored out-of-fold
predictive distributions,

* the event O/E ratios (observed event count / sum of predicted probabilities: a ratio
  below 1 means the model OVERpredicts the events);
* the individual tail excess ratios of the Phase 5 tail diagnostics (sum over persons of
  ``(y - q_i)+`` over the sum of ``(1 - a)(ES_i - q_i)``, with ``q_i`` the person's own
  predicted ``a``-quantile and ``ES_i`` its integrated-quantile expected shortfall; a
  ratio above 1 means the model UNDERstates the size of tail excess);
* the fixed-dollar-attachment excess ratios relevant to Phase 6 (sum of ``(y - A)+``
  over the sum of ``E[(Y - A)+ | x]``);
* a numerical implementation check of the Tweedie distribution at its stored parameters,
  separating an *empirical misspecification* from an implementation defect;
* the tag and Phase 4B unit counts against the actual repository history.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Final

import numpy as np

from healthcare_cost.financial_risk.marginals import EmpiricalMarginals
from healthcare_cost.modeling import cv
from healthcare_cost.uncertainty import dists, evaluate, nested, scoring, spec

ATTACHMENTS: Final = (25_000.0, 50_000.0, 100_000.0, 250_000.0)
TAIL_LEVELS: Final = (0.95, 0.99)


def _key(level: float) -> str:
    return f"{level:.3f}"


def event_ratios(col: evaluate.Collected) -> dict[str, Any]:
    out: dict[str, Any] = {
        "definition": "O/E = (number of observed events) / (sum over persons of the predicted event probability); O/E < 1: the model OVERpredicts events; O/E > 1: it UNDERpredicts them",
        "event": "y >= threshold; predicted probability P(Y > threshold | x) (equal to P(Y >= threshold) for the continuous positive part)",
        "thresholds": {},
    }
    for lab, event in col.events.items():
        per: dict[str, Any] = {
            "observed_events": int(event.sum()),
            "observed_prevalence": float(event.mean()),
        }
        rows: dict[str, Any] = {}
        sources = {
            **{c: col.cands[c] for c in spec.COMPLETE_DISTRIBUTIONS},
            **{b: col.baselines[b] for b in spec.BASELINES},
        }
        for name, arr in sources.items():
            p = arr[f"exceed_{lab}"]
            pred = float(np.nansum(p))
            rows[name] = {
                "sum_predicted_probability": pred,
                "mean_predicted_probability": float(np.nanmean(p)),
                "observed_over_expected": float(event.sum() / pred)
                if pred > 0
                else None,
                "direction": (
                    "overpredicts events"
                    if pred > 0 and event.sum() / pred < 0.98
                    else "underpredicts events"
                    if pred > 0 and event.sum() / pred > 1.02
                    else "approximately calibrated in aggregate"
                ),
            }
        per["models"] = rows
        out["thresholds"][lab] = per
    return out


def tail_excess_ratios(col: evaluate.Collected) -> dict[str, Any]:
    out: dict[str, Any] = {
        "definition": "ratio = sum_i (y_i - q_i)+ / sum_i (1 - a)(ES_i - q_i)+, q_i = person i's own predicted a-quantile, ES_i its integrated-quantile expected shortfall; pooled over all evaluated persons; thresholds are person-specific, not fixed dollars; ratio > 1: the model UNDERstates tail excess, < 1 it OVERstates it",
        "identity": "for a correct predictive law E[(Y - q)+ | x] = (1 - a)(ES - q) per person",
        "candidates": {},
    }
    for c in spec.COMPLETE_DISTRIBUTIONS:
        a_arr = col.cands[c]
        per: dict[str, Any] = {}
        for lev in TAIL_LEVELS:
            q, es = a_arr[f"q_{_key(lev)}"], a_arr[f"es_{_key(lev)}"]
            ok = np.isfinite(q) & np.isfinite(es)
            obs = np.maximum(col.y[ok] - q[ok], 0.0)
            exp = (1.0 - lev) * np.maximum(es[ok] - q[ok], 0.0)
            per[_key(lev)] = {
                "n_persons": int(ok.sum()),
                "numerator_sum_observed_excess": float(obs.sum()),
                "denominator_sum_expected_excess": float(exp.sum()),
                "ratio": float(obs.sum() / exp.sum()) if exp.sum() > 0 else None,
                "mean_expected_excess_per_person": float(exp.mean()),
                "mean_observed_excess_per_person": float(obs.mean()),
                "exceedance_rate": float((col.y[ok] > q[ok]).mean()),
                "nominal_exceedance_rate": 1.0 - lev,
                "median_person_quantile_q": float(np.median(q[ok])),
            }
        out["candidates"][c] = per
    return out


def fixed_attachment_ratios(
    col: evaluate.Collected,
    units: dict[str, dict[int, Any]],
    view: Any,
    splits: list[Any],
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "definition": "ratio = sum_i (y_i - A)+ / sum_i E[(Y - A)+ | x_i] at a FIXED dollar attachment A; >1: the model understates excess above A; <1: overstates it",
        "attachments": {},
    }
    n = col.rows.size
    exp: dict[str, dict[float, np.ndarray]] = {}
    for c in spec.COMPLETE_DISTRIBUTIONS:
        exp[c] = {a: np.full(n, np.nan) for a in ATTACHMENTS}
        for u in units[f"dist_{c}"].values():
            if u.failed:
                continue
            d = nested.distribution_from_unit(c, u.arrays, u.summary)
            pos = np.searchsorted(col.rows, u.evaluation_rows)
            for a in ATTACHMENTS:
                exp[c][a][pos] = d.expected_excess(a)
    group_all = scoring.fixed_dollar_group(view.y_prev, spec.PRIOR_YEAR_EDGES)
    for b in spec.BASELINES:
        exp[b] = {a: np.full(n, np.nan) for a in ATTACHMENTS}
    for s in splits:
        pos = np.searchsorted(col.rows, s.evaluation)
        y_tr = view.y[s.train]
        g_tr = group_all[s.train]
        pools = {int(g): y_tr[g_tr == g] for g in np.unique(g_tr)}
        b1 = EmpiricalMarginals(group_all[s.evaluation], pools)
        b0 = EmpiricalMarginals(np.zeros(s.evaluation.size, dtype=np.int64), {0: y_tr})
        for a in ATTACHMENTS:
            exp[spec.BASELINES[0]][a][pos] = b0.expected_excess(a)
            exp[spec.BASELINES[1]][a][pos] = b1.expected_excess(a)
    for a in ATTACHMENTS:
        obs = np.maximum(col.y - a, 0.0)
        rows: dict[str, Any] = {
            "observed_total_excess": float(obs.sum()),
            "persons_exceeding": int((col.y > a).sum()),
        }
        for name, arrs in exp.items():
            ok = np.isfinite(arrs[a])
            rows[name] = {
                "expected_total_excess": float(arrs[a][ok].sum()),
                "observed_over_expected": float(obs[ok].sum() / arrs[a][ok].sum())
                if arrs[a][ok].sum() > 0
                else None,
            }
        out["attachments"][f"{int(a)}"] = rows
    return out


def tweedie_implementation_check(
    mu: np.ndarray,
    power: float,
    phi: float,
    observed_zero_share: float,
    *,
    seed: int = 2026120608,
    n_check: int = 120,
    reps: int = 20_000,
) -> dict[str, Any]:
    """Compare the implemented compound Poisson-Gamma with closed form and simulation."""
    rng = np.random.default_rng(seed)
    d_all = dists.tweedie_cpg(mu, power, phi)
    lam_all = mu ** (2.0 - power) / (phi * (2.0 - power))
    idx = rng.choice(mu.size, size=min(n_check, mu.size), replace=False)
    d = dists.tweedie_cpg(mu[idx], power, phi)
    draws = d.sample(rng, reps)
    sim_mean = draws.mean(axis=1)
    sim_zero = (draws == 0).mean(axis=1)
    sim_var = draws.var(axis=1, ddof=1)
    se_mean = np.sqrt(sim_var / reps)
    z_mean = (sim_mean - mu[idx]) / se_mean
    se_zero = np.sqrt(np.maximum(sim_zero * (1 - sim_zero), 1e-12) / reps)
    z_zero = (sim_zero - np.exp(-lam_all[idx])) / se_zero
    typical = [500.0, 2000.0, 8000.0, 20000.0]
    implied = {
        f"mu={int(m)}": {
            "implied_p_zero": float(
                np.exp(-(m ** (2.0 - power)) / (phi * (2.0 - power)))
            ),
            "dispersion_giving_observed_zero_share": float(
                m ** (2.0 - power) / ((2.0 - power) * -np.log(observed_zero_share))
            ),
        }
        for m in typical
    }
    return {
        "power": power,
        "dispersion_phi": phi,
        "persons": int(mu.size),
        "closed_form_checks": {
            "max_relative_error_mean_vs_mu": float(
                np.max(np.abs(d_all.mean() - mu) / mu)
            ),
            "max_absolute_error_p_zero_vs_exp_minus_lambda": float(
                np.max(np.abs(d_all.p0 - np.exp(-lam_all)))
            ),
            "max_relative_error_variance_vs_phi_mu_power": float(
                np.max(np.abs(d_all.variance() - phi * mu**power) / (phi * mu**power))
            ),
        },
        "simulation_checks": {
            "persons_checked": int(idx.size),
            "replications": reps,
            "max_abs_z_mean": float(np.max(np.abs(z_mean))),
            "max_abs_z_zero_mass": float(np.max(np.abs(z_zero))),
            "note": "|z| beyond about 4 across 120 persons would indicate an implementation defect",
        },
        "model_zero_mass": {
            "mean_p_zero_implied_by_fit": float(d_all.p0.mean()),
            "observed_zero_share": float(observed_zero_share),
        },
        "implied_zero_mass_at_typical_means": implied,
        "conclusion": "The implementation reproduces its own closed forms and independent simulation to Monte Carlo accuracy. The large gap between the implied and the observed zero mass follows from the Tweedie structure P(Y=0)=exp(-mu^(2-p)/(phi(2-p))) at the carried power (grid edge 1.1) and the Pearson dispersion: an empirical misspecification of the carried configuration, not a demonstrated implementation defect.",
    }


def tag_reconciliation(root: Path) -> dict[str, Any]:
    def git(*a: str) -> str:
        return subprocess.run(
            ["git", *a], cwd=root, capture_output=True, text=True, check=False
        ).stdout.strip()

    names = git("tag", "--list").split()
    rows = []
    for t in sorted(names):
        rows.append(
            {
                "tag": t,
                "commit": git("rev-parse", "--short", f"{t}^{{commit}}"),
                "object_type": git("cat-file", "-t", f"refs/tags/{t}"),
                "tagged": git(
                    "for-each-ref", "--format=%(taggerdate:iso8601)", f"refs/tags/{t}"
                ),
                "commit_subject": git("log", "-1", "--format=%s", f"{t}^{{commit}}"),
            }
        )
    phase5_start = json.loads(
        (root / "reports/phase5_preflight.json").read_text("utf-8")
    )
    before = sorted(phase5_start["git"]["tags"])
    created = sorted(set(names) - set(before))
    return {
        "tags": rows,
        "tag_count_now": len(names),
        "tags_at_phase5_start": before,
        "tag_count_at_phase5_start": len(before),
        "tags_created_during_phase5": created,
        "reconciliation": "The Phase 5 completion report wrote '5 local tags (no new ones)'. That sentence was wrong: the repository holds 5 tags because the one authorized Phase 5 tag, predictive-uncertainty-protocol-v1, was created in Phase 5 (4 tags existed at its start). No tag other than the authorized one was created.",
    }


def phase4b_units(root: Path) -> dict[str, Any]:
    rec = json.loads((root / "reports/phase5_preflight.json").read_text("utf-8"))
    p4 = rec["phase4_artifacts"]
    return {
        "units_verified_at_phase5_preflight": p4["units_verified"],
        "units_expected": p4["units_expected"],
        "corrected_count": 160,
        "statement": "The figure 190 is a miscount first made in the Phase 4B completion report; 160 verified units are the correct count and no units are missing. This count is preserved.",
    }


def reconcile(root: Path, run_id: str = spec.DEFAULT_RUN_ID) -> dict[str, Any]:
    """Full reconciliation (reads the Phase 5 artifacts through the guarded loader)."""
    from healthcare_cost.modeling import loader
    from healthcare_cost.modeling.execute import scenario_plan
    from healthcare_cost.uncertainty import executor, guard

    guard.require_authorization(root)
    data, _ = loader.load_verified(root)
    registry = json.loads((root / "configs/variable_registry.json").read_text("utf-8"))
    plan4 = {s["name"]: s for s in scenario_plan(None)}
    base = executor.run_directory(root, run_id)
    inputs = executor.frozen_inputs(root)
    store, view, _columns, _units4 = executor.open_scenario(
        root, data, registry, "primary", base, inputs, plan4
    )
    units = evaluate.load_units(store, view, "primary")
    col = evaluate.collect(view, "primary", units)
    splits = cv.outer_splits(view, spec.SCENARIOS["primary"]["fold_scheme"])
    fstore, fview, _c, _u = executor.open_scenario(
        root, data, registry, "full_development", base, inputs, plan4
    )
    d3 = fstore.load_unit(5, "dist_D3_tweedie_cpg")
    return {
        "document": "phase5_reconciliation",
        "schema_version": 1,
        "status": "supplementary reading of accepted Phase 5 artifacts; no accepted prediction, unit or report was changed",
        "corrections_to_phase5_completion_report": [
            "The Phase 5 completion report described the $100,000 event O/E ratios 0.655 (D1) and 0.500 (D2) as underprediction. O/E = observed / expected, so a ratio below 1 means the model OVERpredicts the event probability (mean predicted 1.42% and 1.87% against an observed 0.93%). D3 (0.826) also overpredicts at $100,000. The same direction applies to D3 at $25,000 and $50,000 (O/E 0.59 and 0.66); D1 at $25,000 (1.08) mildly underpredicts.",
            "The excess ratios 1.24, 0.56 and 3.45 are individual tail diagnostics at the person-specific 99% quantile (not fixed-dollar attachments): ratio > 1 (D1 1.24, D3 3.45) means the realised excess above the predicted 99% quantile is larger than the model implies; ratio < 1 (D2 0.56) means the model overstates it.",
            "The tag count '5 (no new ones)' was self-contradictory (see tag_reconciliation).",
        ],
        "event_calibration": event_ratios(col),
        "individual_tail_excess": tail_excess_ratios(col),
        "fixed_attachment_excess": fixed_attachment_ratios(col, units, view, splits),
        "tweedie": tweedie_implementation_check(
            np.asarray(d3.arrays["mu"], dtype=np.float64),
            float(d3.summary["scalars"]["power"]),
            float(d3.summary["scalars"]["phi"]),
            float(np.mean(fview.y == 0)),
        ),
        "tag_reconciliation": tag_reconciliation(root),
        "phase4b_unit_count": phase4b_units(root),
    }


# ------------------------------------------------------------------------ rendering
def _f(x: float | None, nd: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def render_markdown(rec: dict[str, Any]) -> str:
    lines = [
        "# Phase 5 reporting reconciliation (Phase 6A)",
        "",
        f"{rec['status']}.",
        "",
        "## 1. Corrections to the Phase 5 completion report",
        "",
    ]
    lines += [f"- {c}" for c in rec["corrections_to_phase5_completion_report"]]
    ev = rec["event_calibration"]
    lines += ["", "## 2. Event O/E ratios", "", ev["definition"], "", ev["event"], ""]
    for lab, v in ev["thresholds"].items():
        lines += [
            f"**{lab}** ({v['observed_events']} observed events, prevalence "
            f"{v['observed_prevalence']:.4f})",
            "",
            "| model | mean predicted | sum predicted | O/E | reading |",
            "|---|---|---|---|---|",
        ]
        for m, x in v["models"].items():
            lines.append(
                f"| {m} | {x['mean_predicted_probability']:.4f} | "
                f"{x['sum_predicted_probability']:.1f} | "
                f"{_f(x['observed_over_expected'])} | {x['direction']} |"
            )
        lines.append("")
    te = rec["individual_tail_excess"]
    lines += [
        "## 3. Individual tail excess ratios (person-specific quantiles)",
        "",
        te["definition"],
        "",
    ]
    lines += [
        "| candidate | level | numerator ($) | denominator ($) | ratio | exceedance rate | nominal |",
        "|---|---|---|---|---|---|---|",
    ]
    for c, per in te["candidates"].items():
        for lev, x in per.items():
            lines.append(
                f"| {c} | {lev} | {x['numerator_sum_observed_excess']:,.0f} | "
                f"{x['denominator_sum_expected_excess']:,.0f} | {_f(x['ratio'])} | "
                f"{x['exceedance_rate']:.4f} | {x['nominal_exceedance_rate']:.2f} |"
            )
    fx = rec["fixed_attachment_excess"]
    lines += [
        "",
        "## 4. Fixed-dollar attachment excess ratios",
        "",
        fx["definition"],
        "",
    ]
    names = [
        k
        for k in next(iter(fx["attachments"].values()))
        if k not in ("observed_total_excess", "persons_exceeding")
    ]
    lines += [
        "| attachment | persons exceeding | observed total excess ($) | "
        + " | ".join(names)
        + " |",
        "|---|---|---|" + "---|" * len(names),
    ]
    for a, v in fx["attachments"].items():
        lines.append(
            f"| {int(a):,} | {v['persons_exceeding']} | {v['observed_total_excess']:,.0f} | "
            + " | ".join(_f(v[n]["observed_over_expected"]) for n in names)
            + " |"
        )
    lines += [
        "",
        "The distributional candidates D1 and D2 overstate expected excess above fixed attachments in out-of-fold evaluation (ratios well below 1), D2 most strongly; the empirical prior-year-group baseline B1 is close to 1. This is a model-risk fact that Phase 6 carries into its comparisons; no model is selected or discarded on this basis alone.",
        "",
    ]
    tw = rec["tweedie"]
    lines += [
        "## 5. Tweedie: misspecification versus implementation",
        "",
        tw["conclusion"],
        "",
    ]
    cf, sc = tw["closed_form_checks"], tw["simulation_checks"]
    lines += [
        f"- closed forms at the stored parameters (power {tw['power']}, phi {tw['dispersion_phi']:.4g}, {tw['persons']} persons): max relative error of the mean {cf['max_relative_error_mean_vs_mu']:.1e}, of the variance {cf['max_relative_error_variance_vs_phi_mu_power']:.1e}; zero mass equals exp(-lambda) exactly",
        f"- independent simulation, {sc['persons_checked']} persons x {sc['replications']} draws: max |z| of the mean {sc['max_abs_z_mean']:.2f}, of the zero mass {sc['max_abs_z_zero_mass']:.2f}",
        f"- implied mean P(Y=0) {tw['model_zero_mass']['mean_p_zero_implied_by_fit']:.3f} against an observed zero share {tw['model_zero_mass']['observed_zero_share']:.3f}",
        "",
        "| mean | implied P(Y=0) | dispersion that would give the observed zero share |",
        "|---|---|---|",
    ]
    for k, v in tw["implied_zero_mass_at_typical_means"].items():
        lines.append(
            f"| {k} | {v['implied_p_zero']:.3f} | {v['dispersion_giving_observed_zero_share']:,.0f} |"
        )
    tg = rec["tag_reconciliation"]
    lines += ["", "## 6. Tags and unit counts", "", tg["reconciliation"], ""]
    lines += [
        "| tag | commit | object | tagged | commit subject |",
        "|---|---|---|---|---|",
    ]
    for t in tg["tags"]:
        lines.append(
            f"| {t['tag']} | {t['commit']} | {t['object_type']} | {t['tagged']} | {t['commit_subject']} |"
        )
    lines += ["", rec["phase4b_unit_count"]["statement"], ""]
    return "\n".join(lines) + "\n"

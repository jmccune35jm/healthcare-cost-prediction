"""Post-hoc descriptive diagnostics run after the final validation.

Nothing here selects, tunes or re-tests a method; the selection and the final
verdict are fixed by ``amendment_validation`` before this module runs.

1. **Design effect.**  ``deff = V_psu / V_household`` of the paired-difference
   estimators, where ``V_psu`` is the stratified PSU-level linearized variance
   (the proposed procedure) and ``V_household`` is the same estimator with each
   household treated as an independent cluster inside its stratum (what an
   ordinary household bootstrap implicitly assumes).  A ``deff`` near one means a
   scenario barely distinguishes the two procedures.

2. **Strong-dependence stress check.**  The prespecified final scenarios turned out
   to carry only mild-to-moderate PSU clustering, so they do not reproduce the
   Phase 2C household-bootstrap failure.  Two additional strong-dependence null
   scenarios are therefore simulated for the already selected method and the two
   Phase 2C reference rules.  This is a supplementary, explicitly post-hoc check
   (it departs from the "no additional scenarios" budget note of the design file
   and is disclosed as such); it cannot change the selection.

Synthetic data only; seeds are disjoint from the development and final seeds.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, Final

import numpy as np

from healthcare_cost.inference import amendment_methods as am
from healthcare_cost.inference import amendment_sim as sim
from healthcare_cost.inference import amendment_validation as val

DIAGNOSTIC_SEED_BASE: Final = 2026120601
STRESS_SEED_BASE: Final = 2026120701
N_DRAWS: Final = 150
N_STRESS: Final = 500
B_STRESS: Final = 499
B_STRESS_REFERENCE: Final = 299
REPORT_PATH: Final = Path("reports/inference_amendment_diagnostics.json")
TRUTH: Final = "T0_global_null"

STRESS_SCENARIOS: Final = (
    sim.Scenario(
        "stress_strong_psu",
        sigma=1.6,
        household_share=0.1,
        psu_share=0.75,
        psu_effect_sd=0.8,
        stratum_effect_sd=0.3,
    ),
    sim.Scenario(
        "stress_very_strong_psu",
        sigma=1.6,
        household_share=0.05,
        psu_share=0.9,
        psu_effect_sd=1.2,
        stratum_effect_sd=0.3,
    ),
)


def _variance(n_c: np.ndarray, d_c: np.ndarray, s: am.SurveyStructure) -> float:
    theta = am.observed_ratio(n_c, d_c)
    z = am.ratio_scores(n_c, d_c, theta)
    return float(am.stratified_sum_of_squares(z, s))


def _totals(
    name: str,
    structure: am.SurveyStructure,
    sample: sim.SimSample,
    pred: dict[str, np.ndarray],
    hist: np.ndarray,
    model: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if name == "H1":
        return am.mse_difference_totals(
            structure, sample.y, pred["reduced"], pred["full"]
        )
    return am.capture_difference_totals(structure, sample.y, hist, model)


def _draw(entropy: Sequence[int], scenario: sim.Scenario) -> tuple[Any, ...]:
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(list(entropy))))
    sample = sim.draw_sample(rng, scenario)
    pred = sim.model_predictions(rng, sample, scenario, TRUTH)
    hist, model = sim.ranking_scores(rng, sample, scenario, TRUTH)
    return sample, pred, hist, model


def design_effects(
    scenario: sim.Scenario, entropy_prefix: Sequence[int], n_draws: int = N_DRAWS
) -> dict[str, list[float]]:
    """``deff`` of the H1 and H4 estimators over ``n_draws`` null samples."""
    out: dict[str, list[float]] = {"H1": [], "H4": []}
    for i in range(n_draws):
        sample, pred, hist, model = _draw([*entropy_prefix, i], scenario)
        psu = am.build_structure(sample.stratum, sample.psu)
        hh = am.build_structure(sample.stratum, sample.household)
        for name in out:
            v_psu = _variance(*_totals(name, psu, sample, pred, hist, model), psu)
            v_hh = _variance(*_totals(name, hh, sample, pred, hist, model), hh)
            out[name].append(v_psu / v_hh)
    return out


def summarize(values: Sequence[float]) -> dict[str, float]:
    a = np.asarray(values)
    q = np.quantile(a, [0.1, 0.5, 0.9])
    return {
        "median": round(float(q[1]), 3),
        "p10": round(float(q[0]), 3),
        "p90": round(float(q[2]), 3),
        "mean": round(float(a.mean()), 3),
    }


def stress_check(scenario: sim.Scenario, index: int) -> dict[str, Any]:
    """Null rejection rates of lin_t and the Phase 2C reference rules."""
    rows: dict[str, list[list[float]]] = {"lin_t": [], "hh_full": [], "rw_full": []}
    for i in range(N_STRESS):
        entropy = (STRESS_SEED_BASE, index, i)
        p = val.simulate_once(scenario, TRUTH, entropy, B_STRESS, B_STRESS_REFERENCE)
        for method in rows:
            rows[method].append(p[method])
    nulls = np.ones(4, dtype=bool)
    out: dict[str, Any] = {}
    matrices = {m: np.asarray(v, dtype=float) for m, v in rows.items()}
    for method, pmat in matrices.items():
        out[method] = {
            "raw": {
                h: am.rate_summary(pmat[:, j] <= val.ALPHA)
                for j, h in enumerate(val.HYPOTHESES)
            },
            "fwer": am.familywise_error(pmat, nulls, val.ALPHA),
        }
    joint = am.holm_rejections(matrices["hh_full"]) & am.holm_rejections(
        matrices["rw_full"]
    )
    out["robust_both"] = {"fwer": am.rate_summary(joint.any(axis=1))}
    return val._round(out)


def main() -> int:
    if REPORT_PATH.exists():
        raise SystemExit(f"refusing to overwrite {REPORT_PATH}")
    report: dict[str, Any] = {
        "report_type": "inference_amendment_diagnostics",
        "status": "post-hoc descriptive; not used to select or tune any method",
        "data": "synthetic only; no MEPS value used",
        "truth": TRUTH,
        "deff_definition": "V_psu / V_household (stratified linearized variance of the "
        "paired-difference ratio statistic; households as independent clusters)",
        "draws_per_scenario": N_DRAWS,
        "seed_base": DIAGNOSTIC_SEED_BASE,
        "design_effect": {},
        "stress": {
            "note": "supplementary post-hoc strong-dependence null scenarios",
            "seed_base": STRESS_SEED_BASE,
            "simulations": N_STRESS,
            "B": B_STRESS,
            "B_reference": B_STRESS_REFERENCE,
            "scenarios": {},
        },
    }
    scenarios: list[tuple[sim.Scenario, int]] = [
        *((s, i) for i, s in enumerate(val.FINAL_SCENARIOS)),
        *((s, 100 + i) for i, s in enumerate(STRESS_SCENARIOS)),
    ]
    deff_by_name = {}
    for scenario, index in scenarios:
        effects = design_effects(scenario, (DIAGNOSTIC_SEED_BASE, index))
        deff_by_name[scenario.name] = {k: summarize(v) for k, v in effects.items()}
    report["design_effect"] = deff_by_name
    progress: Callable[[str], None] = print
    for i, scenario in enumerate(STRESS_SCENARIOS):
        report["stress"]["scenarios"][scenario.name] = {
            "parameters": asdict(scenario),
            "null_results": stress_check(scenario, i),
        }
        progress(f"stress {scenario.name} done")
    REPORT_PATH.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    for name, e in deff_by_name.items():
        print(name, e["H1"]["median"], e["H4"]["median"])
    return 0


if __name__ == "__main__":
    sys.exit(main())

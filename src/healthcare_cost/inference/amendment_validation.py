"""Phase 2D synthetic validation of candidate inference procedures.

Staged protocol (all synthetic; no MEPS value is used)
------------------------------------------------------
``design``  write the prespecification (scenarios, truths, seeds, replicate counts,
            candidate methods, acceptance criteria and selection rule) and its
            digest to ``reports/inference_amendment_design.json`` *before* any run.
``dev``     method development on development seeds and six development scenarios;
            writes the development summary.
``select``  apply the prespecified selection rule to the development summary only.
``final``   validate on fresh seeds and twelve scenarios (six of which are new);
            every candidate is reported, but only the dev-selected combination is
            evaluated against the acceptance criteria; nothing is re-selected.

The Phase 2C validation report is not touched.  Run (two workers at most)::

    python -m healthcare_cost.inference.amendment_validation design
    python -m healthcare_cost.inference.amendment_validation dev
    python -m healthcare_cost.inference.amendment_validation select
    python -m healthcare_cost.inference.amendment_validation final
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, Final

import numpy as np

from healthcare_cost.inference import amendment_methods as am
from healthcare_cost.inference import amendment_sim as sim
from healthcare_cost.inference.confirmatory import (
    FamilyInputs,
    PsuDesign,
    evaluate_confirmatory_family,
    evaluate_psu_robustness,
)

DEV_SEED_BASE: Final = 2026120401
FINAL_SEED_BASE: Final = 2026120501
HYPOTHESES: Final = ("H1", "H2", "H3", "H4")
ALPHA: Final = 0.05
N_DEV: Final = {
    "T0_global_null": 250,
    "T1_all_alternative": 150,
    "T2_partial_null": 200,
}
N_FINAL: Final = {
    "T0_global_null": 600,
    "T1_all_alternative": 200,
    "T2_partial_null": 400,
}
B_DEV: Final = 499
B_FINAL: Final = 999
B_REFERENCE: Final = 299
MAX_WORKERS: Final = 2

CANDIDATES_H123: Final = ("lin_t", "wild", "wild_t", "rw_obs", "rw_mean")
CANDIDATES_H4: Final = (*CANDIDATES_H123, "rw_full")
REFERENCE_RULES: Final = ("hh_full", "rw_full", "robust_both")

DESIGN_PATH: Final = Path("reports/inference_amendment_design.json")
REPORT_PATH: Final = Path("reports/inference_amendment_validation.json")
RAW_DIR: Final = Path("data/processed/inference_amendment")  # git-ignored

_COMMON = {"household_effect_sd": 0.6}


def _scen(name: str, **kw: Any) -> sim.Scenario:
    return sim.Scenario(name=name, **kw)


_DEP = {
    "hh": {"household_share": 0.4, "psu_share": 0.0},
    "psu": {
        "household_share": 0.3,
        "psu_share": 0.3,
        "psu_effect_sd": 0.5,
        "stratum_effect_sd": 0.3,
    },
}
_TAILS = {"moderate": 1.0, "heavy": 1.6, "extreme": 2.2}

DEV_SCENARIOS: Final = tuple(
    _scen(f"dev_{tail}_{dep}", sigma=sigma, **_DEP[dep])
    for tail, sigma in _TAILS.items()
    for dep in ("hh", "psu")
)
FINAL_SCENARIOS: Final = (
    *(
        _scen(f"final_{tail}_{dep}", sigma=sigma, **_DEP[dep])
        for tail, sigma in _TAILS.items()
        for dep in ("hh", "psu")
    ),
    _scen(
        "final_independent_heavy",
        sigma=1.6,
        household_share=0.0,
        psu_share=0.0,
        household_effect_sd=0.0,
    ),
    _scen("final_equal_sizes_psu_heavy", sigma=1.6, equal_sizes=True, **_DEP["psu"]),
    _scen(
        "final_strong_psu_heavy",
        sigma=1.6,
        household_share=0.2,
        psu_share=0.5,
        psu_effect_sd=0.8,
        stratum_effect_sd=0.3,
    ),
    _scen("final_ties_psu_heavy", sigma=1.6, ranking_levels=20, **_DEP["psu"]),
    _scen(
        "final_sparse_highcost_psu",
        sigma=1.0,
        zero_probability=0.6,
        catastrophic_probability=0.01,
        **_DEP["psu"],
    ),
    _scen(
        "final_singleton_strata_heavy",
        sigma=1.6,
        singleton_fraction=0.08,
        **_DEP["psu"],
    ),
)

ACCEPTANCE: Final = {
    "alpha": ALPHA,
    "cell_pass": "estimated rate <= 0.065 and Wilson 95% upper bound <= 0.085",
    "cell_hard_fail": "estimated rate > 0.080",
    "group_pass": "at least 90% of null cells pass and no null cell is a hard fail",
    "familywise_pass": "the same cell rule applied to pmat(any Holm rejection among true nulls) in every scenario x truth with at least one true null; at least 90% of cells pass and none is a hard fail",
    "usefulness": "moderate-tail PSU scenario power under T1 of at least 0.50 (reported; a calibrated but underpowered method is flagged, not rejected)",
    "monte_carlo": "every rate is reported with its Monte Carlo SE and Wilson 95% interval; no rate is accepted on its point estimate alone",
}
SELECTION_RULE: Final = {
    "data": "development summary only (dev seeds, dev scenarios)",
    "screen": "keep a method if, in every development scenario, the mean type-I error of the group's true-null hypotheses under T0 is <= 0.075 and the T0 familywise error of the method applied to all four hypotheses is <= 0.075",
    "choose": "among kept methods choose the highest mean T1 power over development scenarios (ties within 0.03: the simpler method in the order lin_t, wild, wild_t, rw_obs, rw_mean, rw_full)",
    "none_kept": "no formal procedure for that group: report descriptive effect sizes only",
    "groups": {"H1_H3": list(CANDIDATES_H123), "H4": list(CANDIDATES_H4)},
}
SIMPLICITY_ORDER: Final = ("lin_t", "wild", "wild_t", "rw_obs", "rw_mean", "rw_full")


def prespecification() -> dict[str, Any]:
    """The full prespecified design (hashed before any validation run)."""
    return {
        "document": "inference_amendment_design",
        "schema_version": 1,
        "purpose": "choose, from a small prespecified set, an inference procedure for H1-H4 under PSU dependence, using synthetic data only",
        "candidate_methods": {
            "lin_t": "B: linearized stratified-PSU variance of the ratio statistic, Student-t reference on PSUs - strata degrees of freedom",
            "wild": "C: null-imposed stratified Rademacher wild-cluster multiplier on stratum-centered PSU scores, percentile p-value",
            "wild_t": "C: as wild, studentized per replicate (bootstrap-t)",
            "rw_obs": "A (baseline convention): Rao-Wu PSU bootstrap, deviations centered at the observed statistic",
            "rw_mean": "A (improved null centering): Rao-Wu PSU bootstrap, deviations centered at the replicate mean",
            "rw_full": "H4 only: the Phase 2C person-level Rao-Wu procedure that recomputes ranking, capacity, ties and denominator in every replicate",
            "descriptive": "D: no formal rejection; effect sizes only (the fallback when no candidate is calibrated)",
        },
        "reference_rules": {
            "hh_full": "Phase 2C household-cluster bootstrap, person-level, centered, B = 299 here",
            "rw_full": "Phase 2C Rao-Wu PSU robustness analysis, person-level, B = 299 here",
            "robust_both": "Phase 2C 'robust' label rule: a hypothesis is robustly rejected only if hh_full and rw_full both reject after Holm",
        },
        "statistics": {
            "H1_H3": "mean paired squared-error difference (comparator - candidate); theta > 0 iff RMSE(comparator) > RMSE(candidate); unit PSU within stratum",
            "H4": "top-5% capture difference (model - historical); aggregate candidates condition on fixed top-k sets, rw_full recomputes",
        },
        "truths": {
            name: {
                "scale_factors": sim.SCALE_FACTORS[name],
                "ranking_factor": sim.RANKING_FACTOR[name],
                "true_nulls": list(sim.TRUE_NULLS[name]),
            }
            for name in sim.TRUTHS
        },
        "null_definition": "models with equal error scale have exactly equal expected squared error (noise is independent of the outcome with mean zero); rankings with equal noise scale are exchangeable so the expected capture difference is exactly zero, also under tied (discretized) scores",
        "alternative_definition": "error scales (relative to the comparator's 1.0): full 0.5, actuarial 0.6, nonlinear 0.35 under T1; full 0.5 and nonlinear 0.5 under T2 (linear = actuarial = 1.0); model ranking noise 0.3 times the historical noise under T1",
        "dependence_structures": {
            "independent": "no household or PSU effect, no clustered noise",
            "hh": "household noise share 0.4, no PSU component",
            "psu": "household 0.3 + PSU 0.3 noise shares, PSU outcome effect sd 0.5, stratum effect sd 0.3",
            "strong_psu": "household 0.2 + PSU 0.5, PSU outcome effect sd 0.8",
            "note": "noise components are drawn independently per model, so the loss differential has a mean-zero PSU random effect",
        },
        "design": {
            "strata": sim.N_STRATA,
            "psus_per_stratum": "2,3,4,5 with probabilities 0.3,0.4,0.2,0.1 (3 when equal sizes; 1 with the stated probability in the singleton scenario)",
            "households_per_psu": "lognormal(log 12, 0.6) clipped to [3, 80] (15 when equal sizes)",
            "household_sizes": "1-6 persons, unequal",
            "persons": "about 6,500 (comparable to one holdout panel); file order randomized",
        },
        "tails": {
            "moderate": 1.0,
            "heavy": 1.6,
            "extreme": 2.2,
            "note": "lognormal shape; zero probability 0.25 except the sparse scenario",
        },
        "scenarios": {
            "development": [asdict(s) for s in DEV_SCENARIOS],
            "final": [asdict(s) for s in FINAL_SCENARIOS],
            "new_in_final_only": [s.name for s in FINAL_SCENARIOS[6:]],
        },
        "seeds": {
            "development_base": DEV_SEED_BASE,
            "final_base": FINAL_SEED_BASE,
            "per_simulation": "SeedSequence([base, scenario_index, truth_index, simulation_index])",
            "phase_2c_simulation_seed": 2026120203,
        },
        "replicates": {
            "development_B": B_DEV,
            "final_B": B_FINAL,
            "reference_rules_B": B_REFERENCE,
        },
        "simulations": {"development": N_DEV, "final": N_FINAL},
        "computational_budget": {
            "workers": MAX_WORKERS,
            "thread_caps": "OMP/OPENBLAS/MKL = 1",
            "note": "bounded; no additional scenarios or methods are added after the final run",
        },
        "acceptance_criteria": ACCEPTANCE,
        "selection_rule": SELECTION_RULE,
        "familywise": "Holm at 0.05 over H1-H4 using the p-values of the same method (and, for the selected combination, the selected method per group); evaluated under the global null T0 and the partial null T2 (H2 and H4 true nulls); also the Phase 2C robust_both rule",
        "separation": "development scenarios and seeds are never reused in the final run; final results are not used to change the selection",
        "caveat": "synthetic validation does not prove validity for the actual MEPS population",
    }


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def digest(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("ascii")).hexdigest()


# ------------------------------------------------------------------- one simulation
def _p_for_all(
    sample: sim.SimSample,
    structure: am.SurveyStructure,
    predictions: Mapping[str, np.ndarray],
    hist: np.ndarray,
    model: np.ndarray,
    n_rep: int,
    seed: int,
) -> dict[str, list[float]]:
    pairs = (
        ("H1", predictions["reduced"], predictions["full"]),
        ("H2", predictions["linear"], predictions["actuarial"]),
        ("H3", predictions["actuarial"], predictions["nonlinear"]),
    )
    p: dict[str, list[float]] = {m: [] for m in CANDIDATES_H123}
    for j, (_, base, cand) in enumerate(pairs):
        n_c, d_c = am.mse_difference_totals(structure, sample.y, base, cand)
        for m, v in am.p_values_for(
            n_c, d_c, structure, n_replicates=n_rep, seed=seed + j
        ).items():
            p[m].append(v)
    n_c, d_c = am.capture_difference_totals(structure, sample.y, hist, model)
    for m, v in am.p_values_for(
        n_c, d_c, structure, n_replicates=n_rep, seed=seed + 3
    ).items():
        p[m].append(v)
    return p


def simulate_once(
    scenario: sim.Scenario,
    truth: str,
    entropy: Sequence[int],
    n_rep: int,
    n_rep_reference: int,
) -> dict[str, list[float]]:
    """All p-values (``H1..H4``) of every method for one synthetic sample."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(list(entropy))))
    sample = sim.draw_sample(rng, scenario)
    predictions = sim.model_predictions(rng, sample, scenario, truth)
    hist, model = sim.ranking_scores(rng, sample, scenario, truth)
    structure = am.build_structure(sample.stratum, sample.psu)
    seed = int(rng.integers(1, 2**31 - 8))
    out = _p_for_all(sample, structure, predictions, hist, model, n_rep, seed)
    inputs = FamilyInputs(
        y=sample.y,
        household=[f"H{h}" for h in sample.household],
        h1=(predictions["reduced"], predictions["full"]),
        h2=(predictions["linear"], predictions["actuarial"]),
        h3=(predictions["actuarial"], predictions["nonlinear"]),
        h4=(hist, model),
    )
    household = evaluate_confirmatory_family(
        inputs, n_replicates=n_rep_reference, seed=seed
    )
    design = PsuDesign(
        [f"S{s}" for s in sample.stratum], [f"pmat{p}" for p in sample.psu]
    )
    rao_wu = evaluate_psu_robustness(
        inputs, design, n_replicates=n_rep_reference, seed=seed
    )
    out["hh_full"] = [household[h].p_value for h in HYPOTHESES]
    out["rw_full"] = [rao_wu[h].p_value for h in HYPOTHESES]
    return out


def _task(args: tuple[Any, ...]) -> tuple[int, int, int, dict[str, list[float]]]:
    s_idx, t_idx, i, base, scenario, truth, n_rep, n_ref = args
    entropy = (base, s_idx, t_idx, i)
    return s_idx, t_idx, i, simulate_once(scenario, truth, entropy, n_rep, n_ref)


def run_stage(
    scenarios: Sequence[sim.Scenario],
    n_sims: Mapping[str, int],
    base: int,
    n_rep: int,
) -> dict[tuple[int, int], dict[str, np.ndarray]]:
    """Run every (scenario, truth) cell; return ``(s, t) -> method -> (n, 4)`` p's."""
    tasks = [
        (s, t, i, base, scenario, truth, n_rep, B_REFERENCE)
        for s, scenario in enumerate(scenarios)
        for t, truth in enumerate(sim.TRUTHS)
        for i in range(n_sims[truth])
    ]
    methods = (*CANDIDATES_H123, "hh_full", "rw_full")
    cells: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    with mp.get_context("spawn").Pool(MAX_WORKERS) as pool:
        for s, t, i, p in pool.imap_unordered(_task, tasks, chunksize=8):
            cell = cells.setdefault(
                (s, t),
                {m: np.full((n_sims[sim.TRUTHS[t]], 4), np.nan) for m in methods},
            )
            for m in methods:
                cell[m][i] = p[m]
    return cells


# --------------------------------------------------------------------------- analysis
def _rates(pmat: np.ndarray) -> dict[str, Any]:
    raw = pmat <= ALPHA
    holm = am.holm_rejections(pmat, ALPHA)
    return {
        "raw": {h: am.rate_summary(raw[:, j]) for j, h in enumerate(HYPOTHESES)},
        "holm": {h: am.rate_summary(holm[:, j]) for j, h in enumerate(HYPOTHESES)},
    }


def analyze_cell(
    methods: Mapping[str, np.ndarray], truth: str
) -> dict[str, dict[str, Any]]:
    """Per-method rates, familywise error and the robust_both rule for one cell."""
    nulls = np.array([h in sim.TRUE_NULLS[truth] for h in HYPOTHESES])
    out: dict[str, dict[str, Any]] = {}
    for name, pmat in methods.items():
        entry = _rates(pmat)
        if nulls.any():
            entry["fwer"] = am.familywise_error(pmat, nulls, ALPHA)
        out[name] = entry
    joint = am.holm_rejections(methods["hh_full"], ALPHA) & am.holm_rejections(
        methods["rw_full"], ALPHA
    )
    robust: dict[str, Any] = {
        "holm": {h: am.rate_summary(joint[:, j]) for j, h in enumerate(HYPOTHESES)}
    }
    if nulls.any():
        robust["fwer"] = am.rate_summary(joint[:, nulls].any(axis=1))
    out["robust_both"] = robust
    return out


def summarize(
    cells: Mapping[tuple[int, int], Mapping[str, np.ndarray]],
    scenarios: Sequence[sim.Scenario],
) -> dict[str, Any]:
    """Nested summary ``scenario -> truth -> method -> metrics`` (rounded)."""
    out: dict[str, Any] = {}
    for (s, t), methods in sorted(cells.items()):
        truth = sim.TRUTHS[t]
        out.setdefault(scenarios[s].name, {})[truth] = _round(
            analyze_cell(methods, truth)
        )
    return out


def _round(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _round(v) for k, v in obj.items()}
    if isinstance(obj, float):
        return round(obj, 4)
    return obj


# --------------------------------------------------------------------------- selection
def _group_type_one(summary: Mapping[str, Any], method: str, group: str) -> list[float]:
    """Per-scenario mean raw T0 type-I error of the group's hypotheses."""
    hyps = ("H1", "H2", "H3") if group == "H1_H3" else ("H4",)
    return [
        float(np.mean([t["T0_global_null"][method]["raw"][h]["rate"] for h in hyps]))
        for t in summary.values()
    ]


def _mean_power(summary: Mapping[str, Any], method: str, group: str) -> float:
    hyps = ("H1", "H2", "H3") if group == "H1_H3" else ("H4",)
    return float(
        np.mean(
            [
                t["T1_all_alternative"][method]["raw"][h]["rate"]
                for t in summary.values()
                for h in hyps
            ]
        )
    )


def select_methods(development: Mapping[str, Any]) -> dict[str, Any]:
    """Apply the prespecified selection rule to the development summary only."""
    result: dict[str, Any] = {}
    for group, candidates in (("H1_H3", CANDIDATES_H123), ("H4", CANDIDATES_H4)):
        table: dict[str, Any] = {}
        kept: list[str] = []
        for method in candidates:
            type_one = _group_type_one(development, method, group)
            fwer = [
                float(t["T0_global_null"][method]["fwer"]["rate"])
                for t in development.values()
            ]
            power = _mean_power(development, method, group)
            ok = max(type_one) <= 0.075 and max(fwer) <= 0.075
            table[method] = {
                "max_type_I_over_scenarios": round(max(type_one), 4),
                "max_T0_fwer_over_scenarios": round(max(fwer), 4),
                "mean_power": round(power, 4),
                "kept": ok,
            }
            if ok:
                kept.append(method)
        if not kept:
            chosen = None
        else:
            best = max(table[m]["mean_power"] for m in kept)
            near = [m for m in kept if table[m]["mean_power"] >= best - 0.03]
            chosen = min(near, key=SIMPLICITY_ORDER.index)
        result[group] = {"table": table, "kept": kept, "chosen": chosen}
    return result


# ------------------------------------------------------------------------ evaluation
def _cell_passes(entry: Mapping[str, float]) -> tuple[bool, bool]:
    ok = entry["rate"] <= 0.065 and entry["wilson_high"] <= 0.085
    hard = entry["rate"] > 0.080
    return ok, hard


def evaluate_selected(
    summary: Mapping[str, Any], chosen: Mapping[str, str | None]
) -> dict[str, Any]:
    """Acceptance verdicts for the dev-selected methods on the final summary."""
    verdict: dict[str, Any] = {}
    for group, hyps in (("H1_H3", ("H1", "H2", "H3")), ("H4", ("H4",))):
        method = chosen[group]
        if method is None:
            verdict[group] = {
                "method": None,
                "formal_inference": False,
                "reason": "no candidate met the development screen",
            }
            continue
        cells, passes, hard = 0, 0, 0
        worst = 0.0
        for scenario in summary.values():
            for truth, methods in scenario.items():
                for h in hyps:
                    if h not in sim.TRUE_NULLS[truth]:
                        continue
                    ok, bad = _cell_passes(methods[method]["raw"][h])
                    cells += 1
                    passes += ok
                    hard += bad
                    worst = max(worst, methods[method]["raw"][h]["rate"])
        pass_fraction = passes / cells
        verdict[group] = {
            "method": method,
            "null_cells": cells,
            "cells_passing": passes,
            "pass_fraction": round(pass_fraction, 4),
            "hard_fail_cells": hard,
            "worst_rate": round(worst, 4),
            "calibrated": pass_fraction >= 0.9 and hard == 0,
        }
    return verdict


def selected_family(
    cells: Mapping[tuple[int, int], Mapping[str, np.ndarray]],
    scenarios: Sequence[sim.Scenario],
    chosen: Mapping[str, str | None],
) -> dict[str, Any]:
    """Familywise error and power of the selected per-group combination."""
    if chosen["H1_H3"] is None or chosen["H4"] is None:
        return {"evaluated": False}
    out: dict[str, Any] = {}
    cell_total = cell_pass = cell_hard = 0
    for (s, t), methods in sorted(cells.items()):
        truth = sim.TRUTHS[t]
        pmat = np.column_stack(
            [methods[chosen["H1_H3"]][:, :3], methods[chosen["H4"]][:, 3:4]]
        )
        entry: dict[str, Any] = {
            "holm": {
                h: _round(am.rate_summary(am.holm_rejections(pmat, ALPHA)[:, j]))
                for j, h in enumerate(HYPOTHESES)
            }
        }
        nulls = np.array([h in sim.TRUE_NULLS[truth] for h in HYPOTHESES])
        if nulls.any():
            fw = am.familywise_error(pmat, nulls, ALPHA)
            entry["fwer"] = _round(fw)
            ok, hard = _cell_passes(fw)
            cell_total += 1
            cell_pass += ok
            cell_hard += hard
        out.setdefault(scenarios[s].name, {})[truth] = entry
    return {
        "evaluated": True,
        "chosen": dict(chosen),
        "cells": out,
        "fwer_cells": cell_total,
        "fwer_cells_passing": cell_pass,
        "fwer_hard_fail_cells": cell_hard,
        "familywise_calibrated": cell_total > 0
        and cell_pass / cell_total >= 0.9
        and cell_hard == 0,
    }


# ------------------------------------------------------------------------------ CLI
def _write(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _save_raw(
    name: str, cells: Mapping[tuple[int, int], Mapping[str, np.ndarray]]
) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    flat = {f"{s}|{t}|{m}": v for (s, t), ms in cells.items() for m, v in ms.items()}
    np.savez_compressed(RAW_DIR / f"{name}.npz", **flat)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=["design", "dev", "select", "final"])
    args = parser.parse_args(argv)
    design = prespecification()
    design_digest = digest(design)
    if args.stage == "design":
        if DESIGN_PATH.exists():
            raise SystemExit(f"refusing to overwrite {DESIGN_PATH}")
        _write(DESIGN_PATH, {**design, "design_digest_sha256": design_digest})
        print(f"wrote {DESIGN_PATH} digest {design_digest}")
        return 0
    stored = json.loads(DESIGN_PATH.read_text(encoding="utf-8"))
    if stored.get("design_digest_sha256") != design_digest:
        raise SystemExit("prespecification differs from the written design file")
    report: dict[str, Any] = (
        json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        if REPORT_PATH.exists()
        else {}
    )
    report.update(
        {
            "report_type": "inference_amendment_validation",
            "design_digest_sha256": design_digest,
            "data": "synthetic only; no MEPS value used",
        }
    )
    start = time.time()
    if args.stage == "dev":
        if "development" in report:
            raise SystemExit("development stage already recorded")
        cells = run_stage(DEV_SCENARIOS, N_DEV, DEV_SEED_BASE, B_DEV)
        _save_raw("development", cells)
        report["development"] = summarize(cells, DEV_SCENARIOS)
        report["development_seconds"] = round(time.time() - start, 1)
    elif args.stage == "select":
        if "development" not in report or "selection" in report:
            raise SystemExit("select requires development and no prior selection")
        report["selection"] = select_methods(report["development"])
    else:
        if "selection" not in report or "final" in report:
            raise SystemExit(
                "final requires a recorded selection and no prior final run"
            )
        chosen = {g: report["selection"][g]["chosen"] for g in ("H1_H3", "H4")}
        cells = run_stage(FINAL_SCENARIOS, N_FINAL, FINAL_SEED_BASE, B_FINAL)
        _save_raw("final", cells)
        summary = summarize(cells, FINAL_SCENARIOS)
        report["final"] = {
            "scenarios": summary,
            "selected_family": selected_family(cells, FINAL_SCENARIOS, chosen),
            "verdict": evaluate_selected(summary, chosen),
            "seconds": round(time.time() - start, 1),
        }
    _write(REPORT_PATH, report)
    print(f"{args.stage} done in {time.time() - start:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Synthetic validation of the cluster-bootstrap inference procedures.

Run as a module to write ``reports/inference_synthetic_validation.json``::

    OMP_NUM_THREADS=1 python -m healthcare_cost.inference.validation --workers 2

Design (stated before running):

* scenarios: zero-inflated lognormal outcomes with shape ``sigma`` in
  {1.0, 1.6, 2.2}, household random effect, unequal household sizes;
* truths: ``null`` (population effect exactly 0) and ``alternative``;
* hypotheses: an RMSE-difference hypothesis (H1-H3 form) and the H4 capture
  difference, evaluated on the *same* resamples;
* methods: ``centered`` (shift bootstrap), ``studentized`` (bootstrap-t) and, for
  reference only, ``naive`` (``(1 + #{theta* <= 0}) / (B + 1)``);
* acceptance (one-sided, nominal 0.05): the empirical type-I error must lie in
  ``[0.03, 0.07]`` for the method to be adopted for a scenario family, and the
  null 95% interval must cover 0 in ``[0.92, 0.98]`` of simulations.  With 500
  simulations the Monte-Carlo SE of a 0.05 rate is about 0.01, so the band is
  roughly +/- 2 SE.

Nothing here reads MEPS data.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from healthcare_cost.inference import synthetic as syn
from healthcare_cost.inference.bootstrap import (
    ClusterIndex,
    Draws,
    capture_difference_statistic,
    centered_p_value,
    collect_draws,
    household_multiplier_chunks,
    mse_difference_statistic,
    rao_wu_multiplier_chunks,
    rmse_difference_statistic,
    summarize,
)
from healthcare_cost.inference.lonely_psu import lonely_scale_factor

SIMULATION_SEED = 2026120203
ALPHA = 0.05
TYPE_I_BAND = (0.03, 0.07)
COVERAGE_BAND = (0.92, 0.98)
SCENARIOS = {
    "moderate_tail": syn.OutcomeModel(sigma=1.0),
    "heavy_tail": syn.OutcomeModel(sigma=1.6),
    "extreme_tail": syn.OutcomeModel(sigma=2.2),
}
KINDS = ("rmse", "mse", "capture")
TRUTHS = ("null", "alternative")


def _naive_p(draws: Draws) -> float:
    return (1 + int(np.count_nonzero(draws.theta <= 0))) / (draws.theta.size + 1)


def simulate_once(
    scenario: str,
    truth: str,
    sim: int,
    *,
    n_households: int,
    n_replicates: int,
) -> dict[str, Any]:
    """One synthetic data set; both hypotheses on the same resamples."""
    key = [SIMULATION_SEED, list(SCENARIOS).index(scenario), TRUTHS.index(truth), sim]
    ss = np.random.SeedSequence(key)
    data_rng = np.random.Generator(np.random.PCG64(ss.spawn(1)[0]))
    boot_seed = int(ss.generate_state(1, dtype=np.uint64)[0] % (2**31))
    sample = syn.draw_outcomes(data_rng, n_households, SCENARIOS[scenario])
    base, cand = syn.rmse_pair(data_rng, sample, truth)  # type: ignore[arg-type]
    model_rank, hist_rank = syn.ranking_pair(data_rng, sample, truth)  # type: ignore[arg-type]
    idx = ClusterIndex(sample.household)
    statistics = {
        "rmse": rmse_difference_statistic(idx, sample.y, base, cand),
        "mse": mse_difference_statistic(idx, sample.y, base, cand),
        "capture": capture_difference_statistic(idx, sample.y, model_rank, hist_rank),
    }
    ones = np.ones((1, idx.n_clusters), dtype=np.int64)
    observed = {name: s(ones) for name, s in statistics.items()}
    draws = collect_draws(
        household_multiplier_chunks(idx.n_clusters, n_replicates, seed=boot_seed),
        statistics,
    )
    out: dict[str, Any] = {}
    for kind in KINDS:
        row: dict[str, Any] = {}
        for method in ("centered", "studentized"):
            res = summarize(kind, observed[kind], draws[kind], method=method)  # type: ignore[arg-type]
            row[method] = {
                "p": res.p_value,
                "lo": res.interval[0],
                "hi": res.interval[1],
                "degenerate": res.n_degenerate,
                "zero_total": res.n_zero_total,
            }
        row["naive"] = {"p": _naive_p(draws[kind])}
        row["estimate"] = float(observed[kind].theta[0])
        row["se_obs"] = float(observed[kind].se[0])
        row["se_boot_sd"] = float(np.std(draws[kind].theta, ddof=1))
        out[kind] = row
    return out


def _task(
    args: tuple[str, str, int, int, int, int],
) -> tuple[str, str, list[dict[str, Any]]]:
    scenario, truth, start, stop, n_households, n_replicates = args
    return (
        scenario,
        truth,
        [
            simulate_once(
                scenario, truth, s, n_households=n_households, n_replicates=n_replicates
            )
            for s in range(start, stop)
        ],
    )


def _rate(flags: Sequence[bool]) -> dict[str, float]:
    n = len(flags)
    p = sum(flags) / n
    return {"rate": p, "mc_se": math.sqrt(max(p * (1 - p), 1e-12) / n), "n": n}


def summarize_runs(
    runs: Mapping[tuple[str, str], list[dict[str, Any]]],
) -> dict[str, Any]:
    table: dict[str, Any] = {}
    for (scenario, truth), sims in sorted(runs.items()):
        for kind in KINDS:
            for method in ("centered", "studentized", "naive"):
                rejects = [s[kind][method]["p"] <= ALPHA for s in sims]
                entry: dict[str, Any] = {"reject_at_0.05": _rate(rejects)}
                if method != "naive":
                    cover = [
                        s[kind][method]["lo"] <= 0.0 <= s[kind][method]["hi"]
                        for s in sims
                    ]
                    entry["interval_covers_zero"] = _rate(cover)
                    entry["mean_degenerate_replicates"] = float(
                        np.mean([s[kind][method]["degenerate"] for s in sims])
                    )
                    entry["max_zero_total_replicates"] = int(
                        max(s[kind][method]["zero_total"] for s in sims)
                    )
                table[f"{scenario}|{truth}|{kind}|{method}"] = entry
            est = np.array([s[kind]["estimate"] for s in sims])
            se_boot = np.array([s[kind]["se_boot_sd"] for s in sims])
            se_obs = np.array([s[kind]["se_obs"] for s in sims])
            table[f"{scenario}|{truth}|{kind}|dispersion"] = {
                "sd_of_estimate_across_simulations": float(np.std(est, ddof=1)),
                "mean_bootstrap_sd": float(np.mean(se_boot)),
                "mean_analytic_se_observed": float(np.nanmean(se_obs)),
                "ratio_mean_bootstrap_sd_to_sd_of_estimate": float(
                    np.mean(se_boot) / np.std(est, ddof=1)
                ),
            }
    return table


def run_household_validation(
    *, n_sims: int, n_households: int, n_replicates: int, workers: int
) -> dict[str, Any]:
    block = 25
    tasks = [
        (sc, tr, a, min(a + block, n_sims), n_households, n_replicates)
        for sc in SCENARIOS
        for tr in TRUTHS
        for a in range(0, n_sims, block)
    ]
    runs: dict[tuple[str, str], list[dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for scenario, truth, sims in pool.map(_task, tasks):
            runs.setdefault((scenario, truth), []).extend(sims)
    return summarize_runs(runs)


# ---------------------------------------------------------------------------
# PSU-level (Rao-Wu) robustness validation
# ---------------------------------------------------------------------------
def _psu_design(rng: np.random.Generator, n_strata: int) -> tuple[list[int], list[int]]:
    """PSUs per stratum (2-4) and households per PSU (15-35)."""
    psus = rng.integers(2, 5, size=n_strata).tolist()
    hh = [int(rng.integers(15, 36)) for _ in range(int(sum(psus)))]
    return psus, hh


def psu_simulation(
    *, n_sims: int, n_strata: int, n_replicates: int, psu_sd: float, truth: str
) -> dict[str, Any]:
    rows: list[dict[str, float]] = []
    model = syn.OutcomeModel(sigma=1.0, household_sd=0.4)
    for sim in range(n_sims):
        ss = np.random.SeedSequence([SIMULATION_SEED, 99, TRUTHS.index(truth), sim])
        rng = np.random.Generator(np.random.PCG64(ss.spawn(1)[0]))
        boot_seed = int(ss.generate_state(1, dtype=np.uint64)[0] % (2**31))
        psus, hh_per_psu = _psu_design(
            np.random.default_rng(12345), n_strata
        )  # fixed design
        n_hh = int(sum(hh_per_psu))
        household_psu = np.repeat(np.arange(len(hh_per_psu)), hh_per_psu)
        psu_effect = rng.standard_normal(len(hh_per_psu)) * psu_sd
        stratum_of_psu = np.repeat(np.arange(n_strata), psus)
        sample = syn.draw_outcomes(
            rng, n_hh, model, household_shift=psu_effect[household_psu]
        )
        person_psu = household_psu[sample.household_code]
        # prediction noise shared at PSU level, so the loss differential is
        # clustered above the household (the case a household bootstrap misses)
        psu_level = replace(sample, household_code=person_psu.astype(np.int64))
        base, cand = syn.rmse_pair(rng, psu_level, truth, noise_share=0.5)  # type: ignore[arg-type]
        hh_idx = ClusterIndex(sample.household)
        psu_labels = np.array([f"P{p:04d}" for p in person_psu])
        psu_idx = ClusterIndex(psu_labels)
        # stratum for each PSU cluster in the PSU index's label order
        stratum_by_cluster = np.array(
            [stratum_of_psu[int(label[1:])] for label in psu_idx.labels]
        )
        est_stat = rmse_difference_statistic(hh_idx, sample.y, base, cand)
        theta_hat = float(
            est_stat(np.ones((1, hh_idx.n_clusters), dtype=np.int64)).theta[0]
        )
        hh_draws = collect_draws(
            household_multiplier_chunks(
                hh_idx.n_clusters, n_replicates, seed=boot_seed
            ),
            {"t": est_stat},
        )["t"]
        psu_stat = rmse_difference_statistic(psu_idx, sample.y, base, cand)
        psu_draws = collect_draws(
            rao_wu_multiplier_chunks(stratum_by_cluster, n_replicates, seed=boot_seed),
            {"t": psu_stat},
        )["t"]
        rows.append(
            {
                "theta": theta_hat,
                "hh_p": centered_p_value(theta_hat, hh_draws.theta),
                "psu_p": centered_p_value(theta_hat, psu_draws.theta),
                "hh_sd": float(np.std(hh_draws.theta, ddof=1)),
                "psu_sd": float(np.std(psu_draws.theta, ddof=1)),
            }
        )
    est = np.array([r["theta"] for r in rows])
    return {
        "truth": truth,
        "n_sims": n_sims,
        "n_strata": n_strata,
        "psus_per_stratum_range": [2, 4],
        "psu_effect_sd": psu_sd,
        "sd_of_estimate_across_simulations": float(np.std(est, ddof=1)),
        "mean_household_bootstrap_sd": float(np.mean([r["hh_sd"] for r in rows])),
        "mean_psu_rao_wu_bootstrap_sd": float(np.mean([r["psu_sd"] for r in rows])),
        "household_reject_at_0.05": _rate([r["hh_p"] <= ALPHA for r in rows]),
        "psu_rao_wu_reject_at_0.05": _rate([r["psu_p"] <= ALPHA for r in rows]),
        "lonely_scale_factor_if_one_singleton_of_30": lonely_scale_factor(
            [1] + [2] * 29
        ),
    }


def h4_diagnostics(
    *, n_households: int, n_replicates: int, n_sims: int
) -> dict[str, Any]:
    """Capacity-boundary, tie and zero-total behaviour of the H4 statistic."""
    # 1. capacity recomputation versus a fixed observed-sample capacity
    rng = np.random.default_rng(np.random.SeedSequence([SIMULATION_SEED, 7]))
    sample = syn.draw_outcomes(rng, n_households, SCENARIOS["heavy_tail"])
    model_rank, hist_rank = syn.ranking_pair(rng, sample, "null")
    idx = ClusterIndex(sample.household)
    sizes = idx.sizes
    stats = {
        "recompute": capture_difference_statistic(
            idx, sample.y, model_rank, hist_rank, capacity="recompute"
        ),
        "fixed": capture_difference_statistic(
            idx, sample.y, model_rank, hist_rank, capacity="fixed"
        ),
    }
    multipliers = list(
        household_multiplier_chunks(idx.n_clusters, n_replicates, seed=SIMULATION_SEED)
    )
    draws = collect_draws(iter(multipliers), stats)
    k_rep = (5 * np.concatenate([m @ sizes for m in multipliers]) + 99) // 100
    k_obs = (5 * int(sizes.sum()) + 99) // 100
    out: dict[str, Any] = {
        "capacity": {
            "observed_k": int(k_obs),
            "replicate_k_min": int(k_rep.min()),
            "replicate_k_max": int(k_rep.max()),
            "replicate_k_sd": float(k_rep.std(ddof=1)),
            "sd_theta_recompute": float(np.std(draws["recompute"].theta, ddof=1)),
            "sd_theta_fixed": float(np.std(draws["fixed"].theta, ddof=1)),
        }
    }
    # 2. tied predictions: both rankings coarsened to a few levels
    rejects = []
    for sim in range(n_sims):
        ss = np.random.SeedSequence([SIMULATION_SEED, 8, sim])
        r = np.random.Generator(np.random.PCG64(ss.spawn(1)[0]))
        smp = syn.draw_outcomes(r, n_households, SCENARIOS["heavy_tail"])
        a, b = syn.ranking_pair(r, smp, "null")
        a = np.round(a * 2) / 2  # roughly a dozen distinct levels
        b = np.round(b * 2) / 2
        ix = ClusterIndex(smp.household)
        st = capture_difference_statistic(ix, smp.y, a, b)
        obs = st(np.ones((1, ix.n_clusters), dtype=np.int64))
        dr = collect_draws(
            household_multiplier_chunks(
                ix.n_clusters, n_replicates, seed=int(ss.generate_state(1)[0] % (2**31))
            ),
            {"c": st},
        )["c"]
        rejects.append(summarize("c", obs, dr, method="centered").p_value <= ALPHA)
    out["tied_predictions_null"] = {
        "distinct_levels_approx": len(np.unique(a)),
        "reject_at_0.05_centered": _rate(rejects),
    }
    # 3. zero-total resamples (very small, mostly-zero sample)
    zrng = np.random.default_rng(np.random.SeedSequence([SIMULATION_SEED, 9]))
    tiny = syn.draw_outcomes(
        zrng, 12, syn.OutcomeModel(zero_probability=0.93, sigma=1.0)
    )
    ma, mb = syn.ranking_pair(zrng, tiny, "null")
    ti = ClusterIndex(tiny.household)
    tst = capture_difference_statistic(ti, tiny.y, ma, mb)
    tdraws = collect_draws(
        household_multiplier_chunks(ti.n_clusters, 4000, seed=SIMULATION_SEED),
        {"c": tst},
    )["c"]
    out["zero_total_small_sample"] = {
        "n_households": 12,
        "positive_outcomes_in_sample": int(np.count_nonzero(tiny.y)),
        "zero_total_replicate_fraction": float(np.mean(tdraws.zero_total)),
        "theta_in_zero_total_replicates": float(
            np.max(np.abs(tdraws.theta[tdraws.zero_total]))
            if tdraws.zero_total.any()
            else 0.0
        ),
    }
    return out


def final_replicate_check(*, n_households: int) -> dict[str, Any]:
    """Run the frozen family at B = 20,000 on one synthetic sample, two seeds."""
    import time

    from healthcare_cost.inference.bootstrap import N_FINAL_REPLICATES
    from healthcare_cost.inference.confirmatory import (
        FamilyInputs,
        evaluate_confirmatory_family,
    )

    rng = np.random.default_rng(np.random.SeedSequence([SIMULATION_SEED, 11]))
    sample = syn.draw_outcomes(rng, n_households, SCENARIOS["heavy_tail"])
    b1, c1 = syn.rmse_pair(rng, sample, "alternative")
    b2, c2 = syn.rmse_pair(rng, sample, "alternative")
    b3, c3 = syn.rmse_pair(rng, sample, "null")
    hist, model = syn.ranking_pair(rng, sample, "alternative")
    inputs = FamilyInputs(
        y=sample.y,
        household=list(sample.household),
        h1=(b1, c1),
        h2=(b2, c2),
        h3=(b3, c3),
        h4=(hist, model),
    )
    runs = []
    for seed in (2026120202, 2026120302):
        t0 = time.perf_counter()
        res = evaluate_confirmatory_family(
            inputs, n_replicates=N_FINAL_REPLICATES, seed=seed
        )
        runs.append(
            {
                "seed": seed,
                "seconds": round(time.perf_counter() - t0, 1),
                "p_values": {k: v.p_value for k, v in res.items()},
                "holm_adjusted": {k: v.holm_adjusted_p for k, v in res.items()},
                "reject_holm": {k: v.reject_holm for k, v in res.items()},
                "zero_total": {k: v.zero_total_replicates for k, v in res.items()},
            }
        )
    return {
        "n_replicates": N_FINAL_REPLICATES,
        "n_households": n_households,
        "runs": runs,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-sims", type=int, default=500)
    parser.add_argument("--n-households", type=int, default=1500)
    parser.add_argument("--n-replicates", type=int, default=499)
    parser.add_argument("--psu-sims", type=int, default=300)
    parser.add_argument("--psu-replicates", type=int, default=399)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--psu-only",
        action="store_true",
        help="recompute only the PSU robustness block inside an existing report",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.workers > 2:
        parser.error("workers are capped at 2")
    if os.environ.get("OMP_NUM_THREADS") not in {"1", "2"}:
        parser.error("set OMP_NUM_THREADS=1 (or 2) to bound threads")
    psu_block = [
        psu_simulation(
            n_sims=args.psu_sims,
            n_strata=30,
            n_replicates=args.psu_replicates,
            psu_sd=sd,
            truth="null",
        )
        for sd in (0.0, 0.6, 1.2)
    ]
    if args.psu_only:
        existing = json.loads(args.out.read_text(encoding="utf-8"))
        existing["psu_robustness"] = psu_block
        args.out.write_text(
            json.dumps(existing, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return 0
    result: dict[str, Any] = {
        "report_type": "inference_synthetic_validation",
        "data": "synthetic only; no MEPS value used",
        "acceptance": {
            "alpha_one_sided": ALPHA,
            "type_I_error_band": list(TYPE_I_BAND),
            "null_interval_coverage_band": list(COVERAGE_BAND),
        },
        "settings": {
            "n_sims": args.n_sims,
            "n_households": args.n_households,
            "n_replicates": args.n_replicates,
            "simulation_seed": SIMULATION_SEED,
            "scenarios": {k: {"sigma": v.sigma} for k, v in SCENARIOS.items()},
        },
        "household_bootstrap": run_household_validation(
            n_sims=args.n_sims,
            n_households=args.n_households,
            n_replicates=args.n_replicates,
            workers=args.workers,
        ),
        "h4_diagnostics": h4_diagnostics(
            n_households=args.n_households, n_replicates=args.n_replicates, n_sims=150
        ),
        "final_replicate_check": final_replicate_check(n_households=args.n_households),
        "psu_robustness": psu_block,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

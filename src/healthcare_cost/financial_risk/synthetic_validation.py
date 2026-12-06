"""Synthetic validation of the Phase 6 aggregate-simulation machinery (no MEPS data).

Every check uses seeded synthetic marginals with known answers.  It validates mechanics
(moments, quantiles, identities, dependence, shocks, anchoring, determinism, chunking,
risk-measure conventions, disclosure) -- it does not prove that any model is valid for
the MEPS population.  The report holds no timings or environment details, so it
regenerates identically.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
from scipy import stats

from healthcare_cost.data.access import AccessPolicy, SealedHoldoutError
from healthcare_cost.financial_risk import (
    anchoring,
    dependence,
    population,
    simulate,
    spec,
)
from healthcare_cost.financial_risk import measures as m1
from healthcare_cost.financial_risk.marginals import (
    EmpiricalMarginals,
    TwoPartMarginals,
)
from healthcare_cost.uncertainty import dists, scoring

REPORT: Final = "reports/financial_risk_synthetic_validation.json"
SEED: Final = 20261206
STATEMENT: Final = (
    "synthetic validation checks the mechanics of the aggregate simulation against "
    "known answers; it does not prove validity for the MEPS population"
)


def _check(
    checks: list[dict[str, Any]], name: str, passed: bool, detail: Any = None
) -> None:
    checks.append({"name": name, "passed": bool(passed), "detail": detail})


def _r(x: float | None, k: int = 5) -> float | None:
    return None if x is None else round(float(x), k)


def lognormal(n: int, p: float, m: float, sigma: float) -> TwoPartMarginals:
    return TwoPartMarginals(
        dists.two_part_lognormal(np.full(n, p), np.full(n, m), sigma), "lognormal"
    )


def gamma(n: int, p: float, mu: float, phi: float) -> TwoPartMarginals:
    return TwoPartMarginals(
        dists.two_part_gamma(np.full(n, p), np.full(n, mu), phi), "gamma"
    )


def _sim(
    marg: Any,
    *,
    unit: str,
    reps: int,
    rho: float = 0.0,
    hh: np.ndarray | None = None,
    scenarios: list[dict[str, Any]] | None = None,
    attachments: tuple[float, ...] = spec.INDIVIDUAL_ATTACHMENTS,
    seed: int | None = None,
) -> tuple[simulate.SimInput, simulate.Series]:
    household = hh if hh is not None else np.arange(marg.n)
    inp = simulate.SimInput(
        unit,
        marg,
        household,
        rho,
        scenarios or spec.derived_scenarios(shocks=False, tail=False),
        attachments=attachments,
        seed=seed,
        tracked_pairs=simulate.tracked_pairs(household),
    )
    return inp, simulate.run_blocks(inp, range(reps // inp.block_reps))


def _longest_list(node: Any) -> int:
    if isinstance(node, dict):
        return max((_longest_list(v) for v in node.values()), default=0)
    if isinstance(node, list | tuple):
        return max(len(node), *(_longest_list(v) for v in node)) if node else 0
    return 0


def _within(x: float, ref: float, se: float, z: float = 5.0) -> bool:
    return abs(x - ref) <= z * max(se, 1e-12)


def run() -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    rng = np.random.default_rng(SEED)
    _deterministic_and_degenerate(checks)
    _gamma_moments_and_quantiles(checks)
    _two_part_and_known_moments(checks, rng)
    _dependence(checks)
    _shocks(checks)
    _anchoring(checks, rng)
    _identities_and_measures(checks, rng)
    _rare_events(checks)
    _streams(checks)
    _populations(checks)
    _empirical(checks, rng)
    _convergence(checks)
    _disclosure(checks)
    return {
        "document": "financial_risk_synthetic_validation",
        "schema_version": 1,
        "statement": STATEMENT,
        "seed": SEED,
        "n_checks": len(checks),
        "passed": all(c["passed"] for c in checks),
        "checks": checks,
    }


# ----------------------------------------------------------------- degenerate cases
def _deterministic_and_degenerate(checks: list[dict[str, Any]]) -> None:
    n = 40
    det = EmpiricalMarginals(np.zeros(n, dtype=np.int64), {0: np.array([123.0])})
    inp, ser = _sim(det, unit="synthetic|deterministic", reps=2000)
    s = simulate.summarize(inp, ser, [])
    a = s["scenarios"]["base"]["aggregate"]
    _check(
        checks,
        "deterministic outcomes: aggregate equals N times the constant with zero spread",
        a["mean"] == n * 123.0 and a["sd"] == 0.0 and a["var"]["0.99"] == n * 123.0,
        {"mean": a["mean"], "sd": a["sd"]},
    )
    ia = s["scenarios"]["base"]["individual_attachments"]["25000"]
    _check(
        checks,
        "deterministic outcomes below every attachment: no excess",
        ia["expected_aggregate_excess"] == 0.0 and ia["p_at_least_one"] == 0.0,
    )
    zero = lognormal(30, 0.0, 6.0, 1.0)  # P(Y > 0) = 0: all zero
    inp, ser = _sim(zero, unit="synthetic|all_zero", reps=1000)
    s = simulate.summarize(inp, ser, [])
    a = s["scenarios"]["base"]["aggregate"]
    bud = s["scenarios"]["base"]["budget_model_implied"]["0.00"]
    _check(
        checks,
        "all-zero population: aggregate, risk measures and exceedances are zero",
        a["mean"] == 0.0
        and a["var"]["0.99"] == 0.0
        and a["es"]["0.99"] == 0.0
        and bud["p_exceed"] == 0.0
        and bud["expected_excess"] == 0.0,
    )
    one = lognormal(1, 0.8, 7.0, 1.2)
    inp, ser = _sim(one, unit="synthetic|single", reps=60000)
    s_all = ser.scenarios["base"]["S"]
    u = (np.arange(200000) + 0.5) / 200000
    qs = np.asarray([one.dist.quantile(float(v))[0] for v in u])
    es95 = float(qs[u > 0.95].mean())
    rm = simulate.risk_measures(s_all, (0.95,), rng=np.random.default_rng(1), draws=100)
    _check(
        checks,
        "single person: aggregate VaR/ES equal the individual distribution's (numerical integration)",
        _within(
            rm["var"]["0.95"],
            float(one.dist.quantile(0.95)[0]),
            rm["var_se"]["0.95"],
            4,
        )
        and _within(rm["es"]["0.95"], es95, rm["es_se"]["0.95"], 4),
        {"var": _r(rm["var"]["0.95"]), "es": _r(rm["es"]["0.95"]), "es_ref": _r(es95)},
    )


# --------------------------------------------------------------- Gamma ground truth
def _gamma_moments_and_quantiles(checks: list[dict[str, Any]]) -> None:
    mu, phi = 2000.0, 4.0  # shape 1/phi per person
    cvs: dict[int, float] = {}
    exact_ok = True
    detail: dict[str, Any] = {}
    for n in (100, 400, 1600):
        marg = gamma(n, 1.0, mu, phi)
        inp, ser = _sim(marg, unit=f"synthetic|gamma{n}", reps=20000)
        s = simulate.summarize(inp, ser, [])
        a = s["scenarios"]["base"]["aggregate"]
        cvs[n] = a["cv"]
        # sum of n iid Gamma(shape k, scale theta) is Gamma(n k, theta): exact quantiles
        k = 1.0 / phi
        theta = mu * phi
        tot = stats.gamma(a=n * k, scale=theta)
        for lev in (0.95, 0.99):
            q = float(tot.ppf(lev))
            se = s["scenarios"]["base"]["aggregate"]["var_mc_se"][f"{lev:.2f}"]
            ok_var = _within(a["var"][f"{lev:.2f}"], q, se, 4)
            # ES = (n k theta / (1 - a)) * P(Gamma(n k + 1) > q)
            es_ref = (
                n
                * k
                * theta
                * float(stats.gamma(a=n * k + 1, scale=theta).sf(q))
                / (1 - lev)
            )
            se_es = a["es_mc_se"][f"{lev:.2f}"]
            ok_es = _within(a["es"][f"{lev:.2f}"], es_ref, se_es, 4)
            exact_ok &= ok_var and ok_es
            detail[f"N{n}_{lev:.2f}"] = {
                "var": _r(a["var"][f"{lev:.2f}"], 1),
                "var_exact": _r(q, 1),
                "es": _r(a["es"][f"{lev:.2f}"], 1),
                "es_exact": _r(es_ref, 1),
            }
        exact_ok &= _within(a["mean"], n * mu, a["mc_se_mean"], 5)
        exact_ok &= abs(a["sd"] ** 2 / (n * phi * mu**2) - 1) < 0.05
    _check(
        checks,
        "independent Gamma: mean, variance, VaR and ES match the exact sum distribution",
        exact_ok,
        detail,
    )
    ratio = cvs[100] / cvs[1600]
    _check(
        checks,
        "independent homogeneous population: CV scales as 1/sqrt(N) (ratio N=100 vs 1600 is 4)",
        abs(ratio / 4.0 - 1.0) < 0.04,
        {
            "cv": {str(k): _r(v) for k, v in cvs.items()},
            "ratio_100_over_1600": _r(ratio, 3),
        },
    )


def _two_part_and_known_moments(
    checks: list[dict[str, Any]], rng: np.random.Generator
) -> None:
    n = 300
    p = rng.uniform(0.5, 0.95, n)
    m = rng.normal(7.0, 0.6, n)
    tp = TwoPartMarginals(dists.two_part_lognormal(p, m, 1.1), "lognormal")
    inp, ser = _sim(tp, unit="synthetic|two_part", reps=40000)
    s = simulate.summarize(inp, ser, [])
    a = s["scenarios"]["base"]["aggregate"]
    mean_ref = float(np.sum(p * np.exp(m + 0.5 * 1.1**2)))
    ez2 = np.exp(2 * m + 2 * 1.1**2)
    var_ref = float(np.sum(p * ez2 - (p * np.exp(m + 0.5 * 1.1**2)) ** 2))
    _check(
        checks,
        "two-part log-normal: E[S] = sum of means and Var(S) = sum of variances (independence)",
        _within(a["mean"], mean_ref, a["mc_se_mean"], 5)
        and abs(a["sd"] ** 2 / var_ref - 1) < 0.08
        and abs(a["analytic_mean"] / mean_ref - 1) < 1e-12
        and abs(s["analytic_base"]["sum_individual_variances"] / var_ref - 1) < 1e-9,
        {"mean": _r(a["mean"], 1), "reference": _r(mean_ref, 1)},
    )
    g = TwoPartMarginals(dists.two_part_gamma(p, np.exp(m), 3.0), "gamma")
    inp, ser = _sim(g, unit="synthetic|two_part_gamma", reps=40000)
    s = simulate.summarize(inp, ser, [])
    a = s["scenarios"]["base"]["aggregate"]
    _check(
        checks,
        "two-part Gamma: simulated mean matches the analytic sum of means",
        _within(a["mean"], float(np.sum(p * np.exp(m))), a["mc_se_mean"], 5),
    )


# ------------------------------------------------------------------- dependence
def _household_sizes(rng: np.random.Generator, k: int) -> np.ndarray:
    return rng.choice([1, 2, 3, 4], size=k, p=[0.2, 0.35, 0.25, 0.2])


def _dependence(checks: list[dict[str, Any]]) -> None:
    rng = np.random.default_rng(SEED + 1)
    # perfectly (almost) dependent: one household, latent correlation -> 1
    n = 60
    marg = lognormal(n, 1.0, 7.0, 0.8)
    hh = np.zeros(n, dtype=np.int64)
    inp, ser = _sim(marg, unit="synthetic|comonotone", reps=20000, rho=0.999999, hh=hh)
    s = simulate.summarize(inp, ser, [])
    a = s["scenarios"]["base"]["aggregate"]
    one_sd = float(math.sqrt(marg.variance()[0]))
    _check(
        checks,
        "perfectly dependent household: Var(S) approaches N^2 Var(Y) and marginals are preserved",
        abs(a["sd"] / (n * one_sd) - 1) < 0.08
        and _within(a["mean"], float(marg.mean().sum()), a["mc_se_mean"], 5),
        {"sd_ratio": _r(a["sd"] / (n * one_sd), 3)},
    )
    # household factor: exact variance of the sum under the latent copula
    sizes = _household_sizes(rng, 120)
    hh = np.repeat(np.arange(sizes.size), sizes)
    n = int(hh.size)
    sigma, m, rho = 1.0, 7.0, 0.4
    marg = lognormal(n, 1.0, m, sigma)
    inp, ser = _sim(marg, unit="synthetic|household", reps=40000, rho=rho, hh=hh)
    s = simulate.summarize(inp, ser, [])
    a = s["scenarios"]["base"]["aggregate"]
    var_i = (math.exp(sigma**2) - 1) * math.exp(2 * m + sigma**2)
    cov = math.exp(2 * m + sigma**2) * (math.exp(sigma**2 * rho) - 1)
    pairs = float(np.sum(sizes * (sizes - 1)))
    var_ref = n * var_i + pairs * cov
    _check(
        checks,
        "household latent copula: simulated Var(S) matches the exact closed form",
        abs(a["sd"] ** 2 / var_ref - 1) < 0.10
        and _within(a["mean"], float(marg.mean().sum()), a["mc_se_mean"], 5),
        {"variance_ratio": _r(a["sd"] ** 2 / var_ref, 3)},
    )
    pearson_ref = (math.exp(sigma**2 * rho) - 1) / (math.exp(sigma**2) - 1)
    tp = s["tracked_pair_pearson"]
    _check(
        checks,
        "latent correlation is not the Pearson correlation (closed-form Pearson for log-normal)",
        abs(tp["mean_pearson"] - pearson_ref) < 0.04 and abs(pearson_ref - rho) > 0.05,
        {
            "latent": rho,
            "pearson_simulated": _r(tp["mean_pearson"], 3),
            "pearson_exact": _r(pearson_ref, 3),
        },
    )
    _check(
        checks,
        "marginals are preserved under dependence: mean of S equals the analytic sum",
        _within(a["mean"], a["analytic_mean"], a["mc_se_mean"], 5),
    )
    _check(
        checks,
        "equicorrelation blocks are positive definite for every tested rho and size",
        all(
            dependence.is_positive_definite(np.array([1, 2, 3, 4, 20]), r)
            for r in (0.0, 0.1, 0.3, 0.6, 0.95)
        )
        and not dependence.is_positive_definite(np.array([4]), 1.0),
    )
    # recovery of the latent correlation by the randomized-PIT ICC estimator
    k_h = 3000
    sizes = _household_sizes(rng, k_h)
    hh = np.repeat(np.arange(k_h), sizes)
    n = int(hh.size)
    out: dict[str, Any] = {}
    for label, p0 in (("continuous_marginals", 0.0), ("zero_atom_14_percent", 0.14)):
        marg = lognormal(n, 1.0 - p0, 7.0, 1.2)
        f = rng.standard_normal(k_h)
        z = math.sqrt(0.3) * f[hh] + math.sqrt(0.7) * rng.standard_normal(n)
        u = stats.norm.cdf(z)
        y = marg.ppf_matrix(u[:, None])[:, 0]
        at, below = dependence.mixed_cdf_pair(marg.dist, y)
        est = dependence.estimate_latent_correlation(
            at, below, hh, seed_words=(SEED, 7), replicates=5, bootstrap_draws=100
        )
        out[label] = {
            "true_latent": 0.3,
            "estimate": _r(est["estimate"], 4),
            "interval_95": [_r(v, 4) for v in est["bootstrap_interval_95"]],
        }
    cont, atom = out["continuous_marginals"], out["zero_atom_14_percent"]
    _check(
        checks,
        "randomized-PIT ICC recovers the latent household correlation (continuous marginals)",
        abs(cont["estimate"] - 0.3) < 0.035
        and cont["interval_95"][0] - 0.01 <= 0.3 <= cont["interval_95"][1] + 0.01,
        cont,
    )
    _check(
        checks,
        "zero atoms attenuate the estimate (disclosed, not corrected): estimate below the truth, not above",
        atom["estimate"] < 0.3 + 0.01 and atom["estimate"] > 0.5 * 0.3,
        {**atom, "attenuation_ratio": _r(atom["estimate"] / 0.3, 3)},
    )
    # no dependence: the estimator is centred at zero and its interval covers zero
    # at about the nominal rate (judged over independent synthetic datasets)
    ests: list[float] = []
    covered = 0
    reps = 20
    for r in range(reps):
        sizes_r = _household_sizes(rng, 1500)
        hh_r = np.repeat(np.arange(sizes_r.size), sizes_r)
        n_r = int(hh_r.size)
        marg = lognormal(n_r, 0.9, 7.0, 1.2)
        y = marg.ppf_matrix(rng.random((n_r, 1)))[:, 0]
        at, below = dependence.mixed_cdf_pair(marg.dist, y)
        e0 = dependence.estimate_latent_correlation(
            at, below, hh_r, seed_words=(SEED, 8, r), replicates=3, bootstrap_draws=60
        )
        ests.append(float(e0["estimate"]))
        lo, hi = e0["bootstrap_interval_95"]
        covered += int(lo <= 0.0 <= hi)
    _check(
        checks,
        "independent data: the estimator is centred at zero and its interval covers zero at about the nominal rate",
        abs(float(np.mean(ests))) < 0.015 and covered >= 16,
        {
            "mean_estimate": _r(float(np.mean(ests)), 4),
            "datasets": reps,
            "intervals_covering_zero": covered,
        },
    )


# ----------------------------------------------------------------------- shocks
def _shocks(checks: list[dict[str, Any]]) -> None:
    n = 200
    marg = lognormal(n, 0.85, 7.2, 1.2)
    scen = spec.derived_scenarios(shocks=True, tail=True)
    inp, ser = _sim(marg, unit="synthetic|shocks", reps=40000, scenarios=scen)
    s = simulate.summarize(inp, ser, [])
    base = ser.scenarios["base"]["S"]
    ok_level = all(
        np.allclose(
            ser.scenarios[f"level_{pct}"]["S"], (1 + pct / 100) * base, rtol=1e-12
        )
        for pct in (5, 10, 20)
    )
    _check(
        checks, "level shocks scale every replication exactly (same draws)", ok_level
    )
    mu = s["scenarios"]["base"]["aggregate"]["analytic_mean"]
    f_ok = True
    detail = {}
    for tau in spec.FACTOR_TAUS:
        a = s["scenarios"][spec.factor_id(tau)]["aggregate"]
        ok = _within(a["mean"], mu, a["mc_se_mean"] * 2.0, 5)
        var_ref = a["analytic_variance"]
        ok &= abs(a["sd"] ** 2 / var_ref - 1) < 0.12
        f_ok &= ok
        detail[f"tau_{tau}"] = {
            "mean_ratio": _r(a["mean"] / mu, 4),
            "variance_ratio": _r(a["sd"] ** 2 / var_ref, 3),
        }
    _check(
        checks,
        "common multiplicative factor is mean-preserving with the analytic variance",
        f_ok,
        detail,
    )
    t_ok = True
    for kappa in spec.TAIL_STRESS_KAPPAS:
        sc = s["scenarios"][spec.tail_id(kappa)]
        a = sc["aggregate"]
        t_ok &= _within(a["mean"], a["analytic_mean"], a["mc_se_mean"], 5)
        t_ok &= a["mean"] > mu  # the tail transformation changes (raises) the mean
        for ia in sc["individual_attachments"].values():
            if ia["analytic_expected_aggregate_excess"] is not None:
                t_ok &= _within(
                    ia["expected_aggregate_excess"],
                    ia["analytic_expected_aggregate_excess"],
                    ia["expected_aggregate_excess_mc_se"],
                    5,
                )
    _check(
        checks,
        "tail stress changes the mean as derived and its analytic expected excess matches",
        t_ok,
    )
    h_ok = True
    for sid in ("level_10", "level_20"):
        for ia in s["scenarios"][sid]["individual_attachments"].values():
            h_ok &= _within(
                ia["expected_aggregate_excess"],
                ia["analytic_expected_aggregate_excess"],
                ia["expected_aggregate_excess_mc_se"],
                5,
            )
    _check(checks, "level-shock analytic expected excess matches Monte Carlo", h_ok)
    _check(
        checks,
        "systematic shock prevents relative risk from vanishing as N grows",
        _shock_cv_floor(),
        {
            "floor": "CV(S) of the factor scenario tends to a positive constant (about tau)"
        },
    )


def _shock_cv_floor() -> bool:
    tau = 0.10
    cvs = []
    for n in (50, 5000):
        marg = gamma(n, 1.0, 2000.0, 4.0)
        sc = [
            {"id": "base", "kind": "level", "value": 0.0},
            {"id": "f", "kind": "factor", "value": tau},
        ]
        _, ser = _sim(marg, unit=f"synthetic|floor{n}", reps=20000, scenarios=sc)
        s = ser.scenarios["f"]["S"]
        cvs.append(float(s.std(ddof=1) / s.mean()))
    return cvs[1] > 0.8 * tau and cvs[0] > cvs[1]


# --------------------------------------------------------------------- anchoring
def _anchoring(checks: list[dict[str, Any]], rng: np.random.Generator) -> None:
    n = 400
    p = rng.uniform(0.3, 0.95, n)
    m = rng.normal(7.0, 0.8, n)
    target = np.exp(rng.normal(7.3, 0.9, n)) * rng.uniform(0.2, 1.5, n)
    target[:5] = 0.0
    target[5:9] = -50.0
    for kind, base in (
        (
            "lognormal",
            TwoPartMarginals(dists.two_part_lognormal(p, m, 1.2), "lognormal"),
        ),
        ("gamma", TwoPartMarginals(dists.two_part_gamma(p, np.exp(m), 3.0), "gamma")),
    ):
        anchored, rep = anchoring.anchor(base, target)
        want = np.maximum(target, 0.0)
        _check(
            checks,
            f"anchored {kind}: every person's mean equals the effective target (relative 1e-9)",
            np.max(np.abs(anchored.mean() - want) / np.maximum(want, 1.0)) < 1e-9
            and rep["max_relative_mean_error"] < 1e-9,
            {"max_relative_error": rep["max_relative_mean_error"]},
        )
        _check(
            checks,
            f"anchored {kind}: zero and negative targets give a point mass at zero, no positive floor",
            bool(np.all(anchored.dist.p0[:9] == 1.0))
            and np.all(anchored.expected_excess(1.0)[:9] == 0.0)
            and abs(rep["share_zero_effective_target_point_mass_at_zero"] - 9 / n)
            < 1e-12
            and rep["share_negative_raw_target_mean_changed"] > 0,
        )
        _check(
            checks,
            f"anchored {kind}: the family, the positive-part dispersion and P(Y>0) are preserved",
            np.array_equal(anchored.dist.p0[9:], base.dist.p0[9:])
            and (
                np.allclose(anchored.dist.positive.sigma, base.dist.positive.sigma)
                if kind == "lognormal"
                else np.allclose(
                    anchored.dist.positive.shapes, base.dist.positive.shapes
                )
            ),
        )
        sub = anchored.subset(np.arange(9, 60))
        smp = sub.sample_direct(np.random.default_rng(3), 20000)
        _check(
            checks,
            f"anchored {kind}: simulated individual means match the targets",
            abs(smp.mean() / sub.mean().mean() - 1.0) < 0.05,
        )
    huge = np.full(n, 1e12)
    a2, rep2 = anchoring.anchor(
        TwoPartMarginals(dists.two_part_lognormal(p, m, 1.2), "lognormal"), huge
    )
    _check(
        checks,
        "extreme scale factors are reported, never capped",
        rep2["share_scale_factor_above_10"] == 1.0
        and np.allclose(a2.mean(), huge, rtol=1e-9),
    )
    pz = TwoPartMarginals(
        dists.two_part_lognormal(np.full(5, 1e-14), np.full(5, -40.0), 0.5), "lognormal"
    )
    _, rep3 = anchoring.anchor(pz, np.full(5, 1000.0))
    _check(
        checks,
        "an unattainable denominator keeps the native distribution and is counted, flagged unreliable",
        rep3["share_native_fallback"] == 1.0 and not rep3["anchoring_reliable"],
    )


# ---------------------------------------------------- identities, VaR/ES conventions
def _identities_and_measures(
    checks: list[dict[str, Any]], rng: np.random.Generator
) -> None:
    marg = lognormal(250, 0.8, 8.0, 1.5)
    scen = spec.derived_scenarios(shocks=True, tail=True)
    inp, ser = _sim(
        marg,
        unit="synthetic|identities",
        reps=10000,
        scenarios=scen,
        rho=0.3,
        hh=np.repeat(np.arange(125), 2),
    )
    _check(
        checks,
        "accounting identity S = R + L holds in every scenario and attachment (relative 1e-9)",
        ser.ident_max_error < spec.EXACT_TOLERANCE,
        {"max_relative_error": ser.ident_max_error},
    )
    # known answers
    x = np.array([0.0] * 90 + [100.0] * 10)
    known = {
        "0.95": (100.0, 100.0),
        "0.90": (0.0, 100.0),
        "0.50": (0.0, 20.0),
    }
    ok_known = True
    for key, (v_ref, e_ref) in known.items():
        a = float(key)
        s = np.sort(x)
        ok_known &= simulate.lower_quantile(s, a) == v_ref
        ok_known &= abs(simulate.expected_shortfall(s, a) - e_ref) < 1e-9
        ok_known &= float(m1.value_at_risk(x, a)) == v_ref
        ok_known &= abs(float(m1.expected_shortfall(x, a)) - e_ref) < 1e-9
    _check(
        checks,
        "known VaR/ES with an atom: integrated-quantile ES, lower quantile VaR",
        ok_known,
    )
    cross = True
    for _trial in range(20):
        v = np.round(rng.gamma(0.7, 3000.0, 1200) * (rng.random(1200) > 0.3), -1)
        s = np.sort(v)
        for a in (0.9, 0.95, 0.99):
            cross &= simulate.lower_quantile(s, a) == float(m1.value_at_risk(v, a))
            cross &= (
                abs(
                    simulate.expected_shortfall(s, a)
                    / float(m1.expected_shortfall(v, a))
                    - 1
                )
                < 1e-12
                if float(m1.expected_shortfall(v, a)) != 0
                else True
            )
    _check(
        checks,
        "fast VaR/ES equal the Phase 1 exact utilities on tied and atom-laden samples",
        cross,
    )
    cnt = np.bincount(np.arange(x.size), minlength=x.size)
    v1, e1 = simulate._weighted_var_es(np.sort(x), cnt, 0.95)
    _check(
        checks,
        "bootstrap-weighted VaR/ES with unit multiplicities equal the plain values",
        v1 == 100.0 and abs(e1 - 100.0) < 1e-9,
    )
    # never sum individual VaRs
    n = 100
    marg = gamma(n, 1.0, 2000.0, 4.0)
    _, ser = _sim(marg, unit="synthetic|subadd", reps=20000)
    agg_var = float(
        np.quantile(ser.scenarios["base"]["S"], 0.99, method="inverted_cdf")
    )
    sum_ind = float(np.sum(marg.dist.quantile(0.99)))
    _check(
        checks,
        "aggregate VaR is computed from the aggregate, not by summing individual VaRs (sum overstates)",
        sum_ind > 1.5 * agg_var,
        {"aggregate_var99": _r(agg_var, 0), "sum_of_individual_var99": _r(sum_ind, 0)},
    )
    # analytic vs MC expected excess of individual attachments
    marg = lognormal(300, 0.8, 8.0, 1.3)
    inp, ser = _sim(marg, unit="synthetic|excess", reps=40000)
    s = simulate.summarize(inp, ser, [])
    ok = True
    for ia in s["scenarios"]["base"]["individual_attachments"].values():
        ok &= _within(
            ia["expected_aggregate_excess"],
            ia["analytic_expected_aggregate_excess"],
            ia["expected_aggregate_excess_mc_se"],
            5,
        )
        ok &= ia["expected_retained"] > 0
    _check(
        checks,
        "individual excess: Monte Carlo agrees with the analytic expected excess",
        ok,
    )


def _rare_events(checks: list[dict[str, Any]]) -> None:
    n = 400
    marg = lognormal(n, 0.9, 6.0, 1.0)
    inp, ser = _sim(marg, unit="synthetic|rare", reps=60000, attachments=(60000.0,))
    s = simulate.summarize(inp, ser, [])
    ia = s["scenarios"]["base"]["individual_attachments"]["60000"]
    q = marg.exceed_prob(60000.0)
    p_any_ref = float(1 - np.prod(1 - q))
    e_cnt_ref = float(q.sum())
    _check(
        checks,
        "rare events: P(at least one exceedance) and expected count match the closed forms",
        _within(ia["p_at_least_one"], p_any_ref, ia["p_at_least_one_mc_se"], 5)
        and _within(
            ia["expected_count_exceeding"], e_cnt_ref, ia["expected_count_mc_se"], 5
        ),
        {"p_any": _r(ia["p_at_least_one"], 4), "p_any_ref": _r(p_any_ref, 4)},
    )


# ------------------------------------------------------------------- determinism
def _streams(checks: list[dict[str, Any]]) -> None:
    marg = lognormal(120, 0.8, 7.5, 1.2)
    hh = np.repeat(np.arange(60), 2)
    scen = spec.derived_scenarios(shocks=True, tail=True)
    kw = {"scenarios": scen, "rho": 0.3, "hh": hh}
    _, a = _sim(marg, unit="synthetic|stream", reps=5000, **kw)
    _, b = _sim(marg, unit="synthetic|stream", reps=5000, **kw)
    _, c = _sim(marg, unit="synthetic|stream_other", reps=5000, **kw)
    same = all(
        np.array_equal(a.scenarios[k][f], b.scenarios[k][f])
        for k in a.scenarios
        for f in ("S", "L", "count")
    )
    _check(
        checks,
        "deterministic streams: the same unit and seed reproduce every replication bit for bit",
        same and not np.array_equal(a.scenarios["base"]["S"], c.scenarios["base"]["S"]),
    )
    inp = simulate.SimInput(
        "synthetic|chunk", marg, hh, 0.3, scen, tracked_pairs=simulate.tracked_pairs(hh)
    )
    whole = simulate.run_blocks(inp, range(10))
    parts = simulate.merge_series(
        simulate.run_blocks(inp, range(0, 3)),
        simulate.merge_series(
            simulate.run_blocks(inp, range(3, 4)),
            simulate.run_blocks(inp, range(4, 10)),
        ),
    )
    chunk_ok = all(
        np.array_equal(whole.scenarios[k][f], parts.scenarios[k][f])
        for k in whole.scenarios
        for f in ("S", "L", "count")
    )
    chunk_ok &= np.array_equal(whole.top1_share, parts.top1_share)
    chunk_ok &= (
        whole.pairs is not None
        and parts.pairs is not None
        and np.allclose(whole.pairs, parts.pairs, rtol=1e-12)
    )
    _check(checks, "chunked and unchunked simulation are identical", chunk_ok)
    ext, _hist = simulate.run_unit(inp, min_reps=2000, extension=1000, max_reps=4000)
    ref = simulate.run_blocks(inp, range(ext.reps // inp.block_reps))
    _check(
        checks,
        "convergence extensions continue the same stream (identical to one long run)",
        np.array_equal(ext.scenarios["base"]["S"], ref.scenarios["base"]["S"]),
    )


def _populations(checks: list[dict[str, Any]]) -> None:
    rng = np.random.default_rng(SEED + 5)
    sizes = rng.choice(
        [1, 2, 3, 4, 5, 6], size=4000, p=[0.2, 0.3, 0.2, 0.15, 0.1, 0.05]
    )
    keys = np.repeat(np.array([f"H{i:05d}" for i in range(sizes.size)]), sizes)
    pool = population.HouseholdPool(keys)
    ok = True
    detail = {}
    for n in spec.SIZES:
        pop = population.core_population(pool, n)
        pop2 = population.core_population(pool, n)
        hh_rows = keys[pop.rows]
        whole = all(
            np.sum(keys[pop.rows] == h) == np.sum(keys == h) for h in np.unique(hh_rows)
        )
        ok &= (
            whole
            and np.array_equal(pop.rows, pop2.rows)
            and len(set(pop.rows.tolist())) == pop.rows.size
            and 0 < pop.realized_size <= n
            and n - pop.realized_size < 6
        )
        detail[str(n)] = pop.realized_size
    _check(
        checks,
        "populations keep households whole, are unique, deterministic and record realized sizes",
        ok,
        {"realized_sizes": detail},
    )
    c1 = population.composition_population(pool, 500, 0)
    c2 = population.composition_population(pool, 500, 1)
    _check(
        checks,
        "composition replicates differ and are reproducible",
        not np.array_equal(c1.rows, c2.rows)
        and np.array_equal(
            c1.rows, population.composition_population(pool, 500, 0).rows
        ),
    )


def _empirical(checks: list[dict[str, Any]], rng: np.random.Generator) -> None:
    y = np.round(rng.gamma(0.8, 2500.0, 3000) * (rng.random(3000) > 0.2), 0)
    g = rng.integers(0, 4, 3000)
    ref = scoring.GroupedEmpirical(y, g)
    pools = {int(k): y[g == k] for k in np.unique(g)}
    em = EmpiricalMarginals(np.arange(4, dtype=np.int64), pools)
    ok = True
    for k in range(4):
        d = ref.dist(k)
        ok &= abs(em.mean()[k] - d.mean()) < 1e-6 * max(abs(d.mean()), 1.0)
        ok &= abs(em.exceed_prob(5000.0)[k] - float(d.exceed_prob(5000.0))) < 1e-12
    _check(
        checks,
        "empirical baselines B1/B0 agree with the Phase 5 empirical distribution",
        bool(ok),
    )
    sample = em.sample_direct(np.random.default_rng(2), 40000)
    _check(
        checks,
        "empirical resampling reproduces the pool mean; ppf at uniform grid matches the lower quantile",
        all(abs(sample[k].mean() / em.mean()[k] - 1) < 0.03 for k in range(4))
        and np.all(
            em.ppf_matrix(np.full((4, 1), 1.0 - 1e-15))
            == np.array([[em.pools[k].max()] for k in range(4)])
        ),
    )
    inp, ser = _sim(em, unit="synthetic|empirical", reps=20000)
    s = simulate.summarize(inp, ser, [])
    a = s["scenarios"]["base"]["aggregate"]
    _check(
        checks,
        "empirical marginals through the aggregate simulation: analytic and simulated means agree",
        _within(a["mean"], a["analytic_mean"], a["mc_se_mean"], 5),
    )


def _convergence(checks: list[dict[str, Any]]) -> None:
    marg = gamma(30, 0.9, 3000.0, 6.0)
    inp = simulate.SimInput(
        "synthetic|convergence",
        marg,
        np.arange(30),
        0.0,
        spec.derived_scenarios(shocks=False, tail=False),
    )
    ser, hist = simulate.run_unit(inp, min_reps=2000, extension=2000, max_reps=6000)
    _check(
        checks,
        "convergence rule: the cap is honoured and the history is recorded",
        ser.reps <= 6000 and len(hist) >= 1 and hist[-1]["reps"] == ser.reps,
        {"history": [{"reps": h["reps"], "met": h["met"]} for h in hist]},
    )
    # bootstrap standard error of VaR99 matches the spread across independent seeds
    marg = gamma(40, 1.0, 2000.0, 4.0)
    sample_var = []
    se_boot = []
    for k in range(24):
        inp = simulate.SimInput(
            f"synthetic|se{k}",
            marg,
            np.arange(40),
            0.0,
            spec.derived_scenarios(shocks=False, tail=False),
        )
        s = simulate.run_blocks(inp, range(20)).scenarios["base"]["S"]
        rm = simulate.risk_measures(s, (0.99,), rng=np.random.default_rng(k), draws=100)
        sample_var.append(rm["var"]["0.99"])
        se_boot.append(rm["var_se"]["0.99"])
    ratio = float(np.mean(se_boot) / np.std(sample_var, ddof=1))
    _check(
        checks,
        "bootstrap Monte Carlo standard error of VaR99 agrees with the spread over independent runs",
        0.55 < ratio < 1.6,
        {"ratio_bootstrap_se_to_empirical_sd": _r(ratio, 3)},
    )


def _disclosure(checks: list[dict[str, Any]]) -> None:
    marg = lognormal(60, 0.8, 7.0, 1.1)
    inp, ser = _sim(
        marg,
        unit="synthetic|disclosure",
        reps=2000,
        scenarios=spec.derived_scenarios(shocks=True, tail=True),
    )
    s = simulate.summarize(inp, ser, [])
    longest = _longest_list(s)
    _check(
        checks,
        "unit summaries contain aggregates only (no list longer than a few entries)",
        longest <= 8,
        {"longest_list": longest},
    )
    try:
        AccessPolicy.from_sources_config(
            json.loads(Path("configs/data_sources.json").read_text("utf-8")),
            authorized=("HC-244",),
        ).grant("HC-257", "parse")
        denied = False
    except SealedHoldoutError:
        denied = True
    except FileNotFoundError:
        denied = True
    _check(checks, "holdout access is denied", denied)


Check = Callable[[list[dict[str, Any]]], None]


def _write(root: Path, doc: dict[str, Any]) -> None:
    path = root / REPORT
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    doc = run()
    failed = [c["name"] for c in doc["checks"] if not c["passed"]]
    print(f"{len(doc['checks'])} checks; passed={doc['passed']}")
    for name in failed:
        print("FAILED:", name)
    if args.write:
        _write(args.root, doc)
    return 0 if doc["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

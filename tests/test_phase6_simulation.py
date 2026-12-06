"""Phase 6 aggregate simulation: marginals, populations, dependence, risk measures,
spec integrity and the synthetic validation (synthetic data only)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from healthcare_cost.financial_risk import (
    dependence,
    population,
    simulate,
    spec,
    synthetic_validation,
)
from healthcare_cost.financial_risk import measures as m1
from healthcare_cost.financial_risk.marginals import (
    EmpiricalMarginals,
    MarginalError,
    TwoPartMarginals,
)
from healthcare_cost.uncertainty import dists


# ------------------------------------------------------------------------- spec
def test_unit_matrix_is_frozen_shape() -> None:
    units = spec.unit_matrix()
    ids = [u["id"] for u in units]
    assert len(ids) == len(set(ids))
    assert len(spec.core_units()) == 30
    assert len([u for u in units if u["tier"] == "optional"]) == 7
    assert {u["n"] for u in units} <= set(spec.SIZES)
    assert {u["dependence"] for u in units} <= set(spec.DEPENDENCES)
    assert all(u["model"] in spec.NATIVE_MODELS + spec.ANCHORED_MODELS for u in units)
    # D3 and D4 never enter the aggregate matrix
    assert not any(u["model"].startswith(("D3", "D4")) for u in units)
    assert set(spec.EXCLUDED_FROM_AGGREGATION) == {"D3_tweedie_cpg", "D4_hgb_quantile"}


def test_seeds_are_distinct_and_unit_seeds_deterministic() -> None:
    seeds = [
        spec.POPULATION_SEED,
        spec.SIM_SEED,
        spec.DEPENDENCE_SEED,
        spec.PARAMETER_SEED,
        spec.COMPOSITION_SEED,
        spec.RISK_BOOTSTRAP_SEED,
        spec.ANCHOR_BOOTSTRAP_SEED,
    ]
    assert len(set(seeds)) == len(seeds)
    u = [x["id"] for x in spec.unit_matrix()]
    assert len({spec.unit_seed(i) for i in u}) == len(u)
    assert spec.unit_seed(u[0]) == spec.unit_seed(u[0])


def test_replication_rule_never_below_minimum() -> None:
    assert spec.MIN_REPS == 20_000
    assert all(v >= spec.MIN_REPS for v in spec.MAX_REPS_BY_SIZE.values())
    assert spec.MIN_REPS % spec.BLOCK_REPS == 0
    assert spec.EXTENSION_REPS % spec.BLOCK_REPS == 0
    assert spec.MAX_WORKERS == 2 and spec.MAX_THREADS == 2


def test_anchor_criteria_are_frozen_in_spec() -> None:
    c = spec.ANCHOR_CRITERIA
    assert c["AC1_max_relative_increase"] == 0.02
    assert c["primary_distribution_unchanged"].startswith("D2 native")
    assert "not promoted" in c["outcome"]


# ------------------------------------------------------------------- marginals
def test_two_part_marginals_ppf_matches_cdf_and_sampling() -> None:
    rng = np.random.default_rng(1)
    n = 6
    p = rng.uniform(0.4, 0.9, n)
    for kind, marg in (
        (
            "lognormal",
            TwoPartMarginals(
                dists.two_part_lognormal(p, rng.normal(7, 0.5, n), 1.0), "lognormal"
            ),
        ),
        (
            "gamma",
            TwoPartMarginals(
                dists.two_part_gamma(p, np.exp(rng.normal(7, 0.5, n)), 3.0), "gamma"
            ),
        ),
    ):
        u = np.linspace(0.01, 0.99, 25)
        y = marg.ppf_matrix(np.tile(u, (n, 1)))
        for k, uk in enumerate(u):
            cdf = np.asarray(marg.dist.cdf(y[:, k]))
            assert np.all(cdf >= uk - 1e-6), kind
            positive = y[:, k] > 0
            assert np.allclose(cdf[positive], uk, atol=1e-5), kind
        # zero exactly where u <= p0
        assert np.all((y == 0.0) == (u[None, :] <= (1 - p)[:, None]))
        s = marg.sample_direct(np.random.default_rng(5), 40000)
        assert np.allclose(s.mean(axis=1), marg.mean(), rtol=0.06)
        sub = marg.subset(np.array([2, 4]))
        assert np.allclose(sub.mean(), marg.mean()[[2, 4]])
    with pytest.raises(MarginalError):
        TwoPartMarginals(dists.two_part_gamma(p, np.exp(np.zeros(n)), 3.0), "lognormal")


def test_empirical_marginals_conventions() -> None:
    pool = np.array([0.0, 0.0, 10.0, 20.0, 100.0])
    em = EmpiricalMarginals(np.zeros(3, dtype=np.int64), {0: pool})
    assert np.allclose(em.mean(), pool.mean())
    assert np.allclose(em.variance(), pool.var())
    assert np.allclose(em.p_zero(), 0.4)
    assert np.allclose(em.exceed_prob(10.0), 0.4)
    assert np.allclose(em.expected_excess(10.0), (0 + 10 + 90) / 5)
    # lower quantile: Q(0.4) = 0, Q(0.4+) = 10
    u = np.array([[0.4], [0.41], [1.0]])
    assert em.ppf_matrix(u).tolist() == [[0.0], [10.0], [100.0]]
    with pytest.raises(MarginalError):
        EmpiricalMarginals(np.array([0, 1]), {0: pool})
    with pytest.raises(MarginalError):
        EmpiricalMarginals(np.array([0]), {0: np.array([])})


# ------------------------------------------------------------------ populations
def test_populations_keep_households_whole_and_are_deterministic() -> None:
    rng = np.random.default_rng(3)
    sizes = rng.choice([1, 2, 3, 4, 6], size=3000)
    keys = np.repeat(np.array([f"P1:{i:06d}" for i in range(sizes.size)]), sizes)
    pool = population.HouseholdPool(keys)
    for n in (100, 500, 1000):
        pop = population.core_population(pool, n)
        assert 0 < pop.realized_size <= n
        assert pop.realized_size > n - 7
        assert len(set(pop.rows.tolist())) == pop.rows.size
        hh = keys[pop.rows]
        for h in np.unique(hh)[:50]:
            assert np.sum(hh == h) == np.sum(keys == h)
        assert np.array_equal(pop.rows, population.core_population(pool, n).rows)
        assert pop.household_index.max() + 1 == pop.n_households
    a = population.composition_population(pool, 500, 0)
    b = population.composition_population(pool, 500, 1)
    assert not np.array_equal(a.rows, b.rows)
    with pytest.raises(ValueError):
        population.build_population(pool, 0, (1,))


# ----------------------------------------------------------------- risk measures
def test_risk_measures_match_phase1_utilities() -> None:
    rng = np.random.default_rng(8)
    for _ in range(10):
        x = np.round(rng.gamma(0.6, 2000.0, 900) * (rng.random(900) > 0.25), -1)
        s = np.sort(x)
        for a in (0.5, 0.9, 0.95, 0.99):
            assert simulate.lower_quantile(s, a) == float(m1.value_at_risk(x, a))
            es_ref = float(m1.expected_shortfall(x, a))
            assert simulate.expected_shortfall(s, a) == pytest.approx(
                es_ref, rel=1e-12, abs=1e-9
            )


def test_bootstrap_counts_var_es_equal_expanded_sample() -> None:
    rng = np.random.default_rng(2)
    x = np.sort(np.round(rng.gamma(0.8, 1000.0, 200), 0))
    counts = rng.integers(0, 4, x.size)
    counts[0] = max(counts[0], 1)
    expanded = np.repeat(x, counts)
    for a in (0.9, 0.95, 0.99):
        v, e = simulate._weighted_var_es(x, counts, a)
        assert v == simulate.lower_quantile(np.sort(expanded), a)
        assert e == pytest.approx(
            simulate.expected_shortfall(np.sort(expanded), a), rel=1e-10
        )


def test_aggregate_var_is_not_sum_of_individual_vars() -> None:
    marg = synthetic_validation.gamma(60, 1.0, 2000.0, 4.0)
    _, ser = synthetic_validation._sim(marg, unit="t|subadditive", reps=10000)
    agg = simulate.lower_quantile(np.sort(ser.scenarios["base"]["S"]), 0.99)
    assert float(np.sum(marg.dist.quantile(0.99))) > agg


# ------------------------------------------------------------------- simulation
def test_gamma_sum_matches_exact_distribution() -> None:
    n, mu, phi = 150, 2000.0, 4.0
    marg = synthetic_validation.gamma(n, 1.0, mu, phi)
    inp, ser = synthetic_validation._sim(marg, unit="t|gamma", reps=20000)
    s = simulate.summarize(inp, ser, [])
    a = s["scenarios"]["base"]["aggregate"]
    tot = stats.gamma(a=n / phi, scale=mu * phi)
    assert a["mean"] == pytest.approx(n * mu, abs=5 * a["mc_se_mean"])
    assert a["var"]["0.99"] == pytest.approx(
        tot.ppf(0.99), abs=4 * a["var_mc_se"]["0.99"]
    )
    assert a["cv"] == pytest.approx(math.sqrt(phi / n), rel=0.04)
    assert s["identity_max_relative_error"] < 1e-9


def test_household_dependence_inflates_variance_and_preserves_mean() -> None:
    n = 200
    marg = synthetic_validation.lognormal(n, 0.9, 7.0, 1.0)
    hh = np.repeat(np.arange(n // 2), 2)
    ind_inp, ind = synthetic_validation._sim(marg, unit="t|dep", reps=20000)
    dep_inp, dep = synthetic_validation._sim(
        marg, unit="t|dep", reps=20000, rho=0.5, hh=hh
    )
    si = simulate.summarize(ind_inp, ind, [])["scenarios"]["base"]["aggregate"]
    sd = simulate.summarize(dep_inp, dep, [])
    assert sd["scenarios"]["base"]["aggregate"]["sd"] > 1.15 * si["sd"]
    assert (
        sd["scenarios"]["base"]["aggregate"]["variance_inflation_vs_independent"] > 1.3
    )
    assert sd["scenarios"]["base"]["aggregate"]["mean"] == pytest.approx(
        si["analytic_mean"], abs=6 * sd["scenarios"]["base"]["aggregate"]["mc_se_mean"]
    )
    assert sd["tracked_pair_pearson"]["mean_pearson"] > 0.1


def test_invalid_inputs_are_rejected() -> None:
    marg = synthetic_validation.gamma(10, 1.0, 100.0, 2.0)
    with pytest.raises(ValueError):
        simulate.SimInput(
            "t",
            marg,
            np.arange(9),
            0.0,
            spec.derived_scenarios(shocks=False, tail=False),
        )
    with pytest.raises(ValueError):
        simulate.SimInput(
            "t",
            marg,
            np.arange(10),
            1.0,
            spec.derived_scenarios(shocks=False, tail=False),
        )
    with pytest.raises(ValueError):
        dependence.randomized_pit(
            np.array([0.2]), np.array([0.5]), np.random.default_rng(0)
        )


def test_chunking_and_resume_do_not_change_results() -> None:
    marg = synthetic_validation.lognormal(80, 0.8, 7.0, 1.2)
    hh = np.repeat(np.arange(40), 2)
    inp = simulate.SimInput(
        "t|chunk", marg, hh, 0.3, spec.derived_scenarios(shocks=True, tail=True)
    )
    whole = simulate.run_blocks(inp, range(8))
    split = simulate.merge_series(
        simulate.run_blocks(inp, range(0, 5)), simulate.run_blocks(inp, range(5, 8))
    )
    for sid in whole.scenarios:
        for f in ("S", "L", "count"):
            assert np.array_equal(whole.scenarios[sid][f], split.scenarios[sid][f])
    ser, hist = simulate.run_unit(inp, min_reps=2000, extension=1000, max_reps=3000)
    ref = simulate.run_blocks(inp, range(ser.reps // inp.block_reps))
    assert np.array_equal(ser.scenarios["base"]["S"], ref.scenarios["base"]["S"])
    assert hist[-1]["reps"] == ser.reps


def test_convergence_cap_is_reported_not_hidden() -> None:
    marg = synthetic_validation.lognormal(20, 0.8, 8.0, 2.2)  # very heavy tail
    inp = simulate.SimInput(
        "t|cap",
        marg,
        np.arange(20),
        0.0,
        spec.derived_scenarios(shocks=False, tail=False),
    )
    ser, hist = simulate.run_unit(inp, min_reps=1000, extension=1000, max_reps=2000)
    assert ser.reps <= 2000
    assert hist[-1]["met"] or ser.reps == 2000


def test_unit_summary_is_aggregate_only() -> None:
    marg = synthetic_validation.lognormal(50, 0.8, 7.0, 1.0)
    inp, ser = synthetic_validation._sim(
        marg,
        unit="t|agg",
        reps=1000,
        scenarios=spec.derived_scenarios(shocks=True, tail=True),
    )
    s = simulate.summarize(inp, ser, [])
    assert synthetic_validation._longest_list(s) <= 8


# -------------------------------------------------------- the full synthetic run
@pytest.fixture(scope="module")
def synthetic_report() -> dict:  # type: ignore[type-arg]
    return synthetic_validation.run()


def test_synthetic_validation_passes(synthetic_report: dict) -> None:  # type: ignore[type-arg]
    failed = [c["name"] for c in synthetic_report["checks"] if not c["passed"]]
    assert not failed, failed
    assert synthetic_report["n_checks"] >= 45
    assert "does not prove validity" in synthetic_report["statement"]


def test_synthetic_validation_regenerates_identically(synthetic_report: dict) -> None:  # type: ignore[type-arg]
    import json

    again = synthetic_validation.run()
    assert json.dumps(again, sort_keys=True) == json.dumps(
        synthetic_report, sort_keys=True
    )

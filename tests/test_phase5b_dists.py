"""Predictive-distribution mathematics validated against independent references.

References used: ``scipy.stats`` densities/quantiles, adaptive quadrature of the CRPS and
expected-shortfall definitions, direct simulation of the compound Poisson-Gamma sum, and
the Dunn-Smyth (2005) series for the Tweedie density.  Synthetic parameters only.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate, special, stats

from healthcare_cost.uncertainty import dists

MU = np.array([40.0, 900.0, 5000.0, 31000.0])
P_POS = np.array([0.35, 0.8, 0.95, 0.99])


def _row(d: dists.MixedDistribution, i: int) -> dists.MixedDistribution:
    """One-person copy of a mixed distribution (for scalar quadrature references)."""
    z = d.positive
    if isinstance(z, dists.GammaMixture):
        part: dists.PositivePart = dists.GammaMixture(
            z.shapes, z.scale[i : i + 1], z.weights[i : i + 1]
        )
    else:
        assert isinstance(z, dists.LogNormalPart)
        part = dists.LogNormalPart(z.m[i : i + 1], z.sigma[i : i + 1])
    return dists.MixedDistribution(d.p0[i : i + 1], part)


def _all_models() -> dict[str, dists.MixedDistribution]:
    return {
        "gamma": dists.two_part_gamma(P_POS, MU, 1.7),
        "lognormal": dists.two_part_lognormal(P_POS, np.log(MU) - 0.4, 0.9),
        "tweedie": dists.tweedie_cpg(MU, 1.5, 40.0),
        "tweedie_low_power": dists.tweedie_cpg(MU, 1.1, 800.0),
        "tweedie_high_power": dists.tweedie_cpg(MU, 1.9, 300.0),
    }


# ----------------------------------------------------------- Gamma / log-normal
def test_gamma_two_part_matches_scipy() -> None:
    phi = 1.7
    d = dists.two_part_gamma(P_POS, MU, phi)
    ref = stats.gamma(a=1 / phi, scale=MU * phi)
    ys = np.array([10.0, 500.0, 4000.0, 60000.0])
    assert np.allclose(d.positive.cdf(ys), ref.cdf(ys), rtol=1e-12)
    assert np.allclose(d.positive.logpdf(ys), ref.logpdf(ys), rtol=1e-11)
    assert np.allclose(d.positive.ppf(np.full(4, 0.7)), ref.ppf(0.7), rtol=1e-9)
    assert np.allclose(d.positive.mean(), MU)
    assert np.allclose(
        d.positive.second_moment() - MU**2, phi * MU**2, rtol=1e-10
    )  # Var Z = phi mu^2
    assert np.allclose(d.mean(), P_POS * MU)


def test_lognormal_two_part_retransformation_and_scipy() -> None:
    m, s = np.log(MU) - 0.3, 0.8
    d = dists.two_part_lognormal(P_POS, m, s)
    ref = stats.lognorm(s=s, scale=np.exp(m))
    ys = np.array([10.0, 500.0, 4000.0, 60000.0])
    assert np.allclose(d.positive.cdf(ys), ref.cdf(ys), rtol=1e-12)
    assert np.allclose(d.positive.logpdf(ys), ref.logpdf(ys), rtol=1e-11)
    assert np.allclose(d.positive.mean(), np.exp(m + s**2 / 2))  # correct retransform
    assert np.allclose(d.positive.mean(), ref.mean(), rtol=1e-12)
    assert not np.allclose(d.positive.mean(), np.exp(m))  # naive exp(m) is biased
    assert np.allclose(d.positive.ppf(np.full(4, 0.3)), ref.ppf(0.3), rtol=1e-10)


# ----------------------------------------------------- Tweedie (Dunn-Smyth series)
def _dunn_smyth_density(y: float, mu: float, phi: float, p: float) -> float:
    """Independent Tweedie density for y > 0, 1 < p < 2 (Dunn & Smyth 2005)."""
    alpha = (2 - p) / (1 - p)
    j = np.arange(1, 400, dtype=np.float64)
    log_w = (
        -j * alpha * math.log(y)
        + alpha * j * math.log(p - 1)
        - j * (1 - alpha) * math.log(phi)
        - j * math.log(2 - p)
        - special.gammaln(j + 1)
        - special.gammaln(-j * alpha)
    )
    log_a = special.logsumexp(log_w) - math.log(y)
    expo = (y * mu ** (1 - p) / (1 - p) - mu ** (2 - p) / (2 - p)) / phi
    return math.exp(log_a + expo)


@pytest.mark.parametrize(("p", "phi", "mu"), [(1.5, 40.0, 900.0), (1.2, 5.0, 300.0)])
def test_tweedie_density_matches_dunn_smyth(p: float, phi: float, mu: float) -> None:
    d = dists.tweedie_cpg(np.array([mu]), p, phi)
    for y in (50.0, 400.0, 3000.0, 20000.0):
        mine = math.exp(d.positive.logpdf(np.array([y]))[0]) * (1 - d.p0[0])
        assert mine == pytest.approx(_dunn_smyth_density(y, mu, phi, p), rel=1e-6)
    # Tweedie facts: P0, mean, variance
    lam = mu ** (2 - p) / (phi * (2 - p))
    assert d.p0[0] == pytest.approx(math.exp(-lam), rel=1e-12)
    assert d.mean()[0] == pytest.approx(mu, rel=1e-10)
    assert d.variance()[0] == pytest.approx(phi * mu**p, rel=1e-8)


def test_tweedie_simulation_agrees_with_closed_forms() -> None:
    rng = np.random.default_rng(5)
    mu, p, phi = 800.0, 1.4, 25.0
    d = dists.tweedie_cpg(np.array([mu]), p, phi)
    # independent direct simulation of N ~ Poisson, Y = sum of Gamma jumps
    lam = mu ** (2 - p) / (phi * (2 - p))
    alpha, gam = (2 - p) / (p - 1), phi * (p - 1) * mu ** (p - 1)
    n = rng.poisson(lam, 300_000)
    sim = np.where(n > 0, rng.gamma(np.maximum(n, 1) * alpha, gam), 0.0)
    assert sim.mean() == pytest.approx(mu, rel=0.01)
    assert sim.var() == pytest.approx(phi * mu**p, rel=0.03)
    assert (sim == 0).mean() == pytest.approx(d.p0[0], abs=0.004)
    for u in (0.5, 0.8, 0.95, 0.99):
        assert d.quantile(np.array([u]))[0] == pytest.approx(
            np.quantile(sim, u, method="inverted_cdf"), rel=0.03, abs=2.0
        )
    # the package's own sampler agrees as well
    own = d.sample(np.random.default_rng(9), 300_000)[0]
    assert own.mean() == pytest.approx(mu, rel=0.01)
    assert (own == 0).mean() == pytest.approx(d.p0[0], abs=0.004)


# ----------------------------------------------------------------- normalization
@pytest.mark.parametrize("name", list(_all_models()))
def test_cdf_monotone_normalized_and_density_integrates(name: str) -> None:
    d = _all_models()[name]
    ys = np.linspace(0.0, 400000.0, 400)
    for i in range(d.n):
        r = _row(d, i)
        cdfs = np.array([r.cdf(np.array([y]))[0] for y in ys])
        assert np.all(np.diff(cdfs) >= -1e-12)
        assert cdfs[0] == pytest.approx(r.p0[0], abs=1e-12)
        assert cdfs[-1] <= 1.0 + 1e-12
    for i in range(d.n):
        r = _row(d, i)
        zero_mass = math.exp(-r.log_score(np.array([0.0]))[0])
        assert zero_mass == pytest.approx(max(r.p0[0], dists.PROB_FLOOR), rel=1e-9)
        lo, hi = 0.2 * MU[i], 3.0 * MU[i]
        area, _ = integrate.quad(
            lambda y, r=r: math.exp(-r.log_score(np.array([y]))[0]), lo, hi
        )
        delta = r.cdf(np.array([hi]))[0] - r.cdf(np.array([lo]))[0]
        assert area == pytest.approx(delta, rel=1e-6)  # density consistent with CDF


# ---------------------------------------------------------------------- CRPS
def _numeric_crps(r: dists.MixedDistribution, y: float) -> float:
    def f(x: float) -> float:
        return (r.cdf(np.array([x]))[0] - (1.0 if x >= y else 0.0)) ** 2

    mean = float(r.mean()[0])
    sd = float(np.sqrt(r.variance()[0]))
    upper = max(mean + 80 * sd, y * 3 + 1.0, 1.0)
    a, _ = integrate.quad(f, 0, y, limit=400, epsabs=1e-9, epsrel=1e-10)
    b, _ = integrate.quad(f, y, upper, limit=800, epsabs=1e-9, epsrel=1e-10)
    return a + b


@pytest.mark.parametrize("name", list(_all_models()))
def test_closed_form_crps_matches_quadrature(name: str) -> None:
    d = _all_models()[name]
    for i in (0, 1, 2):
        r = _row(d, i)
        for y in (0.0, 0.3 * MU[i], 2.0 * MU[i], 12.0 * MU[i]):
            got = r.crps(np.array([y]))[0]
            ref = _numeric_crps(r, y)
            assert got == pytest.approx(ref, rel=2e-5, abs=1e-5), (name, i, y)


def test_crps_is_proper_in_the_expected_sense() -> None:
    """Expected CRPS under the true law is smaller than under a shifted law."""
    rng = np.random.default_rng(1)
    truth = dists.tweedie_cpg(np.array([700.0]), 1.5, 30.0)
    y = truth.sample(rng, 40_000)[0]
    t = dists.tweedie_cpg(np.full(y.size, 700.0), 1.5, 30.0)
    wrong_scale = dists.tweedie_cpg(np.full(y.size, 1400.0), 1.5, 30.0)
    wrong_disp = dists.tweedie_cpg(np.full(y.size, 700.0), 1.5, 600.0)
    s_true = t.crps(y).mean()
    assert s_true < wrong_scale.crps(y).mean()
    assert s_true < wrong_disp.crps(y).mean()
    # log score is also proper
    assert t.log_score(y).mean() < wrong_scale.log_score(y).mean()


def test_log_score_uses_mixed_measure_for_zero_and_positive() -> None:
    d = dists.two_part_gamma(np.array([0.3]), np.array([1000.0]), 2.0)
    assert d.log_score(np.array([0.0]))[0] == pytest.approx(-math.log(0.7))
    pdf = stats.gamma(a=0.5, scale=2000.0).pdf(500.0)
    assert d.log_score(np.array([500.0]))[0] == pytest.approx(
        -(math.log(0.3) + math.log(pdf))
    )
    # a certain-zero prediction never produces an infinite score
    sure = dists.two_part_gamma(np.array([0.0]), np.array([1000.0]), 2.0)
    assert np.isfinite(sure.log_score(np.array([0.0]))[0])


# --------------------------------------------------------------------- quantiles
@pytest.mark.parametrize("name", list(_all_models()))
def test_quantile_inverts_cdf_with_atom_at_zero(name: str) -> None:
    d = _all_models()[name]
    for u in (0.05, 0.25, 0.5, 0.9, 0.99):
        q = d.quantile(np.full(d.n, u))
        assert np.all(q >= 0)
        f = d.cdf(q)
        assert np.all(f >= u - 1e-9)  # lower-quantile convention: F(Q(u)) >= u
        pos = q > 0
        assert np.allclose(f[pos], u, atol=1e-8)
        # points just below Q have F < u
        below = np.where(pos, q * (1 - 1e-6), 0.0)
        assert np.all(d.cdf(below)[pos] < u + 1e-9)
    mono = np.array([d.quantile(np.full(d.n, u)) for u in (0.05, 0.5, 0.95, 0.99)])
    assert np.all(np.diff(mono, axis=0) >= 0)
    assert np.all(d.quantile(np.full(d.n, 0.05))[d.p0 >= 0.05] == 0.0)


# ----------------------------------------------------------- tails and functionals
@pytest.mark.parametrize("name", ["gamma", "lognormal", "tweedie"])
def test_expected_shortfall_matches_integrated_quantile(name: str) -> None:
    d = _all_models()[name]
    for a in (0.9, 0.95, 0.99):
        es = d.expected_shortfall(a)
        for i in (0, 2):
            r = _row(d, i)
            ref, _ = integrate.quad(
                lambda u, r=r: r.quantile(np.array([u]))[0],
                a,
                1.0 - 1e-13,
                limit=400,
                epsabs=1e-7,
                epsrel=1e-9,
            )
            assert es[i] == pytest.approx(ref / (1 - a), rel=2e-5, abs=1e-3)
        assert np.all(es >= d.quantile(np.full(d.n, a)) - 1e-6)


@pytest.mark.parametrize("name", ["gamma", "lognormal", "tweedie"])
def test_expected_excess_and_exceedance_match_survival_integral(name: str) -> None:
    d = _all_models()[name]
    t = 3000.0
    for i in range(d.n):
        r = _row(d, i)
        upper = float(r.mean()[0] + 80 * np.sqrt(r.variance()[0])) + t
        ref, _ = integrate.quad(
            lambda x, r=r: 1.0 - r.cdf(np.array([x]))[0],
            t,
            upper,
            limit=800,
            epsabs=1e-9,
        )
        assert d.expected_excess(np.full(d.n, t))[i] == pytest.approx(
            ref, rel=1e-5, abs=1e-6
        )
        assert d.exceed_prob(np.full(d.n, t))[i] == pytest.approx(
            1 - r.cdf(np.array([t]))[0]
        )
    # excess at zero equals the mean; exceedance of a negative threshold is certain
    assert np.allclose(d.expected_excess(np.zeros(d.n)), d.mean())
    assert np.allclose(d.exceed_prob(np.full(d.n, -1.0)), 1.0)


def test_mean_identity_for_two_part_models() -> None:
    d = dists.two_part_gamma(P_POS, MU, 1.2)
    assert np.allclose(d.mean(), P_POS * MU)  # E[Y|X] = P(Y>0) E[Y|Y>0]
    sample = d.sample(np.random.default_rng(3), 200_000)
    assert np.allclose(sample.mean(axis=1), d.mean(), rtol=0.05)
    assert np.allclose((sample > 0).mean(axis=1), P_POS, atol=0.01)


# ------------------------------------------------------------ extreme values
def test_extreme_parameters_remain_finite_and_valid() -> None:
    tiny = dists.tweedie_cpg(np.array([1e-3, 1.0, 1e6, 1e7]), 1.5, 40.0)
    assert np.all(np.isfinite(tiny.mean())) and np.all(np.isfinite(tiny.variance()))
    assert tiny.p0[0] > 0.99 and tiny.p0[-1] < 1e-6
    y = np.array([0.0, 0.0, 1e6, 1e7])
    assert np.all(np.isfinite(tiny.crps(y))) and np.all(tiny.crps(y) >= 0)
    assert np.all(np.isfinite(tiny.quantile(np.full(4, 0.99))))
    sure_zero = dists.two_part_gamma(np.array([0.0, 1.0]), np.array([10.0, 10.0]), 1.0)
    q = sure_zero.quantile(np.array([0.5, 0.5]))
    assert q[0] == 0.0 and q[1] == pytest.approx(10.0 * math.log(2.0), rel=1e-9)
    assert sure_zero.cdf(np.array([0.0, 0.0]))[0] == 1.0


def test_too_many_poisson_terms_fails_instead_of_truncating_silently() -> None:
    # lambda = mu^0.9 / (8 * 0.9) is about 1,500 for the largest mean: beyond the cap
    with pytest.raises(dists.DistributionError, match="terms"):
        dists.tweedie_cpg(MU, 1.1, 8.0)
    # and the term count adapts to lambda (few terms when lambda is small)
    assert dists.poisson_terms(np.array([0.05])) < 15
    assert dists.poisson_terms(np.array([20.0])) < 90


def test_invalid_parameters_are_rejected() -> None:
    with pytest.raises(dists.DistributionError):
        dists.tweedie_cpg(np.array([10.0]), 2.0, 5.0)
    with pytest.raises(dists.DistributionError):
        dists.tweedie_cpg(np.array([10.0]), 1.5, -1.0)
    with pytest.raises(dists.DistributionError):
        dists.tweedie_cpg(np.array([-10.0]), 1.5, 5.0)
    with pytest.raises(dists.DistributionError):
        dists.two_part_gamma(np.array([0.5]), np.array([10.0]), float("nan"))
    with pytest.raises(dists.DistributionError):
        dists.two_part_lognormal(np.array([0.5]), np.array([1.0]), 0.0)
    d = dists.two_part_gamma(np.array([0.5]), np.array([10.0]), 1.0)
    with pytest.raises(dists.DistributionError):
        d.quantile(np.array([1.0]))
    with pytest.raises(dists.DistributionError):
        d.crps(np.array([-1.0]))


# ------------------------------------------------------------------ quantile sets
def test_quantile_set_repairs_crossing_and_refuses_the_tails() -> None:
    levels = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
    raw = np.array(
        [[10, 5, 30, 20, 100, 400, 350, 900], [-5, 0, 0, 10, 50, 80, 120, 300]], float
    )
    q = dists.QuantileSet(levels, raw)
    assert q.n_crossing_rows == 1
    assert np.all(np.diff(q.values, axis=1) >= 0) and np.all(q.values >= 0)
    assert q.at_level(0.5)[1] == pytest.approx(10.0)
    assert q.quantile(0.375)[1] == pytest.approx(5.0)  # linear in the level
    with pytest.raises(dists.IncompleteDistributionError):
        q.quantile(0.999)
    with pytest.raises(dists.IncompleteDistributionError):
        q.quantile(0.01)
    with pytest.raises(dists.IncompleteDistributionError):
        q.cdf(np.array([1.0]))
    with pytest.raises(dists.IncompleteDistributionError):
        q.mean()
    with pytest.raises(dists.IncompleteDistributionError):
        q.at_level(0.975)

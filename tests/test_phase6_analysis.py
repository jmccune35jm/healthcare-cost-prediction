"""Phase 6 anchoring evaluation, household dependence estimation, refit and composition
sensitivities, anchoring construction (synthetic data only)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from healthcare_cost.financial_risk import (
    anchor_validation,
    anchoring,
    dependence,
    population,
    refit,
    spec,
)
from healthcare_cost.financial_risk.inputs import OutOfFold
from healthcare_cost.financial_risk.marginals import TwoPartMarginals
from healthcare_cost.modeling import runner
from healthcare_cost.uncertainty import dists
from phase4a_helpers import load_registry, small_data


def _synthetic_oof(
    *, rho: float, n_hh: int = 1600, bias: float = 1.0, seed: int = 5
) -> OutOfFold:
    """Two folds of persons drawn from the model's own distribution with household
    dependence; ``bias`` rescales the OLS/ridge targets away from the model mean."""
    rng = np.random.default_rng(seed)
    sizes = rng.choice([1, 2, 3, 4], size=n_hh, p=[0.25, 0.35, 0.25, 0.15])
    hh = np.repeat(np.arange(n_hh), sizes)
    n = hh.size
    p = rng.uniform(0.6, 0.95, n)
    m = rng.normal(7.0, 0.7, n)
    d2 = TwoPartMarginals(dists.two_part_lognormal(p, m, 1.2), "lognormal")
    d1 = TwoPartMarginals(dists.two_part_gamma(p, np.exp(m + 0.3), 3.0), "gamma")
    f = rng.standard_normal(n_hh)
    z = math.sqrt(rho) * f[hh] + math.sqrt(1 - rho) * rng.standard_normal(n)
    from scipy import special

    y = d2.ppf_matrix(special.ndtr(z)[:, None])[:, 0]
    folds = []
    half = int(np.searchsorted(hh, n_hh // 2))
    for lo, hi in ((0, half), (half, n)):
        idx = np.arange(lo, hi)
        folds.append(
            {
                "outer": len(folds),
                "rows": idx,
                "y": y[idx],
                "household": np.array([f"H{h:05d}" for h in hh[idx]]),
                "D1_two_part_gamma": d1.subset(idx),
                "D2_two_part_lognormal": d2.subset(idx),
                "target_ols": d2.subset(idx).mean() * bias,
                "target_ridge": d2.subset(idx).mean() * bias * 1.02,
            }
        )
    return OutOfFold(folds=folds, n=n)


# ------------------------------------------------------------------ anchoring
def test_anchoring_to_own_means_changes_nothing_material() -> None:
    oof = _synthetic_oof(rho=0.0, n_hh=400)
    res = anchor_validation.evaluate_anchoring(oof, bootstrap_draws=40)
    d2 = res["families"]["D2"]
    for name in ("ols", "ridge"):
        a = d2["anchored"][name]
        assert a["anchoring_report"]["anchoring_reliable"]
        assert a["anchoring_report"]["max_relative_mean_error"] < 1e-9
        crit = a["assessment"]["criteria"]
        assert abs(crit["AC1_crps"]["relative_change"]) < 0.03
        assert a["assessment"]["primary_distribution_unchanged"].startswith("D2 native")
        lo, hi = a["relative_crps_uncertainty"]["relative_crps_change_interval_95"]
        assert lo <= a["relative_crps_uncertainty"]["relative_crps_change_point"] <= hi
    assert d2["native"]["n_persons"] == oof.n


def test_assessment_never_promotes_and_flags_failures() -> None:
    oof = _synthetic_oof(rho=0.0, n_hh=300, bias=0.3)  # targets far from the truth
    res = anchor_validation.evaluate_anchoring(oof, bootstrap_draws=20)
    a = res["families"]["D2"]["anchored"]["ols"]["assessment"]
    assert not a["all_passed"]
    assert a["outcome"] == "retained as a model-risk sensitivity only"
    for fam in res["families"].values():
        for v in fam["anchored"].values():
            outcome = v["assessment"]["outcome"]
            assert outcome in (
                "retained as a model-risk sensitivity only",
                "eligible for human promotion review (not promoted)",
            )


def test_assess_arithmetic_on_known_metrics() -> None:
    base = {
        "mean_crps": 100.0,
        "coverage": {"0.90": 0.90},
        "rmse_mean": 50.0,
        "mean_p_positive": 0.86,
        "observed_share_positive": 0.86,
        "excess": {
            "50000": {"observed_over_expected": 0.8},
            "100000": {"observed_over_expected": 0.6},
        },
    }
    better = dict(base, mean_crps=101.0, rmse_mean=48.0)
    out = anchor_validation.assess(base, better)
    assert out["all_passed"]
    worse = dict(base, mean_crps=103.0)
    assert not anchor_validation.assess(base, worse)["criteria"]["AC1_crps"]["passed"]
    bad_zero = dict(base, mean_p_positive=0.9)
    assert not anchor_validation.assess(base, bad_zero)["criteria"]["AC4_zero_mass"][
        "passed"
    ]
    bad_excess = dict(
        base,
        excess={
            "50000": {"observed_over_expected": 0.4},
            "100000": {"observed_over_expected": 0.6},
        },
    )
    assert not anchor_validation.assess(base, bad_excess)["criteria"]["AC5_excess"][
        "passed"
    ]


def test_person_metrics_and_pooling() -> None:
    oof = _synthetic_oof(rho=0.0, n_hh=200)
    f = oof.folds[0]
    m = anchor_validation.person_metrics(f["D2_two_part_lognormal"], f["y"])
    assert m["crps"].shape == f["y"].shape
    assert np.all(m["crps"] >= 0)
    assert set(spec.ANCHOR_INTERVAL_LEVELS) == {0.5, 0.8, 0.9, 0.95}
    pooled = anchor_validation.pooled([m], f["y"], f["household"])
    assert pooled["n_persons"] == f["y"].size
    assert 0.5 < pooled["coverage"]["0.90"] <= 1.0


# ----------------------------------------------------------------- dependence
def test_dependence_estimate_recovers_household_correlation() -> None:
    oof = _synthetic_oof(rho=0.35, n_hh=2500, seed=9)
    res = anchor_validation.estimate_household_dependence(oof)
    e = res["estimates"]["D2"]
    assert e["supported"]
    assert (
        abs(e["estimate"] - 0.35 * 0.8) < 0.1
    )  # attenuated by zero atoms, not inflated
    assert res["latent_correlation_used"] == pytest.approx(e["estimate"])
    assert res["positive_definite_for_all_household_sizes"]
    assert "attenuat" in res["note"]


def test_dependence_unsupported_falls_back_to_labelled_value() -> None:
    oof = _synthetic_oof(rho=0.0, n_hh=60, seed=2)  # too few multi-member households
    res = anchor_validation.estimate_household_dependence(oof)
    assert not res["estimates"]["D2"]["supported"]
    assert res["latent_correlation_used"] == spec.UNSUPPORTED_FALLBACK_RHO
    assert "fallback" in res["source"]


def test_dependence_helpers() -> None:
    sizes = np.array([1, 2, 3, 5])
    assert dependence.is_positive_definite(sizes, 0.9)
    assert not dependence.is_positive_definite(np.array([3]), 1.0)
    z = np.array([1.0, 1.0, -1.0, -1.0])
    assert dependence.intraclass_correlation(
        z, np.array([0, 0, 1, 1])
    ) == pytest.approx(1.0)
    assert dependence.intraclass_correlation(z, np.array([0, 1, 2, 3])) is None
    lo, hi = dependence.equicorrelation_eigenvalues(np.array([4]), 0.5)
    assert lo == pytest.approx(0.5) and hi == pytest.approx(2.5)


# ---------------------------------------------------------------------- refit
@pytest.fixture(scope="module")
def tiny():  # type: ignore[no-untyped-def]
    data = small_data((120, 140), seed=33)
    cols = runner.policy_columns(load_registry(), "primary")
    pool = population.HouseholdPool(data.household)
    return data, cols, pool


def test_household_resample_keeps_households_whole(tiny) -> None:  # type: ignore[no-untyped-def]
    data, _cols, pool = tiny
    rows = refit.resample_households(pool, 3)
    assert np.array_equal(rows, refit.resample_households(pool, 3))
    assert not np.array_equal(rows, refit.resample_households(pool, 4))
    hh = data.household[rows]
    keys, counts = np.unique(hh, return_counts=True)
    full = {k: int(np.sum(data.household == k)) for k in keys[:30]}
    # every drawn household appears a whole multiple of its size
    for k, c in list(zip(keys, counts, strict=True))[:30]:
        assert c % full[k] == 0


def test_refit_d2_produces_a_valid_distribution(tiny) -> None:  # type: ignore[no-untyped-def]
    data, cols, pool = tiny
    marg = refit.refit_d2(data, cols, pool, c_value=1.0, alpha=10.0, refit=0)
    assert marg.n == data.n
    assert np.all(np.isfinite(marg.mean())) and np.all(marg.mean() >= 0)
    rec = refit.parameter_refit_record(data, cols, pool, 1.0, 10.0, 1)
    assert not rec["failed"]
    assert set(rec["populations"]) == {"1000", "5000"} or set(rec["populations"]) == {
        str(n) for n in refit.PARAMETER_SIZES
    }
    again = refit.parameter_refit_record(data, cols, pool, 1.0, 10.0, 1)
    assert again == rec  # deterministic


def test_parameter_summary_and_composition(tiny) -> None:  # type: ignore[no-untyped-def]
    data, cols, pool = tiny
    recs = [
        refit.parameter_refit_record(data, cols, pool, 1.0, 10.0, k) for k in range(6)
    ]
    ref = recs[0]["populations"]
    out = refit.summarize_parameter_refits(recs, ref)
    assert out["refits_completed"] == 6
    assert "design-based" in out["status"]
    few = refit.summarize_parameter_refits(recs[:2], ref)
    assert "fewer than 5" in few["note"]
    m1 = refit.refit_d2(data, cols, pool, 1.0, 10.0, 0)
    comp = [refit.composition_record({"D2": m1}, pool, 100, r) for r in range(8)]
    s = refit.summarize_composition(comp)
    sz = s["sizes"]["100"]
    assert sz["n_compositions"] == 8
    assert (
        "not combined" in s["status"]
        or "never" in s["status"]
        or "separate" in s["status"]
    )
    per = sz["models"]["D2"]["mean_per_person"]
    assert per["sd"] >= 0 and per["percentile_2.5"] <= per["percentile_97.5"]


def test_functionals_consistent_with_marginals() -> None:
    rng = np.random.default_rng(1)
    marg = TwoPartMarginals(
        dists.two_part_lognormal(rng.uniform(0.5, 0.9, 50), rng.normal(8, 1, 50), 1.2),
        "lognormal",
    )
    rows = np.arange(10, 30)
    f = refit.functionals(marg, rows)
    assert f["mean_total"] == pytest.approx(marg.mean()[rows].sum())
    assert f["sd_total_independent"] == pytest.approx(
        math.sqrt(marg.variance()[rows].sum())
    )
    assert f["expected_excess_50000"] == pytest.approx(
        marg.expected_excess(50000.0)[rows].sum()
    )
    assert f["mean_per_person"] == pytest.approx(f["mean_total"] / 20)


def test_anchor_zero_and_negative_targets_and_reports() -> None:
    p = np.full(6, 0.8)
    base = TwoPartMarginals(
        dists.two_part_lognormal(p, np.full(6, 7.0), 1.0), "lognormal"
    )
    target = np.array([0.0, -5.0, 100.0, 5000.0, np.nan, 1e6])
    anchored, rep = anchoring.anchor(base, target)
    assert anchored.dist.p0[0] == 1.0 and anchored.dist.p0[1] == 1.0
    assert anchored.mean()[2] == pytest.approx(100.0, rel=1e-9)
    assert anchored.mean()[3] == pytest.approx(5000.0, rel=1e-9)
    # NaN target keeps the native distribution and is counted
    assert anchored.mean()[4] == pytest.approx(base.mean()[4])
    assert rep["share_native_fallback"] == pytest.approx(1 / 6)
    assert rep["share_negative_raw_target_mean_changed"] == pytest.approx(1 / 6)
    assert not rep["anchoring_reliable"]
    with pytest.raises(ValueError):
        anchoring.anchor(base, target[:3])

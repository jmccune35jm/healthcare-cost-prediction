"""Calibration mappings, scoring rules, intervals, probabilities, baselines (synthetic)."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn import metrics as skm

from healthcare_cost.uncertainty import calibration, dists, scoring, spec


# -------------------------------------------------------------------- calibration
def _preds(scale: float = 1.0, n: int = 6000, seed: int = 1):  # type: ignore[no-untyped-def]
    rng = np.random.default_rng(seed)
    true_mean = rng.gamma(2.0, 1500.0, n)
    y = rng.gamma(1.0, true_mean) * (rng.random(n) > 0.1) / 0.9  # mean-correct
    return true_mean * scale, y, np.arange(n) % 3


def test_calibrators_are_nonnegative_and_fit_known_structure() -> None:
    p, y, _ = _preds(scale=2.0)
    mult = calibration.fit_calibrator(spec.CAL_MULTIPLICATIVE, p, y)
    assert mult.params["c"] == pytest.approx(y.sum() / p.sum())
    assert mult.params["c"] < 0.7  # recovers the 2x over-prediction
    aff = calibration.fit_calibrator(spec.CAL_AFFINE, p, y)
    assert aff.params["b"] >= 0
    iso = calibration.fit_calibrator(spec.CAL_ISOTONIC, p, y)
    grid = np.sort(p)[::50]
    assert np.all(np.diff(iso.apply(grid)) >= -1e-9)  # monotone
    for cal in (mult, aff, iso, calibration.fit_calibrator(spec.CAL_IDENTITY, p, y)):
        assert np.all(cal.apply(np.array([-5.0, 0.0, 1e9])) >= 0)


def test_multiplicative_with_zero_aggregate_is_flagged_not_silent() -> None:
    cal = calibration.fit_calibrator(spec.CAL_MULTIPLICATIVE, np.zeros(5), np.ones(5))
    assert cal.params["degenerate_zero_sum"] is True
    assert np.all(cal.apply(np.zeros(3)) == 0)


def test_negative_slope_is_replaced_by_a_constant_monotone_map() -> None:
    p = np.arange(100.0)
    y = 100.0 - p
    cal = calibration.fit_calibrator(spec.CAL_AFFINE, p, y)
    assert cal.params["b"] == 0 and cal.params["constant"]
    assert cal.apply(np.array([0.0, 99.0]))[0] == pytest.approx(y.mean())


def test_selection_keeps_identity_when_already_calibrated() -> None:
    p, y, fold = _preds(scale=1.0)
    chosen, scores = calibration.select_calibrator(p, y, fold)
    assert chosen == spec.CAL_IDENTITY
    assert set(scores) == set(spec.CAL_CANDIDATES)


def test_selection_replaces_identity_for_a_clearly_biased_predictor() -> None:
    p, y, fold = _preds(scale=2.5)
    chosen, scores = calibration.select_calibrator(p, y, fold)
    assert chosen != spec.CAL_IDENTITY
    assert (
        scores[chosen]["cv_mse"]
        < (1 - spec.CAL_IDENTITY_TOLERANCE) * scores[spec.CAL_IDENTITY]["cv_mse"]
    )


def test_calibrators_reject_nonfinite_inputs() -> None:
    with pytest.raises(calibration.CalibrationError):
        calibration.fit_calibrator(spec.CAL_AFFINE, np.array([1.0, np.nan]), np.ones(2))
    cal = calibration.fit_calibrator(spec.CAL_IDENTITY, np.ones(2), np.ones(2))
    with pytest.raises(calibration.CalibrationError):
        cal.apply(np.array([np.inf]))


# ---------------------------------------------------------------------- scoring
def test_pinball_matches_definition() -> None:
    y = np.array([0.0, 10.0, 5.0])
    q = np.array([2.0, 4.0, 5.0])
    assert np.allclose(scoring.pinball(y, q, 0.9), [0.1 * 2.0, 0.9 * 6.0, 0.0])
    # the true quantile minimizes expected pinball loss
    rng = np.random.default_rng(0)
    sample = rng.exponential(3.0, 20000)
    best = np.quantile(sample, 0.9)
    losses = [
        scoring.pinball(sample, np.full_like(sample, c), 0.9).mean()
        for c in (best * 0.5, best, best * 2)
    ]
    assert losses[1] == min(losses)


def test_interval_score_and_summary_match_formulas() -> None:
    y = np.array([1.0, 5.0, 12.0])
    lo, hi = np.array([2.0, 2.0, 2.0]), np.array([10.0, 10.0, 10.0])
    alpha = 0.1
    expected = (
        (hi - lo)
        + (2 / alpha) * np.array([1.0, 0.0, 0.0])
        + (2 / alpha) * np.array([0.0, 0.0, 2.0])
    )
    assert np.allclose(scoring.interval_score(y, lo, hi, alpha), expected)
    s = scoring.interval_summary(y, lo, hi, alpha)
    assert s["coverage"] == pytest.approx(1 / 3)
    assert s["lower_miss_rate"] == pytest.approx(1 / 3) and s[
        "upper_miss_rate"
    ] == pytest.approx(1 / 3)
    assert s["mean_width"] == 8.0


@pytest.mark.parametrize("level", spec.INTERVAL_LEVELS)
def test_correctly_specified_model_attains_nominal_coverage(level: float) -> None:
    rng = np.random.default_rng(3)
    n = 20_000
    mu = rng.gamma(2.0, 1500.0, n) + 50
    d = dists.tweedie_cpg(mu, 1.5, 30.0)
    y = d.sample(rng, 1)[:, 0]
    lo_u, hi_u = scoring.central_levels(level)
    lo, hi = d.quantile(np.full(n, lo_u)), d.quantile(np.full(n, hi_u))
    s = scoring.interval_summary(y, lo, hi, 1 - level)
    # the atom at zero makes inclusive coverage slightly conservative, never anti-conservative
    assert s["coverage"] >= level - 0.006
    assert s["coverage"] <= level + 0.05


def test_excess_calibration_is_one_for_the_true_model() -> None:
    rng = np.random.default_rng(4)
    n = 30_000
    mu = rng.gamma(2.0, 1500.0, n) + 50
    d = dists.tweedie_cpg(mu, 1.5, 30.0)
    y = d.sample(rng, 1)[:, 0]
    out = scoring.excess_calibration(
        y, d.quantile(np.full(n, 0.95)), d.expected_shortfall(0.95), 0.95
    )
    assert out["observed_over_expected_excess"] == pytest.approx(1.0, rel=0.08)
    assert out["exceedance_rate"] == pytest.approx(0.05, abs=0.006)


# ------------------------------------------------------------------- probabilities
def test_binary_scores_match_sklearn_and_suppress_small_event_counts() -> None:
    rng = np.random.default_rng(2)
    p = rng.beta(1, 15, 5000)
    e = (rng.random(5000) < p).astype(int)
    s = scoring.binary_scores(e, p)
    assert s["roc_auc"] == pytest.approx(skm.roc_auc_score(e, p))
    assert s["average_precision"] == pytest.approx(skm.average_precision_score(e, p))
    assert s["brier"] == pytest.approx(skm.brier_score_loss(e, p))
    assert s["log_loss"] == pytest.approx(skm.log_loss(e, p), rel=1e-9)
    sparse = np.zeros(5000, dtype=int)
    sparse[:5] = 1
    t = scoring.binary_scores(sparse, p)
    assert t["n_events"] is None and t["events_suppressed"]


def test_reliability_never_reports_small_cells() -> None:
    rng = np.random.default_rng(5)
    p = rng.beta(1, 80, 4000)
    e = (rng.random(4000) < p).astype(int)
    for g in scoring.reliability(e, p, bins=10):
        if not g.get("suppressed"):
            assert g["n"] >= scoring.MIN_CELL
    rows = [g for g in scoring.reliability(e, p, bins=10) if not g.get("suppressed")]
    n_tot = sum(g["n"] for g in rows)
    assert n_tot <= 4000
    # the merged groups have increasing predicted probability
    mp = [g["mean_predicted"] for g in rows]
    assert mp == sorted(mp)


def test_capacity_metrics_and_calibration_table() -> None:
    score = np.arange(100.0)
    event = (score >= 90).astype(int)
    rows = scoring.capacity_metrics(event, score, [0.05, 0.10])
    # 10 events < 11: every count-revealing quantity is suppressed
    assert rows[0]["precision"] is None and rows[1]["recall"] is None
    assert rows[1]["lift_over_prevalence"] is None
    big = np.arange(1000.0)
    ev = (big >= 900).astype(int)
    r = scoring.capacity_metrics(ev, big, [0.1])
    assert r[0]["precision"] == 1.0 and r[0]["recall"] == 1.0
    tab = scoring.calibration_table(np.ones(100), np.ones(100) * 2.0, groups=20)
    assert tab[0]["suppressed"]  # 5 persons per group < 11


# ---------------------------------------------------------------------- baselines
def test_empirical_crps_matches_brute_force() -> None:
    rng = np.random.default_rng(6)
    sample = rng.gamma(1.0, 1000.0, 300) * (rng.random(300) > 0.2)
    emp = scoring.EmpiricalDistribution(sample)
    ys = np.array([0.0, 50.0, 900.0, 10_000.0])
    for y, got in zip(ys, emp.crps(ys), strict=True):
        pair = np.abs(sample[:, None] - sample[None, :]).mean()
        ref = np.abs(sample - y).mean() - 0.5 * pair
        assert got == pytest.approx(ref, rel=1e-10)
    assert emp.quantile(0.5) == np.quantile(sample, 0.5, method="inverted_cdf")
    assert emp.exceed_prob(1000.0) == pytest.approx((sample > 1000.0).mean())


def test_grouped_empirical_uses_training_groups_only() -> None:
    y_tr = np.array([0.0, 0, 0, 100, 200, 300, 5000, 6000, 7000])
    grp = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    ge = scoring.GroupedEmpirical(y_tr, grp)
    assert ge.mean(np.array([0, 1, 2]))[2] == pytest.approx(6000.0)
    # an unseen group falls back to the pooled training distribution
    assert ge.mean(np.array([9]))[0] == pytest.approx(y_tr.mean())
    groups = scoring.fixed_dollar_group(
        np.array([0.0, 100.0, 1000.0, 5000.0, 2e4]), spec.PRIOR_YEAR_EDGES
    )
    assert groups.tolist() == [0, 1, 2, 3, 4]


def test_household_bootstrap_is_deterministic_and_covers_the_mean() -> None:
    rng = np.random.default_rng(8)
    hh = np.repeat(np.arange(500), 3)
    a = rng.normal(0.2, 1.0, hh.size)
    b = np.zeros(hh.size)
    r1 = scoring.household_bootstrap_difference(a, b, hh, draws=200, seed=1)
    r2 = scoring.household_bootstrap_difference(a, b, hh, draws=200, seed=1)
    assert r1 == r2
    assert r1["ci_lower_2.5"] < r1["mean_difference"] < r1["ci_upper_97.5"]


def test_mean_metrics_report_calibration_regression() -> None:
    y = np.array([0.0, 10.0, 20.0, 30.0])
    m = scoring.mean_metrics(y, y * 2)
    assert m["aggregate_ratio_pred_over_obs"] == pytest.approx(2.0)
    assert m["calibration_slope"] == pytest.approx(0.5)
    assert m["rmse"] == pytest.approx(np.sqrt(np.mean(y**2)))

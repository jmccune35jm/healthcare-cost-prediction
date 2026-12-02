"""Phase 2D: candidate PSU-level inference, simulation truth and MC diagnostics.

Synthetic data only.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from healthcare_cost.inference import amendment_methods as am
from healthcare_cost.inference import amendment_sim as sim
from healthcare_cost.inference import amendment_validation as val
from healthcare_cost.inference.lonely_psu import LonelyPsuError, design_variance
from healthcare_cost.inference.multiplicity import holm_adjust


def _structure(sizes: list[int], persons_per_psu: int = 5):
    """Strata with the given PSU counts; ``persons_per_psu`` persons per PSU."""
    stratum, psu = [], []
    next_psu = 0
    for h, n_psu in enumerate(sizes):
        for _ in range(n_psu):
            stratum += [h] * persons_per_psu
            psu += [next_psu] * persons_per_psu
            next_psu += 1
    return np.array(stratum), np.array(psu)


# ------------------------------------------------------------ special functions
def test_student_t_sf_known_values() -> None:
    assert am.student_t_sf(1.0, 1) == pytest.approx(0.25, abs=1e-12)
    for t in (0.5, 1.0, 2.0, 4.0):
        assert am.student_t_sf(t, 2) == pytest.approx(
            0.5 * (1 - t / math.sqrt(2 + t * t)), abs=1e-12
        )
    assert am.student_t_sf(0.0, 7) == pytest.approx(0.5)
    assert am.student_t_sf(1.644854, 1e6) == pytest.approx(0.05, abs=2e-6)
    assert am.student_t_sf(2.228139, 10) == pytest.approx(0.025, abs=1e-6)
    assert am.student_t_sf(-1.3, 9) == pytest.approx(1 - am.student_t_sf(1.3, 9))
    assert am.student_t_sf(math.inf, 5) == 0.0
    assert am.student_t_sf(-math.inf, 5) == 1.0
    for bad_df in (0, -1, math.inf, math.nan):
        with pytest.raises(ValueError):
            am.student_t_sf(1.0, bad_df)
    with pytest.raises(ValueError):
        am.student_t_sf(math.nan, 3)


def test_incomplete_beta_identities() -> None:
    assert am.regularized_incomplete_beta(1, 1, 0.37) == pytest.approx(0.37)
    assert am.regularized_incomplete_beta(3, 3, 0.5) == pytest.approx(0.5)
    assert am.regularized_incomplete_beta(2, 5, 0.0) == 0.0
    assert am.regularized_incomplete_beta(2, 5, 1.0) == 1.0
    assert am.regularized_incomplete_beta(2, 5, 0.3) + am.regularized_incomplete_beta(
        5, 2, 0.7
    ) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        am.regularized_incomplete_beta(0, 1, 0.5)
    with pytest.raises(ValueError):
        am.regularized_incomplete_beta(1, 1, 1.5)


# --------------------------------------------------------------------- structure
def test_structure_counts_strata_psus_and_df() -> None:
    stratum, psu = _structure([2, 3, 4])
    s = am.build_structure(stratum, psu)
    assert (s.n_psus, s.n_strata, s.design_df) == (9, 3, 6)
    assert s.n_psu_in_stratum.tolist() == [2, 3, 4]
    assert s.lonely_scale == 1.0 and s.n_lonely == 0
    assert s.psu_of_person.max() == 8


def test_lonely_strata_use_the_average_rule_inflation() -> None:
    stratum, psu = _structure([1, 3, 3, 3])
    s = am.build_structure(stratum, psu)
    assert s.n_lonely == 1
    assert s.lonely_scale == pytest.approx(4 / 3)
    stratum, psu = _structure([1, 1])
    with pytest.raises(LonelyPsuError):
        am.build_structure(stratum, psu)


def test_shared_psu_cells_across_panels_are_one_cluster() -> None:
    # the same (stratum, psu) label appearing in two panels is one PSU
    stratum = np.array(["S1", "S1", "S1", "S1", "S2", "S2", "S2", "S2"])
    psu = np.array(["U1", "U1", "U2", "U2", "U1", "U1", "U2", "U2"])
    s = am.build_structure(stratum, psu)
    assert s.n_psus == 4 and s.n_strata == 2
    # a PSU label recurring in a different stratum is a different cell
    assert s.psu_of_person[0] == s.psu_of_person[1] != s.psu_of_person[4]
    with pytest.raises(ValueError):
        am.build_structure(stratum[:3], psu)


def test_variance_matches_the_frozen_lonely_psu_module() -> None:
    stratum, psu = _structure([1, 2, 3, 4, 2])
    s = am.build_structure(stratum, psu)
    rng = np.random.default_rng(3)
    z = rng.standard_normal(s.n_psus)
    mine = float(am.stratified_sum_of_squares(z, s))
    ref = design_variance(
        z,
        np.ones(s.n_psus),
        [str(x) for x in s.stratum_of_psu],
        [str(i) for i in range(s.n_psus)],
        rule="average",
    ).variance
    assert mine == pytest.approx(ref, rel=1e-12)
    # replicate axis: each row equals the single-vector result
    matrix = rng.standard_normal((4, s.n_psus))
    rows = am.stratified_sum_of_squares(matrix, s)
    assert rows[2] == pytest.approx(float(am.stratified_sum_of_squares(matrix[2], s)))


# --------------------------------------------------------------- statistic builders
def test_mse_totals_sign_and_denominator() -> None:
    stratum, psu = _structure([2, 2])
    s = am.build_structure(stratum, psu)
    y = np.arange(20.0)
    good, bad = y.copy(), y + 3.0
    n_c, d_c = am.mse_difference_totals(s, y, bad, good)  # comparator worse
    assert n_c.sum() / d_c.sum() == pytest.approx(9.0)
    assert d_c.tolist() == [5.0] * 4
    n_c2, _ = am.mse_difference_totals(s, y, good, bad)
    assert n_c2.sum() == pytest.approx(-n_c.sum())


def test_capture_totals_use_ceil_capacity_ties_and_nonnegative_outcomes() -> None:
    stratum, psu = _structure([2, 2], persons_per_psu=5)  # n = 20, k = ceil(1) = 1
    s = am.build_structure(stratum, psu)
    y = np.arange(20.0)
    model = y.copy()  # picks the largest outcome (index 19)
    hist = np.zeros(20)  # all tied: ascending index, so index 0 is picked
    n_c, d_c = am.capture_difference_totals(s, y, hist, model)
    assert d_c.sum() == pytest.approx(y.sum())
    assert n_c.sum() == pytest.approx(19.0 - 0.0)
    # 21 persons: k = ceil(1.05) = 2
    stratum21 = np.r_[stratum, [1]]
    psu21 = np.r_[psu, [3]]
    s21 = am.build_structure(stratum21, psu21)
    member = am.top_k_membership(np.arange(21.0), am.CAPACITY_FRACTION)
    assert member.sum() == 2 and member[20] == member[19] == 1
    with pytest.raises(ValueError):
        am.capture_difference_totals(s21, -np.ones(21), np.zeros(21), np.zeros(21))


# ------------------------------------------------------------------------ the tests
def _null_p(method: str, seed: int, n_rep: int = 199) -> float:
    rng = np.random.default_rng(seed)
    stratum, psu = _structure([3] * 30, persons_per_psu=12)
    s = am.build_structure(stratum, psu)
    d = rng.standard_normal(stratum.size) * 2.0
    n_c = am.psu_totals(s, d)
    d_c = am.psu_totals(s, np.ones(d.size))
    return am.p_values_for(
        n_c, d_c, s, n_replicates=n_rep, seed=seed, methods=(method,)
    )[method]


@pytest.mark.parametrize("method", am.METHODS)
def test_null_p_values_are_roughly_uniform_and_deterministic(method: str) -> None:
    ps = np.array([_null_p(method, seed) for seed in range(120)])
    assert ps.min() > 0.0 and ps.max() <= 1.0
    assert 0.35 < ps.mean() < 0.65  # uniform has mean 0.5
    assert np.mean(ps <= 0.10) < 0.20
    assert _null_p(method, 5) == _null_p(method, 5)


@pytest.mark.parametrize("method", am.METHODS)
def test_clear_effect_rejects_and_reversed_effect_does_not(method: str) -> None:
    rng = np.random.default_rng(1)
    stratum, psu = _structure([3] * 30, persons_per_psu=12)
    s = am.build_structure(stratum, psu)
    d = rng.standard_normal(stratum.size) + 0.8
    n_c, d_c = am.psu_totals(s, d), am.psu_totals(s, np.ones(d.size))
    kw = {"n_replicates": 399, "seed": 2, "methods": (method,)}
    assert am.p_values_for(n_c, d_c, s, **kw)[method] < 0.01
    assert am.p_values_for(-n_c, d_c, s, **kw)[method] > 0.95


def test_null_centering_of_the_rao_wu_variants() -> None:
    # the mean-centered reference removes the bootstrap bias of the ratio
    # statistic; the observed-centered one does not.  With skewed PSU totals
    # the two p-values must differ, and both stay valid probabilities.
    rng = np.random.default_rng(8)
    stratum, psu = _structure([3] * 20, persons_per_psu=4)
    s = am.build_structure(stratum, psu)
    d = rng.lognormal(0, 1.5, stratum.size) - np.exp(1.5**2 / 2)
    n_c, d_c = am.psu_totals(s, d), am.psu_totals(s, np.ones(d.size))
    p = am.p_values_for(
        n_c, d_c, s, n_replicates=999, seed=4, methods=("rw_obs", "rw_mean")
    )
    assert p["rw_obs"] != p["rw_mean"]
    assert all(0 < v <= 1 for v in p.values())
    with pytest.raises(ValueError):
        am.p_rao_wu(n_c, d_c, s, 50, 1, center="median")
    with pytest.raises(ValueError):
        am.p_values_for(n_c, d_c, s, n_replicates=50, seed=1, methods=("nope",))


def test_wild_restricted_null_distribution_is_symmetric_and_centered() -> None:
    rng = np.random.default_rng(2)
    stratum, psu = _structure([4] * 25, persons_per_psu=6)
    s = am.build_structure(stratum, psu)
    d = rng.standard_normal(stratum.size)
    n_c, d_c = am.psu_totals(s, d), am.psu_totals(s, np.ones(d.size))
    centered = am._null_scores(n_c, d_c, s)
    # centering within strata: the stratum sums of the null scores are zero
    assert np.add.reduceat(centered, s.starts) == pytest.approx(0.0, abs=1e-12)
    v = rng.integers(0, 2, size=(4000, s.n_psus)) * 2.0 - 1.0
    assert abs((v @ centered).mean()) < 4 * (v @ centered).std() / math.sqrt(4000)


def test_studentization_and_lonely_inflation_are_applied() -> None:
    rng = np.random.default_rng(4)
    stratum, psu = _structure([1] + [3] * 20, persons_per_psu=5)
    s = am.build_structure(stratum, psu)
    assert s.lonely_scale > 1
    d = rng.standard_normal(stratum.size) + 0.3
    n_c, d_c = am.psu_totals(s, d), am.psu_totals(s, np.ones(d.size))
    p = am.p_values_for(n_c, d_c, s, n_replicates=499, seed=9)
    assert set(p) == set(am.METHODS) and all(0 < v <= 1 for v in p.values())


# ------------------------------------------------------- Monte Carlo diagnostics
def test_wilson_interval_and_rate_summary() -> None:
    lo, hi = am.wilson_interval(0, 100)
    assert lo == pytest.approx(0.0, abs=1e-12)
    assert 0.03 < hi < 0.04
    lo, hi = am.wilson_interval(50, 100)
    assert (lo, hi) == pytest.approx((0.4038, 0.5962), abs=1e-3)
    summary = am.rate_summary([True] * 30 + [False] * 970)
    assert summary["rate"] == pytest.approx(0.03)
    assert summary["mc_se"] == pytest.approx(math.sqrt(0.03 * 0.97 / 1000))
    assert summary["wilson_low"] < 0.03 < summary["wilson_high"]
    for bad in ((5, 0), (-1, 5), (6, 5)):
        with pytest.raises(ValueError):
            am.wilson_interval(*bad)


def test_holm_rejections_agree_with_the_scalar_holm_adjustment() -> None:
    rng = np.random.default_rng(6)
    p = rng.uniform(0, 0.08, size=(300, 4))
    matrix = am.holm_rejections(p, 0.05)
    for row, rejected in zip(p, matrix, strict=True):
        adjusted = holm_adjust({f"H{j}": float(v) for j, v in enumerate(row)})
        assert [adjusted[f"H{j}"] <= 0.05 for j in range(4)] == rejected.tolist()
    with pytest.raises(ValueError):
        am.holm_rejections(np.array([[0.5, 1.5]]))
    with pytest.raises(ValueError):
        am.holm_rejections(np.array([0.5, 0.2]))


def test_familywise_error_of_independent_uniform_pvalues() -> None:
    rng = np.random.default_rng(7)
    p = rng.uniform(size=(40_000, 4))
    fwer = am.familywise_error(p, [True] * 4)
    # Holm with independent uniform p-values: FWER = 1 - (1 - alpha/m)^m-ish, < alpha
    assert 0.040 < fwer["rate"] < 0.052
    partial = am.familywise_error(p, [False, True, False, True])
    assert partial["rate"] < fwer["rate"] + 0.005
    assert fwer["wilson_low"] < fwer["rate"] < fwer["wilson_high"]
    with pytest.raises(ValueError):
        am.familywise_error(p, [False] * 4)
    with pytest.raises(ValueError):
        am.familywise_error(p, [True] * 3)


def test_holm_cannot_repair_anti_conservative_pvalues() -> None:
    # p-values that are uniform on [0, 0.2] (grossly anti-conservative) keep a
    # familywise rate far above 0.05 after Holm: correction is only as good as
    # the individual p-values.
    rng = np.random.default_rng(9)
    p = rng.uniform(0, 0.2, size=(20_000, 4))
    assert am.familywise_error(p, [True] * 4)["rate"] > 0.15


def test_joint_rejection_rule_is_the_intersection_of_the_two_holm_decisions() -> None:
    rng = np.random.default_rng(10)
    household = rng.uniform(0, 0.12, size=(500, 4))
    rao_wu = rng.uniform(0, 0.12, size=(500, 4))
    cell = val.analyze_cell(
        {
            "hh_full": household,
            "rw_full": rao_wu,
            "lin_t": rao_wu,
        },
        "T0_global_null",
    )
    joint = am.holm_rejections(household) & am.holm_rejections(rao_wu)
    for j, h in enumerate(val.HYPOTHESES):
        assert cell["robust_both"]["holm"][h]["rate"] == pytest.approx(
            joint[:, j].mean()
        )
    assert cell["robust_both"]["fwer"]["rate"] == pytest.approx(
        joint.any(axis=1).mean()
    )
    both_rate = cell["robust_both"]["fwer"]["rate"]
    assert both_rate <= cell["hh_full"]["fwer"]["rate"]
    assert both_rate <= cell["rw_full"]["fwer"]["rate"]
    # a truth with no true null has no familywise error entry
    alt = val.analyze_cell(
        {"hh_full": household, "rw_full": rao_wu}, "T1_all_alternative"
    )
    assert "fwer" not in alt["robust_both"] and "fwer" not in alt["hh_full"]


# --------------------------------------------------------------- the simulation truth
def _theta_z(scenario: sim.Scenario, truth: str, n: int = 60) -> list[float]:
    columns: list[list[float]] = [[], [], [], []]
    for i in range(n):
        rng = np.random.default_rng([2026, i])
        sample = sim.draw_sample(rng, scenario)
        pred = sim.model_predictions(rng, sample, scenario, truth)
        hist, model = sim.ranking_scores(rng, sample, scenario, truth)
        st = am.build_structure(sample.stratum, sample.psu)
        pairs = (
            ("reduced", "full"),
            ("linear", "actuarial"),
            ("actuarial", "nonlinear"),
        )
        for j, (a, b) in enumerate(pairs):
            n_c, d_c = am.mse_difference_totals(st, sample.y, pred[a], pred[b])
            columns[j].append(am.observed_ratio(n_c, d_c))
        n_c, d_c = am.capture_difference_totals(st, sample.y, hist, model)
        columns[3].append(am.observed_ratio(n_c, d_c))
    return [float(np.mean(c) / (np.std(c, ddof=1) / math.sqrt(n))) for c in columns]


def test_nulls_have_zero_expected_effect_and_alternatives_are_positive() -> None:
    scenario = val.DEV_SCENARIOS[1]  # moderate tail, PSU dependence
    null_z = _theta_z(scenario, "T0_global_null")
    assert max(abs(z) for z in null_z) < 3.8
    alt_z = _theta_z(scenario, "T1_all_alternative")
    assert all(z > 3.0 for z in alt_z)
    partial = _theta_z(scenario, "T2_partial_null")
    assert partial[0] > 3.0 and partial[2] > 3.0  # H1, H3 alternatives
    assert abs(partial[1]) < 3.8 and abs(partial[3]) < 3.8  # H2, H4 true nulls
    assert sim.TRUE_NULLS["T2_partial_null"] == ("H2", "H4")


def test_generator_is_deterministic_and_has_unequal_sizes() -> None:
    scenario = val.DEV_SCENARIOS[1]
    a = sim.draw_sample(np.random.default_rng(1), scenario)
    b = sim.draw_sample(np.random.default_rng(1), scenario)
    assert np.array_equal(a.y, b.y) and np.array_equal(a.psu, b.psu)
    assert 5000 < a.y.size < 8500
    psu_sizes = np.bincount(a.psu)
    assert psu_sizes.max() > 2 * psu_sizes.min()
    per_stratum = np.bincount(a.stratum, minlength=sim.N_STRATA)
    assert per_stratum.min() > 0
    n_psus = [len(set(a.psu[a.stratum == h])) for h in range(sim.N_STRATA)]
    assert len(set(n_psus)) > 1
    # every household sits in one PSU
    hh_psu = {}
    for h, p in zip(a.household, a.psu, strict=True):
        assert hh_psu.setdefault(int(h), int(p)) == int(p)
    assert np.all(a.y >= 0)


def test_scenario_variants() -> None:
    rng = np.random.default_rng(3)
    equal = sim.draw_sample(rng, sim.Scenario("e", 1.0, 0.3, 0.3, equal_sizes=True))
    assert {len(set(equal.psu[equal.stratum == h])) for h in range(sim.N_STRATA)} == {3}
    single = sim.draw_sample(
        rng, sim.Scenario("s", 1.0, 0.3, 0.3, singleton_fraction=0.3)
    )
    counts = [len(set(single.psu[single.stratum == h])) for h in range(sim.N_STRATA)]
    assert 1 in counts
    sparse = sim.draw_sample(
        rng,
        sim.Scenario(
            "p", 1.0, 0.3, 0.3, zero_probability=0.6, catastrophic_probability=0.02
        ),
    )
    assert np.mean(sparse.y == 0) > 0.5 and sparse.y.max() > 5000
    tied = sim.Scenario("t", 1.0, 0.3, 0.3, ranking_levels=20)
    hist, model = sim.ranking_scores(rng, sparse, tied, "T0_global_null")
    assert len(np.unique(hist)) == 20 and len(np.unique(model)) == 20
    for bad in (
        {"household_share": 0.6, "psu_share": 0.5},
        {"singleton_fraction": 1.0},
        {"ranking_levels": 1},
    ):
        kwargs = {"name": "x", "sigma": 1.0, "household_share": 0.1, "psu_share": 0.1}
        kwargs.update(bad)
        with pytest.raises(ValueError):
            sim.Scenario(**kwargs)


def test_ties_use_the_ascending_index_rule() -> None:
    member = am.top_k_membership(np.zeros(40), am.CAPACITY_FRACTION)  # k = 2
    assert member[:2].tolist() == [1.0, 1.0] and member[2:].sum() == 0
    scores = np.array([1.0, 3.0, 3.0, 3.0, 0.0] + [0.0] * 35)  # three tied leaders
    member = am.top_k_membership(scores, am.CAPACITY_FRACTION)
    assert member[[1, 2]].tolist() == [1.0, 1.0] and member[3] == 0


# --------------------------------------------------------- prespecification and rules
def test_prespecification_is_hashed_and_matches_the_written_design() -> None:
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    stored = json.loads((root / "reports/inference_amendment_design.json").read_text())
    design = val.prespecification()
    assert stored.pop("design_digest_sha256") == val.digest(design)
    assert stored == json.loads(val.canonical_json(design))
    assert design["seeds"]["development_base"] != design["seeds"]["final_base"]
    dev = {s["name"] for s in design["scenarios"]["development"]}
    final = {s["name"] for s in design["scenarios"]["final"]}
    assert not dev & final
    assert set(design["scenarios"]["new_in_final_only"]) <= final
    assert len(dev) == 6 and len(final) == 12


def test_required_scenario_features_are_covered() -> None:
    scenarios = val.FINAL_SCENARIOS
    assert any(s.household_share == 0 and s.psu_share == 0 for s in scenarios)
    assert any(s.household_share > 0 and s.psu_share == 0 for s in scenarios)
    assert any(s.psu_share > 0 for s in scenarios)
    assert any(s.equal_sizes for s in scenarios) and any(
        not s.equal_sizes for s in scenarios
    )
    assert {s.sigma for s in scenarios} >= {1.0, 1.6, 2.2}
    assert any(s.ranking_levels for s in scenarios)
    assert any(s.catastrophic_probability > 0 for s in scenarios)
    assert any(s.singleton_fraction > 0 for s in scenarios)


def _fake_summary(rates: dict[str, tuple[float, float, float]]) -> dict:
    """``method -> (type_I, fwer, power)`` replicated over two scenarios."""

    def cell(rate: float) -> dict[str, float]:
        return {"rate": rate, "wilson_high": rate + 0.02}

    scenario = {}
    scenario["T0_global_null"] = {
        m: {
            "raw": {h: cell(t1) for h in val.HYPOTHESES},
            "fwer": cell(fw),
        }
        for m, (t1, fw, _) in rates.items()
    }
    scenario["T1_all_alternative"] = {
        m: {"raw": {h: cell(pw) for h in val.HYPOTHESES}}
        for m, (_, _, pw) in rates.items()
    }
    return {"s1": scenario, "s2": scenario}


def test_selection_rule_screens_then_chooses_power_with_simplicity_tiebreak() -> None:
    methods = (*val.CANDIDATES_H4,)
    rates = dict.fromkeys(methods, (0.05, 0.05, 0.5))
    rates["wild"] = (0.05, 0.05, 0.60)
    rates["rw_obs"] = (0.09, 0.05, 0.90)  # anti-conservative: screened out
    rates["rw_mean"] = (0.05, 0.09, 0.90)  # familywise failure: screened out
    chosen = val.select_methods(_fake_summary(rates))
    assert chosen["H1_H3"]["chosen"] == "wild"
    assert "rw_obs" not in chosen["H1_H3"]["kept"]
    assert "rw_mean" not in chosen["H1_H3"]["kept"]
    tie = dict.fromkeys(methods, (0.05, 0.05, 0.5))
    tie["wild_t"] = (0.05, 0.05, 0.52)  # within 0.03 of the best
    tie["lin_t"] = (0.05, 0.05, 0.50)
    assert val.select_methods(_fake_summary(tie))["H1_H3"]["chosen"] == "lin_t"


def test_selection_returns_none_when_no_method_is_calibrated() -> None:
    rates = dict.fromkeys(val.CANDIDATES_H4, (0.12, 0.12, 0.8))
    result = val.select_methods(_fake_summary(rates))
    assert result["H1_H3"]["chosen"] is None and result["H4"]["chosen"] is None
    verdict = val.evaluate_selected({}, {"H1_H3": None, "H4": None})
    assert verdict["H1_H3"]["formal_inference"] is False


def test_cell_pass_rule_uses_the_interval_and_a_hard_failure_threshold() -> None:
    assert val._cell_passes({"rate": 0.05, "wilson_high": 0.07}) == (True, False)
    assert val._cell_passes({"rate": 0.05, "wilson_high": 0.09}) == (False, False)
    assert val._cell_passes({"rate": 0.066, "wilson_high": 0.08}) == (False, False)
    assert val._cell_passes({"rate": 0.085, "wilson_high": 0.11}) == (False, True)

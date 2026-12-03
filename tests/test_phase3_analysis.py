"""Phase 3: statistics against independent references, on synthetic arrays only."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from healthcare_cost.analysis import associations as assoc
from healthcare_cost.analysis import diagnostics as diag
from healthcare_cost.analysis import disclosure as dz
from healthcare_cost.analysis import dynamics as dyn
from healthcare_cost.analysis import summaries as sm
from healthcare_cost.analysis import weighted as wt
from healthcare_cost.evaluation import pooling


def rng(seed: int = 3) -> np.random.Generator:
    return np.random.default_rng(seed)


def heavy_tail(n: int, seed: int = 3, zero_share: float = 0.2) -> np.ndarray:
    g = rng(seed)
    x = np.round(g.lognormal(7.0, 1.6, n), 2)
    x[g.random(n) < zero_share] = 0.0
    return x


# ------------------------------------------------------------------- disclosure
def test_small_counts_are_suppressed_and_zero_is_allowed() -> None:
    assert dz.safe_count(0) == 0
    assert dz.safe_count(10) is None
    assert dz.safe_count(11) == 11
    assert dz.safe_count(None) is None
    assert dz.gate(1.5, 10) is None
    assert dz.gate(1.5, 11) == 1.5
    assert dz.gate(float("nan"), 50) is None


def test_quantile_gating_never_reports_above_the_99th_percentile() -> None:
    assert not dz.quantile_allowed(0.995, 10**9)
    assert not dz.quantile_allowed(1.0, 10**9)
    assert dz.quantile_allowed(0.99, 1100)
    assert not dz.quantile_allowed(0.99, 1099)
    assert dz.quantile_allowed(0.95, 220)
    assert not dz.quantile_allowed(0.95, 219)
    q = dz.safe_quantiles(heavy_tail(300), (0.5, 0.95, 0.99))
    assert q["p50"] is not None and q["p95"] is not None and q["p99"] is None


def test_complementary_suppression_leaves_no_recoverable_cell() -> None:
    for counts in (
        [[30, 5], [20, 25]],
        [[40, 40, 3], [50, 60, 70], [20, 30, 40]],
        [[12, 12], [12, 12]],
        [[0, 4], [30, 30]],
    ):
        table = dz.suppress_table(counts)
        arr = np.asarray(counts)
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                if 0 < arr[i, j] < dz.MIN_CELL:
                    assert table[i, j] is None
        hidden = np.vectorize(lambda v: v is None)(table)
        assert not any(row.sum() == 1 for row in hidden)
        assert not any(col.sum() == 1 for col in hidden.T)
    assert dz.suppress_table([[12, 13], [14, 15]]).tolist() == [[12, 13], [14, 15]]


def test_vector_suppression_hides_a_second_cell_when_a_total_is_shown() -> None:
    assert dz.suppress_vector([5, 20, 30]) == [None, None, 30]
    assert dz.suppress_vector([5, 20, 30], total_shown=False) == [None, 20, 30]
    assert dz.suppress_vector([5, 6, 30]) == [None, None, 30]


def test_histogram_bins_always_hold_at_least_the_minimum_cell() -> None:
    values = np.concatenate([heavy_tail(500, 1), [1e6, 2e6, 3e6]])
    edges, counts = dz.safe_histogram(values, np.linspace(0, 1e6, 40))
    assert counts.sum() == values.size
    assert (counts[counts > 0] >= dz.MIN_CELL).all()
    assert edges.size == counts.size
    assert float(edges[-1]) < 1e6  # the open top bin absorbs the sparse tail


def test_survival_limit_is_a_coarse_lower_value_with_enough_support() -> None:
    x = rng(5).lognormal(8, 1, 500)
    limit = dz.survival_grid_limit(x)
    assert np.count_nonzero(x >= limit) >= dz.MIN_CELL
    assert limit <= np.sort(x)[-dz.MIN_CELL]
    assert math.isnan(dz.survival_grid_limit(x[:5]))
    assert dz.round_down_two_significant(123456.0) == 120000.0
    assert dz.round_down_two_significant(0.0456) == pytest.approx(0.045)


def test_audit_flags_identifiers_extremes_small_counts_and_nonfinite() -> None:
    clean = {"n": 50, "mean": 3.0, "n_strata": 3, "levels": [1, 2]}
    assert dz.audit_report(clean) == []
    dirty = {
        "dupersid": "x",
        "maximum": 9.0,
        "n_persons": 4,
        "deep": {"note": "id 123456789012"},
        "bad": float("nan"),
        "rows": [{"household_id": 1}],
    }
    problems = dz.audit_report(dirty)
    text = " ".join(problems)
    for needle in (
        "dupersid",
        "maximum",
        "n_persons",
        "long digit",
        "non-finite",
        "household_id",
    ):
        assert needle in text
    with pytest.raises(dz.DisclosureError):
        dz.require_clean(dirty)


# -------------------------------------------------------------- distributions
def test_moments_match_scipy_and_statistics() -> None:
    x = heavy_tail(1500, 4)
    m = sm.moment_statistics(x)
    assert m["mean"] == pytest.approx(float(np.mean(x)))
    assert m["sd"] == pytest.approx(float(np.std(x, ddof=1)))
    assert m["skewness"] == pytest.approx(float(stats.skew(x, bias=True)))
    assert m["excess_kurtosis"] == pytest.approx(
        float(stats.kurtosis(x, fisher=True, bias=True))
    )
    assert m["cv"] == pytest.approx(m["sd"] / m["mean"])


def test_higher_moments_are_withheld_for_small_samples_and_constants() -> None:
    assert sm.moment_statistics(heavy_tail(50))["skewness"] is None
    m = sm.moment_statistics(np.full(500, 7.0))
    assert m["skewness"] is None and m["excess_kurtosis"] is None and m["sd"] == 0.0


def test_distribution_summary_quantiles_zero_prevalence_and_gating() -> None:
    x = heavy_tail(1500, 6)
    s = sm.distribution_summary(x)
    for q in sm.QUANTILE_LEVELS:
        assert s["quantiles"][f"p{round(q * 100)}"] == pytest.approx(
            float(np.quantile(x, q))
        )
    assert s["n"] == 1500 and s["n_zero"] == int(np.sum(x == 0))
    assert s["zero_prevalence"] == pytest.approx(np.mean(x == 0))
    assert s["iqr"] == pytest.approx(float(np.quantile(x, 0.75) - np.quantile(x, 0.25)))
    assert s["aggregate"] == pytest.approx(float(x.sum()))
    assert not any("max" in k or "min" in k for k in s)
    small = sm.distribution_summary(heavy_tail(300, 6))
    assert small["quantiles"]["p99"] is None and small["quantiles"]["p95"] is not None
    tiny = sm.distribution_summary(np.arange(8.0))
    assert tiny["n"] is None and "mean" not in tiny


def test_positive_only_summary_excludes_zeros() -> None:
    x = heavy_tail(1500, 8)
    p = sm.positive_summary(x)
    pos = x[x > 0]
    assert p["n"] == pos.size
    assert p["mean"] == pytest.approx(float(pos.mean()))
    assert p["share_of_all_persons"] == pytest.approx(pos.size / x.size)


# -------------------------------------------------------------- concentration
def gini_bruteforce(x: np.ndarray) -> float:
    d = np.abs(x[:, None] - x[None, :]).sum()
    return float(d / (2 * x.size**2 * x.mean()))


def test_concentration_matches_independent_references() -> None:
    x = np.arange(1.0, 101.0)
    c = sm.concentration_summary(x)
    assert c["gini"] == pytest.approx(gini_bruteforce(x))
    assert c["top_share"]["top_1pct"] == pytest.approx(100 / 5050)
    assert c["top_share"]["top_10pct"] == pytest.approx(sum(range(91, 101)) / 5050)
    assert c["bottom_50pct_share"] == pytest.approx(sum(range(1, 51)) / 5050)
    pop = c["lorenz"]["population_share"]
    cum = c["lorenz"]["cumulative_share"]
    assert cum[pop.index(0.5)] == pytest.approx(1275 / 5050)
    assert pop[-1] == 1.0 and cum[-1] == 1.0
    assert max(pop[:-1]) <= 0.99  # the curve is not resolved above the 99th percentile
    y = heavy_tail(200, 12)
    assert sm.concentration_summary(y)["gini"] == pytest.approx(gini_bruteforce(y))


def test_concentration_edge_cases() -> None:
    assert sm.concentration_summary(np.full(50, 3.0))["gini"] == 0.0
    zeros = sm.concentration_summary(np.zeros(50))
    assert zeros["defined"] is False and "gini" not in zeros
    assert sm.concentration_summary(np.arange(5.0)) == {"defined": None}
    one = np.zeros(200)
    one[0] = 5.0
    assert sm.concentration_summary(one)["gini"] == pytest.approx(199 / 200)


def test_high_cost_counts_use_inclusive_thresholds() -> None:
    x = np.concatenate(
        [
            np.full(30, 25000.0),
            np.full(15, 60000.0),
            np.full(12, 150000.0),
            np.full(243, 1000.0),
        ]
    )
    h = sm.high_cost_block(x)
    total = x.sum()
    assert h["ge_25000"]["n_high_cost"] == 57
    assert h["ge_25000"]["prevalence"] == pytest.approx(57 / 300)
    assert h["ge_25000"]["expenditure_share"] == pytest.approx(
        (30 * 25000 + 15 * 60000 + 12 * 150000) / total
    )
    assert h["ge_50000"]["n_high_cost"] == 27
    assert h["ge_100000"]["n_high_cost"] == 12
    sparse = np.concatenate([np.full(5, 150000.0), np.full(295, 1000.0)])
    s = sm.high_cost_block(sparse)["ge_100000"]
    assert s == {"n_high_cost": None, "prevalence": None, "expenditure_share": None}


def test_development_percentile_is_the_lower_empirical_quantile() -> None:
    x = heavy_tail(400, 14)
    block = sm.development_percentile_block(x)
    expected = np.sort(x)[math.ceil(Fraction(0.95) * 400) - 1]
    assert block["threshold"] == pytest.approx(float(expected))
    assert block["n_at_or_above_threshold"] >= 20
    assert "not the final frozen threshold" in block["label"]


# ------------------------------------------------------------------ financial risk
def test_risk_measures_match_independent_references() -> None:
    x = heavy_tail(2000, 16, zero_share=0.1) + rng(17).random(2000)  # distinct values
    block = sm.risk_block(x)
    ordered = np.sort(x)
    n = x.size
    assert block["aggregate"] == pytest.approx(float(x.sum()))
    assert block["mean"] == pytest.approx(float(x.mean()))
    for level in (0.90, 0.95):
        alpha = Fraction(str(level))
        key = str(round(level * 100))
        var = ordered[math.ceil(alpha * n) - 1]
        assert block["var_individual"][key] == pytest.approx(float(var))
        # expected shortfall: average of the worst (1 - alpha) * n unit masses
        remaining, acc = (1 - alpha) * n, Fraction(0)
        for value in ordered[::-1].tolist():
            take = min(Fraction(1), remaining)
            acc += take * Fraction(value)
            remaining -= take
            if remaining == 0:
                break
        assert block["es_individual"][key] == pytest.approx(
            float(acc / ((1 - alpha) * n))
        )
        assert block["es_individual"][key] >= block["var_individual"][key]
    a = block["excess_above_attachment"]["a_25000"]
    excess = np.maximum(x - 25000, 0)
    assert a["total_excess"] == pytest.approx(float(excess.sum()))
    assert a["n_exceeding"] == int((x > 25000).sum())


def test_tail_risk_measures_are_withheld_without_enough_tail_support() -> None:
    block = sm.risk_block(heavy_tail(300, 18))
    assert (
        block["var_individual"]["99"] is None and block["es_individual"]["99"] is None
    )
    assert block["var_individual"]["90"] is not None
    assert sm.risk_block(heavy_tail(5)) == {}


# --------------------------------------------------------------------- dynamics
def hand_transition_data() -> tuple[np.ndarray, np.ndarray]:
    y1 = np.array([10.0] * 30 + [10.0] * 15 + [60.0] * 20 + [60.0] * 25)
    y2 = np.array([10.0] * 30 + [60.0] * 15 + [10.0] * 20 + [60.0] * 25)
    return y1, y2


def test_transition_table_matches_the_hand_computation() -> None:
    y1, y2 = hand_transition_data()
    assert dyn.transition_counts(y1, y2, 50.0).tolist() == [[30, 15], [20, 25]]
    block = dyn.transition_block(y1, y2, 50.0)
    assert block["counts"] == {
        "not_hc_y1_not_hc_y2": 30,
        "not_hc_y1_hc_y2": 15,
        "hc_y1_not_hc_y2": 20,
        "hc_y1_hc_y2": 25,
    }
    r = block["rates"]
    assert r["persistence_p_hc_y2_given_hc_y1"] == pytest.approx(25 / 45)
    assert r["p_hc_y2_given_not_hc_y1"] == pytest.approx(15 / 45)
    assert r["emerging_prevalence"] == pytest.approx(15 / 90)
    assert r["share_of_hc_y2_not_hc_y1"] == pytest.approx(15 / 40)
    assert r["prevalence_y1"] == pytest.approx(45 / 90)
    assert r["prevalence_y2"] == pytest.approx(40 / 90)
    shares = block["y2_expenditure_share_by_group"]
    assert shares["hc_y1_hc_y2"] == pytest.approx(1500 / 2900)
    assert sum(shares.values()) == pytest.approx(1.0)


def test_a_value_exactly_at_the_threshold_is_high_cost_and_pairs_are_supported() -> (
    None
):
    y1 = np.array([50.0, 49.99, 100.0, 1.0])
    y2 = np.array([50.0, 50.0, 0.0, 60.0])
    assert dyn.transition_counts(y1, y2, 50.0).tolist() == [[0, 2], [1, 1]]
    assert dyn.transition_counts(y1, y2, (100.0, 60.0)).tolist() == [[2, 1], [1, 0]]


def test_small_transition_cells_are_suppressed_with_complements() -> None:
    y1 = np.array([10.0] * 30 + [10.0] * 5 + [60.0] * 20 + [60.0] * 25)
    y2 = np.array([10.0] * 30 + [60.0] * 5 + [10.0] * 20 + [60.0] * 25)
    block = dyn.transition_block(y1, y2, 50.0)
    assert block["counts"]["not_hc_y1_hc_y2"] is None
    visible = [v for v in block["counts"].values() if v is not None]
    assert (
        len(visible) != 3
    )  # a single hidden cell would be recoverable from the margins
    assert block["rates"]["emerging_prevalence"] is None
    assert block["rates"]["prevalence_y1"] is None


def test_correlations_match_scipy() -> None:
    x = heavy_tail(500, 21)
    y = x * 0.5 + heavy_tail(500, 22)
    c = dyn.correlation_block(x, y)
    assert c["pearson"] == pytest.approx(stats.pearsonr(x, y)[0])
    assert c["spearman"] == pytest.approx(stats.spearmanr(x, y)[0])
    assert c["pearson_log1p"] == pytest.approx(
        stats.pearsonr(np.log1p(x), np.log1p(y))[0]
    )
    assert dyn.pearson([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) is None
    assert dyn.spearman([1.0, 2.0], [1.0, 2.0]) is None


def test_historical_ranking_matches_a_hand_example() -> None:
    y1 = np.arange(1.0, 21.0)
    y2 = np.arange(20.0, 0.0, -1.0)
    r = dyn.historical_ranking(y1, y2, fractions=(0.05, 0.10))
    assert r["top_5pct"]["k"] == 1 and r["top_10pct"]["k"] == 2
    assert r["top_5pct"]["capture_historical"] == pytest.approx(1 / 210)
    assert r["top_10pct"]["capture_historical"] == pytest.approx(3 / 210)
    assert r["top_5pct"]["capture_perfect_hindsight_upper_bound"] == pytest.approx(
        20 / 210
    )
    assert r["top_10pct"]["capture_perfect_hindsight_upper_bound"] == pytest.approx(
        39 / 210
    )
    assert r["top_10pct"]["capture_uniform_random_expectation"] == pytest.approx(0.1)
    assert r["top_5pct"]["overlap_with_realized_top_k"] == 0.0


def test_ranking_ties_are_broken_by_ascending_index_and_bounds_hold() -> None:
    y1 = np.zeros(40)
    y2 = np.arange(40.0)
    r = dyn.historical_ranking(y1, y2, fractions=(0.10,))["top_10pct"]
    assert r["k"] == 4
    assert r["capture_historical"] == pytest.approx((0 + 1 + 2 + 3) / y2.sum())
    g = heavy_tail(600, 31)
    h = g * rng(32).uniform(0.5, 1.5, 600)
    for key, entry in dyn.historical_ranking(g, h).items():
        if key.startswith("top_"):
            assert (
                entry["capture_historical"]
                <= entry["capture_perfect_hindsight_upper_bound"]
            )
            assert 0 <= entry["capture_historical"] <= 1


def test_baseline_groups_partition_positives_exactly_once() -> None:
    y1, y2 = heavy_tail(1000, 41), heavy_tail(1000, 42)
    groups = {g["group"]: g for g in dyn.baseline_groups(y1, y2)}
    deciles = [groups[f"positive_y1_decile_{i}"]["n"] for i in range(1, 11)]
    assert sum(deciles) == int((y1 > 0).sum())
    assert groups["zero_y1"]["n"] == int((y1 == 0).sum())
    assert groups["zero_y1"]["mean_y2"] == pytest.approx(float(y2[y1 == 0].mean()))
    top5 = np.argsort(-y1, kind="stable")[:50]
    assert groups["top_5pct_y1_overall"]["n"] == 50
    assert groups["top_5pct_y1_overall"]["mean_y1"] == pytest.approx(
        float(y1[top5].mean())
    )


# -------------------------------------------------------------------- weighted
def test_weighted_estimators_match_hand_calculations() -> None:
    y = {"A": np.array([10.0, 20.0, 30.0]), "B": np.array([0.0, 100.0])}
    w = {"A": np.array([1.0, 1.0, 2.0]), "B": np.array([3.0, 1.0])}
    block = wt.composite_block(y, w)
    total_a = (10 + 20 + 60) / 2 + (0 + 100) / 2
    mean_a = (10 + 20 + 60) / 4
    mean_b = 100 / 4
    assert block["estimator_A_composite_total"] == pytest.approx(total_a)
    assert block["estimator_B_equal_panel_weighted_mean"] == pytest.approx(
        (mean_a + mean_b) / 2
    )
    assert block["equal_panel_mean_unweighted"] == pytest.approx((20 + 50) / 2)
    assert block["proportional_person_pooled_mean_unweighted"] == pytest.approx(
        np.mean([10, 20, 30, 0, 100])
    )
    assert block["zero_prevalence_equal_panel"] == pytest.approx((0 + 0.75) / 2)


def test_within_panel_weighted_block_agrees_with_pooling() -> None:
    y = heavy_tail(400, 51)
    w = rng(52).uniform(500, 30000, 400)
    b = wt.weighted_year_block(y, w)
    assert b["weighted_mean"] == pytest.approx(pooling.weighted_mean(y, w))
    assert b["weighted_total"] == pytest.approx(float(np.dot(w, y)))
    assert b["weighted_zero_prevalence"] == pytest.approx(
        float(w[y == 0].sum() / w.sum())
    )


def test_composition_and_weighting_effects_add_up() -> None:
    g = rng(61)
    y = heavy_tail(300, 62)
    in_bc = g.random(300) < 0.9
    w = g.uniform(1, 10, 300)
    d = wt.effect_decomposition(y, in_bc, w)
    assert d["composition_effect_A_to_BC"] + d["weighting_effect_BC"] == pytest.approx(
        d["total_difference_A_to_BC_weighted"]
    )
    assert d["mean_BC_weighted"] == pytest.approx(
        float(np.average(y[in_bc], weights=w[in_bc]))
    )
    assert d["mean_A_unweighted"] == pytest.approx(float(y.mean()))


def test_weight_diagnostics_use_the_kish_formula() -> None:
    w = rng(71).uniform(1, 50, 200)
    d = wt.weight_diagnostics(w)
    n_eff = w.sum() ** 2 / np.sum(w**2)
    assert d["kish_effective_n"] == pytest.approx(n_eff)
    assert d["weight_design_effect_kish"] == pytest.approx(200 / n_eff)
    assert wt.weight_diagnostics(w[:5]) == {"n": None}


def test_design_description_counts_shared_cells() -> None:
    strata = {"P1": [1, 1, 1, 2, 2, 2], "P2": [1, 2, 3, 3, 3, 3]}
    psu = {"P1": [1, 2, 1, 1, 1, 1], "P2": [1, 1, 1, 2, 1, 2]}
    d = wt.design_description(strata, psu)
    # P1 cells {(1,1),(1,2),(2,1)}; P2 cells {(1,1),(2,1),(3,1),(3,2)}
    assert d["n_cells_shared"] == 2
    assert d["panels"]["P1"]["n_strata"] == 2
    assert d["panels"]["P2"]["n_strata"] == 3
    assert d["panels"]["P1"]["single_psu_strata"] == 1


# ----------------------------------------------------------------- associations
def test_standardized_difference_formula() -> None:
    a, b = np.array([1.0, 2.0, 3.0, 4.0]), np.array([3.0, 4.0, 5.0, 6.0])
    expected = (a.mean() - b.mean()) / math.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    assert assoc.standardized_difference(a, b) == pytest.approx(expected)
    assert assoc.standardized_difference([1.0, 1.0], [1.0, 1.0]) is None
    assert assoc.standardized_difference([1.0], [1.0, 2.0]) is None


def test_group_summary_suppresses_small_categories_with_a_complement() -> None:
    y = np.arange(100.0)
    labels = np.array(["a"] * 60 + ["b"] * 35 + ["c"] * 5, dtype=object)
    rows = {r["category"]: r for r in assoc.group_summary(y, labels)}
    assert rows["c"]["n"] is None
    assert rows["b"]["n"] is None  # complementary suppression of the next-smallest cell
    assert rows["a"]["n"] == 60
    assert rows["a"]["mean_y2"] == pytest.approx(float(y[:60].mean()))
    valid = np.arange(100) < 60
    only = assoc.group_summary(y, labels, valid)
    assert [r["category"] for r in only] == ["a"]


def test_age_bands_cover_every_valid_age_once() -> None:
    ages = np.array([0, 17, 18, 34, 35, 49, 50, 64, 65, 90, np.nan])
    bands = assoc.age_band_labels(ages).tolist()
    assert bands == [
        "0-17",
        "0-17",
        "18-34",
        "18-34",
        "35-49",
        "35-49",
        "50-64",
        "50-64",
        "65+",
        "65+",
        "missing",
    ]


def test_continuous_association_uses_valid_pairs_only() -> None:
    g = rng(81)
    x = g.normal(size=400)
    y = np.exp(x) + g.random(400)
    x2 = x.copy()
    x2[::7] = np.nan
    res = assoc.continuous_association(x2, y)
    ok = np.isfinite(x2)
    flat = repr(res)
    assert str(round(float(stats.spearmanr(x2[ok], y[ok])[0]), 3))[:4] in flat or any(
        isinstance(v, float) and v == pytest.approx(stats.spearmanr(x2[ok], y[ok])[0])
        for v in res.values()
    )


def test_missingness_stratified_summaries_split_by_code_kind() -> None:
    y = np.arange(150.0)
    codes = np.array([0] * 100 + [-1] * 25 + [-9] * 25)
    res = assoc.missingness_stratified(y, codes)
    text = repr(res)
    assert "valid" in text and "structural" in text and "item_missing" in text


# ------------------------------------------------------------------ diagnostics
def test_variable_profile_state_shares_and_near_constancy() -> None:
    values = np.array([1.0] * 199 + [2.0])
    codes = np.zeros(200, dtype=int)
    p = diag.variable_profile(values, codes)
    assert p["is_near_constant"] is True and p["is_constant"] is False
    assert p["top_value_share"] == pytest.approx(199 / 200)
    assert p["state_share"]["valid"] == 1.0
    values2 = np.concatenate([np.arange(150.0), np.full(50, np.nan)])
    codes2 = np.array([0] * 150 + [-1] * 25 + [-9] * 25)
    p2 = diag.variable_profile(values2, codes2)
    assert p2["state_share"]["structural"] == pytest.approx(0.125)
    assert p2["state_share"]["item_missing"] == pytest.approx(0.125)
    assert p2["n_valid"] == 150


def test_accounting_identity_bands_are_exact() -> None:
    parts = {"a": np.arange(100.0), "b": np.full(100, 5.0)}
    total = parts["a"] + parts["b"]
    total[:20] += 1.0  # within tolerance
    total[20:35] += 10.0  # above tolerance
    res = diag.accounting_identity(total, parts)
    bands = res["residual_band_counts"]
    assert bands["plus_1_to_tolerance"] == 20
    assert bands["above_tolerance"] == 15
    assert bands["exactly_zero"] == 65
    assert res["share_exact"] == pytest.approx(0.65)
    assert res["mean_residual"] == pytest.approx((20 * 1 + 15 * 10) / 100)


def test_collinearity_detects_exact_dependency_and_matches_reference_vif() -> None:
    g = rng(91)
    n = 500
    x1, x2 = g.normal(size=n), g.normal(size=n)
    x3 = 0.6 * x1 + 0.4 * g.normal(size=n)
    frame = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3})
    res = diag.collinearity(frame)
    z = (frame - frame.mean()) / frame.std(ddof=1)
    assert res["condition_number_standardized"] == pytest.approx(
        np.linalg.cond(z.to_numpy())
    )
    for j, name in enumerate(frame.columns):
        others = z.drop(columns=name).to_numpy()
        beta = np.linalg.lstsq(others, z[name].to_numpy(), rcond=None)[0]
        resid = z[name].to_numpy() - others @ beta
        r2 = 1 - resid.var() / z[name].to_numpy().var()
        assert res["vif"][name] == pytest.approx(1 / (1 - r2), rel=1e-6), j
    assert res["rank_deficient"] is False
    exact = frame.assign(x4=frame["x1"] + frame["x2"])
    res2 = diag.collinearity(exact)
    assert res2["rank_deficient"] is True
    assert {"x1", "x2", "x4"} <= set(res2["exact_dependency_variables"])
    assert res2["vif"] is None


def test_collinearity_drops_constants_and_uses_complete_cases() -> None:
    g = rng(92)
    frame = pd.DataFrame({"a": g.normal(size=100), "b": g.normal(size=100), "c": 1.0})
    frame.loc[:9, "a"] = np.nan
    res = diag.collinearity(frame)
    assert res["constant_variables_dropped"] == ["c"]
    assert res["n_complete_cases"] == 90


def test_missing_patterns_report_only_common_patterns() -> None:
    codes = pd.DataFrame(
        {
            "a": [0] * 100 + [-9] * 20 + [-9] * 5,
            "b": [0] * 100 + [0] * 20 + [-1] * 5,
        }
    )
    res = diag.missing_patterns(codes)
    assert res["n_distinct_patterns"] == 3
    assert res["share_with_no_missing_predictor"] == pytest.approx(100 / 125)
    assert all(p["n"] >= dz.MIN_CELL for p in res["most_common_patterns"])
    assert res["n_patterns_with_fewer_than_11_persons"] == 1


def test_cross_panel_levels_ignore_sparse_levels() -> None:
    a = np.array([1.0] * 20 + [2.0] * 20 + [3.0] * 3)
    b = np.array([1.0] * 20 + [2.0] * 20 + [4.0] * 15)
    res = diag.cross_panel_levels({"P1": a, "P2": b})
    assert res["levels_only_in"]["P2"] == [4.0]
    assert res["levels_only_in"]["P1"] == []

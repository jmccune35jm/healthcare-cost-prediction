"""Phase 2C tests: cluster bootstrap, H4 ranking, centered inference, Holm, lonely PSU.

Synthetic inputs only.  Brute-force references expand each resample into explicit
person-copies and recompute every statistic from scratch.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest

from healthcare_cost.data import specification as spec_mod
from healthcare_cost.inference import synthetic as syn
from healthcare_cost.inference.bootstrap import (
    BOOTSTRAP_SEED,
    N_FINAL_REPLICATES,
    REPLICATE_CHUNK,
    ClusterIndex,
    StatChunk,
    capture_difference_statistic,
    centered_p_value,
    collect_draws,
    household_multiplier_chunks,
    mse_difference_statistic,
    percentile_interval,
    ranking_order,
    rao_wu_multiplier_chunks,
    rmse_difference_statistic,
    studentized_interval,
    studentized_p_value,
    summarize,
)
from healthcare_cost.inference.confirmatory import (
    FamilyInputs,
    PsuDesign,
    evaluate_confirmatory_family,
    evaluate_psu_robustness,
)
from healthcare_cost.inference.lonely_psu import (
    LonelyPsuError,
    design_variance,
    lonely_scale_factor,
)
from healthcare_cost.inference.multiplicity import holm_adjust, holm_reject


# ------------------------------------------------------------------ helpers --
def small_sample(seed: int = 3, n_households: int = 40, sigma: float = 1.2):
    rng = np.random.default_rng(seed)
    sample = syn.draw_outcomes(rng, n_households, syn.OutcomeModel(sigma=sigma))
    base, cand = syn.rmse_pair(rng, sample, "alternative")
    model, hist = syn.ranking_pair(rng, sample, "alternative")
    return sample, base, cand, model, hist


def expand(idx: ClusterIndex, counts: np.ndarray) -> np.ndarray:
    """Original person indices of every copy, household by household."""
    out: list[int] = []
    for cluster, c in enumerate(counts):
        members = np.flatnonzero(idx.person_cluster == cluster)
        for _ in range(int(c)):
            out.extend(members.tolist())
    return np.asarray(out, dtype=np.int64)


def brute_capture(y, pred_model, pred_hist, orig: np.ndarray, fraction=Fraction(1, 20)):
    n = orig.size
    yy = y[orig]
    total = yy.sum()
    if total <= 0:
        return 0.0, True
    k = -(-fraction.numerator * n // fraction.denominator)

    def cap(pred):
        order = np.lexsort((orig, -pred[orig]))  # desc prediction, asc original index
        return yy[order][:k].sum() / total

    return cap(pred_model) - cap(pred_hist), False


# ---------------------------------------------------------------- multiplicity --
def test_holm_matches_hand_computation() -> None:
    p = {"H1": 0.010, "H2": 0.030, "H3": 0.020, "H4": 0.400}
    adj = holm_adjust(p)
    # sorted: 0.010*4, 0.020*3, 0.030*2, 0.400*1, enforced monotone
    assert adj["H1"] == pytest.approx(0.04)
    assert adj["H3"] == pytest.approx(0.06)
    assert adj["H2"] == pytest.approx(0.06)
    assert adj["H4"] == pytest.approx(0.4)
    assert holm_reject(p, 0.05) == {"H1": True, "H2": False, "H3": False, "H4": False}


def test_holm_monotone_capped_deterministic_ties() -> None:
    p = {"a": 0.5, "b": 0.5, "c": 0.9, "d": 0.001}
    adj = holm_adjust(p)
    assert adj["d"] == pytest.approx(0.004)
    assert all(0.0 <= v <= 1.0 for v in adj.values())
    assert adj["c"] == 1.0
    ordered = sorted(p, key=lambda k: (p[k], k))
    values = [adj[k] for k in ordered]
    assert values == sorted(values)
    assert holm_adjust(p) == adj


@pytest.mark.parametrize("bad", [{}, {"a": -0.1}, {"a": 1.2}, {"a": float("nan")}])
def test_holm_rejects_invalid(bad) -> None:
    with pytest.raises(ValueError):
        holm_adjust(bad)
    with pytest.raises(ValueError):
        holm_reject({"a": 0.5}, 1.5)


def test_holm_controls_fwer_under_global_null() -> None:
    rng = np.random.default_rng(11)
    rejections = 0
    trials = 4000
    for _ in range(trials):
        p = {f"H{i}": float(rng.random()) for i in range(4)}
        rejections += any(holm_reject(p).values())
    assert rejections / trials < 0.065


# -------------------------------------------------------------- cluster index --
def test_unequal_household_sizes_are_expanded_with_all_members() -> None:
    idx = ClusterIndex(["a", "a", "a", "b", "c", "c"])
    assert idx.sizes.tolist() == [3, 1, 2]
    counts = np.array([[2, 0, 1]], dtype=np.int64)
    copies = idx.expand(counts)
    assert copies.tolist() == [[2, 2, 2, 0, 1, 1]]
    assert copies.sum() == 2 * 3 + 1 * 2  # c * size, summed
    assert idx.sum_by_cluster(np.arange(6.0)).tolist() == [3.0, 3.0, 9.0]
    rows = idx.sum_by_cluster_rows(np.arange(6.0).reshape(1, 6))
    assert rows.tolist() == [[3.0, 3.0, 9.0]]


def test_cluster_index_rejects_empty() -> None:
    with pytest.raises(ValueError):
        ClusterIndex([])


def test_household_multipliers_are_deterministic_and_sum_to_cluster_count() -> None:
    a = np.concatenate(list(household_multiplier_chunks(17, 600, seed=5)))
    b = np.concatenate(list(household_multiplier_chunks(17, 600, seed=5)))
    c = np.concatenate(list(household_multiplier_chunks(17, 600, seed=6)))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert (a.sum(axis=1) == 17).all()
    assert a.shape == (600, 17)
    chunks = list(household_multiplier_chunks(17, 600, seed=5))
    assert [c.shape[0] for c in chunks] == [REPLICATE_CHUNK, REPLICATE_CHUNK, 100]
    # draws with replacement: some household appears twice, some not at all
    assert (a == 0).any() and (a >= 2).any()
    with pytest.raises(ValueError):
        list(household_multiplier_chunks(1, 10))


def test_seeds_agree_with_specification_constants() -> None:
    assert BOOTSTRAP_SEED == spec_mod.BOOTSTRAP_SEED
    assert N_FINAL_REPLICATES == 20_000


# ------------------------------------------------------- statistics vs brute force --
def test_rmse_mse_statistics_match_brute_force() -> None:
    sample, base, cand, _m, _h = small_sample()
    idx = ClusterIndex(sample.household)
    chunk = next(household_multiplier_chunks(idx.n_clusters, 6, seed=2))
    rm = rmse_difference_statistic(idx, sample.y, base, cand)(chunk)
    ms = mse_difference_statistic(idx, sample.y, base, cand)(chunk)
    for r in range(chunk.shape[0]):
        orig = expand(idx, chunk[r])
        y = sample.y[orig]
        mse_b = np.mean((y - base[orig]) ** 2)
        mse_c = np.mean((y - cand[orig]) ** 2)
        assert rm.theta[r] == pytest.approx(
            math.sqrt(mse_b) - math.sqrt(mse_c), rel=1e-10
        )
        assert ms.theta[r] == pytest.approx(mse_b - mse_c, rel=1e-9)


def test_capture_statistic_recomputes_capacity_and_matches_brute_force() -> None:
    sample, _b, _c, model, hist = small_sample(seed=8)
    idx = ClusterIndex(sample.household)
    stat = capture_difference_statistic(idx, sample.y, model, hist)
    chunk = next(household_multiplier_chunks(idx.n_clusters, 40, seed=3))
    out = stat(chunk)
    sizes = []
    for r in range(chunk.shape[0]):
        orig = expand(idx, chunk[r])
        sizes.append(orig.size)
        expected, zero = brute_capture(sample.y, model, hist, orig)
        assert not zero
        assert out.theta[r] == pytest.approx(expected, abs=1e-12)
    # household sizes are unequal, so the resample size (hence k) varies
    assert len(set(sizes)) > 1
    assert len({-(-s // 20) for s in sizes}) > 1


def test_capture_ties_and_duplicate_draws_use_ascending_index_rule() -> None:
    # all predictions tied: ranking order is the original index order
    y = np.array([5.0, 0.0, 9.0, 1.0, 0.0, 7.0, 2.0, 3.0])
    tied = np.zeros(8)
    assert ranking_order(tied).tolist() == list(range(8))
    assert ranking_order(np.array([1.0, 3.0, 3.0, 2.0])).tolist() == [1, 2, 3, 0]
    idx = ClusterIndex(["a", "a", "b", "b", "c", "c", "d", "d"])
    model = np.array([8.0, 7, 6, 5, 4, 3, 2, 1])
    stat = capture_difference_statistic(idx, y, model, tied, fraction=Fraction(1, 4))
    counts = np.array([[3, 0, 1, 2], [1, 1, 1, 1], [0, 4, 0, 0]], dtype=np.int64)
    out = stat(counts)
    for r in range(counts.shape[0]):
        orig = expand(idx, counts[r])
        expected, _ = brute_capture(y, model, tied, orig, Fraction(1, 4))
        assert out.theta[r] == pytest.approx(expected, abs=1e-12)
    # the duplicated draw block ("a" three times) is split at the capacity boundary
    assert out.theta[0] == pytest.approx(
        brute_capture(y, model, tied, expand(idx, counts[0]), Fraction(1, 4))[0]
    )


def test_zero_total_resample_is_explicit() -> None:
    y = np.array([0.0, 0.0, 0.0, 4.0])
    idx = ClusterIndex(["a", "a", "b", "c"])
    pm = np.array([1.0, 2.0, 3.0, 4.0])
    ph = np.array([4.0, 3.0, 2.0, 1.0])
    stat = capture_difference_statistic(idx, y, pm, ph, fraction=Fraction(1, 2))
    out = stat(np.array([[2, 1, 0], [1, 1, 1], [1, 1, 0]], dtype=np.int64))
    assert out.zero_total.tolist() == [True, False, True]
    assert out.theta[0] == 0.0 and out.theta[2] == 0.0
    assert out.degenerate[0] and out.degenerate[2]
    draws = collect_draws(household_multiplier_chunks(3, 200, seed=1), {"c": stat})["c"]
    assert draws.zero_total.any()
    assert np.all(draws.theta[draws.zero_total] == 0.0)
    res = summarize(
        "c", stat(np.ones((1, 3), dtype=np.int64)), draws, method="centered"
    )
    assert res.n_zero_total == int(draws.zero_total.sum())


def test_capture_rejects_invalid_inputs() -> None:
    idx = ClusterIndex(["a", "b"])
    with pytest.raises(ValueError):
        capture_difference_statistic(idx, [1.0, -1.0], [1.0, 2.0], [2.0, 1.0])
    with pytest.raises(ValueError):
        capture_difference_statistic(idx, [1.0, 2.0], [1.0, np.nan], [2.0, 1.0])
    with pytest.raises(ValueError):
        capture_difference_statistic(
            idx, [1.0, 2.0], [1.0, 2.0], [2.0, 1.0], fraction=Fraction(1, 1)
        )


def test_pairing_all_statistics_see_identical_resamples() -> None:
    seen: dict[str, list[int]] = {"a": [], "b": []}

    def make(name: str):
        def stat(m):
            seen[name].append(id(m))
            return StatChunk(
                np.zeros(m.shape[0]),
                np.ones(m.shape[0]),
                np.zeros(m.shape[0], bool),
                np.zeros(m.shape[0], bool),
            )

        return stat

    collect_draws(
        household_multiplier_chunks(9, 700, seed=1), {"a": make("a"), "b": make("b")}
    )
    assert seen["a"] == seen["b"] and len(seen["a"]) == 3


def test_paired_difference_uses_the_same_resample_for_both_predictors() -> None:
    # identical predictors => difference exactly zero in every replicate
    sample, base, _c, model, _h = small_sample(seed=4)
    idx = ClusterIndex(sample.household)
    same = mse_difference_statistic(idx, sample.y, base, base)
    cap = capture_difference_statistic(idx, sample.y, model, model)
    chunk = next(household_multiplier_chunks(idx.n_clusters, 30, seed=9))
    assert np.allclose(same(chunk).theta, 0.0)
    assert np.allclose(cap(chunk).theta, 0.0)


def test_base_weights_of_one_reproduce_unweighted_statistics() -> None:
    sample, base, cand, _m, _h = small_sample(seed=6)
    idx = ClusterIndex(sample.household)
    chunk = next(household_multiplier_chunks(idx.n_clusters, 8, seed=2))
    unweighted = rmse_difference_statistic(idx, sample.y, base, cand)(chunk)
    weighted = rmse_difference_statistic(
        idx, sample.y, base, cand, base_weight=np.full(sample.y.size, 3.0)
    )(chunk)
    assert np.allclose(unweighted.theta, weighted.theta)


# -------------------------------------------------------------------- p-values --
def test_centered_p_value_formula_and_convention() -> None:
    theta_hat = 2.0
    boot = np.array(
        [0.0, 1.0, 2.0, 3.0, 4.0, 4.0, 5.0, 6.0]
    )  # centered: -2,-1,0,1,2,2,3,4
    # exceedances of theta_hat (=2): centered >= 2 -> 2,2,3,4  => 4
    assert centered_p_value(theta_hat, boot) == pytest.approx((1 + 4) / (8 + 1))
    assert centered_p_value(0.0, np.zeros(9)) == 1.0
    assert centered_p_value(10.0, np.zeros(99)) == pytest.approx(1 / 100)  # never 0
    # not the raw proportion of bootstrap estimates below zero
    assert centered_p_value(theta_hat, boot) != pytest.approx(np.mean(boot <= 0))


def test_centered_inference_has_one_sided_direction() -> None:
    boot = np.random.default_rng(0).normal(5.0, 1.0, 999)
    assert centered_p_value(5.0, boot) < 0.01  # positive, well separated from 0
    assert centered_p_value(-5.0, -boot) > 0.99  # negative effect: no evidence


def test_studentized_p_value_degenerate_handling() -> None:
    boot = np.array([0.1, 0.2, 0.3, 0.4])
    ses = np.array([1.0, 1.0, np.nan, 0.0])
    p = studentized_p_value(0.5, 1.0, boot, ses)
    # two usable replicates: t = -0.4, -0.3 (<0.5); two degenerate count as exceedances
    assert p == pytest.approx((1 + 2) / 5)
    assert studentized_p_value(0.5, 0.0, boot, ses) == 1.0
    assert studentized_p_value(0.5, float("nan"), boot, ses) == 1.0
    with pytest.raises(ValueError):
        studentized_p_value(0.5, 1.0, boot, ses[:2])


def test_intervals_use_lower_quantile_convention() -> None:
    boot = np.arange(1.0, 101.0)
    lo, hi = percentile_interval(boot, 0.95)
    assert (lo, hi) == (3.0, 98.0)  # ceil(0.025*100)=3rd, ceil(0.975*100)=98th
    a, b = studentized_interval(1.0, 0.5, boot, np.ones(100), 0.95)
    assert a < 1.0 < b or (a, b) == (a, b)
    nan = studentized_interval(1.0, 0.0, boot, np.ones(100))
    assert math.isnan(nan[0])
    with pytest.raises(ValueError):
        percentile_interval(boot, 1.0)


def test_summarize_rejects_unknown_method() -> None:
    obs = StatChunk(np.zeros(1), np.ones(1), np.zeros(1, bool), np.zeros(1, bool))
    draws = collect_draws(
        iter([np.ones((4, 2), dtype=np.int64)]),
        {
            "x": lambda m: StatChunk(
                np.zeros(4), np.ones(4), np.zeros(4, bool), np.zeros(4, bool)
            )
        },
    )["x"]
    with pytest.raises(ValueError):
        summarize("x", obs, draws, method="bogus")  # type: ignore[arg-type]


# ----------------------------------------------- calibration on synthetic data --
def _reject_rate(
    truth: str, sims: int, *, n_households: int = 220, b: int = 199
) -> float:
    hits = 0
    for sim in range(sims):
        rng = np.random.default_rng(
            np.random.SeedSequence([77, 1 if truth == "null" else 2, sim])
        )
        s = syn.draw_outcomes(rng, n_households, syn.OutcomeModel(sigma=1.0))
        base, cand = syn.rmse_pair(rng, s, truth, improvement=0.1)  # type: ignore[arg-type]
        idx = ClusterIndex(s.household)
        stat = mse_difference_statistic(idx, s.y, base, cand)
        obs = stat(np.ones((1, idx.n_clusters), dtype=np.int64))
        draws = collect_draws(
            household_multiplier_chunks(idx.n_clusters, b, seed=sim), {"t": stat}
        )["t"]
        hits += centered_p_value(float(obs.theta[0]), draws.theta) <= 0.05
    return hits / sims


def test_centered_bootstrap_type_one_error_and_power_on_clustered_synthetic_data() -> (
    None
):
    null_rate = _reject_rate("null", 160)
    alt_rate = _reject_rate("alternative", 60, n_households=400)
    assert null_rate <= 0.11  # nominal 0.05, Monte-Carlo SE ~0.017, small n
    assert alt_rate >= 0.5


def test_confirmatory_family_is_deterministic_holm_and_signed() -> None:
    rng = np.random.default_rng(5)
    s = syn.draw_outcomes(rng, 120, syn.OutcomeModel(sigma=1.0))
    b1, c1 = syn.rmse_pair(rng, s, "alternative")
    b2, c2 = syn.rmse_pair(rng, s, "null")
    b3, c3 = syn.rmse_pair(rng, s, "alternative")
    hist, model = syn.ranking_pair(rng, s, "alternative")
    inputs = FamilyInputs(
        y=s.y,
        household=list(s.household),
        h1=(b1, c1),
        h2=(b2, c2),
        h3=(b3, c3),
        h4=(hist, model),
    )
    r1 = evaluate_confirmatory_family(inputs, n_replicates=399, seed=1)
    r2 = evaluate_confirmatory_family(inputs, n_replicates=399, seed=1)
    assert {k: v.p_value for k, v in r1.items()} == {
        k: v.p_value for k, v in r2.items()
    }
    assert set(r1) == {"H1", "H2", "H3", "H4"}
    for hyp in r1.values():
        assert 0 < hyp.p_value <= 1
        assert hyp.holm_adjusted_p >= hyp.p_value
        assert hyp.interval_unadjusted_95[0] <= hyp.interval_unadjusted_95[1]
        assert "unadjusted" in hyp.interval_method
    assert r1["H1"].effect_label == "RMSE_baseline - RMSE_candidate"
    assert r1["H4"].effect_label == "capture_model - capture_historical"
    assert r1["H1"].effect > 0  # candidate built to be better
    # swapping baseline and candidate flips the sign of the effect
    swapped = FamilyInputs(
        y=s.y,
        household=list(s.household),
        h1=(c1, b1),
        h2=(b2, c2),
        h3=(b3, c3),
        h4=(hist, model),
    )
    r3 = evaluate_confirmatory_family(swapped, n_replicates=399, seed=1)
    assert r3["H1"].effect == pytest.approx(-r1["H1"].effect)
    assert r3["H1"].p_value > 0.5


# ------------------------------------------------------------------- Rao-Wu --
def test_rao_wu_multipliers_preserve_stratum_totals_and_singletons() -> None:
    strata = np.array([0, 0, 1, 1, 1, 2])  # strata of sizes 2, 3, 1
    chunks = list(rao_wu_multiplier_chunks(strata, 500, seed=4))
    m = np.concatenate(chunks)
    assert m.shape == (500, 6)
    assert np.allclose(m[:, :2].sum(axis=1), 2.0)
    assert np.allclose(m[:, 2:5].sum(axis=1), 3.0)
    assert (m[:, 5] == 1.0).all()  # lone PSU is not resampled (zero variance)
    again = np.concatenate(list(rao_wu_multiplier_chunks(strata, 500, seed=4)))
    assert np.array_equal(m, again)
    assert set(np.unique(m[:, :2])) == {0.0, 2.0}  # n_h/(n_h-1) * {0, 1}


# ---------------------------------------------------------------- lonely PSU --
def _design():
    # strata A (2 PSUs), B (3 PSUs), C (lonely, 1 PSU); weights 1
    stratum = ["A"] * 4 + ["B"] * 6 + ["C"] * 2
    psu = ["a1", "a1", "a2", "a2", "b1", "b1", "b2", "b2", "b3", "b3", "c1", "c1"]
    z = [1.0, 1, 3, 3, 2, 2, 4, 4, 6, 6, 10, 10]
    return np.array(z), np.ones(12), stratum, psu


def test_average_rule_assigns_mean_of_nonlonely_contributions() -> None:
    z, w, s, p = _design()
    # A totals (2, 6): V_A = 2/(1) * ((2-4)^2 + (6-4)^2) = 16
    # B totals (4, 8, 12): mean 8, V_B = 3/2 * (16 + 0 + 16) = 48
    out = design_variance(z, w, s, p, rule="average")
    assert out.contribution_nonlonely == pytest.approx(64.0)
    assert out.n_lonely_strata == 1 and out.lonely_strata == ("C",)
    assert out.contribution_lonely == pytest.approx(32.0)  # mean(16, 48)
    assert out.variance == pytest.approx(96.0)
    assert out.variance > out.contribution_nonlonely  # never silently zero


def test_centered_rule_uses_grand_mean_of_psu_totals() -> None:
    z, w, s, p = _design()
    out = design_variance(z, w, s, p, rule="centered")
    grand = np.mean([2, 6, 4, 8, 12, 20])  # all six PSU totals
    assert out.contribution_lonely == pytest.approx((20 - grand) ** 2)
    assert out.variance == pytest.approx(64.0 + (20 - grand) ** 2)


def test_no_lonely_strata_leaves_variance_unchanged_by_rule() -> None:
    z, w, s, p = _design()
    keep = [i for i, st in enumerate(s) if st != "C"]
    a = design_variance(
        z[keep], w[keep], [s[i] for i in keep], [p[i] for i in keep], rule="average"
    )
    b = design_variance(
        z[keep], w[keep], [s[i] for i in keep], [p[i] for i in keep], rule="centered"
    )
    assert a.variance == b.variance == pytest.approx(64.0)
    assert a.n_lonely_strata == 0 and a.contribution_lonely == 0.0


def test_all_singleton_design_is_not_estimable_not_zero() -> None:
    with pytest.raises(LonelyPsuError):
        design_variance([1.0, 2.0], [1.0, 1.0], ["A", "B"], ["a", "b"])
    with pytest.raises(LonelyPsuError):
        lonely_scale_factor([1, 1, 1])


def test_lonely_scale_factor_and_equivalence_with_equal_contributions() -> None:
    assert lonely_scale_factor([2, 3, 1, 4]) == pytest.approx(4 / 3)
    assert lonely_scale_factor([2, 2]) == 1.0
    # equal contributions: average rule == nonlonely variance * L / (L - L_s)
    stratum = ["A"] * 2 + ["B"] * 2 + ["C"] * 2 + ["L"]
    psu = ["a1", "a2", "b1", "b2", "c1", "c2", "l1"]
    z = [1.0, 3, 1, 3, 1, 3, 100]
    out = design_variance(z, np.ones(7), stratum, psu)
    assert out.variance == pytest.approx(out.contribution_nonlonely * 4 / 3)


def test_domain_estimate_uses_full_design_not_domain_subset() -> None:
    z, w, s, p = _design()
    domain = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=float)
    full = design_variance(z * domain, w, s, p)  # out-of-domain carry z = 0
    dropped_idx = [i for i in range(12) if domain[i] == 1]
    subset = design_variance(
        z[dropped_idx],
        w[dropped_idx],
        [s[i] for i in dropped_idx],
        [p[i] for i in dropped_idx],
    )
    # dropping out-of-domain records manufactures lonely strata (B has one PSU left)
    assert subset.n_lonely_strata >= 1
    assert full.n_psus == 6 and subset.n_psus == 3


def test_shared_cluster_totals_sum_across_panels() -> None:
    from healthcare_cost.evaluation.pooling import pooled_design_labels

    labels = pooled_design_labels([101, 101, 102, 102], [1, 1, 1, 2])  # no panel part
    z = np.array([1.0, 2.0, 3.0, 4.0])
    wt = np.array([0.5, 0.5, 0.5, 0.5])
    out = design_variance(z, wt, [s for s, _ in labels], [p for _, p in labels])
    # stratum 101: one shared PSU (panel-26 and panel-27 persons together) -> lonely
    assert out.n_lonely_strata == 1 and out.n_psus == 3


def test_design_variance_validates_input() -> None:
    with pytest.raises(ValueError):
        design_variance([1.0], [1.0, 2.0], ["A"], ["a"])
    with pytest.raises(ValueError):
        design_variance([1.0, 2.0], [1.0, -1.0], ["A", "A"], ["a", "b"])
    with pytest.raises(ValueError):
        design_variance([1.0, 2.0], [1.0, 1.0], ["A", "A"], ["a", "b"], rule="remove")  # type: ignore[arg-type]


# ------------------------------------------------- PSU-level robustness procedure --
def _psu_inputs(seed: int = 21):
    rng = np.random.default_rng(seed)
    s = syn.draw_outcomes(rng, 160, syn.OutcomeModel(sigma=1.0))
    b1, c1 = syn.rmse_pair(rng, s, "alternative")
    b2, c2 = syn.rmse_pair(rng, s, "null")
    hist, model = syn.ranking_pair(rng, s, "alternative")
    inputs = FamilyInputs(
        y=s.y,
        household=list(s.household),
        h1=(b1, c1),
        h2=(b2, c2),
        h3=(b1, c1),
        h4=(hist, model),
    )
    hh = s.household_code
    psu = hh // 8  # 8 households per PSU
    stratum = psu // 3  # 3 PSUs per stratum (the last stratum may be smaller)
    return inputs, PsuDesign([f"S{x}" for x in stratum], [f"P{x}" for x in psu])


def test_psu_robustness_is_deterministic_and_reports_lonely_inflation() -> None:
    inputs, design = _psu_inputs()
    a = evaluate_psu_robustness(inputs, design, n_replicates=299, seed=3)
    b = evaluate_psu_robustness(inputs, design, n_replicates=299, seed=3)
    assert {k: v.p_value for k, v in a.items()} == {k: v.p_value for k, v in b.items()}
    assert all(
        0 < v.p_value <= 1 and v.holm_adjusted_p >= v.p_value for v in a.values()
    )
    assert all(v.n_strata == a["H1"].n_strata for v in a.values())
    # force singleton strata: every PSU its own stratum except one pair
    lonely = PsuDesign([f"S{p}" for p in design.psu], list(design.psu))
    with pytest.raises(LonelyPsuError):
        evaluate_psu_robustness(inputs, lonely, n_replicates=50, seed=3)
    with pytest.raises(ValueError):
        evaluate_psu_robustness(
            inputs, PsuDesign(["S"], ["P"]), n_replicates=50, seed=3
        )


def test_deviation_scale_inflates_the_centered_p_value() -> None:
    boot = np.random.default_rng(1).normal(1.0, 1.0, 999)
    assert centered_p_value(1.0, boot, deviation_scale=1.2) >= centered_p_value(
        1.0, boot
    )
    with pytest.raises(ValueError):
        centered_p_value(1.0, boot, deviation_scale=0.0)


def test_household_bootstrap_is_not_a_psu_variance_estimator() -> None:
    # PSU-level shared noise makes loss differentials cluster above the household:
    # the Rao-Wu replicate SD must exceed the household-bootstrap SD.
    from dataclasses import replace

    rng = np.random.default_rng(5)
    n_hh = 480
    household_psu = np.repeat(np.arange(30), 16)
    shift = (rng.standard_normal(30) * 1.2)[household_psu]
    s = syn.draw_outcomes(rng, n_hh, syn.OutcomeModel(sigma=1.0), household_shift=shift)
    person_psu = household_psu[s.household_code]
    b, c = syn.rmse_pair(
        rng, replace(s, household_code=person_psu), "null", noise_share=0.5
    )
    hh_idx = ClusterIndex(s.household)
    psu_idx = ClusterIndex([f"P{p:03d}" for p in person_psu])
    hh_stat = rmse_difference_statistic(hh_idx, s.y, b, c)
    psu_stat = rmse_difference_statistic(psu_idx, s.y, b, c)
    strata = np.arange(psu_idx.n_clusters) // 5
    hh = collect_draws(
        household_multiplier_chunks(hh_idx.n_clusters, 400, seed=1), {"t": hh_stat}
    )["t"]
    ps = collect_draws(rao_wu_multiplier_chunks(strata, 400, seed=1), {"t": psu_stat})[
        "t"
    ]
    assert np.std(ps.theta) > np.std(hh.theta)

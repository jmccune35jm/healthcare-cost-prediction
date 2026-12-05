"""Estimator adapters and metrics, with independent-implementation cross-checks."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest
import statsmodels.api as sm
from sklearn.metrics import mean_tweedie_deviance

from healthcare_cost.modeling import metrics, spec
from healthcare_cost.modeling.estimators import (
    FITTERS,
    FitContext,
    FitFailureError,
    apply_nonnegative_rule,
)

CTX = FitContext(seed=5, n_jobs=1)
OLS = spec.grid_ids("ols")[0]


def design(n: int = 600, p: int = 6, seed: int = 1, zero_share: float = 0.2):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, p))
    mu = np.exp(6.0 + 0.5 * x[:, 0] - 0.3 * x[:, 1])
    y = rng.gamma(1.5, mu / 1.5)
    y[rng.random(n) < zero_share] = 0.0
    return x, y


# ------------------------------------------------------------------ OLS / ridge
def test_ols_matches_statsmodels_on_full_rank_design() -> None:
    x, y = design(zero_share=0.0)
    xt = np.random.default_rng(9).normal(size=(50, x.shape[1]))
    out = FITTERS["ols"].fit_predict(x, y, xt, CTX)[OLS]
    ref = (
        sm.OLS(y, sm.add_constant(x))
        .fit()
        .predict(sm.add_constant(xt, has_constant="add"))
    )
    assert out.ok and np.allclose(out.pred_raw, ref, rtol=1e-8, atol=1e-6)
    assert out.diagnostics["rank_deficient"] is False


def test_ols_rank_deficiency_gives_deterministic_minimum_norm_solution() -> None:
    x, y = design(zero_share=0.0)
    x = np.column_stack([x, x[:, 0] + x[:, 1]])  # exact dependence
    xt = np.random.default_rng(9).normal(size=(40, 6))
    xt = np.column_stack([xt, xt[:, 0] + xt[:, 1]])
    a = FITTERS["ols"].fit_predict(x, y, xt, CTX)[OLS]
    b = FITTERS["ols"].fit_predict(x, y, xt, CTX)[OLS]
    assert a.ok and a.diagnostics["rank_deficient"] is True
    assert np.array_equal(a.pred_raw, b.pred_raw)
    pinv = np.linalg.pinv(np.column_stack([np.ones(len(x)), x]), rcond=spec.RANK_RCOND)
    ref = np.column_stack([np.ones(len(xt)), xt]) @ (pinv @ y)
    assert np.allclose(a.pred_raw, ref, rtol=1e-7, atol=1e-5)


def test_ridge_matches_closed_form_with_unpenalized_intercept() -> None:
    x, y = design(zero_share=0.0)
    xt = np.random.default_rng(2).normal(size=(30, x.shape[1]))
    out = FITTERS["ridge"].fit_predict(x, y, xt, CTX)
    for cid, oc in out.items():
        alpha = spec.config_by_id("ridge", cid).params["alpha"]
        xc, yc = x - x.mean(axis=0), y - y.mean()
        beta = np.linalg.solve(xc.T @ xc + alpha * np.eye(x.shape[1]), xc.T @ yc)
        ref = (xt - x.mean(axis=0)) @ beta + y.mean()
        assert oc.ok and np.allclose(oc.pred_raw, ref, rtol=1e-7, atol=1e-5), cid


def test_ridge_alpha_grid_is_the_protocol_grid() -> None:
    alphas = sorted(c.params["alpha"] for c in spec.GRIDS["ridge"])
    assert alphas == [0.1, 1.0, 10.0, 100.0, 1000.0]
    assert "ridge" not in {f for r in spec.PROCEDURES.values() for f in r}


# --------------------------------------------------------------------- GLM families
def test_tweedie_matches_statsmodels_glm_at_zero_penalty() -> None:
    x, y = design()
    xt = np.random.default_rng(3).normal(size=(40, x.shape[1]))
    cid = next(
        c.id
        for c in spec.GRIDS["tweedie"]
        if c.params["alpha"] == 0 and c.params["power"] == 1.5
    )
    oc = FITTERS["tweedie"].fit_predict(x, y, xt, CTX, [cid])[cid]
    ref = (
        sm.GLM(y, sm.add_constant(x), family=sm.families.Tweedie(var_power=1.5))
        .fit()
        .predict(sm.add_constant(xt, has_constant="add"))
    )
    assert oc.ok and np.allclose(oc.pred_raw, ref, rtol=2e-3)
    assert np.all(
        oc.pred_raw > 0
    )  # log link: strictly positive means, zeros allowed in y


def test_two_part_equals_logistic_times_positive_only_gamma() -> None:
    x, y = design()
    xt = np.random.default_rng(4).normal(size=(40, x.shape[1]))
    cfg = next(c for c in spec.GRIDS["two_part"] if c.params["alpha"] == 0)
    oc = FITTERS["two_part"].fit_predict(x, y, xt, CTX, [cfg.id])[cfg.id]
    assert oc.ok
    pos = y > 0
    gamma = sm.GLM(
        y[pos],
        sm.add_constant(x[pos]),
        family=sm.families.Gamma(sm.families.links.Log()),
    ).fit()
    mu = gamma.predict(sm.add_constant(xt, has_constant="add"))
    assert np.allclose(oc.extras["mu_positive"], mu, rtol=2e-3)
    assert np.allclose(oc.pred_raw, oc.extras["p_positive"] * oc.extras["mu_positive"])
    assert np.all((oc.extras["p_positive"] >= 0) & (oc.extras["p_positive"] <= 1))


def test_two_part_gamma_ignores_zero_rows_entirely() -> None:
    x, y = design()
    xt = np.random.default_rng(4).normal(size=(20, x.shape[1]))
    cfg = spec.GRIDS["two_part"][0]
    a = FITTERS["two_part"].fit_predict(x, y, xt, CTX, [cfg.id])[cfg.id]
    x2 = x.copy()
    x2[y == 0] = 50.0  # destroy the features of the zero-outcome rows
    b = FITTERS["two_part"].fit_predict(x2, y, xt, CTX, [cfg.id])[cfg.id]
    assert np.allclose(a.extras["mu_positive"], b.extras["mu_positive"], rtol=1e-9)
    assert not np.allclose(a.extras["p_positive"], b.extras["p_positive"])


def test_two_part_shared_component_fits_equal_independent_fits() -> None:
    x, y = design()
    xt = np.random.default_rng(4).normal(size=(20, x.shape[1]))
    ids = spec.grid_ids("two_part")
    together = FITTERS["two_part"].fit_predict(x, y, xt, CTX, ids)
    for cid in (ids[0], ids[-1]):
        alone = FITTERS["two_part"].fit_predict(x, y, xt, CTX, [cid])[cid]
        assert np.array_equal(together[cid].pred_raw, alone.pred_raw)


def test_degenerate_class_and_too_few_positives_are_recorded_not_replaced() -> None:
    x, y = design(n=200)
    all_zero = np.zeros_like(y)
    oc = FITTERS["two_part"].fit_predict(x, all_zero, x[:5], CTX)
    assert all(not o.ok and o.failure == "degenerate_class" for o in oc.values())
    sparse = np.zeros_like(y)
    sparse[:15] = 1000.0  # 15 positives: enough for the logistic part, not for Gamma
    oc = FITTERS["two_part"].fit_predict(x, sparse, x[:5], CTX)
    assert all(not o.ok and o.failure == "too_few_positives" for o in oc.values())
    assert all(o.pred_raw is None for o in oc.values())  # no mean substitution


def test_nonconvergence_is_a_recorded_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    x, y = design()
    monkeypatch.setattr(spec, "SOLVER_MAX_ITER", 1)
    oc = FITTERS["tweedie"].fit_predict(x, y, x[:5], CTX)
    assert {o.failure for o in oc.values()} == {"not_converged"}
    assert all(o.pred_raw is None for o in oc.values())


def test_prediction_explosion_is_a_failure_not_a_cap() -> None:
    x, y = design(zero_share=0.0)
    xt = np.full((3, x.shape[1]), 1e6)  # extrapolation far outside the training range
    oc = FITTERS["ols"].fit_predict(x, y, xt, CTX)[OLS]
    assert not oc.ok and oc.failure == "prediction_explosion"


def test_failure_reasons_are_closed_set() -> None:
    with pytest.raises(ValueError):
        FitFailureError("made_up_reason")
    assert {"not_converged", "prediction_explosion", "degenerate_class"} <= set(
        spec.FAILURE_REASONS
    )


# --------------------------------------------------------------------- trees
def test_tree_models_fit_zeros_and_respect_training_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(spec.FIXED_PARAMETERS["rf"], "n_estimators", 20)
    x, y = design(n=300)
    xt = np.random.default_rng(8).normal(size=(30, x.shape[1])) * 3
    rf = FITTERS["rf"].fit_predict(x, y, xt, CTX, [spec.GRIDS["rf"][0].id])
    (rf_oc,) = rf.values()
    assert (
        rf_oc.ok and rf_oc.pred_raw.min() >= y.min() and rf_oc.pred_raw.max() <= y.max()
    )
    hgb = FITTERS["hgb"].fit_predict(x, y, xt, CTX, [spec.GRIDS["hgb"][0].id])
    (h_oc,) = hgb.values()
    assert h_oc.ok and np.all(np.isfinite(h_oc.pred_raw))


def test_tree_fits_are_reproducible_given_the_seed_within_tolerance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(spec.FIXED_PARAMETERS["rf"], "n_estimators", 20)
    x, y = design(n=300)
    cid = spec.GRIDS["rf"][0].id
    a = FITTERS["rf"].fit_predict(x, y, x[:20], FitContext(7, 1), [cid])[cid]
    b = FITTERS["rf"].fit_predict(x, y, x[:20], FitContext(7, 2), [cid])[cid]
    # parallel prediction may change the floating-point summation order of the trees
    assert np.allclose(
        a.pred_raw, b.pred_raw, rtol=spec.RELATIVE_REPRODUCIBILITY_TOLERANCE, atol=0.0
    )


def test_nonnegative_rule_is_a_clip_at_zero_and_counts() -> None:
    clipped, n = apply_nonnegative_rule(np.array([-5.0, 0.0, 3.0]))
    assert clipped.tolist() == [0.0, 0.0, 3.0] and n == 1


def test_grids_match_the_approved_protocol() -> None:
    assert len(spec.GRIDS["two_part"]) == 12 and len(spec.GRIDS["tweedie"]) == 12
    tw = {(c.params["power"], c.params["alpha"]) for c in spec.GRIDS["tweedie"]}
    assert tw == {(p, a) for p in (1.1, 1.5, 1.9) for a in (0.0, 0.01, 0.1, 1.0)}
    tp = {(c.params["C"], c.params["alpha"]) for c in spec.GRIDS["two_part"]}
    assert tp == {(c, a) for c in (0.1, 1.0, 10.0) for a in (0.0, 0.01, 0.1, 1.0)}
    rf = {
        (c.params["max_depth"], c.params["min_samples_leaf"], c.params["max_features"])
        for c in spec.GRIDS["rf"]
    }
    assert rf == {
        (d, leaf, f) for d in (8, 16, None) for leaf in (10, 30) for f in (0.5, 1.0)
    }
    assert spec.FIXED_PARAMETERS["rf"]["n_estimators"] == 200
    assert len(spec.GRIDS["hgb"]) <= 12
    assert all(len(g) <= spec.MAX_CONFIGS_PER_FAMILY for g in spec.GRIDS.values())
    assert len(spec.GRIDS["ols"]) == 1


# --------------------------------------------------------------------- metrics
def py_mse(y, p):
    return sum((a - b) ** 2 for a, b in zip(y, p, strict=True)) / len(y)


def test_primary_rmse_is_person_pooled_and_distinct_from_equal_panel_and_mean_of_rmses() -> (
    None
):
    y = np.array([0.0, 10.0, 0.0, 100.0, 0.0, 50.0])
    p = np.array([0.0, 0.0, 0.0, 0.0, 10.0, 10.0])
    panel = np.array(["A", "A", "B", "B", "B", "B"])
    mse = metrics.mse_by_panel(y, p, panel)
    assert mse["A"] == py_mse([0.0, 10.0], [0.0, 0.0])
    assert mse["B"] == py_mse([0.0, 100.0, 0.0, 50.0], [0.0, 0.0, 10.0, 10.0])
    person = metrics.person_pooled_rmse(y, p)
    assert math.isclose(person, math.sqrt(py_mse(y, p)))
    equal = metrics.equal_panel_rmse(mse)
    assert math.isclose(equal, math.sqrt((mse["A"] + mse["B"]) / 2))
    mean_of_rmse = (math.sqrt(mse["A"]) + math.sqrt(mse["B"])) / 2
    assert not math.isclose(person, equal)
    assert not math.isclose(equal, mean_of_rmse)
    assert not math.isclose(person, mean_of_rmse)
    ev = metrics.evaluate_predictions(y, np.maximum(p, 0), panel)
    assert math.isclose(ev["pooled"]["rmse"], person)
    assert math.isclose(ev["equal_panel"]["rmse"], equal)
    assert math.isclose(
        ev["equal_panel"]["mean_of_panel_rmse_not_pooled"], mean_of_rmse
    )


def test_tweedie_deviance_matches_independent_implementations() -> None:
    rng = np.random.default_rng(0)
    y = np.where(rng.random(300) < 0.2, 0.0, rng.gamma(1.0, 900.0, 300))
    mu = rng.gamma(2.0, 400.0, 300) + 1.0
    got, n_floor = metrics.tweedie_deviance(y, mu)
    assert n_floor == 0
    assert math.isclose(got, mean_tweedie_deviance(y, mu, power=1.5), rel_tol=1e-9)
    p = 1.5
    manual = sum(
        2
        * (
            (a ** (2 - p) / ((1 - p) * (2 - p)) if a > 0 else 0.0)
            - a * m ** (1 - p) / (1 - p)
            + m ** (2 - p) / (2 - p)
        )
        for a, m in zip(y.tolist(), mu.tolist(), strict=True)
    ) / len(y)
    assert math.isclose(got, manual, rel_tol=1e-9)


def test_tweedie_deviance_floor_applies_only_inside_the_deviance() -> None:
    y = np.array([0.0, 100.0])
    pred = np.array([0.0, 0.2])
    dev, n_floor = metrics.tweedie_deviance(y, pred)
    assert n_floor == 2
    assert math.isclose(dev, mean_tweedie_deviance(y, np.array([1.0, 1.0]), power=1.5))
    # zero-prediction zero-outcome deviance equals 2 * floor^0.5 / 0.5
    assert math.isclose(
        metrics.tweedie_deviance(np.array([0.0]), np.array([0.0]))[0], 4.0
    )
    with pytest.raises(ValueError):
        metrics.tweedie_deviance(y, pred, power=2.5)


def manual_average_ranks(a):
    order = sorted(range(len(a)), key=lambda i: a[i])
    ranks = [0.0] * len(a)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and a[order[j + 1]] == a[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def test_spearman_matches_manual_rank_correlation() -> None:
    rng = np.random.default_rng(1)
    y = np.round(rng.gamma(1.0, 3.0, 200))  # many ties
    p = np.round(y * 0.5 + rng.normal(size=200) * 2)
    ry, rp = manual_average_ranks(y.tolist()), manual_average_ranks(p.tolist())
    my, mp = sum(ry) / len(ry), sum(rp) / len(rp)
    num = sum((a - my) * (b - mp) for a, b in zip(ry, rp, strict=True))
    den = math.sqrt(sum((a - my) ** 2 for a in ry) * sum((b - mp) ** 2 for b in rp))
    assert math.isclose(metrics.spearman(y, p), num / den, rel_tol=1e-9)
    assert metrics.spearman(y, np.ones_like(y)) is None  # constant ranking: undefined


def test_capture_share_matches_independent_implementation_with_ties() -> None:
    rng = np.random.default_rng(2)
    n = 137
    y = rng.gamma(0.7, 1000.0, n)
    score = np.round(rng.gamma(1.0, 50.0, n))  # heavy ties
    for frac in (Fraction(5, 100), Fraction(1, 100), Fraction(10, 100)):
        k = math.ceil(frac * n)
        order = sorted(range(n), key=lambda i: (-score[i], i))  # ties: ascending index
        want = math.fsum(y[i] for i in order[:k]) / math.fsum(y)
        assert math.isclose(
            metrics.capture_share(y, score, float(frac)), want, rel_tol=1e-12
        )
    block = metrics.capture_block(y, y)
    assert math.isclose(
        block["top_5pct"]["model"], block["top_5pct"]["perfect_hindsight"]
    )
    assert (
        block["top_5pct"]["random_expectation"] == block["top_5pct"]["capacity_k"] / n
    )


def test_evaluate_predictions_secondary_metrics_agree_with_manual_values() -> None:
    rng = np.random.default_rng(3)
    y = np.where(rng.random(120) < 0.3, 0.0, rng.gamma(1.0, 800.0, 120))
    pred = np.maximum(y * 0.6 + rng.normal(0, 100, 120), 0.0)
    panel = np.array(["HC-244"] * 60 + ["HC-252"] * 60)
    res = metrics.evaluate_predictions(y, pred, panel)
    for lab, sl in (("HC-244", slice(0, 60)), ("HC-252", slice(60, 120))):
        yy, pp = y[sl].tolist(), pred[sl].tolist()
        got = res["panels"][lab]
        assert math.isclose(got["mse"], py_mse(yy, pp), rel_tol=1e-12)
        assert math.isclose(
            got["mae"], sum(abs(a - b) for a, b in zip(yy, pp, strict=True)) / 60
        )
        assert math.isclose(
            got["bias"], sum(b - a for a, b in zip(yy, pp, strict=True)) / 60
        )
        assert math.isclose(
            got["aggregate_relative_error"],
            (sum(pp) - sum(yy)) / sum(yy),
            rel_tol=1e-12,
        )
        assert math.isclose(
            got["observed_over_expected"], sum(yy) / sum(pp), rel_tol=1e-12
        )
    assert math.isclose(
        res["pooled"]["rmse"],
        math.sqrt(
            (res["panels"]["HC-244"]["mse"] + res["panels"]["HC-252"]["mse"]) / 2
        ),
    )
    with pytest.raises(ValueError):
        metrics.evaluate_predictions(y, pred - 10_000.0, panel)  # negative predictions


def test_weighted_evaluation_uses_the_same_rows_and_weights() -> None:
    y = np.array([10.0, 0.0, 30.0, 40.0, 0.0, 5.0])
    pred = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    panel = np.array(["A", "A", "A", "B", "B", "B"])
    w = np.array([1.0, 3.0, 1.0, 2.0, 2.0, 0.0])
    in_bc = np.array([True, True, True, True, True, True])
    res = metrics.weighted_bc_evaluation(y, pred, panel, w, in_bc)
    assert res["n_rows"] == 5  # zero weight row removed from both versions
    assert math.isclose(res["survey_weighted"]["panel_mse"]["A"], (100 + 900) / 5)
    assert math.isclose(res["unweighted_same_population"]["panel_mse"]["A"], 1000 / 3)
    in_bc[2] = False
    assert metrics.weighted_bc_evaluation(y, pred, panel, w, in_bc)["n_rows"] == 4


def test_two_part_diagnostics_independent_values() -> None:
    y = np.array([0.0, 0.0, 100.0, 200.0])
    p = np.array([0.1, 0.4, 0.8, 0.9])
    mu = np.array([50.0, 60.0, 150.0, 100.0])
    d = metrics.two_part_diagnostics(y, p, mu, n_bins=2)
    brier = ((0.1 - 0) ** 2 + (0.4 - 0) ** 2 + (0.8 - 1) ** 2 + (0.9 - 1) ** 2) / 4
    assert math.isclose(d["brier_score"], brier)
    assert d["positive_severity"]["n_positive"] == 2
    assert math.isclose(d["positive_severity"]["rmse"], math.sqrt((50**2 + 100**2) / 2))
    assert d["calibration_bins"][0]["observed_rate"] == 0.0


def test_high_cost_threshold_uses_greater_equal_and_auc_matches_pairs() -> None:
    y = np.array([10.0, 25_000.0, 24_999.99, 60_000.0, 5.0, 25_000.0])
    score = np.array([1.0, 5.0, 2.0, 6.0, 0.5, 4.0])
    d = metrics.high_cost_discrimination(y, score, 25_000.0)
    assert d["n_events"] == 3  # >= includes exactly 25,000
    pos, neg = score[y >= 25_000], score[y < 25_000]
    pairs = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (
        len(pos) * len(neg)
    )
    assert math.isclose(d["auc"], pairs)
    assert (
        metrics.high_cost_discrimination(np.zeros(4), score[:4], 25_000.0)["auc"]
        is None
    )

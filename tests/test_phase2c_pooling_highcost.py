"""Phase 2C tests: composite weights, pooled estimators, RMSE aggregation, high-cost.

Synthetic inputs only.
"""

from __future__ import annotations

import math
from decimal import Decimal

import numpy as np
import pytest

from healthcare_cost.data import price_index as pix
from healthcare_cost.evaluation import high_cost as hc
from healthcare_cost.evaluation import pooling as pool

# ------------------------------------------------------------------ pooling --
P26 = {"x": [1.0, 2.0, 3.0, 4.0], "w": [10.0, 10.0, 20.0, 60.0]}  # total weight 100
P27 = {"x": [10.0, 20.0], "w": [250.0, 250.0]}  # total weight 500


def test_composite_weights_halve_longwt_for_two_panels() -> None:
    cw = pool.composite_weights({"p26": P26["w"], "p27": P27["w"]})
    assert cw["p26"].tolist() == [5.0, 5.0, 10.0, 30.0]
    assert cw["p27"].tolist() == [125.0, 125.0]
    # the compositing factors sum to one across panels
    assert sum(1 / len(cw) for _ in cw) == pytest.approx(1.0)
    three = pool.composite_weights({"a": [2.0], "b": [2.0], "c": [2.0]})
    assert three["a"].tolist() == [pytest.approx(2 / 3)]
    with pytest.raises(ValueError):
        pool.composite_weights({})
    with pytest.raises(ValueError):
        pool.composite_weights({"a": [-1.0, 1.0]})


def test_composite_total_is_estimator_a() -> None:
    values = {"p26": P26["x"], "p27": P27["x"]}
    weights = {"p26": P26["w"], "p27": P27["w"]}
    expected = 0.5 * np.dot(P26["w"], P26["x"]) + 0.5 * np.dot(P27["w"], P27["x"])
    assert pool.composite_total(values, weights) == pytest.approx(expected)
    # equals the average of the two panel totals
    totals = [np.dot(P26["w"], P26["x"]), np.dot(P27["w"], P27["x"])]
    assert pool.composite_total(values, weights) == pytest.approx(np.mean(totals))
    with pytest.raises(ValueError):
        pool.composite_total({"p26": P26["x"]}, weights)


def test_equal_panel_mean_differs_from_composite_ratio_and_pooled_mean() -> None:
    values = {"p26": P26["x"], "p27": P27["x"]}
    weights = {"p26": P26["w"], "p27": P27["w"]}
    m26 = np.dot(P26["w"], P26["x"]) / 100.0  # 3.2
    m27 = 15.0
    b = pool.equal_panel_weighted_mean(values, weights)
    assert b == pytest.approx((m26 + m27) / 2)
    ratio = pool.composite_ratio_mean(values, weights)
    assert ratio == pytest.approx((100 * m26 + 500 * m27) / 600)
    assert ratio != pytest.approx(b)  # panel totals differ, so the estimators differ
    proportional = pool.proportional_panel_mean(values)
    assert proportional == pytest.approx(np.mean(P26["x"] + P27["x"]))
    assert proportional != pytest.approx(b)


def test_equal_panel_mean_equals_composite_ratio_when_panel_totals_match() -> None:
    values = {"a": [1.0, 3.0], "b": [5.0, 9.0]}
    weights = {"a": [2.0, 2.0], "b": [1.0, 3.0]}  # both panels total weight 4
    assert pool.equal_panel_weighted_mean(values, weights) == pytest.approx(
        pool.composite_ratio_mean(values, weights)
    )


def test_normalized_weights_are_within_panel() -> None:
    assert pool.normalized_weights([1.0, 3.0]).tolist() == [0.25, 0.75]
    assert pool.weighted_mean([1.0, 3.0], [1.0, 3.0]) == pytest.approx(2.5)
    with pytest.raises(ValueError):
        pool.normalized_weights([0.0, 0.0])
    with pytest.raises(ValueError):
        pool.weighted_mean([1.0, 2.0], [1.0])


def test_unweighted_panel_equal_versus_person_pooled() -> None:
    values = {"a": [1.0, 1.0, 1.0, 1.0], "b": [5.0]}
    assert pool.equal_panel_mean(values) == pytest.approx(3.0)
    assert pool.proportional_panel_mean(values) == pytest.approx(1.8)


def test_rmse_aggregation_conventions() -> None:
    mse = {"p26": 4.0, "p27": 16.0}
    pooled = pool.pooled_rmse(mse)
    avg_rmse = pool.mean_of_panel_rmse(mse)
    assert pooled == pytest.approx(math.sqrt(10.0))  # sqrt of the equal-weighted MSE
    assert avg_rmse == pytest.approx(3.0)  # average of 2 and 4
    assert pooled > avg_rmse  # Jensen
    same = {"a": 9.0, "b": 9.0}
    assert pool.pooled_rmse(same) == pytest.approx(pool.mean_of_panel_rmse(same))
    for bad in ({}, {"a": -1.0}, {"a": float("nan")}):
        with pytest.raises(ValueError):
            pool.pooled_rmse(bad)
        with pytest.raises(ValueError):
            pool.mean_of_panel_rmse(bad)


def test_pooled_rmse_is_additive_in_loss_not_in_rmse() -> None:
    # the equal-weighted pooled MSE equals the stacked-panel MSE for equal sizes
    rng = np.random.default_rng(1)
    e1, e2 = rng.normal(size=500), rng.normal(size=500) * 3
    mse = {"a": float(np.mean(e1**2)), "b": float(np.mean(e2**2))}
    stacked = float(np.mean(np.concatenate([e1, e2]) ** 2))
    assert pool.pooled_rmse(mse) ** 2 == pytest.approx(stacked)


def test_pooled_design_labels_have_no_panel_component() -> None:
    a = pool.pooled_design_labels([1001, 1002], [1, 2])
    b = pool.pooled_design_labels([1001, 1002], [1, 2])
    assert a == b == [("1001", "1"), ("1002", "2")]
    with pytest.raises(ValueError):
        pool.pooled_design_labels([1], [1, 2])


# ---------------------------------------------------------------- high cost --
def test_fixed_thresholds_are_constant_2024_dollars_and_inclusive() -> None:
    assert hc.FIXED_THRESHOLDS_CONSTANT_2024 == (25_000, 50_000, 100_000)
    flags = hc.high_cost_flags([24_999.0, 25_000.0, 25_001.0], 25_000)
    assert flags.tolist() == [False, True, True]  # >= threshold
    with pytest.raises(ValueError):
        hc.high_cost_flags([1.0], float("nan"))
    with pytest.raises(ValueError):
        hc.high_cost_flags([-1.0], 5.0)


def test_nominal_equivalents_use_each_years_own_index() -> None:
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    index = pix.load_index(json.loads((root / "configs/price_index.json").read_text()))
    assert index[2021] == Decimal("107.573") and index[2024] == Decimal("116.049")
    for year in (2021, 2022, 2023, 2024):
        nominal = pix.convert_threshold_to_nominal(
            Decimal(25_000), reference_year=year, index=index
        )
        assert float(nominal) == pytest.approx(
            25_000 * float(index[year] / index[2024])
        )
    # a Y1 dollar variable uses the first calendar year, a Y2 variable the second
    y1 = pix.convert_monetary_variable(
        1000,
        units="nominal US dollars of the first year",
        period="Y1",
        panel_years=(2022, 2023),
        index=index,
    )
    y2 = pix.convert_monetary_variable(
        1000,
        units="nominal US dollars of the first year",
        period="Y2",
        panel_years=(2022, 2023),
        index=index,
    )
    assert float(y1) == pytest.approx(1000 * 116.049 / 110.256)
    assert float(y2) == pytest.approx(1000 * 116.049 / 113.121)
    with pytest.raises(pix.PriceIndexError):  # counts are never price-adjusted
        pix.convert_monetary_variable(
            3, units="count", period="Y1", panel_years=(2022, 2023), index=index
        )


def test_percentile_threshold_uses_lower_empirical_quantile() -> None:
    x = np.arange(1.0, 21.0)  # 1..20
    assert hc.training_fold_threshold(x, 0.95) == 19.0  # x_(ceil(0.95*20)) = x_(19)
    y = np.arange(1.0, 11.0)
    assert hc.training_fold_threshold(y, 0.95) == 10.0  # ceil(9.5) = 10
    # an observed value, never an interpolation
    z = np.array([0.0, 0.0, 0.0, 5.0, 100.0])
    assert hc.training_fold_threshold(z, 0.95) in set(z)


def test_fold_local_threshold_never_uses_its_own_fold() -> None:
    rng = np.random.default_rng(3)
    x = rng.pareto(2.0, 400) * 1000
    folds = np.arange(400) % 5
    base = hc.fold_local_thresholds(x, folds)
    altered = x.copy()
    altered[folds == 2] = 1e9  # corrupt only fold 2's values
    after = hc.fold_local_thresholds(altered, folds)
    assert after[2] == base[2]  # fold 2's threshold is unaffected by fold 2's values
    for f in (0, 1, 3, 4):
        assert after[f] > base[f]  # every other fold's training set changed
    assert base[2] == hc.training_fold_threshold(x[folds != 2])
    with pytest.raises(ValueError):
        hc.fold_local_thresholds(x, np.zeros(400, dtype=int))
    with pytest.raises(ValueError):
        hc.fold_local_thresholds(x, folds[:10])


def test_final_threshold_is_from_the_full_development_population() -> None:
    x = np.arange(1.0, 101.0)
    assert hc.final_threshold(x) == hc.training_fold_threshold(x) == 95.0


def test_h4_capacity_and_descriptive_capacities_are_exact_ceil() -> None:
    assert hc.h4_capacity(100) == 5
    assert hc.h4_capacity(101) == 6
    assert hc.h4_capacity(8601) == 431  # ceil(430.05)
    assert hc.h4_capacity(1) == 1
    caps = hc.descriptive_capacities(250)
    assert caps == {"top_1pct": 3, "top_10pct": 25}
    # H4 capacity is a ranking capacity, distinct from a threshold outcome
    assert hc.H4_CAPACITY_FRACTION == 0.05
    assert hc.PERCENTILE_LEVEL == 0.95

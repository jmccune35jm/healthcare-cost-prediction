"""Interval coverage, width and pinball loss."""

import math

import numpy as np
import pytest

from healthcare_cost.evaluation import (
    interval_coverage,
    mean_interval_width,
    pinball_loss,
)

Y = [1, 5, 10, 20]
LO = [0, 5, 11, 15]
HI = [2, 5, 12, 25]
# covered: yes, yes (closed degenerate interval), no (10 < 11), yes
W = [1, 1, 6, 2]


class TestCoverage:
    def test_hand_calculated(self):
        assert interval_coverage(Y, LO, HI) == pytest.approx(0.75)

    def test_weighted(self):
        # covered weights 1 + 1 + 2 = 4 of 10
        assert interval_coverage(Y, LO, HI, W) == pytest.approx(0.4)

    def test_bounds_are_inclusive(self):
        assert interval_coverage([0.0, 1.0], [0.0, 0.0], [1.0, 1.0]) == 1.0

    def test_just_outside_is_not_covered(self):
        assert interval_coverage([-1e-12, 1.0 + 1e-12], [0.0, 0.0], [1.0, 1.0]) == 0.0

    def test_extremes(self):
        assert interval_coverage([5, 6], [0, 0], [10, 10]) == 1.0
        assert interval_coverage([50, 60], [0, 0], [10, 10]) == 0.0

    def test_zero_weight_observation_ignored(self):
        assert interval_coverage(Y, LO, HI, [0, 0, 1, 0]) == 0.0
        assert interval_coverage(Y, LO, HI, [1, 0, 0, 0]) == 1.0

    def test_random_intervals_always_or_never_covering(self):
        rng = np.random.default_rng(1)
        y = rng.normal(size=200)
        c = interval_coverage(y, y - rng.random(200), y + rng.random(200))
        assert c == 1.0  # intervals built around y always cover it
        c = interval_coverage(y, y + 0.1 + rng.random(200), y + 2.0)
        assert c == 0.0  # intervals lying strictly above y never cover it

    def test_lower_above_upper_rejected(self):
        with pytest.raises(ValueError, match="lower must not exceed upper"):
            interval_coverage([1, 2], [0, 3], [2, 2])

    def test_validation(self):
        with pytest.raises(ValueError, match="equal length"):
            interval_coverage([1, 2], [0], [3])
        with pytest.raises(ValueError, match="finite"):
            interval_coverage([1, math.nan], [0, 0], [3, 3])
        with pytest.raises(ValueError, match="finite"):
            interval_coverage([1, 2], [0, -math.inf], [3, 3])
        with pytest.raises(ValueError, match="must not be empty"):
            interval_coverage([], [], [])
        with pytest.raises(ValueError, match="positive sum"):
            interval_coverage([1], [0], [2], [0])
        with pytest.raises(TypeError, match="real numeric"):
            interval_coverage(["a"], [0], [2])


class TestMeanWidth:
    def test_hand_calculated(self):
        # widths 2, 0, 1, 10
        assert mean_interval_width(LO, HI) == pytest.approx(3.25)

    def test_weighted(self):
        # (2*1 + 0*1 + 1*6 + 10*2) / 10
        assert mean_interval_width(LO, HI, W) == pytest.approx(2.8)

    def test_zero_width_intervals(self):
        assert mean_interval_width([3, 4], [3, 4]) == 0.0

    def test_validation(self):
        with pytest.raises(ValueError, match="lower must not exceed upper"):
            mean_interval_width([2], [1])
        with pytest.raises(ValueError, match="equal length"):
            mean_interval_width([1, 2], [3])
        with pytest.raises(ValueError, match="must not be empty"):
            mean_interval_width([], [])
        with pytest.raises(ValueError, match="nonnegative"):
            mean_interval_width([0, 0], [1, 1], [1, -1])


class TestPinballLoss:
    def test_hand_calculated_tau_090(self):
        # y=10, q=8: under-prediction d=2 -> 0.9*2 = 1.8
        # y=8,  q=10: over-prediction  d=-2 -> 0.1*2 = 0.2
        assert pinball_loss([10, 8], [8, 10], 0.9) == pytest.approx(1.0)
        assert pinball_loss([10], [8], 0.9) == pytest.approx(1.8)
        assert pinball_loss([8], [10], 0.9) == pytest.approx(0.2)

    def test_weighted(self):
        # (3 * 1.8 + 1 * 0.2) / 4
        assert pinball_loss([10, 8], [8, 10], 0.9, [3, 1]) == pytest.approx(1.4)

    def test_tau_half_is_half_the_mean_absolute_error(self):
        y, q = [10.0, 8.0, 3.0], [8.0, 10.0, 3.5]
        mae = np.mean(np.abs(np.subtract(y, q)))
        assert pinball_loss(y, q, 0.5) == pytest.approx(mae / 2)

    def test_perfect_forecast_is_zero(self):
        assert pinball_loss([1, 2, 3], [1, 2, 3], 0.3) == 0.0

    def test_asymmetry(self):
        # high tau penalizes under-prediction more than over-prediction
        assert pinball_loss([10], [9], 0.95) > pinball_loss([9], [10], 0.95)
        assert pinball_loss([10], [9], 0.05) < pinball_loss([9], [10], 0.05)

    def test_nonnegative(self):
        rng = np.random.default_rng(4)
        y, q = rng.normal(size=50), rng.normal(size=50)
        for tau in (0.01, 0.5, 0.99):
            assert pinball_loss(y, q, tau) >= 0.0

    def test_empirical_quantile_minimizes_loss(self):
        # y = 1..10, tau = 0.85 -> empirical quantile x_(ceil(8.5)) = 9 is the
        # unique minimizer over a constant forecast.
        y = np.arange(1, 11, dtype=float)
        grid = np.arange(0.0, 11.5, 0.5)
        losses = [pinball_loss(y, np.full(10, q), 0.85) for q in grid]
        assert grid[int(np.argmin(losses))] == 9.0
        assert sorted(losses)[0] < sorted(losses)[1]

    @pytest.mark.parametrize("tau", [0, 1, -0.1, 1.1, 0.0, 1.0])
    def test_quantile_out_of_range(self, tau):
        with pytest.raises(ValueError, match="quantile must satisfy"):
            pinball_loss([1], [1], tau)

    def test_quantile_type(self):
        with pytest.raises(TypeError, match="real number"):
            pinball_loss([1], [1], True)
        with pytest.raises(TypeError, match="real number"):
            pinball_loss([1], [1], "0.5")
        with pytest.raises(ValueError, match="finite"):
            pinball_loss([1], [1], math.nan)

    def test_validation(self):
        with pytest.raises(ValueError, match="equal length"):
            pinball_loss([1, 2], [1], 0.5)
        with pytest.raises(ValueError, match="finite"):
            pinball_loss([1, math.nan], [1, 1], 0.5)
        with pytest.raises(ValueError, match="must not be empty"):
            pinball_loss([], [], 0.5)
        with pytest.raises(ValueError, match="length 2"):
            pinball_loss([1, 2], [1, 2], 0.5, [1, 1, 1])

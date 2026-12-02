"""Aggregate expenditure, VaR, Expected Shortfall and excess of loss.

Reference expectations are derived by hand or from independent constructions
(NumPy's ``inverted_cdf`` quantile, midpoint integration of the quantile
function, sample replication), never by re-running the module's own algorithm.
"""

import itertools
import math

import numpy as np
import pytest

from healthcare_cost.financial_risk import (
    aggregate_expenditure,
    excess_of_loss,
    expected_shortfall,
    value_at_risk,
)

TEN = [7, 3, 10, 1, 9, 5, 2, 8, 6, 4]  # permutation of 1..10 (unsorted on purpose)


class TestAggregateExpenditure:
    def test_unweighted(self):
        assert aggregate_expenditure([1, 2, 3]) == 6.0

    def test_weighted(self):
        assert aggregate_expenditure([1, 2, 3], [1, 0, 2]) == 7.0

    def test_signed_values_allowed(self):
        assert aggregate_expenditure([-1.0, 1.0]) == 0.0

    def test_order_independent_exact_accumulation(self):
        # Naive left-to-right summation returns 0.0 for this vector.
        assert aggregate_expenditure([1e16, 1.0, -1e16]) == 1.0
        assert aggregate_expenditure([1e16, -1e16, 1.0]) == 1.0

    def test_invalid(self):
        with pytest.raises(ValueError, match="must not be empty"):
            aggregate_expenditure([])
        with pytest.raises(ValueError, match="finite"):
            aggregate_expenditure([1, math.nan])
        with pytest.raises(ValueError, match="nonnegative"):
            aggregate_expenditure([1, 2], [1, -1])
        with pytest.raises(ValueError, match="positive sum"):
            aggregate_expenditure([1, 2], [0, 0])


class TestValueAtRisk:
    @pytest.mark.parametrize(
        ("alpha", "expected"),
        [(0.1, 1), (0.11, 2), (0.5, 5), (0.51, 6), (0.9, 9), (0.91, 10), (0.95, 10)],
    )
    def test_unit_weight_order_statistic_ceil_n_alpha(self, alpha, expected):
        assert value_at_risk(TEN, alpha) == expected

    @pytest.mark.parametrize(("alpha", "expected"), [(0.07, 7), (0.29, 29), (0.57, 57)])
    def test_boundary_index_is_exact_not_float_drifted(self, alpha, expected):
        # ceil(100 * 0.07) evaluates to 8 in binary floating point; the
        # convention is x_(ceil(n * alpha)) with alpha read as the decimal 7/100.
        assert value_at_risk(range(1, 101), alpha) == expected

    def test_discrete_distribution_with_atoms(self):
        x = [0] * 8 + [100, 1000]
        assert value_at_risk(x, 0.8) == 0
        assert value_at_risk(x, 0.81) == 100
        assert value_at_risk(x, 0.9) == 100
        assert value_at_risk(x, 0.91) == 1000

    def test_all_ties(self):
        assert value_at_risk([5, 5, 5, 5], 0.5) == 5.0

    def test_single_observation(self):
        assert value_at_risk([42.0], 0.01) == 42.0
        assert value_at_risk([42.0], 0.99) == 42.0

    def test_negative_values_allowed(self):
        # sorted [-5, -3, -1]; ceil(3 * 0.6) = 2 -> -3
        assert value_at_risk([-5, -1, -3], 0.6) == -3.0

    def test_result_is_an_observed_value(self):
        rng = np.random.default_rng(3)
        x = rng.lognormal(size=37)
        for alpha in (0.05, 0.37, 0.5, 0.95, 0.99):
            assert value_at_risk(x, alpha) in set(x.tolist())

    def test_weighted_hand_calculated(self):
        # cumulative weights 1, 3, 4 of 4  ==  sample [10, 20, 20, 30]
        x, w = [10, 20, 30], [1, 2, 1]
        assert value_at_risk(x, 0.25, w) == 10
        assert value_at_risk(x, 0.26, w) == 20
        assert value_at_risk(x, 0.75, w) == 20
        assert value_at_risk(x, 0.76, w) == 30

    def test_weighted_equals_replicated_sample(self):
        x = np.array([4.0, 1.0, 9.0, 2.0])
        w = np.array([3, 1, 2, 5])
        replicated = np.repeat(x, w)
        for alpha in (0.1, 0.33, 0.5, 0.64, 0.9):
            assert value_at_risk(x, alpha, w) == value_at_risk(replicated, alpha)

    def test_zero_weight_observations_never_returned(self):
        assert value_at_risk([100, 1, 2], 0.99, [0, 1, 1]) == 2.0
        assert value_at_risk([100, 1, 2], 0.01, [0, 1, 1]) == 1.0
        assert value_at_risk([-100, 1, 2], 0.01, [0, 1, 1]) == 1.0

    def test_matches_numpy_inverted_cdf_quantile(self):
        # Independent implementation of the same (type 1) convention. alpha
        # values avoid exact multiples of 1/n where float comparison is ambiguous.
        rng = np.random.default_rng(99)
        for n in (7, 20, 53):
            x = rng.gamma(2.0, 500.0, size=n)
            for alpha in (0.013, 0.37, 0.5071, 0.9, 0.9731):
                if abs(alpha * n - round(alpha * n)) < 1e-6:
                    continue
                assert value_at_risk(x, alpha) == np.quantile(
                    x, alpha, method="inverted_cdf"
                )

    def test_monotone_in_alpha(self):
        rng = np.random.default_rng(5)
        x = rng.exponential(size=40)
        values = [value_at_risk(x, a) for a in np.arange(0.05, 1.0, 0.05).round(2)]
        assert values == sorted(values)

    def test_translation_and_positive_scale_equivariance(self):
        x = np.array(TEN, dtype=float)
        base = value_at_risk(x, 0.7)
        assert value_at_risk(x + 100, 0.7) == base + 100
        assert value_at_risk(3 * x, 0.7) == 3 * base

    @pytest.mark.parametrize("alpha", [0, 1, -0.1, 1.5, 0.0, 1.0])
    def test_alpha_out_of_range(self, alpha):
        with pytest.raises(ValueError, match="alpha must satisfy"):
            value_at_risk(TEN, alpha)

    def test_alpha_invalid_type_or_value(self):
        with pytest.raises(ValueError, match="finite"):
            value_at_risk(TEN, math.nan)
        with pytest.raises(TypeError, match="real number"):
            value_at_risk(TEN, True)
        with pytest.raises(TypeError, match="real number"):
            value_at_risk(TEN, "0.95")

    def test_invalid_data(self):
        with pytest.raises(ValueError, match="must not be empty"):
            value_at_risk([], 0.5)
        with pytest.raises(ValueError, match="finite"):
            value_at_risk([1, math.inf], 0.5)
        with pytest.raises(ValueError, match="positive sum"):
            value_at_risk([1, 2], 0.5, [0, 0])
        with pytest.raises(ValueError, match="length 2"):
            value_at_risk([1, 2], 0.5, [1])


class TestExpectedShortfall:
    def test_tail_exactly_whole_observations(self):
        assert expected_shortfall(TEN, 0.9) == 10.0
        assert expected_shortfall(TEN, 0.8) == 9.5  # (9 + 10) / 2
        assert expected_shortfall(TEN, 0.5) == 8.0  # mean of 6..10

    def test_fractional_tail_integrated_quantile(self):
        # alpha = 0.85: mass 0.15 = 0.05 on x_(9) and 0.10 on x_(10)
        assert expected_shortfall(TEN, 0.85) == pytest.approx(
            (0.05 * 9 + 0.10 * 10) / 0.15, rel=1e-15
        )
        assert expected_shortfall(TEN, 0.85) == pytest.approx(9.666666666666666)
        # alpha = 0.25: 0.05 * 3 + 0.1 * (4 + ... + 10) = 5.05; / 0.75
        assert expected_shortfall(TEN, 0.25) == pytest.approx(5.05 / 0.75, rel=1e-15)

    def test_tail_inside_the_last_observation(self):
        assert expected_shortfall(TEN, 0.95) == 10.0
        assert expected_shortfall(TEN, 0.999) == 10.0

    def test_atoms_integrated_definition_differs_from_naive_tail_mean(self):
        x = [0] * 8 + [100, 1000]
        # alpha=0.75: tail mass 2.5 obs = 0.5*x_(8)=0 + 100 + 1000 -> 1100 / 2.5
        assert expected_shortfall(x, 0.75) == pytest.approx(440.0)
        # Naive "mean of observations >= VaR" with VaR_0.75 = 0 would give 110.
        assert value_at_risk(x, 0.75) == 0
        naive = float(np.mean([v for v in x if v >= 0]))
        assert naive == 110.0
        assert expected_shortfall(x, 0.75) != naive
        # alpha=0.85: 0.5 * 100 + 1000 over 1.5
        assert expected_shortfall(x, 0.85) == pytest.approx(700.0)
        assert expected_shortfall(x, 0.95) == pytest.approx(1000.0)

    def test_all_ties_equals_the_constant(self):
        assert expected_shortfall([5, 5, 5], 0.4) == 5.0

    def test_single_observation(self):
        assert expected_shortfall([42.0], 0.9) == 42.0

    def test_matches_midpoint_integration_of_numpy_quantile_function(self):
        # Independent: ES = mean of Q(u) over (alpha, 1), where Q is NumPy's
        # inverted_cdf quantile. With N = 1000 n midpoints, every jump of Q
        # (at k / n) and the lower limit alpha lie on grid-cell edges, so the
        # midpoint rule is exact. alpha = a / 100 and n a multiple of 20 keep
        # both aligned.
        rng = np.random.default_rng(2024)
        n = 20
        x = rng.gamma(0.5, 2000.0, size=n)
        for a in (13, 37, 50, 71, 90, 97):
            alpha = a / 100
            grid_n = 20000
            u = (np.arange(grid_n) + 0.5) / grid_n
            tail = u[u > alpha]
            integrated = np.quantile(x, tail, method="inverted_cdf").mean()
            assert expected_shortfall(x, alpha) == pytest.approx(integrated, rel=1e-12)

    def test_weighted_hand_calculated(self):
        # sample [10, 20, 30] weights [1, 2, 1] == [10, 20, 20, 30], alpha = 0.5:
        # tail = {20, 30} -> 25
        assert expected_shortfall([10, 20, 30], 0.5, [1, 2, 1]) == pytest.approx(25.0)
        # alpha = 0.6: threshold 2.4; x=20 interval (1,3] contributes 0.6,
        # x=30 contributes 1  ->  (12 + 30) / 1.6
        assert expected_shortfall([10, 20, 30], 0.6, [1, 2, 1]) == pytest.approx(26.25)

    def test_weighted_equals_replicated_sample(self):
        x = np.array([4.0, 1.0, 9.0, 2.0])
        w = np.array([3, 1, 2, 5])
        replicated = np.repeat(x, w)
        for alpha in (0.1, 0.33, 0.5, 0.64, 0.9):
            assert expected_shortfall(x, alpha, w) == pytest.approx(
                expected_shortfall(replicated, alpha), rel=1e-14
            )

    def test_fractional_weights_scale_invariant(self):
        x, w = [3.0, 8.0, 1.0], [0.5, 1.25, 2.0]
        for scale in (1.0, 4.0, 0.125):
            assert expected_shortfall(x, 0.6, [scale * v for v in w]) == pytest.approx(
                expected_shortfall(x, 0.6, w), rel=1e-14
            )

    def test_zero_weight_observation_ignored(self):
        assert expected_shortfall([1000, 1, 2, 3], 0.5, [0, 1, 1, 1]) == pytest.approx(
            expected_shortfall([1, 2, 3], 0.5)
        )

    def test_dominates_var_and_is_bounded_by_max(self):
        rng = np.random.default_rng(8)
        for _ in range(20):
            x = rng.lognormal(sigma=1.5, size=int(rng.integers(3, 80)))
            for alpha in (0.1, 0.5, 0.8, 0.95, 0.99):
                es = expected_shortfall(x, alpha)
                assert value_at_risk(x, alpha) <= es + 1e-9 * es
                assert es <= x.max() * (1 + 1e-12)

    def test_non_decreasing_in_alpha(self):
        rng = np.random.default_rng(15)
        x = rng.exponential(size=33)
        values = [expected_shortfall(x, a) for a in np.arange(0.05, 1.0, 0.05).round(2)]
        assert all(b >= a - 1e-12 for a, b in itertools.pairwise(values))

    def test_translation_and_scale_equivariance(self):
        x = np.array(TEN, dtype=float)
        base = expected_shortfall(x, 0.85)
        assert expected_shortfall(x + 50, 0.85) == pytest.approx(base + 50, rel=1e-14)
        assert expected_shortfall(7 * x, 0.85) == pytest.approx(7 * base, rel=1e-14)

    def test_small_alpha_nearly_the_mean(self):
        # alpha = 0.001 removes 0.001 of the total probability mass, all of it
        # from the smallest value x_(1) = 1. Integrated quantile:
        # (0.099 * 1 + 0.1 * (2 + ... + 10)) / 0.999 = 5.499 / 0.999.
        assert expected_shortfall(TEN, 0.001) == pytest.approx(5.499 / 0.999, rel=1e-12)

    @pytest.mark.parametrize("alpha", [0, 1, -0.5, 2])
    def test_alpha_out_of_range(self, alpha):
        with pytest.raises(ValueError, match="alpha must satisfy"):
            expected_shortfall(TEN, alpha)

    def test_invalid_data(self):
        with pytest.raises(ValueError, match="must not be empty"):
            expected_shortfall([], 0.5)
        with pytest.raises(ValueError, match="finite"):
            expected_shortfall([1, math.nan], 0.5)
        with pytest.raises(ValueError, match="nonnegative"):
            expected_shortfall([1, 2], 0.5, [-1, 2])
        with pytest.raises(TypeError, match="real number"):
            expected_shortfall([1, 2], None)


class TestExcessOfLoss:
    def test_hand_calculated(self):
        np.testing.assert_array_equal(
            excess_of_loss([0, 100, 5000, 20000], 1000), [0, 0, 4000, 19000]
        )

    def test_equal_to_attachment_is_zero(self):
        np.testing.assert_array_equal(excess_of_loss([1000.0], 1000), [0.0])

    def test_zero_attachment_returns_expenditure(self):
        np.testing.assert_array_equal(excess_of_loss([0, 3, 7.5], 0), [0, 3, 7.5])

    def test_attachment_above_all(self):
        np.testing.assert_array_equal(excess_of_loss([1, 2, 3], 10**9), [0, 0, 0])

    def test_layer_decomposition(self):
        x = np.array([0, 50, 100, 250, 1000], dtype=float)
        d = 100
        np.testing.assert_allclose(np.minimum(x, d) + excess_of_loss(x, d), x)

    def test_output_nonnegative_and_input_not_mutated(self):
        x = np.array([5.0, 50.0])
        out = excess_of_loss(x, 20)
        assert np.all(out >= 0)
        np.testing.assert_array_equal(x, [5.0, 50.0])

    def test_numpy_scalar_attachment(self):
        np.testing.assert_array_equal(excess_of_loss([10.0], np.float64(4)), [6.0])

    def test_invalid(self):
        with pytest.raises(ValueError, match="nonnegative"):
            excess_of_loss([-1, 5], 1)
        with pytest.raises(ValueError, match="attachment must be nonnegative"):
            excess_of_loss([1, 5], -1)
        with pytest.raises(ValueError, match="finite"):
            excess_of_loss([1, 5], math.inf)
        with pytest.raises(ValueError, match="finite"):
            excess_of_loss([1, 5], math.nan)
        with pytest.raises(TypeError, match="real number"):
            excess_of_loss([1, 5], True)
        with pytest.raises(TypeError, match="real number"):
            excess_of_loss([1, 5], "10")
        with pytest.raises(ValueError, match="must not be empty"):
            excess_of_loss([], 1)

"""Top-k share, Lorenz curve and Gini coefficient on synthetic vectors."""

import math
from itertools import product
from typing import ClassVar

import numpy as np
import pytest

from healthcare_cost.statistics import (
    gini_coefficient,
    lorenz_curve,
    top_fraction_count,
    top_fraction_share,
    top_k_indices,
    top_k_share,
)


def brute_force_gini(values):
    """Definition: sum_ij |xi - xj| / (2 n^2 mean). Independent of the module."""
    n = len(values)
    mean = sum(values) / n
    total = sum(abs(a - b) for a, b in product(values, values))
    return total / (2 * n * n * mean)


class TestTopKShare:
    X: ClassVar[list[int]] = [10, 0, 30, 60]  # total 100

    @pytest.mark.parametrize(
        ("k", "expected"), [(0, 0.0), (1, 0.6), (2, 0.9), (3, 1.0), (4, 1.0)]
    )
    def test_hand_calculated(self, k, expected):
        assert top_k_share(self.X, k) == pytest.approx(expected, abs=1e-15)

    def test_k_equals_n_is_exactly_one(self):
        assert top_k_share([0.1, 0.2, 0.7, 1e-9], 4) == 1.0

    def test_order_does_not_matter(self):
        assert top_k_share([60, 30, 10, 0], 2) == top_k_share([0, 10, 60, 30], 2)

    def test_ties_at_the_cut_do_not_change_share(self):
        assert top_k_share([5, 5, 5, 5], 2) == 0.5
        assert top_k_share([9, 9, 9, 1], 2) == pytest.approx(18 / 28)

    def test_zero_total_uses_equal_share_convention(self):
        assert top_k_share([0, 0, 0, 0], 1) == 0.25
        assert top_k_share([0, 0, 0, 0], 0) == 0.0
        assert top_k_share([0, 0, 0, 0], 4) == 1.0

    def test_k_out_of_range(self):
        with pytest.raises(ValueError, match="k must satisfy"):
            top_k_share(self.X, 5)
        with pytest.raises(ValueError, match="k must satisfy"):
            top_k_share(self.X, -1)

    @pytest.mark.parametrize("bad_k", [1.5, True, "2", None])
    def test_k_type(self, bad_k):
        with pytest.raises(TypeError, match="k must be an integer"):
            top_k_share(self.X, bad_k)

    def test_numpy_integer_k_accepted(self):
        assert top_k_share(self.X, np.int64(1)) == pytest.approx(0.6)

    def test_negative_expenditure_rejected(self):
        with pytest.raises(ValueError, match="nonnegative"):
            top_k_share([1, -1, 5], 1)

    def test_nan_rejected(self):
        with pytest.raises(ValueError, match="finite"):
            top_k_share([1, math.nan], 1)

    def test_empty_rejected(self):
        with pytest.raises(ValueError, match="must not be empty"):
            top_k_share([], 0)


class TestTopKIndices:
    def test_descending_with_index_tiebreak(self):
        values = [3, 9, 9, 1, 9]
        np.testing.assert_array_equal(top_k_indices(values, 2), [1, 2])
        np.testing.assert_array_equal(top_k_indices(values, 4), [1, 2, 4, 0])
        np.testing.assert_array_equal(top_k_indices(values, 5), [1, 2, 4, 0, 3])

    def test_k_zero_is_empty(self):
        assert top_k_indices([1, 2], 0).size == 0

    def test_all_equal_picks_lowest_indices(self):
        np.testing.assert_array_equal(top_k_indices([7, 7, 7, 7], 2), [0, 1])

    def test_deterministic_across_calls(self):
        values = np.array([2, 2, 1, 2, 1, 2], dtype=float)
        first = top_k_indices(values, 3)
        for _ in range(5):
            np.testing.assert_array_equal(top_k_indices(values.copy(), 3), first)

    def test_matches_python_sort_reference_on_heavily_tied_large_input(self):
        # Large enough that unstable sorts visibly reorder ties; the reference is
        # Python's stable sort on the explicit key (-value, index).
        rng = np.random.default_rng(31)
        x = rng.integers(0, 5, size=500).astype(float)
        reference = sorted(range(x.size), key=lambda i: (-x[i], i))
        for k in (1, 37, 250, 500):
            np.testing.assert_array_equal(top_k_indices(x, k), reference[:k])

    def test_negative_values_allowed_for_ranking(self):
        np.testing.assert_array_equal(top_k_indices([-5, -1, -3], 2), [1, 2])

    def test_k_validation(self):
        with pytest.raises(ValueError, match="k must satisfy"):
            top_k_indices([1, 2], 3)
        with pytest.raises(TypeError, match="integer"):
            top_k_indices([1, 2], 1.0)


class TestTopFractionCount:
    def test_ceil_is_exact_where_float_arithmetic_drifts(self):
        # In binary floating point 100 * 0.07 == 7.000000000000001 -> ceil gives 8.
        assert top_fraction_count(100, 0.07, "ceil") == 7

    def test_floor_is_exact_where_float_arithmetic_drifts(self):
        # 100 * 0.29 == 28.999999999999996 and 100 * 0.57 == 56.99999999999999.
        assert top_fraction_count(100, 0.29, "floor") == 29
        assert top_fraction_count(100, 0.57, "floor") == 57

    @pytest.mark.parametrize(
        ("n", "fraction", "ceil", "floor", "nearest"),
        [
            (10, 0.15, 2, 1, 2),  # 1.5   -> half rounds up
            (10, 0.25, 3, 2, 3),  # 2.5   -> half rounds up (not banker's 2)
            (10, 0.34, 4, 3, 3),  # 3.4
            (10, 0.36, 4, 3, 4),  # 3.6
            (3, 0.01, 1, 0, 0),  # 0.03
            (200, 0.1, 20, 20, 20),  # exact integer
            (7, 1.0, 7, 7, 7),
            (7, 0.0, 0, 0, 0),
        ],
    )
    def test_rules(self, n, fraction, ceil, floor, nearest):
        assert top_fraction_count(n, fraction, "ceil") == ceil
        assert top_fraction_count(n, fraction, "floor") == floor
        assert top_fraction_count(n, fraction, "nearest") == nearest

    def test_default_rule_is_ceil(self):
        assert top_fraction_count(10, 0.15) == 2

    def test_positive_fraction_selects_at_least_one_unit_under_ceil(self):
        assert top_fraction_count(1000, 1e-9) == 1

    def test_invalid_fraction(self):
        for bad in (-0.1, 1.1):
            with pytest.raises(ValueError, match="fraction must satisfy"):
                top_fraction_count(10, bad)
        with pytest.raises(ValueError, match="finite"):
            top_fraction_count(10, math.nan)
        with pytest.raises(TypeError, match="real number"):
            top_fraction_count(10, "0.1")
        with pytest.raises(TypeError, match="real number"):
            top_fraction_count(10, True)

    def test_invalid_n(self):
        with pytest.raises(ValueError, match="at least 1"):
            top_fraction_count(0, 0.1)
        with pytest.raises(TypeError, match="integer"):
            top_fraction_count(10.0, 0.1)

    def test_invalid_rounding(self):
        with pytest.raises(ValueError, match="rounding must be"):
            top_fraction_count(10, 0.1, "round")  # type: ignore[arg-type]


class TestTopFractionShare:
    X: ClassVar[list[int]] = list(range(1, 11))  # total 55

    def test_top_decile(self):
        assert top_fraction_share(self.X, 0.1) == pytest.approx(10 / 55)

    def test_top_fifth(self):
        assert top_fraction_share(self.X, 0.2) == pytest.approx(19 / 55)

    def test_rounding_rule_changes_k(self):
        # 0.25 * 10 = 2.5: floor -> 2, ceil/nearest -> 3
        assert top_fraction_share(self.X, 0.25, "floor") == pytest.approx(19 / 55)
        assert top_fraction_share(self.X, 0.25, "ceil") == pytest.approx(27 / 55)
        assert top_fraction_share(self.X, 0.25, "nearest") == pytest.approx(27 / 55)

    def test_everyone(self):
        assert top_fraction_share(self.X, 1.0) == 1.0

    def test_zero_total(self):
        assert top_fraction_share([0, 0, 0, 0], 0.5) == 0.5


class TestLorenzCurve:
    def test_hand_calculated(self):
        # sorted [1, 2, 3]; cumulative 1, 3, 6 over total 6
        p, lorenz = lorenz_curve([3, 1, 2])
        np.testing.assert_allclose(p, [0, 1 / 3, 2 / 3, 1])
        np.testing.assert_allclose(lorenz, [0, 1 / 6, 3 / 6, 1])

    def test_endpoints_are_exact(self):
        p, lorenz = lorenz_curve([0.1, 0.7, 0.2, 5.0, 1e-7])
        assert (p[0], p[-1], lorenz[0], lorenz[-1]) == (0.0, 1.0, 0.0, 1.0)

    def test_perfect_equality_is_diagonal(self):
        p, lorenz = lorenz_curve([4, 4, 4, 4])
        np.testing.assert_allclose(lorenz, p)

    def test_total_concentration(self):
        _, lorenz = lorenz_curve([0, 0, 0, 10])
        np.testing.assert_allclose(lorenz, [0, 0, 0, 0, 1])

    def test_zero_total_is_line_of_equality(self):
        p, lorenz = lorenz_curve([0, 0])
        np.testing.assert_allclose(p, [0, 0.5, 1])
        np.testing.assert_allclose(lorenz, p)

    def test_single_unit(self):
        p, lorenz = lorenz_curve([42.0])
        np.testing.assert_allclose(p, [0, 1])
        np.testing.assert_allclose(lorenz, [0, 1])

    def test_permutation_invariant_and_ties_deterministic(self):
        a = lorenz_curve([2, 2, 1, 5])
        b = lorenz_curve([5, 1, 2, 2])
        np.testing.assert_array_equal(a[1], b[1])

    def test_monotone_convex_and_below_equality(self):
        rng = np.random.default_rng(20260202)
        for _ in range(25):
            x = rng.lognormal(size=int(rng.integers(2, 60)))
            p, lorenz = lorenz_curve(x)
            assert np.all(np.diff(lorenz) >= 0)
            assert np.all(np.diff(lorenz, n=2) >= -1e-12)  # convex
            assert np.all(lorenz <= p + 1e-12)

    def test_returns_new_arrays(self):
        x = np.array([1.0, 2.0])
        lorenz_curve(x)
        np.testing.assert_array_equal(x, [1.0, 2.0])

    def test_invalid(self):
        with pytest.raises(ValueError, match="nonnegative"):
            lorenz_curve([1, -2])
        with pytest.raises(ValueError, match="must not be empty"):
            lorenz_curve([])
        with pytest.raises(ValueError, match="finite"):
            lorenz_curve([1, math.inf])


class TestGini:
    @pytest.mark.parametrize(
        ("values", "expected"),
        [
            ([1, 1, 1, 1], 0.0),
            ([0, 0, 0, 1], 0.75),  # (n - 1) / n maximum
            ([0, 1], 0.5),
            ([1, 2, 3, 4], 0.25),  # sum|xi-xj| = 20, 2*16*2.5 = 80
            ([0, 0, 1, 3], 0.625),  # sum|xi-xj| = 20, 2*16*1 = 32
            ([1, 3], 0.25),  # 2 * 2 / (2 * 4 * 2)
        ],
    )
    def test_hand_calculated(self, values, expected):
        assert gini_coefficient(values) == pytest.approx(expected, abs=1e-12)

    def test_single_unit_and_zero_total(self):
        assert gini_coefficient([5.0]) == 0.0
        assert gini_coefficient([0.0]) == 0.0
        assert gini_coefficient([0, 0, 0]) == 0.0

    def test_equal_values_exactly_zero_despite_rounding(self):
        assert gini_coefficient([0.1] * 7) == 0.0
        assert gini_coefficient([1 / 3] * 11) == 0.0

    def test_matches_pairwise_definition_on_random_data(self):
        rng = np.random.default_rng(7)
        for _ in range(30):
            n = int(rng.integers(2, 40))
            x = rng.gamma(0.7, 1000.0, size=n)
            x[rng.random(n) < 0.3] = 0.0  # point mass at zero, as in spending
            if x.sum() == 0:
                continue
            assert gini_coefficient(x) == pytest.approx(
                brute_force_gini(x.tolist()), rel=1e-10, abs=1e-12
            )

    def test_equals_one_minus_twice_lorenz_area(self):
        x = [0, 0, 5, 12, 30, 30, 100]
        p, lorenz = lorenz_curve(x)
        area = sum(
            (p[i + 1] - p[i]) * (lorenz[i] + lorenz[i + 1]) / 2 for i in range(len(x))
        )
        assert gini_coefficient(x) == pytest.approx(1 - 2 * area, abs=1e-12)

    def test_scale_and_permutation_invariance(self):
        x = np.array([0.0, 3.0, 8.0, 8.0, 21.0])
        base = gini_coefficient(x)
        assert gini_coefficient(1000 * x) == pytest.approx(base, rel=1e-12)
        assert gini_coefficient(x[::-1]) == pytest.approx(base, rel=1e-12)

    def test_pigou_dalton_transfer_reduces_inequality(self):
        assert gini_coefficient([2, 2]) < gini_coefficient([1, 3])
        assert gini_coefficient([1, 3, 6]) < gini_coefficient([0, 4, 6])

    def test_bounds(self):
        rng = np.random.default_rng(11)
        for _ in range(20):
            x = rng.pareto(1.5, size=int(rng.integers(1, 50)))
            g = gini_coefficient(x)
            assert 0.0 <= g <= (len(x) - 1) / len(x) + 1e-15

    def test_invalid(self):
        with pytest.raises(ValueError, match="nonnegative"):
            gini_coefficient([-1, 1])
        with pytest.raises(ValueError, match="must not be empty"):
            gini_coefficient([])
        with pytest.raises(ValueError, match="finite"):
            gini_coefficient([math.nan, 1.0])
        with pytest.raises(ValueError, match="one-dimensional"):
            gini_coefficient([[1.0, 2.0], [3.0, 4.0]])
        with pytest.raises(TypeError, match="real numeric"):
            gini_coefficient(["1", "2"])

"""Two-part model combination: E[Y|x] = p(x) * mu(x)."""

import math

import numpy as np
import pytest

from healthcare_cost.models import expected_expenditure, expected_total_expenditure

P = [0.0, 0.5, 1.0, 0.2]
MU = [100.0, 200.0, 50.0, 10.0]  # elementwise products: 0, 100, 50, 2


class TestExpectedExpenditure:
    def test_hand_calculated(self):
        np.testing.assert_allclose(expected_expenditure(P, MU), [0.0, 100.0, 50.0, 2.0])

    def test_law_of_total_expectation_on_a_discrete_distribution(self):
        # Y = 0 w.p. 0.6, 10 w.p. 0.2, 30 w.p. 0.2.  E[Y] = 2 + 6 = 8 by direct
        # enumeration.  Two-part form: p = 0.4, mu = (0.2*10 + 0.2*30)/0.4 = 20.
        direct = 0.6 * 0 + 0.2 * 10 + 0.2 * 30
        assert expected_expenditure([0.4], [20.0])[0] == pytest.approx(direct)

    def test_boundary_probabilities(self):
        np.testing.assert_array_equal(
            expected_expenditure([0.0, 1.0], [7.0, 7.0]), [0, 7]
        )

    def test_zero_conditional_mean(self):
        np.testing.assert_array_equal(
            expected_expenditure([0.3, 1.0], [0.0, 0.0]), [0, 0]
        )

    def test_p_one_reduces_to_conditional_mean(self):
        np.testing.assert_allclose(expected_expenditure([1, 1, 1], MU[:3]), MU[:3])

    def test_input_not_mutated(self):
        p = np.array(P)
        mu = np.array(MU)
        expected_expenditure(p, mu)
        np.testing.assert_array_equal(p, P)
        np.testing.assert_array_equal(mu, MU)

    @pytest.mark.parametrize("bad_p", [1.0000001, -1e-9, 2.0])
    def test_probability_out_of_range(self, bad_p):
        with pytest.raises(ValueError, match=r"p_positive must lie in \[0, 1\]"):
            expected_expenditure([0.5, bad_p], [1.0, 1.0])

    def test_negative_conditional_mean(self):
        with pytest.raises(ValueError, match="mean_positive must be nonnegative"):
            expected_expenditure([0.5], [-1.0])

    def test_invalid_mean_even_when_probability_is_zero(self):
        with pytest.raises(ValueError, match="nonnegative"):
            expected_expenditure([0.0], [-1.0])

    @pytest.mark.parametrize("bad", [math.nan, math.inf])
    def test_nonfinite(self, bad):
        with pytest.raises(ValueError, match="finite"):
            expected_expenditure([bad], [1.0])
        with pytest.raises(ValueError, match="finite"):
            expected_expenditure([0.5], [bad])

    def test_length_mismatch(self):
        with pytest.raises(ValueError, match="equal length"):
            expected_expenditure([0.5, 0.5], [1.0])

    def test_empty(self):
        with pytest.raises(ValueError, match="must not be empty"):
            expected_expenditure([], [])


class TestExpectedTotalExpenditure:
    def test_unweighted(self):
        # 0 + 100 + 50 + 2
        assert expected_total_expenditure(P, MU) == pytest.approx(152.0)

    def test_weighted(self):
        # 1*0 + 2*100 + 1*50 + 5*2
        assert expected_total_expenditure(P, MU, [1, 2, 1, 5]) == pytest.approx(260.0)

    def test_unit_weights_equal_unweighted(self):
        assert expected_total_expenditure(P, MU, [1, 1, 1, 1]) == pytest.approx(
            expected_total_expenditure(P, MU)
        )

    def test_zero_weight_drops_person(self):
        assert expected_total_expenditure(P, MU, [1, 0, 1, 0]) == pytest.approx(50.0)

    def test_weights_scale_total_linearly(self):
        assert expected_total_expenditure(P, MU, [3, 6, 3, 15]) == pytest.approx(780.0)

    def test_negative_weight(self):
        with pytest.raises(ValueError, match="nonnegative"):
            expected_total_expenditure(P, MU, [1, 1, 1, -1])

    def test_weight_length(self):
        with pytest.raises(ValueError, match="length 4"):
            expected_total_expenditure(P, MU, [1, 1])

    def test_all_zero_weights(self):
        with pytest.raises(ValueError, match="positive sum"):
            expected_total_expenditure(P, MU, [0, 0, 0, 0])

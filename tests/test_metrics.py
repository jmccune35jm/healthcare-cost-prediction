"""Prediction metrics: hand-calculated examples, identities, validation.

Reference example (all numbers computed by hand)
    y_true = [0, 10, 20, 30]
    y_pred = [5, 10, 10, 50]
    error e = y_pred - y_true = [5, 0, -10, 20]
"""

import math

import numpy as np
import pytest

from healthcare_cost.evaluation import (
    aggregate_error,
    mean_absolute_error,
    mean_squared_error,
    prediction_bias,
    relative_aggregate_error,
    root_mean_squared_error,
)

Y = [0, 10, 20, 30]
P = [5, 10, 10, 50]
W = [1, 2, 3, 4]  # sum 10


class TestHandCalculatedUnweighted:
    def test_mae(self):
        # (5 + 0 + 10 + 20) / 4
        assert mean_absolute_error(Y, P) == pytest.approx(8.75, abs=1e-12)

    def test_mse(self):
        # (25 + 0 + 100 + 400) / 4
        assert mean_squared_error(Y, P) == pytest.approx(131.25, abs=1e-12)

    def test_rmse(self):
        # sqrt(131.25) = 11.4564392373896...
        assert root_mean_squared_error(Y, P) == pytest.approx(
            11.4564392373896, rel=1e-12
        )

    def test_bias_positive_means_overprediction(self):
        # (5 + 0 - 10 + 20) / 4
        assert prediction_bias(Y, P) == pytest.approx(3.75, abs=1e-12)
        assert prediction_bias([10, 10], [0, 0]) == pytest.approx(-10.0)  # under
        assert prediction_bias([0, 0], [10, 10]) == pytest.approx(10.0)  # over

    def test_aggregate_error(self):
        # sum(pred) = 75, sum(true) = 60
        assert aggregate_error(Y, P) == pytest.approx(15.0, abs=1e-12)

    def test_relative_aggregate_error(self):
        assert relative_aggregate_error(Y, P) == pytest.approx(0.25, abs=1e-12)


class TestHandCalculatedWeighted:
    def test_mae(self):
        # (1*5 + 2*0 + 3*10 + 4*20) / 10
        assert mean_absolute_error(Y, P, W) == pytest.approx(11.5, abs=1e-12)

    def test_mse(self):
        # (1*25 + 0 + 3*100 + 4*400) / 10
        assert mean_squared_error(Y, P, W) == pytest.approx(192.5, abs=1e-12)

    def test_bias(self):
        # (5 + 0 - 30 + 80) / 10
        assert prediction_bias(Y, P, W) == pytest.approx(5.5, abs=1e-12)

    def test_aggregate_error(self):
        # sum w*pred = 5+20+30+200 = 255 ; sum w*true = 0+20+60+120 = 200
        assert aggregate_error(Y, P, W) == pytest.approx(55.0, abs=1e-12)

    def test_relative_aggregate_error(self):
        assert relative_aggregate_error(Y, P, W) == pytest.approx(0.275, abs=1e-12)

    def test_zero_weight_removes_observation(self):
        w = [0, 1, 0, 1]  # keeps (10, 10) and (30, 50): errors 0 and 20
        assert mean_absolute_error(Y, P, w) == pytest.approx(10.0)
        assert prediction_bias(Y, P, w) == pytest.approx(10.0)
        assert mean_squared_error(Y, P, w) == pytest.approx(200.0)

    def test_integer_weights_equal_replication(self):
        # Independent construction: replicate row i w_i times, no weights.
        yy = np.repeat(Y, W)
        pp = np.repeat(P, W)
        assert mean_absolute_error(Y, P, W) == pytest.approx(
            mean_absolute_error(yy, pp)
        )
        assert mean_squared_error(Y, P, W) == pytest.approx(mean_squared_error(yy, pp))
        assert aggregate_error(Y, P, W) == pytest.approx(aggregate_error(yy, pp))

    def test_means_are_invariant_to_weight_scale_totals_are_not(self):
        w7 = [7 * v for v in W]
        assert mean_absolute_error(Y, P, w7) == pytest.approx(11.5)
        assert prediction_bias(Y, P, w7) == pytest.approx(5.5)
        assert aggregate_error(Y, P, w7) == pytest.approx(7 * 55.0)
        # The relative error is a ratio of totals, hence scale-free.
        assert relative_aggregate_error(Y, P, w7) == pytest.approx(0.275)


class TestIdentitiesAndBoundaries:
    def test_perfect_prediction_gives_zero(self):
        for f in (
            mean_absolute_error,
            mean_squared_error,
            root_mean_squared_error,
            prediction_bias,
            aggregate_error,
            relative_aggregate_error,
        ):
            assert f(Y, Y) == 0.0

    def test_rmse_squared_is_mse(self):
        assert root_mean_squared_error(Y, P, W) ** 2 == pytest.approx(
            mean_squared_error(Y, P, W)
        )

    def test_unweighted_aggregate_is_n_times_bias(self):
        assert aggregate_error(Y, P) == pytest.approx(len(Y) * prediction_bias(Y, P))

    def test_weighted_aggregate_is_weight_total_times_bias(self):
        assert aggregate_error(Y, P, W) == pytest.approx(
            sum(W) * prediction_bias(Y, P, W)
        )

    def test_rmse_at_least_mae(self):
        assert root_mean_squared_error(Y, P) >= mean_absolute_error(Y, P)

    def test_bias_cannot_exceed_mae_in_magnitude(self):
        assert abs(prediction_bias(Y, P)) <= mean_absolute_error(Y, P)

    def test_single_observation(self):
        assert mean_absolute_error([4.0], [1.0]) == 3.0
        assert prediction_bias([4.0], [1.0]) == -3.0
        assert mean_squared_error([4.0], [1.0]) == 9.0

    def test_negative_predictions_are_allowed(self):
        # linear models can predict negative spending
        assert prediction_bias([0.0, 10.0], [-5.0, 10.0]) == pytest.approx(-2.5)

    def test_inputs_are_not_mutated(self):
        y = np.array(Y, dtype=float)
        p = np.array(P, dtype=float)
        w = np.array(W, dtype=float)
        mean_absolute_error(y, p, w)
        np.testing.assert_array_equal(y, Y)
        np.testing.assert_array_equal(p, P)
        np.testing.assert_array_equal(w, W)

    def test_returns_python_float(self):
        assert type(mean_absolute_error(Y, P)) is float
        assert type(aggregate_error(Y, P)) is float


class TestRelativeAggregateErrorZeroDenominator:
    def test_zero_actual_and_zero_predicted_is_zero(self):
        assert relative_aggregate_error([0, 0, 0], [0, 0, 0]) == 0.0

    def test_zero_actual_nonzero_predicted_is_nan(self):
        assert math.isnan(relative_aggregate_error([0, 0, 0], [0, 1, 0]))

    def test_zero_total_weight_on_nonzero_actuals(self):
        # Observed weighted total is 0 because the only positive actual has
        # zero weight; predicted weighted total is 2.
        assert math.isnan(relative_aggregate_error([0, 5], [2, 9], [1, 0]))

    def test_negative_actuals_rejected(self):
        with pytest.raises(ValueError, match="y_true must be nonnegative"):
            relative_aggregate_error([-1.0, 2.0], [0.0, 0.0])

    def test_underprediction_is_negative(self):
        assert relative_aggregate_error([10, 10], [5, 5]) == pytest.approx(-0.5)


ALL_METRICS = [
    mean_absolute_error,
    mean_squared_error,
    root_mean_squared_error,
    prediction_bias,
    aggregate_error,
    relative_aggregate_error,
]


@pytest.mark.parametrize("metric", ALL_METRICS)
class TestInvalidInputs:
    def test_length_mismatch(self, metric):
        with pytest.raises(ValueError, match="equal length"):
            metric([1, 2, 3], [1, 2])

    def test_empty(self, metric):
        with pytest.raises(ValueError, match="must not be empty"):
            metric([], [])

    @pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
    def test_nonfinite_values(self, metric, bad):
        with pytest.raises(ValueError, match="finite"):
            metric([1.0, bad], [1.0, 1.0])
        with pytest.raises(ValueError, match="finite"):
            metric([1.0, 1.0], [1.0, bad])

    def test_not_one_dimensional(self, metric):
        with pytest.raises(ValueError, match="one-dimensional"):
            metric([[1.0, 2.0]], [[1.0, 2.0]])
        with pytest.raises(ValueError, match="one-dimensional"):
            metric(3.0, 3.0)

    def test_non_numeric(self, metric):
        with pytest.raises(TypeError, match="real numeric"):
            metric(["a", "b"], [1, 2])
        with pytest.raises(TypeError, match="real numeric"):
            metric([True, False], [1, 0])

    def test_negative_weight(self, metric):
        with pytest.raises(ValueError, match="sample_weight must be nonnegative"):
            metric([1, 2], [1, 2], [1, -1])

    def test_weight_length_mismatch(self, metric):
        with pytest.raises(ValueError, match="sample_weight must have length 2"):
            metric([1, 2], [1, 2], [1, 1, 1])

    def test_all_zero_weights(self, metric):
        with pytest.raises(ValueError, match="positive sum"):
            metric([1, 2], [1, 2], [0, 0])

    def test_nan_weight(self, metric):
        with pytest.raises(ValueError, match="finite"):
            metric([1, 2], [1, 2], [1, math.nan])
